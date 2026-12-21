
import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# ============================================================
# 1. Paths and configuration
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

ARRAYS_PATH = ROOT / "datasets" / "splits" / "arrays.npz"
FEATURE_NAMES_PATH = ROOT / "datasets" / "splits" / "feature_names.json"

N_ITERATIONS = 900

INITIAL_TEMPERATURE = 1.0
FINAL_TEMPERATURE = 0.001

LAMBDA = 0.05
RF_ESTIMATORS = 50


# ============================================================
# 2. Arguments
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)

args = parser.parse_args()
RANDOM_SEED = args.seed

rng = np.random.default_rng(RANDOM_SEED)


# ============================================================
# 3. Load data
# ============================================================

data = np.load(ARRAYS_PATH)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

with open(FEATURE_NAMES_PATH, "r") as f:
    feature_names_data = json.load(f)

if isinstance(feature_names_data, dict):
    feature_names = feature_names_data["feature_names"]
else:
    feature_names = feature_names_data

feature_names = list(feature_names)

assert X_train.shape[1] == len(feature_names)
assert X_val.shape[1] == len(feature_names)


# ============================================================
# 4. Build the same feature groups
# ============================================================

groups = {}

for idx, name in enumerate(feature_names):

    if name.startswith("num__"):
        group_name = name.replace("num__", "", 1)

    elif name.startswith("cat__"):
        categorical_name = name.replace("cat__", "", 1)
        group_name = categorical_name.split("_", 1)[0]

    else:
        group_name = name

    groups.setdefault(group_name, []).append(idx)

group_names = list(groups.keys())
group_indices = [groups[name] for name in group_names]

N_GROUPS = len(group_names)
N_FEATURES = len(feature_names)

assert N_GROUPS == 41, f"Expected 41 groups, found {N_GROUPS}"

print("=" * 60)
print("GROUPED SIMULATED ANNEALING")
print("=" * 60)

print(f"Training shape: {X_train.shape}")
print(f"Validation shape: {X_val.shape}")
print(f"Encoded features: {N_FEATURES}")
print(f"Feature groups: {N_GROUPS}")
print(f"Random seed: {RANDOM_SEED}")


# ============================================================
# 5. Output directory
# ============================================================

OUTPUT_DIR = (
    ROOT / "results" / "part2"
    / "sa_30_30_lambda005" / f"seed_{RANDOM_SEED}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESULT_PATH = OUTPUT_DIR / "sa_result.json"
SELECTED_DATA_PATH = OUTPUT_DIR / "selected_data.npz"


# ============================================================
# 6. Baseline
# ============================================================

print("\nCalculating baseline Macro-F1...")

baseline_model = RandomForestClassifier(
    n_estimators=RF_ESTIMATORS,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_val)

baseline_macro_f1 = f1_score(
    y_val,
    baseline_predictions,
    average="macro",
    zero_division=0
)

print(f"Baseline Macro-F1: {baseline_macro_f1:.6f}")


# ============================================================
# 7. Fitness evaluation with caching
# ============================================================

fitness_cache = {}
evaluation_requests = 0


def evaluate(position):

    global evaluation_requests

    evaluation_requests += 1

    key = tuple(position.astype(int))

    if key in fitness_cache:
        return fitness_cache[key]

    selected_groups = np.where(position == 1)[0]

    if len(selected_groups) == 0:
        return -1.0, 0.0

    selected_encoded_indices = []

    for group_idx in selected_groups:
        selected_encoded_indices.extend(group_indices[group_idx])

    selected_encoded_indices = np.array(
        selected_encoded_indices, dtype=int
    )

    model = RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    model.fit(X_train[:, selected_encoded_indices], y_train)

    predictions = model.predict(X_val[:, selected_encoded_indices])

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    penalty = LAMBDA * len(selected_groups) / N_GROUPS

    fitness = macro_f1 - penalty

    result = (fitness, macro_f1)
    fitness_cache[key] = result

    return result


# ============================================================
# 8. Initialize solution
# ============================================================

optimization_start_time = time.perf_counter()

current_position = rng.integers(0, 2, size=N_GROUPS)

if np.sum(current_position) == 0:
    current_position[rng.integers(0, N_GROUPS)] = 1

current_fitness, current_macro_f1 = evaluate(current_position)

best_position = current_position.copy()
best_fitness = current_fitness
best_macro_f1 = current_macro_f1

history = []


# ============================================================
# 9. Simulated Annealing
# ============================================================

print("\nStarting Simulated Annealing...")

for iteration in range(1, N_ITERATIONS + 1):

    progress = (iteration - 1) / max(N_ITERATIONS - 1, 1)

    temperature = (
        INITIAL_TEMPERATURE
        * (FINAL_TEMPERATURE / INITIAL_TEMPERATURE) ** progress
    )

    # Generate a neighboring solution by flipping one group
    neighbor = current_position.copy()

    flip_idx = rng.integers(0, N_GROUPS)
    neighbor[flip_idx] = 1 - neighbor[flip_idx]

    # Avoid empty solutions
    if np.sum(neighbor) == 0:
        neighbor[flip_idx] = 1

    neighbor_fitness, neighbor_macro_f1 = evaluate(neighbor)

    delta = neighbor_fitness - current_fitness

    # Acceptance rule
    if delta > 0:
        accept = True
    else:
        probability = np.exp(
            np.clip(delta / max(temperature, 1e-12), -700, 0)
        )
        accept = rng.random() < probability

    if accept:
        current_position = neighbor.copy()
        current_fitness = neighbor_fitness
        current_macro_f1 = neighbor_macro_f1

    # Update global best
    if current_fitness > best_fitness:
        best_position = current_position.copy()
        best_fitness = current_fitness
        best_macro_f1 = current_macro_f1

    history.append({
        "iteration": iteration,
        "temperature": float(temperature),
        "current_fitness": float(current_fitness),
        "best_fitness": float(best_fitness),
        "best_macro_f1": float(best_macro_f1),
        "selected_groups": int(np.sum(best_position))
    })

    if iteration % 25 == 0 or iteration == 1:
        print(
            f"Iteration {iteration:03d}/{N_ITERATIONS} | "
            f"T={temperature:.5f} | "
            f"Best Fitness={best_fitness:.5f} | "
            f"Macro-F1={best_macro_f1:.5f} | "
            f"Groups={np.sum(best_position)} | "
            f"Unique Evaluations={len(fitness_cache)}"
        )


# ============================================================
# 10. Prepare selected features
# ============================================================

selected_group_indices = np.where(best_position == 1)[0]

selected_group_names = [
    group_names[i] for i in selected_group_indices
]

selected_encoded_indices = []

for group_idx in selected_group_indices:
    selected_encoded_indices.extend(group_indices[group_idx])

selected_encoded_indices = np.array(
    selected_encoded_indices, dtype=int
)

selected_encoded_names = [
    feature_names[i] for i in selected_encoded_indices
]


# ============================================================
# 11. Save results
# ============================================================

result = {
    "algorithm": "Grouped Simulated Annealing",
    "seed": RANDOM_SEED,

    "baseline_macro_f1": float(baseline_macro_f1),

    "best_macro_f1": float(best_macro_f1),
    "best_fitness": float(best_fitness),

    "selected_group_indices": selected_group_indices.tolist(),
    "selected_group_names": selected_group_names,

    "selected_encoded_indices": selected_encoded_indices.tolist(),
    "selected_encoded_names": selected_encoded_names,

    "selected_group_count": int(len(selected_group_indices)),
    "total_group_count": int(N_GROUPS),

    "selected_encoded_count": int(len(selected_encoded_indices)),
    "total_encoded_count": int(N_FEATURES),

    "evaluation_requests": int(evaluation_requests),
    "unique_evaluations": int(len(fitness_cache)),

    "sa_config": {
        "iterations": N_ITERATIONS,
        "initial_temperature": INITIAL_TEMPERATURE,
        "final_temperature": FINAL_TEMPERATURE,
        "neighbor_method": "Flip one feature group",
        "lambda": LAMBDA,
        "rf_estimators": RF_ESTIMATORS,
        "fitness": (
            "Macro-F1 - lambda * "
            "(selected_groups / total_groups)"
        )
    },

    "history": history
}

with open(RESULT_PATH, "w") as f:
    json.dump(result, f, indent=4)

np.savez_compressed(
    SELECTED_DATA_PATH,
    X_train=X_train[:, selected_encoded_indices],
    y_train=y_train,
    X_val=X_val[:, selected_encoded_indices],
    y_val=y_val,
    selected_indices=selected_encoded_indices,
    selected_group_indices=selected_group_indices
)

# Runtime includes SA initialization, optimization, and saving final artifacts.
# Data loading and baseline model evaluation are intentionally excluded.
optimization_runtime_seconds = time.perf_counter() - optimization_start_time

RUNTIME_PATH = OUTPUT_DIR / "runtime.json"

runtime_result = {
    "algorithm": "Grouped Simulated Annealing",
    "seed": RANDOM_SEED,
    "runtime_seconds": float(optimization_runtime_seconds),
    "runtime_minutes": float(optimization_runtime_seconds / 60),
    "runtime_scope": (
        "SA initialization, optimization loop, and saving final result artifacts; "
        "excludes data loading and baseline evaluation"
    )
}

with open(RUNTIME_PATH, "w") as f:
    json.dump(runtime_result, f, indent=4)

print(f"Runtime: {optimization_runtime_seconds:.2f} seconds "
      f"({optimization_runtime_seconds / 60:.2f} minutes)")

print("\n" + "=" * 60)
print("SIMULATED ANNEALING COMPLETED")
print("=" * 60)

print(f"Baseline Macro-F1: {baseline_macro_f1:.6f}")
print(f"Best Macro-F1: {best_macro_f1:.6f}")
print(f"Best Fitness: {best_fitness:.6f}")

print(f"Selected groups: {len(selected_group_indices)} / {N_GROUPS}")
print(
    f"Selected encoded features: "
    f"{len(selected_encoded_indices)} / {N_FEATURES}"
)

print(f"Unique evaluations: {len(fitness_cache)}")
print(f"Evaluation requests: {evaluation_requests}")

print(f"\nResults directory: {OUTPUT_DIR}")
