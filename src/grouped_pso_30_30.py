import time
import argparse
import json
import pickle
import sys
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

N_PARTICLES = 30
NUM_ITERATIONS = 30

W_MAX = 0.9
W_MIN = 0.4

C1 = 1.5
C2 = 1.5

V_MAX = 4.0

LAMBDA = 0.05

RF_ESTIMATORS = 50


# ============================================================
# 2. Arguments
# ============================================================

parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--resume",
    action="store_true",
    help="Resume from the latest checkpoint."
)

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
    if "feature_names" in feature_names_data:
        feature_names = feature_names_data["feature_names"]
    else:
        raise ValueError(
            "Could not find 'feature_names' in feature_names.json"
        )
else:
    feature_names = feature_names_data

feature_names = list(feature_names)

assert X_train.shape[1] == len(feature_names)
assert X_val.shape[1] == len(feature_names)


# ============================================================
# 4. Build the same 41 feature groups used by GA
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

    if group_name not in groups:
        groups[group_name] = []

    groups[group_name].append(idx)


group_names = list(groups.keys())

group_indices = [
    groups[group_name] for group_name in group_names
]

N_GROUPS = len(group_names)
N_FEATURES = len(feature_names)

assert N_GROUPS == 41, (
    f"Expected 41 groups, but found {N_GROUPS}"
)

print("=" * 60)
print("GROUPED BINARY PSO")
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
    ROOT
    / "results"
    / "part2"
    / "pso_pop30_iter30_lambda005"
    / f"seed_{RANDOM_SEED}"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHECKPOINT_PATH = OUTPUT_DIR / "pso_checkpoint.pkl"
RESULT_PATH = OUTPUT_DIR / "pso_result.json"
SELECTED_DATA_PATH = OUTPUT_DIR / "selected_data.npz"


# ============================================================
# 6. Baseline evaluation using all features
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

    selected_group_indices = np.where(position == 1)[0]

    if len(selected_group_indices) == 0:
        return -1.0, 0.0

    selected_encoded_indices = []

    for group_idx in selected_group_indices:
        selected_encoded_indices.extend(
            group_indices[group_idx]
        )

    selected_encoded_indices = np.array(
        selected_encoded_indices,
        dtype=int
    )

    model = RandomForestClassifier(
        n_estimators=RF_ESTIMATORS,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    model.fit(
        X_train[:, selected_encoded_indices],
        y_train
    )

    predictions = model.predict(
        X_val[:, selected_encoded_indices]
    )

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    penalty = (
        LAMBDA
        * len(selected_group_indices)
        / N_GROUPS
    )

    fitness = macro_f1 - penalty

    result = (fitness, macro_f1)

    fitness_cache[key] = result

    return result


# ============================================================
# 8. Helper functions
# ============================================================

def sigmoid(x):

    x = np.clip(x, -50, 50)

    return 1.0 / (1.0 + np.exp(-x))


def save_checkpoint(state):

    temporary_path = CHECKPOINT_PATH.with_suffix(".tmp")

    with open(temporary_path, "wb") as f:
        pickle.dump(state, f)

    temporary_path.replace(CHECKPOINT_PATH)


def save_final_results(
    best_position,
    best_fitness,
    best_macro_f1,
    history
):

    selected_group_indices = np.where(
        best_position == 1
    )[0]

    selected_group_names = [
        group_names[i]
        for i in selected_group_indices
    ]

    selected_encoded_indices = []

    for group_idx in selected_group_indices:
        selected_encoded_indices.extend(
            group_indices[group_idx]
        )

    selected_encoded_indices = np.array(
        selected_encoded_indices,
        dtype=int
    )

    selected_encoded_names = [
        feature_names[i]
        for i in selected_encoded_indices
    ]

    result = {
        "algorithm": "Grouped Binary PSO",
        "seed": RANDOM_SEED,

        "baseline_macro_f1": float(baseline_macro_f1),

        "best_macro_f1": float(best_macro_f1),
        "best_fitness": float(best_fitness),

        "selected_group_indices": (
            selected_group_indices.tolist()
        ),

        "selected_group_names": selected_group_names,

        "selected_encoded_indices": (
            selected_encoded_indices.tolist()
        ),

        "selected_encoded_names": selected_encoded_names,

        "selected_group_count": int(
            len(selected_group_indices)
        ),

        "total_group_count": int(N_GROUPS),

        "selected_encoded_count": int(
            len(selected_encoded_indices)
        ),

        "total_encoded_count": int(N_FEATURES),

        "evaluation_requests": int(evaluation_requests),

        "unique_evaluations": int(len(fitness_cache)),

        "pso_config": {
            "particles": N_PARTICLES,
            "iterations": NUM_ITERATIONS,
            "w_max": W_MAX,
            "w_min": W_MIN,
            "c1": C1,
            "c2": C2,
            "v_max": V_MAX,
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

    print("\nFinal results saved:")
    print(RESULT_PATH)
    print(SELECTED_DATA_PATH)


# ============================================================
# 9. Initialize or resume PSO
# ============================================================
optimization_start_time = time.perf_counter()
if args.resume and CHECKPOINT_PATH.exists():

    print("\nResuming from checkpoint...")

    with open(CHECKPOINT_PATH, "rb") as f:
        state = pickle.load(f)

    positions = state["positions"]
    velocities = state["velocities"]

    personal_best_positions = state["personal_best_positions"]
    personal_best_fitness = state["personal_best_fitness"]
    personal_best_f1 = state["personal_best_f1"]

    global_best_position = state["global_best_position"]
    global_best_fitness = state["global_best_fitness"]
    global_best_f1 = state["global_best_f1"]

    history = state["history"]
    fitness_cache = state["fitness_cache"]

    evaluation_requests = state["evaluation_requests"]
    start_iteration = state["iteration"] + 1

    rng.bit_generator.state = state["rng_state"]

    print(f"Resuming from iteration {start_iteration}")

else:

    print("\nInitializing particles...")

    # Binary positions: 0 or 1
    positions = rng.integers(
        0,
        2,
        size=(N_PARTICLES, N_GROUPS)
    )

    # Ensure every particle selects at least one group
    for i in range(N_PARTICLES):

        if np.sum(positions[i]) == 0:

            random_idx = rng.integers(0, N_GROUPS)

            positions[i, random_idx] = 1

    # Initial velocities
    velocities = rng.uniform(
        -1,
        1,
        size=(N_PARTICLES, N_GROUPS)
    )

    personal_best_positions = positions.copy()

    personal_best_fitness = np.full(
        N_PARTICLES,
        -np.inf
    )

    personal_best_f1 = np.zeros(N_PARTICLES)

    global_best_position = None
    global_best_fitness = -np.inf
    global_best_f1 = 0.0

    history = []

    evaluation_requests = 0

    # Evaluate initial population
    print("\nEvaluating initial particles...")

    for i in range(N_PARTICLES):

        fitness, macro_f1 = evaluate(positions[i])

        personal_best_fitness[i] = fitness
        personal_best_f1[i] = macro_f1

        if fitness > global_best_fitness:

            global_best_fitness = fitness
            global_best_f1 = macro_f1
            global_best_position = positions[i].copy()

    history.append({
        "iteration": 1,
        "best_fitness": float(global_best_fitness),
        "best_macro_f1": float(global_best_f1),
        "selected_groups": int(
            np.sum(global_best_position)
        )
    })

    start_iteration = 2


# ============================================================
# 10. Main Binary PSO loop
# ============================================================

print("\nStarting PSO optimization...")

for iteration in range(start_iteration, NUM_ITERATIONS + 1):

    # Linearly decreasing inertia:
    # First update = 0.9
    # Last update  = 0.4

    update_step = iteration - 2

    total_updates = NUM_ITERATIONS - 1

    w = (
        W_MAX
        - (W_MAX - W_MIN)
        * update_step
        / total_updates
    )

    for i in range(N_PARTICLES):

        r1 = rng.random(N_GROUPS)
        r2 = rng.random(N_GROUPS)

        # Standard PSO velocity update
        velocities[i] = (
            w * velocities[i]

            + C1 * r1 * (
                personal_best_positions[i]
                - positions[i]
            )

            + C2 * r2 * (
                global_best_position
                - positions[i]
            )
        )

        # Velocity clipping
        velocities[i] = np.clip(
            velocities[i],
            -V_MAX,
            V_MAX
        )

        # Convert velocity into probabilities
        probabilities = sigmoid(velocities[i])

        # Binary position update
        positions[i] = (
            rng.random(N_GROUPS) < probabilities
        ).astype(int)

        # Prevent empty particles
        if np.sum(positions[i]) == 0:

            random_idx = rng.integers(0, N_GROUPS)

            positions[i, random_idx] = 1

        # Evaluate new position
        fitness, macro_f1 = evaluate(positions[i])

        # Update personal best
        if fitness > personal_best_fitness[i]:

            personal_best_fitness[i] = fitness

            personal_best_f1[i] = macro_f1

            personal_best_positions[i] = (
                positions[i].copy()
            )

        # Update global best
        if fitness > global_best_fitness:

            global_best_fitness = fitness

            global_best_f1 = macro_f1

            global_best_position = positions[i].copy()

    # Save iteration history
    history.append({
        "iteration": iteration,
        "inertia_weight": float(w),
        "best_fitness": float(global_best_fitness),
        "best_macro_f1": float(global_best_f1),
        "selected_groups": int(
            np.sum(global_best_position)
        )
    })

    # Save complete checkpoint
    state = {
        "iteration": iteration,

        "positions": positions,
        "velocities": velocities,

        "personal_best_positions": personal_best_positions,
        "personal_best_fitness": personal_best_fitness,
        "personal_best_f1": personal_best_f1,

        "global_best_position": global_best_position,
        "global_best_fitness": global_best_fitness,
        "global_best_f1": global_best_f1,

        "history": history,

        "fitness_cache": fitness_cache,

        "evaluation_requests": evaluation_requests,

        "rng_state": rng.bit_generator.state
    }

    save_checkpoint(state)

    print(
        f"Iteration {iteration:02d}/{NUM_ITERATIONS} | "
        f"W={w:.3f} | "
        f"Best Fitness={global_best_fitness:.5f} | "
        f"Macro-F1={global_best_f1:.5f} | "
        f"Groups={np.sum(global_best_position)} | "
        f"Unique Evaluations={len(fitness_cache)}"
    )


# ============================================================
# 11. Save final results
# ============================================================

save_final_results(
    global_best_position,
    global_best_fitness,
    global_best_f1,
    history
)

# ============================================================
# 12. Save optimization runtime
# ============================================================

optimization_runtime_seconds = (
    time.perf_counter() - optimization_start_time
)

runtime_data = {
    "algorithm": "Grouped Binary PSO",
    "seed": RANDOM_SEED,
    "optimization_runtime_seconds": optimization_runtime_seconds,
    "optimization_runtime_minutes": optimization_runtime_seconds / 60,
    "runtime_definition": (
        "Includes PSO initialization, optimization loop, "
        "and saving final results; "
        "excludes data loading and baseline evaluation."
    )
}

RUNTIME_PATH = OUTPUT_DIR / "runtime.json"

with open(RUNTIME_PATH, "w") as f:
    json.dump(runtime_data, f, indent=4)

print(
    f"\nOptimization Runtime: "
    f"{optimization_runtime_seconds:.2f} seconds "
    f"({optimization_runtime_seconds / 60:.2f} minutes)"
)

print(f"Runtime saved to: {RUNTIME_PATH}")

print("\n" + "=" * 60)
print("PSO COMPLETED")
print("=" * 60)

print(f"Baseline Macro-F1: {baseline_macro_f1:.6f}")
print(f"Best Macro-F1: {global_best_f1:.6f}")
print(f"Best Fitness: {global_best_fitness:.6f}")

print(
    f"Selected groups: "
    f"{np.sum(global_best_position)} / {N_GROUPS}"
)

print(
    f"Unique evaluations: {len(fitness_cache)}"
)

print(
    f"Evaluation requests: {evaluation_requests}"
)

print(f"\nResults directory: {OUTPUT_DIR}")
