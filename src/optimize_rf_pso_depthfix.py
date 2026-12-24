"""Task 9 re-run with max_depth ordered [5, ..., 40, None] (None = unlimited depth last).
Outputs go to results/part3/task9_depth_fix/ so the original Task 9 results are untouched."""
import json
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "results" / "part3" / "selected_data.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "part3" / "task9_depth_fix"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

data = np.load(DATA_PATH)
X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

N_PARTICLES = 8
N_ITERATIONS = 8

W = 0.7
C1 = 1.5
C2 = 1.5

rng = np.random.default_rng(RANDOM_SEED)

LOWER = np.array([50, 0, 2, 1], dtype=float)
UPPER = np.array([300, 6, 20, 10], dtype=float)

MAX_DEPTH_OPTIONS = [5, 10, 15, 20, 30, 40, None]  # None (unlimited depth) LAST so the integer index is ordered by depth

evaluation_cache = {}
history = []

def decode_position(position):
    values = np.rint(position).astype(int)

    return {
        "n_estimators": int(np.clip(values[0], 50, 300)),
        "max_depth": MAX_DEPTH_OPTIONS[
            int(np.clip(values[1], 0, 6))
        ],
        "min_samples_split": int(np.clip(values[2], 2, 20)),
        "min_samples_leaf": int(np.clip(values[3], 1, 10))
    }

def evaluate(position):
    params = decode_position(position)

    cache_key = tuple(
        str(params[key])
        for key in [
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf"
        ]
    )

    if cache_key in evaluation_cache:
        return evaluation_cache[cache_key]

    model = RandomForestClassifier(
        **params,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    runtime = time.time() - start

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    objective = 1 - macro_f1
    evaluation_cache[cache_key] = (
        objective, macro_f1, runtime
    )

    return objective, macro_f1, runtime

positions = rng.uniform(
    LOWER,
    UPPER,
    size=(N_PARTICLES, len(LOWER))
)

velocities = np.zeros_like(positions)

personal_best_positions = positions.copy()
personal_best_scores = np.full(N_PARTICLES, np.inf)

global_best_position = None
global_best_score = np.inf
global_best_f1 = 0.0

print("Starting PSO Hyperparameter Optimization")
print("Seed:", RANDOM_SEED)
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Particles:", N_PARTICLES)
print("Iterations:", N_ITERATIONS)

for iteration in range(N_ITERATIONS):
    print(f"\n========== Iteration {iteration + 1} ==========")

    for particle in range(N_PARTICLES):
        objective, macro_f1, runtime = evaluate(
            positions[particle]
        )

        params = decode_position(positions[particle])

        history.append({
            "Iteration": iteration + 1,
            "Particle": particle + 1,
            "Objective": objective,
            "Macro_F1": macro_f1,
            "Runtime_Seconds": runtime,
            **params
        })

        if objective < personal_best_scores[particle]:
            personal_best_scores[particle] = objective
            personal_best_positions[particle] = (
                positions[particle].copy()
            )

        if objective < global_best_score:
            global_best_score = objective
            global_best_position = positions[particle].copy()
            global_best_f1 = macro_f1

        print(
            f"Particle {particle + 1}: "
            f"Macro-F1={macro_f1:.5f}, "
            f"Objective={objective:.5f}"
        )

    print("Best Macro-F1 so far:", round(global_best_f1, 5))

    r1 = rng.random(positions.shape)
    r2 = rng.random(positions.shape)

    velocities = (
        W * velocities
        + C1 * r1 * (personal_best_positions - positions)
        + C2 * r2 * (global_best_position - positions)
    )

    positions = np.clip(
        positions + velocities,
        LOWER,
        UPPER
    )

best_params = decode_position(global_best_position)

history_path = OUTPUT_DIR / f"task9_pso_seed{RANDOM_SEED}_history.csv"
results_df = pd.DataFrame(history)
results_df.to_csv(history_path, index=False)

best_result = {
    "algorithm": "Particle Swarm Optimization",
    "objective": "1 - validation_macro_f1",
    "best_objective": float(global_best_score),
    "best_validation_macro_f1": float(global_best_f1),
    "best_hyperparameters": best_params,
    "particles": N_PARTICLES,
    "iterations": N_ITERATIONS,
    "unique_evaluations": len(evaluation_cache),
    "total_particle_evaluations": len(history),
    "random_seed": RANDOM_SEED
}

best_path = OUTPUT_DIR / f"task9_pso_seed{RANDOM_SEED}_best.json"

with open(best_path, "w", encoding="utf-8") as file:
    json.dump(best_result, file, indent=4)

print("\n========== BEST PSO RESULT ==========")
print(json.dumps(best_result, indent=4))
print("\nSaved:")
print(history_path)
print(best_path)
