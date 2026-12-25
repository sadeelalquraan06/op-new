"""Task 9 re-run with max_depth ordered [5, ..., 40, None] (None = unlimited depth last).
Outputs go to results/part3/task9_depth_fix/ so the original Task 9 results are untouched."""
import json
import sys
import time
import math
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "results" / "part3" / "selected_data.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "part3" / "task9_depth_fix"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

data = np.load(DATA_PATH)
X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]

MAX_DEPTH_OPTIONS = [5, 10, 15, 20, 30, 40, None]  # None (unlimited depth) LAST so the integer index is ordered by depth

LOWER = np.array([50, 0, 2, 1])
UPPER = np.array([300, 6, 20, 10])

MAX_EVALUATIONS = 64
INITIAL_TEMPERATURE = 0.01
FINAL_TEMPERATURE = 0.0005

rng = np.random.default_rng(SEED)
cache = {}
history = []

def decode(position):
    values = np.rint(position).astype(int)
    values = np.clip(values, LOWER, UPPER)

    return {
        "n_estimators": int(values[0]),
        "max_depth": MAX_DEPTH_OPTIONS[int(values[1])],
        "min_samples_split": int(values[2]),
        "min_samples_leaf": int(values[3])
    }

def evaluate(position):
    params = decode(position)

    key = tuple(
        str(params[k]) for k in [
            "n_estimators",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf"
        ]
    )

    if key in cache:
        return cache[key]

    model = RandomForestClassifier(
        **params,
        random_state=SEED,
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    runtime = time.time() - start

    score = f1_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    result = (1 - score, score, runtime)
    cache[key] = result
    return result

def generate_neighbor(position):
    neighbor = position.copy()

    dimensions = rng.choice(
        len(position),
        size=int(rng.integers(1, 3)),
        replace=False
    )

    steps = [40, 1, 3, 2]

    for dimension in dimensions:
        change = int(rng.choice([-1, 1])) * int(
            rng.integers(1, steps[dimension] + 1)
        )
        neighbor[dimension] += change

    return np.clip(neighbor, LOWER, UPPER)

current_position = rng.integers(
    LOWER, UPPER + 1
).astype(float)

current_objective, current_f1, current_runtime = evaluate(
    current_position
)

best_position = current_position.copy()
best_objective = current_objective
best_f1 = current_f1

history.append({
    "Evaluation": 1,
    "Temperature": INITIAL_TEMPERATURE,
    "Objective": current_objective,
    "Macro_F1": current_f1,
    "Accepted": True,
    "Runtime_Seconds": current_runtime,
    **decode(current_position)
})

print("Starting SA Hyperparameter Optimization")
print("Seed:", SEED)
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Maximum evaluations:", MAX_EVALUATIONS)

for evaluation_number in range(2, MAX_EVALUATIONS + 1):

    progress = (evaluation_number - 2) / max(
        MAX_EVALUATIONS - 2, 1
    )

    temperature = INITIAL_TEMPERATURE * (
        FINAL_TEMPERATURE / INITIAL_TEMPERATURE
    ) ** progress

    candidate_position = generate_neighbor(current_position)

    candidate_objective, candidate_f1, runtime = evaluate(
        candidate_position
    )

    delta = candidate_objective - current_objective

    if delta < 0:
        accepted = True
    else:
        probability = math.exp(
            -delta / max(temperature, 1e-12)
        )
        accepted = rng.random() < probability

    if accepted:
        current_position = candidate_position.copy()
        current_objective = candidate_objective
        current_f1 = candidate_f1

    if candidate_objective < best_objective:
        best_position = candidate_position.copy()
        best_objective = candidate_objective
        best_f1 = candidate_f1

    params = decode(candidate_position)

    history.append({
        "Evaluation": evaluation_number,
        "Temperature": temperature,
        "Objective": candidate_objective,
        "Macro_F1": candidate_f1,
        "Accepted": accepted,
        "Runtime_Seconds": runtime,
        **params
    })

    print(
        f"Evaluation {evaluation_number}: "
        f"Macro-F1={candidate_f1:.5f}, "
        f"Objective={candidate_objective:.5f}, "
        f"Accepted={accepted}, "
        f"Temperature={temperature:.6f}"
    )

history_df = pd.DataFrame(history)
history_path = OUTPUT_DIR / f"task9_sa_seed{SEED}_history.csv"
history_df.to_csv(history_path, index=False)

best_result = {
    "algorithm": "Simulated Annealing",
    "objective": "1 - validation_macro_f1",
    "best_objective": float(best_objective),
    "best_validation_macro_f1": float(best_f1),
    "best_hyperparameters": decode(best_position),
    "maximum_evaluations": MAX_EVALUATIONS,
    "unique_evaluations": len(cache),
    "initial_temperature": INITIAL_TEMPERATURE,
    "final_temperature": FINAL_TEMPERATURE,
    "random_seed": SEED
}

best_path = OUTPUT_DIR / f"task9_sa_seed{SEED}_best.json"

with open(best_path, "w", encoding="utf-8") as file:
    json.dump(best_result, file, indent=4)

print("\n========== BEST SA RESULT ==========")
print(json.dumps(best_result, indent=4))
print("\nSaved:", history_path)
print("Saved:", best_path)
