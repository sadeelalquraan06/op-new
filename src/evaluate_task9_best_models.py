import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "results" / "part3" / "selected_data.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "part3"

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

experiments = {
    "GA": {
        "n_estimators": 267,
        "max_depth": 30,
        "min_samples_split": 3,
        "min_samples_leaf": 1
    },
    "PSO": {
        "n_estimators": 271,
        "max_depth": 30,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    },
    "SA": {
        "n_estimators": 139,
        "max_depth": 20,
        "min_samples_split": 13,
        "min_samples_leaf": 1
    }
}

results = []

for algorithm, params in experiments.items():

    print(f"\nEvaluating {algorithm}...")

    model = RandomForestClassifier(
        **params,
        random_state=42,
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    runtime = time.time() - start

    results.append({
        "Algorithm": algorithm,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_Precision": precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro_Recall": recall_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro_F1": f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Runtime_Seconds": runtime,
        "Hyperparameters": json.dumps(params)
    })

    print(f"Accuracy: {results[-1]['Accuracy']:.5f}")
    print(f"Macro-F1: {results[-1]['Macro_F1']:.5f}")
    print(f"Runtime: {runtime:.2f} seconds")

df = pd.DataFrame(results)

output_path = OUTPUT_DIR / "task9_best_models_full_metrics.csv"
df.to_csv(output_path, index=False)

print("\n========== FINAL COMPARISON ==========")
print(df.to_string(index=False))
print(f"\nSaved: {output_path}")
