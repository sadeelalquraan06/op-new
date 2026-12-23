import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part3"
OUT.mkdir(parents=True, exist_ok=True)

data = np.load(OUT / "selected_data.npz")
drift = np.load(ROOT / "datasets" / "splits" / "concept_drift.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]
X_new = data["X_new"]
y_new = data["y_new"]

known_idx = drift["known_idx"]
labels = np.array([0, 1, 2, 3, 4])

# Best PSO hyperparameters from Task 9
params = {
    "n_estimators": 271,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": 42,
    "n_jobs": -1
}

# Train using historical training + validation data
X_final = np.concatenate([X_train, X_val], axis=0)
y_final = np.concatenate([y_train, y_val], axis=0)

print("Training optimized Random Forest...")
model = RandomForestClassifier(**params)
start = time.time()
model.fit(X_final, y_final)
training_time = time.time() - start

all_metrics = []
all_reports = []
all_confusion = []

def evaluate_scenario(name, X, y):
    start = time.time()
    predictions = model.predict(X)
    prediction_time = time.time() - start

    metrics = {
        "Scenario": name,
        "Samples": len(y),
        "Accuracy": accuracy_score(y, predictions),
        "Macro_Precision": precision_score(
            y, predictions, labels=labels,
            average="macro", zero_division=0
        ),
        "Macro_Recall": recall_score(
            y, predictions, labels=labels,
            average="macro", zero_division=0
        ),
        "Macro_F1": f1_score(
            y, predictions, labels=labels,
            average="macro", zero_division=0
        ),
        "Training_Time_Seconds": training_time,
        "Prediction_Time_Seconds": prediction_time
    }
    all_metrics.append(metrics)

    report = classification_report(
        y, predictions, labels=labels,
        output_dict=True, zero_division=0
    )
    report_df = pd.DataFrame(report).transpose()
    report_df.insert(0, "Scenario", name)
    all_reports.append(report_df)

    cm = confusion_matrix(y, predictions, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{x}" for x in labels],
        columns=[f"Predicted_{x}" for x in labels]
    )
    cm_df.insert(0, "Scenario", name)
    all_confusion.append(cm_df.reset_index(names="Actual_Class"))

    print(
        f"{name}: Accuracy={metrics['Accuracy']:.5f}, "
        f"Macro-F1={metrics['Macro_F1']:.5f}"
    )

# Exclude emerging class (label 5) from known-class shift evaluation
X_known = X_new[known_idx]
y_known = y_new[known_idx]

print("\n========== P(X) - COVARIATE SHIFT ==========")
evaluate_scenario("P(X) - Covariate Shift", X_known, y_known)

print("\n========== P(Y) - LABEL DISTRIBUTION SHIFT ==========")
evaluate_scenario("P(Y) - Label Distribution Shift", X_known, y_known)

print("\n========== P(Y|X) - CONCEPT DRIFT ==========")
for level in [0, 15, 30, 45]:
    y_flipped = drift[f"y_flip_{level}"][known_idx]
    evaluate_scenario(
        f"P(Y|X) - {level}% Label Flip",
        X_known,
        y_flipped
    )

pd.DataFrame(all_metrics).to_csv(
    OUT / "task11_shift_scenarios_metrics.csv", index=False
)
pd.concat(all_reports).to_csv(
    OUT / "task11_shift_scenarios_classification_reports.csv"
)
pd.concat(all_confusion).to_csv(
    OUT / "task11_shift_scenarios_confusion_matrices.csv", index=False
)

config = {
    "model": "RandomForestClassifier",
    "model_parameters": params,
    "training_samples": len(y_final),
    "evaluation_samples": len(y_known),
    "excluded_class": 5,
    "excluded_class_reason": "Emerging class evaluated separately",
    "covariate_shift_and_label_shift": (
        "Both evaluated on the same new known-class window; "
        "the shift types are distinguished by the Part 1 distribution analyses."
    ),
    "concept_drift": (
        "Evaluated on known_idx using the four supplied label variants."
    )
}

with open(OUT / "task11_shift_scenarios_config.json", "w") as f:
    json.dump(config, f, indent=2)

print("\nSaved Task 11 shift scenario files:")
print("task11_shift_scenarios_metrics.csv")
print("task11_shift_scenarios_classification_reports.csv")
print("task11_shift_scenarios_confusion_matrices.csv")
print("task11_shift_scenarios_config.json")
