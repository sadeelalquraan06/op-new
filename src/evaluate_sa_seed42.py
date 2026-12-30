
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

# Load data
data = np.load(ROOT / "datasets" / "splits" / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

# Load SA selected features
result_path = (
    ROOT / "results" / "part2" / "sa_30_30_lambda005"
    / "seed_42" / "sa_result.json"
)

with open(result_path, "r") as f:
    result = json.load(f)

selected_indices = result["selected_encoded_indices"]

print("Selected Groups:")
print(result["selected_group_names"])

print("\nSelected Encoded Features:")
print(result["selected_encoded_names"])

print("\nSelected Indices:")
print(selected_indices)

# Apply exactly the same selected feature order
X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]

print("\nTrain shape:", X_train_selected.shape)
print("Validation shape:", X_val_selected.shape)

# Train Random Forest
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_selected, y_train)

# Predictions
y_pred = model.predict(X_val_selected)

# Metrics
accuracy = accuracy_score(y_val, y_pred)
macro_f1 = f1_score(
    y_val,
    y_pred,
    average="macro",
    zero_division=0
)

print("\n" + "=" * 60)
print("SA SEED 42 - DETAILED VALIDATION")
print("=" * 60)

print(f"Accuracy: {accuracy:.6f}")
print(f"Macro-F1: {macro_f1:.6f}")

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        y_pred,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# Save evaluation results
evaluation = {
    "algorithm": "SA",
    "seed": 42,
    "accuracy": float(accuracy),
    "macro_f1": float(macro_f1),
    "selected_encoded_indices": selected_indices,
    "classification_report": classification_report(
        y_val,
        y_pred,
        output_dict=True,
        zero_division=0
    ),
    "confusion_matrix": confusion_matrix(
        y_val,
        y_pred
    ).tolist()
}

output_path = (
    ROOT / "results" / "part2" / "sa_30_30_lambda005"
    / "seed_42" / "sa_evaluation.json"
)

with open(output_path, "w") as f:
    json.dump(evaluation, f, indent=4)

print("\nEvaluation saved to:", output_path)
