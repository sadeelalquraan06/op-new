
import json
import numpy as np

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

ROOT = Path(__file__).resolve().parent.parent

# Load original train/validation split
data = np.load(ROOT / "datasets" / "splits" / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

# Load PSO selected features
result_path = (
    ROOT / "results" / "part2" /
    "pso_pop30_iter30_lambda005" / "seed_42" / "pso_result.json"
)

with open(result_path, "r") as f:
    result = json.load(f)

selected_indices = result["selected_encoded_indices"]

print("Selected encoded indices:", selected_indices)
print("Selected groups:", result["selected_group_names"])

# Apply exactly the same selected feature order
X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]

# Same classifier settings as GA evaluation
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_selected, y_train)

predictions = model.predict(X_val_selected)

print("\n========== PSO VALIDATION RESULTS ==========")

print("Train shape:", X_train_selected.shape)
print("Validation shape:", X_val_selected.shape)

print("Accuracy:", accuracy_score(y_val, predictions))

print(
    "Macro-F1:",
    f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )
)

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        predictions,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, predictions))
