
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    f1_score
)

PROJECT_DIR = Path(__file__).resolve().parents[1]

data = np.load(PROJECT_DIR / "datasets" / "splits" / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

# Baseline: use all encoded features
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)
y_pred = model.predict(X_val)

print("\n========== BASELINE - VALIDATION RESULTS ==========")
print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)

print("\nAccuracy:", accuracy_score(y_val, y_pred))
print("Macro-F1:", f1_score(y_val, y_pred, average="macro"))

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))
