
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Load the same train/validation arrays used by GA
data = np.load(PROJECT_DIR / "datasets" / "splits" / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

# Exact feature order from GA Seed 42
selected_indices = [
    1, 3, 5, 15, 16, 19, 30, 32,
    171, 172, 173, 174, 175, 176, 177, 178
]

X_train_ga = X_train[:, selected_indices]
X_val_ga = X_val[:, selected_indices]

# Same classifier configuration used in GA
model = RandomForestClassifier(
    n_estimators=50,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_ga, y_train)
y_pred = model.predict(X_val_ga)

print("\n========== GA SEED 42 - VALIDATION RESULTS ==========")
print("Selected features:")
for idx in selected_indices:
    print(idx)

print("\nTrain shape:", X_train_ga.shape)
print("Validation shape:", X_val_ga.shape)

print("\nAccuracy:", accuracy_score(y_val, y_pred))
print("Macro-F1:", f1_score(y_val, y_pred, average="macro"))

print("\nClassification Report:")
print(classification_report(y_val, y_pred, zero_division=0))

print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))
