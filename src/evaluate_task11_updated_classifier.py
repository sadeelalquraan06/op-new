import json
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA = np.load(ROOT / "results/part3/selected_data.npz")
OUT = ROOT / "results/part3"
OUT.mkdir(parents=True, exist_ok=True)

X_train = DATA["X_train"]
y_train = DATA["y_train"]
X_val = DATA["X_val"]
y_val = DATA["y_val"]
X_new = DATA["X_new"]
y_new = DATA["y_new"]

# Separate known and previously excluded class samples
X_known = X_new[y_new != 5]
y_known = y_new[y_new != 5]

X_unknown = X_new[y_new == 5]
y_unknown = y_new[y_new == 5]

# Reserve 20% of unknown samples for labeled training examples
X_unknown_support, X_unknown_test, y_unknown_support, y_unknown_test = (
    train_test_split(
        X_unknown,
        y_unknown,
        test_size=0.80,
        random_state=42
    )
)

# Original known-class training data
X_base = np.concatenate([X_train, X_val], axis=0)
y_base = np.concatenate([y_train, y_val], axis=0)

# Add labeled examples of the new class
X_updated_train = np.concatenate(
    [X_base, X_unknown_support], axis=0
)
y_updated_train = np.concatenate(
    [y_base, y_unknown_support], axis=0
)

# Train updated classifier
model = RandomForestClassifier(
    n_estimators=271,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

print("Original training shape:", X_base.shape)
print("Labeled new-class samples:", len(X_unknown_support))
print("Updated training shape:", X_updated_train.shape)

model.fit(X_updated_train, y_updated_train)

# Test on known new data + unseen held-out new-class data
X_test = np.concatenate([X_known, X_unknown_test], axis=0)
y_test = np.concatenate([y_known, y_unknown_test], axis=0)

y_pred = model.predict(X_test)
labels = np.array([0, 1, 2, 3, 4, 5])

metrics = {
    "Dataset": "New Data - Updated Classifier",
    "Unknown_Training_Samples": len(X_unknown_support),
    "Unknown_Test_Samples": len(X_unknown_test),
    "Known_Test_Samples": len(X_known),
    "Training_Samples": len(X_updated_train),
    "Accuracy": accuracy_score(y_test, y_pred),
    "Macro_Precision": precision_score(
        y_test, y_pred, labels=labels,
        average="macro", zero_division=0
    ),
    "Macro_Recall": recall_score(
        y_test, y_pred, labels=labels,
        average="macro", zero_division=0
    ),
    "Macro_F1": f1_score(
        y_test, y_pred, labels=labels,
        average="macro", zero_division=0
    )
}

report = classification_report(
    y_test, y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

cm = confusion_matrix(y_test, y_pred, labels=labels)

pd.DataFrame([metrics]).to_csv(
    OUT / "task11_updated_classifier_metrics.csv",
    index=False
)

pd.DataFrame(report).transpose().to_csv(
    OUT / "task11_updated_classifier_report.csv"
)

pd.DataFrame(
    cm,
    index=[f"Actual_{x}" for x in labels],
    columns=[f"Predicted_{x}" for x in labels]
).to_csv(
    OUT / "task11_updated_classifier_confusion_matrix.csv"
)

config = {
    "model_parameters": {
        "n_estimators": 271,
        "max_depth": 30,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "random_state": 42
    },
    "new_class_label": 5,
    "new_class_training_fraction": 0.20,
    "split_random_state": 42,
    "training_method": "Refit using original training data plus labeled new-class examples"
}

with open(
    OUT / "task11_updated_classifier_config.json", "w"
) as f:
    json.dump(config, f, indent=2)

print("\n========== UPDATED CLASSIFIER RESULTS ==========")
for key, value in metrics.items():
    print(f"{key}: {value}")

print("\nPer-class report:")
print(classification_report(
    y_test, y_pred,
    labels=labels,
    zero_division=0
))

print("\nConfusion Matrix:")
print(cm)

print("\nSaved updated classifier results.")
