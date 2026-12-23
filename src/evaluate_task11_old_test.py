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
    f1_score,
    classification_report,
    confusion_matrix
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "results" / "part3" / "selected_data.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "part3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]
X_old_test = data["X_old_test"]
y_old_test = data["y_old_test"]

# Final training after hyperparameter selection
X_final_train = np.concatenate([X_train, X_val], axis=0)
y_final_train = np.concatenate([y_train, y_val], axis=0)

model = RandomForestClassifier(
    n_estimators=271,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

print("Training shape:", X_final_train.shape)
print("Old Test shape:", X_old_test.shape)
print("Number of features:", X_final_train.shape[1])

start = time.time()
model.fit(X_final_train, y_final_train)
y_pred = model.predict(X_old_test)
runtime = time.time() - start

labels = np.sort(np.unique(y_final_train))

metrics = {
    "Dataset": "Old Test",
    "Accuracy": accuracy_score(y_old_test, y_pred),
    "Macro_Precision": precision_score(
        y_old_test, y_pred, labels=labels,
        average="macro", zero_division=0
    ),
    "Macro_Recall": recall_score(
        y_old_test, y_pred, labels=labels,
        average="macro", zero_division=0
    ),
    "Macro_F1": f1_score(
        y_old_test, y_pred, labels=labels,
        average="macro", zero_division=0
    ),
    "Runtime_Seconds": runtime
}

print("\n========== TASK 11 - OLD TEST ==========")
for key, value in metrics.items():
    print(f"{key}: {value}")

report = classification_report(
    y_old_test,
    y_pred,
    labels=labels,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()
report_df.to_csv(
    OUTPUT_DIR / "task11_old_test_classification_report.csv"
)

pd.DataFrame([metrics]).to_csv(
    OUTPUT_DIR / "task11_old_test_metrics.csv",
    index=False
)

cm = confusion_matrix(y_old_test, y_pred, labels=labels)
pd.DataFrame(
    cm,
    index=[f"Actual_{x}" for x in labels],
    columns=[f"Predicted_{x}" for x in labels]
).to_csv(OUTPUT_DIR / "task11_old_test_confusion_matrix.csv")

print("\nPer-class report:")
print(classification_report(
    y_old_test, y_pred, labels=labels, zero_division=0
))

print("\nSaved Task 11 Old Test results.")
