import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
DATA = np.load(ROOT / "results/part3/selected_data.npz")
OUT = ROOT / "results/part3"
OUT.mkdir(exist_ok=True)

X_train, y_train = DATA["X_train"], DATA["y_train"]
X_val, y_val = DATA["X_val"], DATA["y_val"]
X_new, y_new = DATA["X_new"], DATA["y_new"]

params = dict(
    n_estimators=271,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    random_state=42,
    n_jobs=-1
)

# Calibrate threshold using validation data
calibration_model = RandomForestClassifier(**params)
calibration_model.fit(X_train, y_train)

val_confidence = calibration_model.predict_proba(X_val).max(axis=1)
threshold = float(np.percentile(val_confidence, 5))

# Evaluate unknown detection on new data
confidence = calibration_model.predict_proba(X_new).max(axis=1)
y_true = (y_new == 5).astype(int)
y_pred = (confidence < threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

report = classification_report(
    y_true, y_pred,
    labels=[0, 1],
    target_names=["Known", "Unknown"],
    output_dict=True,
    zero_division=0
)

metrics = {
    "Dataset": "New Data - Unknown Detection",
    "Threshold": threshold,
    "Actual_Unknown": int(y_true.sum()),
    "Detected_Unknown": int(tp),
    "True_Negative": int(tn),
    "False_Positive": int(fp),
    "False_Negative": int(fn),
    "True_Positive": int(tp),
    "Known_False_Alarm_Rate": fp / (tn + fp),
    "Unknown_Precision": report["Unknown"]["precision"],
    "Unknown_Recall": report["Unknown"]["recall"],
    "Unknown_F1": report["Unknown"]["f1-score"],
    "Accuracy": report["accuracy"]
}

pd.DataFrame([metrics]).to_csv(
    OUT / "task11_unknown_detection_metrics.csv", index=False
)
pd.DataFrame(report).transpose().to_csv(
    OUT / "task11_unknown_detection_report.csv"
)
pd.DataFrame(
    confusion_matrix(y_true, y_pred, labels=[0, 1]),
    index=["Actual_Known", "Actual_Unknown"],
    columns=["Predicted_Known", "Predicted_Unknown"]
).to_csv(OUT / "task11_unknown_detection_confusion_matrix.csv")

with open(OUT / "task11_unknown_detection_config.json", "w") as f:
    json.dump({"model_parameters": params, "threshold": threshold,
               "calibration": "5th percentile of validation maximum probability"},
              f, indent=2)

print("Saved Unknown Detection results:")
print("task11_unknown_detection_metrics.csv")
print("task11_unknown_detection_report.csv")
print("task11_unknown_detection_confusion_matrix.csv")
print("task11_unknown_detection_config.json")
print("\nThreshold:", threshold)
print("Unknown Recall:", metrics["Unknown_Recall"])
print("Unknown Precision:", metrics["Unknown_Precision"])
print("Known False Alarm Rate:", metrics["Known_False_Alarm_Rate"])
