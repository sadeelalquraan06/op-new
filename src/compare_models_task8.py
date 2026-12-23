import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "results" / "part3" / "selected_data.npz"
OUTPUT_DIR = PROJECT_DIR / "results" / "part3"

data = np.load(DATA_PATH)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

models = {
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        random_state=42
    ),

    "SVM (Linear)": LinearSVC(
        random_state=42,
        max_iter=5000
    ),

    "MLP": MLPClassifier(
        hidden_layer_sizes=(64, 32),
        max_iter=150,
        early_stopping=True,
        random_state=42
    )
}

# Add XGBoost if it is installed
try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        objective="multi:softprob",
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )
except ImportError:
    print("XGBoost is not installed. It will be skipped.")

print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)

results = []

for name, model in models.items():
    print(f"\n========== {name} ==========")

    try:
        start = time.time()
        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        elapsed = time.time() - start

        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(
            y_val, y_pred, average="macro", zero_division=0
        )
        recall = recall_score(
            y_val, y_pred, average="macro", zero_division=0
        )
        macro_f1 = f1_score(
            y_val, y_pred, average="macro", zero_division=0
        )

        print("Accuracy:", accuracy)
        print("Macro Precision:", precision)
        print("Macro Recall:", recall)
        print("Macro F1:", macro_f1)
        print("Training + prediction time:", round(elapsed, 2), "seconds")

        print("\nPer-class report:")
        print(classification_report(y_val, y_pred, zero_division=0))

        results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro_Precision": precision,
            "Macro_Recall": recall,
            "Macro_F1": macro_f1,
            "Runtime_Seconds": elapsed
        })

    except Exception as error:
        print("ERROR:", error)

if results:
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(
        by="Macro_F1", ascending=False
    )

    output_path = OUTPUT_DIR / "task8_model_comparison.csv"
    results_df.to_csv(output_path, index=False)

    print("\n========== FINAL COMPARISON ==========")
    print(results_df.to_string(index=False))
    print("\nSaved results to:", output_path)
else:
    print("No model completed successfully.")
