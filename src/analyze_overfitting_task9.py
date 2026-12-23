import numpy as np
import pandas as pd
from pathlib import Path
from time import perf_counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "results" / "part3" / "selected_data.npz"
OUT = ROOT / "results" / "part3"

data = np.load(DATA)

X_train = data["X_train"]
y_train = data["y_train"]
X_val = data["X_val"]
y_val = data["y_val"]

experiments = []

for depth in [5, 10, 20, 30, None]:
    experiments.append({
        "Experiment": "max_depth",
        "n_estimators": 271,
        "max_depth": depth,
        "min_samples_split": 2,
        "min_samples_leaf": 1
    })

for leaf in [2, 5, 10]:
    experiments.append({
        "Experiment": "min_samples_leaf",
        "n_estimators": 271,
        "max_depth": 30,
        "min_samples_split": 2,
        "min_samples_leaf": leaf
    })

for split in [5, 10, 20]:
    experiments.append({
        "Experiment": "min_samples_split",
        "n_estimators": 271,
        "max_depth": 30,
        "min_samples_split": split,
        "min_samples_leaf": 1
    })

results = []

for i, params in enumerate(experiments, start=1):
    model_params = {
        key: value for key, value in params.items()
        if key != "Experiment"
    }

    model = RandomForestClassifier(
        **model_params,
        random_state=42,
        n_jobs=-1
    )

    start = perf_counter()
    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    runtime = perf_counter() - start

    train_f1 = f1_score(y_train, train_pred, average="macro")
    val_f1 = f1_score(y_val, val_pred, average="macro")

    results.append({
        **params,
        "Train_Macro_F1": train_f1,
        "Validation_Macro_F1": val_f1,
        "Overfitting_Gap": train_f1 - val_f1,
        "Runtime_Seconds": runtime
    })

    print(
        f"{i}/{len(experiments)} | "
        f"{params['Experiment']} | "
        f"Train F1={train_f1:.5f} | "
        f"Validation F1={val_f1:.5f} | "
        f"Gap={train_f1 - val_f1:.5f}"
    )

results_df = pd.DataFrame(results)
output_file = OUT / "task9_overfitting_analysis.csv"
results_df.to_csv(output_file, index=False)

print("\n========== OVERFITTING ANALYSIS ==========")
print(results_df.to_string(index=False))
print("\nSaved:", output_file)
