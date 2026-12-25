
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part3"
DATA_PATH = OUT / "selected_data.npz"

RANDOM_STATE = 42
EPOCHS = 200
MAX_ITER = 200

GD_RATES = [0.01, 0.05, 0.1]
SGD_RATES = [0.001, 0.01, 0.05]
NEWTON_L2 = [0.00001, 0.0001, 0.001]

L2_DEFAULT = 0.0001

data = np.load(DATA_PATH, allow_pickle=True)

X_train = np.asarray(data["X_train"], dtype=np.float64)
X_val = np.asarray(data["X_val"], dtype=np.float64)

y_train_raw = np.asarray(data["y_train"]).ravel()
y_val_raw = np.asarray(data["y_val"]).ravel()

encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train_raw)
y_val = encoder.transform(y_val_raw)

classes = np.arange(len(encoder.classes_))
n_samples, n_features = X_train.shape

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

summary = []
convergence = []


def record_result(
    name, setting, predictions, probabilities,
    runtime, iterations, extra=None
):
    row = {
        "Optimizer": name,
        "Setting": setting,
        "Accuracy": accuracy_score(y_val, predictions),
        "Macro_Precision": precision_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro_Recall": recall_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Macro_F1": f1_score(
            y_val, predictions,
            average="macro",
            zero_division=0
        ),
        "Validation_Log_Loss": log_loss(
            y_val, probabilities, labels=classes
        ),
        "Runtime_Seconds": runtime,
        "Iterations": iterations
    }

    if extra:
        row.update(extra)

    summary.append(row)

    print(
        f"{name} | {setting} | "
        f"Accuracy={row['Accuracy']:.5f} | "
        f"Macro-F1={row['Macro_F1']:.5f} | "
        f"Training Time={runtime:.2f}s"
    )


# ==================================================
# 1. Batch Gradient Descent
# ==================================================

print("\n========== BATCH GD EXPERIMENTS ==========")

Y_onehot = np.eye(len(classes))[y_train]

for learning_rate in GD_RATES:

    W = np.zeros((n_features, len(classes)))
    b = np.zeros(len(classes))

    training_runtime = 0.0

    for epoch in range(1, EPOCHS + 1):

        start = time.perf_counter()

        logits = X_train @ W + b
        logits -= np.max(logits, axis=1, keepdims=True)

        exp_logits = np.exp(logits)
        probabilities = exp_logits / exp_logits.sum(
            axis=1, keepdims=True
        )

        error = probabilities - Y_onehot

        grad_W = (
            X_train.T @ error
        ) / n_samples + L2_DEFAULT * W

        grad_b = np.mean(error, axis=0)

        W -= learning_rate * grad_W
        b -= learning_rate * grad_b

        training_runtime += time.perf_counter() - start

        # Validation evaluation is excluded from training time
        val_logits = X_val @ W + b
        val_logits -= np.max(val_logits, axis=1, keepdims=True)

        val_exp = np.exp(val_logits)
        val_prob = val_exp / val_exp.sum(axis=1, keepdims=True)

        val_loss = log_loss(
            y_val, val_prob, labels=classes
        )

        convergence.append({
            "Optimizer": "Batch GD",
            "Setting": f"LR={learning_rate}",
            "Step": epoch,
            "Validation_Log_Loss": val_loss
        })

    predictions = np.argmax(val_prob, axis=1)

    record_result(
        "Batch GD",
        f"Learning_Rate={learning_rate}",
        predictions,
        val_prob,
        training_runtime,
        EPOCHS
    )


# ==================================================
# 2. Stochastic Gradient Descent
# ==================================================

print("\n========== SGD EXPERIMENTS ==========")

for learning_rate in SGD_RATES:

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=L2_DEFAULT,
        learning_rate="constant",
        eta0=learning_rate,
        random_state=RANDOM_STATE,
        shuffle=True
    )

    training_runtime = 0.0

    for epoch in range(1, EPOCHS + 1):

        start = time.perf_counter()

        if epoch == 1:
            model.partial_fit(
                X_train, y_train, classes=classes
            )
        else:
            model.partial_fit(X_train, y_train)

        training_runtime += time.perf_counter() - start

        # Validation evaluation is excluded from training time
        val_prob = model.predict_proba(X_val)

        val_loss = log_loss(
            y_val, val_prob, labels=classes
        )

        convergence.append({
            "Optimizer": "SGD",
            "Setting": f"eta0={learning_rate}",
            "Step": epoch,
            "Validation_Log_Loss": val_loss
        })

    predictions = model.predict(X_val)
    val_prob = model.predict_proba(X_val)

    record_result(
        "SGD",
        f"Learning_Rate={learning_rate}",
        predictions,
        val_prob,
        training_runtime,
        EPOCHS
    )


# ==================================================
# 3. Newton-CG experiments
# ==================================================

print("\n========== NEWTON-CG EXPERIMENTS ==========")

for l2_value in NEWTON_L2:

    model = LogisticRegression(
        solver="newton-cg",
        C=1.0 / (n_samples * l2_value),
        max_iter=MAX_ITER,
        tol=1e-4,
        random_state=RANDOM_STATE
    )

    start = time.perf_counter()

    model.fit(X_train, y_train)

    training_runtime = time.perf_counter() - start

    # Evaluation is excluded from training time
    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)
    iterations = int(np.max(model.n_iter_))

    record_result(
        "Newton-CG",
        f"L2={l2_value}",
        predictions,
        probabilities,
        training_runtime,
        iterations,
        {"Newton_Alpha": n_samples * l2_value}
    )

    convergence.append({
        "Optimizer": "Newton-CG",
        "Setting": f"L2={l2_value}",
        "Step": iterations,
        "Validation_Log_Loss": log_loss(
            y_val, probabilities, labels=classes
        )
    })


# ==================================================
# 4. Save results
# ==================================================

summary_df = pd.DataFrame(summary)
convergence_df = pd.DataFrame(convergence)

summary_path = OUT / "task13_gd_sgd_newton_settings.csv"
convergence_path = OUT / "task13_gd_sgd_newton_convergence.csv"
config_path = OUT / "task13_gd_sgd_newton_config.json"

summary_df.to_csv(summary_path, index=False)
convergence_df.to_csv(convergence_path, index=False)

config = {
    "Training_samples": int(n_samples),
    "Validation_samples": int(len(X_val)),
    "Features": int(n_features),
    "Classes": int(len(classes)),
    "Random_state": RANDOM_STATE,
    "Model": "Multinomial Logistic Regression",
    "GD_method": "Batch Gradient Descent",
    "GD_learning_rates": GD_RATES,
    "GD_epochs": EPOCHS,
    "SGD_method": "SGDClassifier with partial_fit",
    "SGD_learning_rates": SGD_RATES,
    "SGD_epochs": EPOCHS,
    "Newton_method": "LogisticRegression with newton-cg solver",
    "Newton_L2_values": NEWTON_L2,
    "Newton_max_iterations": MAX_ITER,
    "Newton_tolerance": 1e-4,
    "Default_L2_for_GD_SGD": L2_DEFAULT,
    "Scaler": "StandardScaler fitted on training data only",
    "Evaluation": "Same fixed training and validation split",
    "Runtime": (
        "Training time only; validation evaluation excluded "
        "for all optimizers"
    )
}

with open(config_path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)

print("\n========== TASK 13 RESULTS ==========")

print(
    summary_df.sort_values(
        "Macro_F1", ascending=False
    ).to_string(index=False)
)

print("\nSaved:")
print(summary_path)
print(convergence_path)
print(config_path)
