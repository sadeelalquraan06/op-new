import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "results" / "part3" / "selected_data.npz"
OUT = ROOT / "results" / "part3"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EPOCHS = 200
GD_LEARNING_RATE = 0.1
L2 = 1e-4

# --------------------------------------------------
# 1. Load the same training and validation split
# --------------------------------------------------
data = np.load(DATA_PATH, allow_pickle=True)

required_keys = ["X_train", "y_train", "X_val", "y_val"]
missing = [key for key in required_keys if key not in data.files]

if missing:
    raise KeyError(
        f"Missing keys in selected_data.npz: {missing}. "
        f"Available keys: {data.files}"
    )

X_train = np.asarray(data["X_train"], dtype=np.float64)
y_train_raw = np.asarray(data["y_train"]).ravel()
X_val = np.asarray(data["X_val"], dtype=np.float64)
y_val_raw = np.asarray(data["y_val"]).ravel()

if not np.isfinite(X_train).all() or not np.isfinite(X_val).all():
    raise ValueError("The feature arrays contain NaN or infinite values.")

encoder = LabelEncoder()
y_train = encoder.fit_transform(y_train_raw)
y_val = encoder.transform(y_val_raw)

classes = np.arange(len(encoder.classes_))
n_classes = len(classes)

# Fit scaler on training data only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)

print("Training shape:", X_train_scaled.shape)
print("Validation shape:", X_val_scaled.shape)
print("Number of classes:", n_classes)

# --------------------------------------------------
# 2. Metrics helper
# --------------------------------------------------
summary = []
convergence = []

def evaluate_model(name, y_true, y_pred, runtime, iterations=None):
    row = {
        "Optimizer": name,
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_Precision": precision_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro_Recall": recall_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Macro_F1": f1_score(
            y_true, y_pred, average="macro", zero_division=0
        ),
        "Runtime_Seconds": runtime,
        "Iterations": iterations
    }
    summary.append(row)
    return row

# --------------------------------------------------
# 3. Batch Gradient Descent for multinomial
#    Logistic Regression (softmax cross-entropy)
# --------------------------------------------------
print("\n========== BATCH GRADIENT DESCENT ==========")

start = time.perf_counter()

n_samples, n_features = X_train_scaled.shape
W = np.zeros((n_features, n_classes), dtype=np.float64)
b = np.zeros(n_classes, dtype=np.float64)

Y_onehot = np.eye(n_classes)[y_train]

for epoch in range(1, EPOCHS + 1):
    logits = X_train_scaled @ W + b
    logits -= np.max(logits, axis=1, keepdims=True)

    exp_logits = np.exp(logits)
    probabilities = exp_logits / np.sum(
        exp_logits, axis=1, keepdims=True
    )

    error = probabilities - Y_onehot
    grad_W = (X_train_scaled.T @ error) / n_samples + L2 * W
    grad_b = np.mean(error, axis=0)

    W -= GD_LEARNING_RATE * grad_W
    b -= GD_LEARNING_RATE * grad_b

    val_logits = X_val_scaled @ W + b
    val_logits -= np.max(val_logits, axis=1, keepdims=True)
    val_exp = np.exp(val_logits)
    val_probabilities = val_exp / np.sum(
        val_exp, axis=1, keepdims=True
    )

    val_loss = log_loss(
        y_val, val_probabilities, labels=classes
    )

    convergence.append({
        "Optimizer": "GD",
        "Step": epoch,
        "Validation_Log_Loss": val_loss
    })

gd_runtime = time.perf_counter() - start

gd_val_prob = val_probabilities
gd_pred = np.argmax(gd_val_prob, axis=1)

gd_result = evaluate_model(
    "Batch GD", y_val, gd_pred, gd_runtime, EPOCHS
)

print("Validation Macro-F1:", gd_result["Macro_F1"])
print("Runtime:", gd_runtime)

# --------------------------------------------------
# 4. Stochastic Gradient Descent
#    Logistic Regression using partial_fit
# --------------------------------------------------
print("\n========== STOCHASTIC GRADIENT DESCENT ==========")

sgd = SGDClassifier(
    loss="log_loss",
    penalty="l2",
    alpha=L2,
    learning_rate="constant",
    eta0=0.01,
    random_state=RANDOM_STATE,
    shuffle=True
)

start = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    if epoch == 1:
        sgd.partial_fit(
            X_train_scaled, y_train, classes=classes
        )
    else:
        sgd.partial_fit(X_train_scaled, y_train)

    val_prob = sgd.predict_proba(X_val_scaled)
    val_loss = log_loss(y_val, val_prob, labels=classes)

    convergence.append({
        "Optimizer": "SGD",
        "Step": epoch,
        "Validation_Log_Loss": val_loss
    })

sgd_runtime = time.perf_counter() - start
sgd_pred = sgd.predict(X_val_scaled)

sgd_result = evaluate_model(
    "SGD", y_val, sgd_pred, sgd_runtime, EPOCHS
)

print("Validation Macro-F1:", sgd_result["Macro_F1"])
print("Runtime:", sgd_runtime)

# --------------------------------------------------
# 5. Newton-CG Logistic Regression
# --------------------------------------------------
print("\n========== NEWTON-CG METHOD ==========")

newton = LogisticRegression(
    solver="newton-cg",
    C=1.0 / (n_samples * L2),
    max_iter=200,
    tol=1e-4,
    random_state=RANDOM_STATE
)

start = time.perf_counter()
newton.fit(X_train_scaled, y_train)
newton_runtime = time.perf_counter() - start

newton_pred = newton.predict(X_val_scaled)
newton_prob = newton.predict_proba(X_val_scaled)
newton_iterations = int(np.max(newton.n_iter_))

newton_result = evaluate_model(
    "Newton-CG",
    y_val,
    newton_pred,
    newton_runtime,
    newton_iterations
)

newton_loss = log_loss(y_val, newton_prob, labels=classes)

convergence.append({
    "Optimizer": "Newton-CG",
    "Step": newton_iterations,
    "Validation_Log_Loss": newton_loss
})

print("Validation Macro-F1:", newton_result["Macro_F1"])
print("Iterations:", newton_iterations)
print("Runtime:", newton_runtime)

# --------------------------------------------------
# 6. Save comparison results
# --------------------------------------------------
summary_df = pd.DataFrame(summary).sort_values(
    "Macro_F1", ascending=False
)

convergence_df = pd.DataFrame(convergence)

summary_path = OUT / "task12_optimizer_comparison.csv"
convergence_path = OUT / "task12_convergence.csv"
config_path = OUT / "task12_config.json"
plot_path = OUT / "task12_convergence.png"

summary_df.to_csv(summary_path, index=False)
convergence_df.to_csv(convergence_path, index=False)

config = {
    "Model": "Multinomial Logistic Regression",
    "Training_samples": int(len(X_train_scaled)),
    "Validation_samples": int(len(X_val_scaled)),
    "Number_of_features": int(X_train_scaled.shape[1]),
    "Number_of_classes": int(n_classes),
    "Random_state": RANDOM_STATE,
    "GD_epochs": EPOCHS,
    "GD_learning_rate": GD_LEARNING_RATE,
    "L2_regularization": L2,
    "SGD_epochs": EPOCHS,
    "SGD_learning_rate": 0.01,
      "SGD_learning_rate_type": "constant",
      "SGD_alpha": L2,
    "Newton_solver": "newton-cg",
      "Newton_alpha": float(n_samples * L2),
      "Newton_max_iterations": 200,
    "Newton_tolerance": 1e-4,
    "Scaler": "StandardScaler fitted on training data only"
}

with open(config_path, "w", encoding="utf-8") as f:
    json.dump(config, f, indent=4)

# --------------------------------------------------
# 7. Plot validation loss convergence
# --------------------------------------------------
plt.figure(figsize=(10, 6))

for optimizer in ["GD", "SGD"]:
    part = convergence_df[
        convergence_df["Optimizer"] == optimizer
    ]
    plt.plot(
        part["Step"],
        part["Validation_Log_Loss"],
        label=optimizer
    )

newton_part = convergence_df[
    convergence_df["Optimizer"] == "Newton-CG"
]
plt.scatter(
    newton_part["Step"],
    newton_part["Validation_Log_Loss"],
    label="Newton-CG final result",
    marker="x",
    s=90
)

plt.xlabel("Epoch / Iteration")
plt.ylabel("Validation Log Loss")
plt.title("Task 12 - Optimizer Convergence")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(plot_path, dpi=300)
plt.close()

print("\n========== TASK 12 RESULTS ==========")
print(summary_df.to_string(index=False))
print("\nSaved files:")
print(summary_path)
print(convergence_path)
print(config_path)
print(plot_path)
