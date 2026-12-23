import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_DIR / "results" / "part3"

convergence = pd.read_csv(
    RESULTS / "task13_gd_sgd_newton_convergence.csv"
)

settings = pd.read_csv(
    RESULTS / "task13_gd_sgd_newton_settings.csv"
)

# 1. Batch GD convergence
plt.figure(figsize=(10, 6))

gd = convergence[convergence["Optimizer"] == "Batch GD"]

for name, group in gd.groupby("Setting"):
    plt.plot(
        group["Step"],
        group["Validation_Log_Loss"],
        label=name
    )

plt.xlabel("Epoch")
plt.ylabel("Validation Log Loss")
plt.title("Task 13 - Batch GD Convergence")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS / "task13_batch_gd_convergence.png", dpi=300)
plt.close()

# 2. SGD convergence
plt.figure(figsize=(10, 6))

sgd = convergence[convergence["Optimizer"] == "SGD"]

for name, group in sgd.groupby("Setting"):
    plt.plot(
        group["Step"],
        group["Validation_Log_Loss"],
        label=name
    )

plt.xlabel("Epoch")
plt.ylabel("Validation Log Loss")
plt.title("Task 13 - SGD Convergence")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS / "task13_sgd_convergence.png", dpi=300)
plt.close()

# 3. Newton-CG regularization comparison
plt.figure(figsize=(9, 6))

newton = settings[settings["Optimizer"] == "Newton-CG"].copy()

plt.plot(
    newton["Setting"],
    newton["Macro_F1"],
    marker="o",
    label="Macro-F1"
)

plt.xlabel("L2 Regularization Setting")
plt.ylabel("Validation Macro-F1")
plt.title("Task 13 - Newton-CG Regularization Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(RESULTS / "task13_newton_regularization.png", dpi=300)
plt.close()

print("Task 13 plots saved successfully:")
print("task13_batch_gd_convergence.png")
print("task13_sgd_convergence.png")
print("task13_newton_regularization.png")
