import json
from pathlib import Path

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "part3"

algorithms = ["sa", "pso", "ga"]
seeds = [7, 21, 42]

rows = []

for algorithm in algorithms:
    for seed in seeds:
        path = RESULTS_DIR / f"task9_{algorithm}_seed{seed}_best.json"

        with open(path, "r", encoding="utf-8") as file:
            result = json.load(file)

        rows.append({
            "Algorithm": algorithm.upper(),
            "Seed": seed,
            "Best_Macro_F1": result["best_validation_macro_f1"],
            "Best_Objective": result["best_objective"],
            "Unique_Evaluations": result["unique_evaluations"],
            "Best_Hyperparameters": json.dumps(
                result["best_hyperparameters"]
            )
        })

raw_df = pd.DataFrame(rows)
raw_path = RESULTS_DIR / "task9_stability_results.csv"
raw_df.to_csv(raw_path, index=False)

summary_df = (
    raw_df.groupby("Algorithm")["Best_Macro_F1"]
    .agg(["mean", "std", "min", "max"])
    .reset_index()
)

summary_df.columns = [
    "Algorithm",
    "Mean_Macro_F1",
    "Std_Macro_F1",
    "Min_Macro_F1",
    "Max_Macro_F1"
]

summary_path = RESULTS_DIR / "task9_stability_summary.csv"
summary_df.to_csv(summary_path, index=False)

print("\n========== STABILITY RESULTS ==========")
print(raw_df.to_string(index=False))

print("\n========== STABILITY SUMMARY ==========")
print(summary_df.to_string(index=False))

print("\nSaved:")
print(raw_path)
print(summary_path)
