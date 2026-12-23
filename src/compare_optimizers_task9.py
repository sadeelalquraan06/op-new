import json
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part3"

algorithms = {
    "PSO": ("task9_pso_best.json", "task9_pso_history.csv", "Iteration"),
    "GA": ("task9_ga_best.json", "task9_ga_history.csv", "Generation"),
    "SA": ("task9_sa_best.json", "task9_sa_history.csv", "Evaluation"),
}

summary = []
convergence = []

parameter_cols = [
    "n_estimators", "max_depth",
    "min_samples_split", "min_samples_leaf"
]

for name, (json_file, csv_file, step_col) in algorithms.items():
    with open(OUT / json_file, encoding="utf-8") as f:
        best = json.load(f)

    history = pd.read_csv(OUT / csv_file)
    unique_configs = history.drop_duplicates(subset=parameter_cols)
    runtime = unique_configs["Runtime_Seconds"].sum()

    step_scores = (
        history.groupby(step_col)["Macro_F1"]
        .max()
        .reset_index()
        .sort_values(step_col)
    )
    step_scores["Best_So_Far"] = step_scores["Macro_F1"].cummax()

    for _, row in step_scores.iterrows():
        convergence.append({
            "Algorithm": name,
            "Step": int(row[step_col]),
            "Best_Macro_F1": row["Best_So_Far"]
        })

    summary.append({
        "Algorithm": name,
        "Best_Macro_F1": best["best_validation_macro_f1"],
        "Best_Objective": best["best_objective"],
        "Unique_Evaluations": len(unique_configs),
        "Total_Budget": len(history),
        "Approx_Unique_Runtime_Seconds": runtime,
        "Best_Hyperparameters": json.dumps(best["best_hyperparameters"])
    })

summary_df = pd.DataFrame(summary).sort_values(
    "Best_Macro_F1", ascending=False
)
convergence_df = pd.DataFrame(convergence)

summary_df.to_csv(OUT / "task9_optimizer_comparison.csv", index=False)
convergence_df.to_csv(OUT / "task9_convergence.csv", index=False)

print("\n========== OPTIMIZER COMPARISON ==========")
print(summary_df.to_string(index=False))
print("\nSaved:", OUT / "task9_optimizer_comparison.csv")
print("Saved:", OUT / "task9_convergence.csv")
