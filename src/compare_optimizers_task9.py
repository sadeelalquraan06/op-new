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
            "Step_Type": step_col,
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

# ---------------------------------------------------------------------------
# Multi-seed comparison (seeds 7, 21, 42).
# The table above is a single run (seed 42) and must NOT be used alone to rank
# GA/PSO/SA: the differences between algorithms are within one standard
# deviation across seeds and the best algorithm changes with the seed.
# ---------------------------------------------------------------------------
SEEDS = [7, 21, 42]
seed_rows = []
for name in ["GA", "PSO", "SA"]:
    for seed in SEEDS:
        best_s = json.load(
            open(OUT / f"task9_{name.lower()}_seed{seed}_best.json", encoding="utf-8")
        )
        hist_s = pd.read_csv(OUT / f"task9_{name.lower()}_seed{seed}_history.csv")
        uniq_s = hist_s.drop_duplicates(subset=parameter_cols)
        seed_rows.append({
            "Algorithm": name,
            "Seed": seed,
            "Best_Macro_F1": best_s["best_validation_macro_f1"],
            "Unique_Evaluations": len(uniq_s),
            "Unique_Runtime_Seconds": uniq_s["Runtime_Seconds"].sum(),
        })
per_seed = pd.DataFrame(seed_rows)

multi = (
    per_seed.groupby("Algorithm")
    .agg(
        Mean_Macro_F1=("Best_Macro_F1", "mean"),
        Std_Macro_F1=("Best_Macro_F1", "std"),   # sample std (ddof=1)
        Min_Macro_F1=("Best_Macro_F1", "min"),
        Max_Macro_F1=("Best_Macro_F1", "max"),
        Mean_Unique_Evaluations=("Unique_Evaluations", "mean"),
        Min_Unique_Evaluations=("Unique_Evaluations", "min"),
        Max_Unique_Evaluations=("Unique_Evaluations", "max"),
        Mean_Unique_Runtime_Seconds=("Unique_Runtime_Seconds", "mean"),
    )
    .reset_index()
)
multi["Mean_Seconds_per_Unique_Evaluation"] = (
    multi["Mean_Unique_Runtime_Seconds"] / multi["Mean_Unique_Evaluations"]
)
multi["Seeds"] = ",".join(str(x) for x in SEEDS)
multi = multi.sort_values("Mean_Macro_F1", ascending=False)

best_per_seed = per_seed.loc[per_seed.groupby("Seed")["Best_Macro_F1"].idxmax()]
winners = {int(r.Seed): r.Algorithm for r in best_per_seed.itertuples()}
multi["Best_Algorithm_Per_Seed"] = json.dumps(winners)
multi["Note"] = (
    "Differences between algorithms are within one std; "
    "report mean +/- std, not the single best run"
)

multi.to_csv(OUT / "task9_optimizer_comparison_multiseed.csv", index=False)
per_seed.to_csv(OUT / "task9_optimizer_comparison_per_seed.csv", index=False)

print("\n========== MULTI-SEED COMPARISON (mean +/- std over seeds 7, 21, 42) ==========")
print(multi.drop(columns=["Note"]).to_string(index=False))
print("Winner per seed:", winners)
print("Saved:", OUT / "task9_optimizer_comparison_multiseed.csv")
print("Saved:", OUT / "task9_optimizer_comparison_per_seed.csv")

print("\n========== OPTIMIZER COMPARISON ==========")
print(summary_df.to_string(index=False))
print("\nSaved:", OUT / "task9_optimizer_comparison.csv")
print("Saved:", OUT / "task9_convergence.csv")
