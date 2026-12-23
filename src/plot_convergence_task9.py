import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results" / "part3"

algorithms = ["ga", "pso", "sa"]
seeds = [7, 21, 42]

parameter_cols = [
    "n_estimators",
    "max_depth",
    "min_samples_split",
    "min_samples_leaf"
]

all_curves = []

for seed in seeds:
    plt.figure(figsize=(10, 6))

    for algorithm in algorithms:
        path = RESULTS_DIR / f"task9_{algorithm}_seed{seed}_history.csv"
        df = pd.read_csv(path)

        # Keep only the first occurrence of each unique configuration
        df = df.drop_duplicates(
            subset=parameter_cols,
            keep="first"
        ).copy()

        # Count actual unique evaluations
        df = df.reset_index(drop=True)
        df["Unique_Evaluation"] = range(1, len(df) + 1)

        # Best Macro-F1 found so far
        df["Best_So_Far"] = df["Macro_F1"].cummax()

        for _, row in df.iterrows():
            all_curves.append({
                "Algorithm": algorithm.upper(),
                "Seed": seed,
                "Unique_Evaluation": row["Unique_Evaluation"],
                "Macro_F1": row["Macro_F1"],
                "Best_So_Far": row["Best_So_Far"]
            })

        plt.plot(
            df["Unique_Evaluation"],
            df["Best_So_Far"],
            label=algorithm.upper(),
            marker="o",
            markersize=3
        )

    plt.title(f"Task 9 - Optimizer Convergence (Seed {seed})")
    plt.xlabel("Unique Model Evaluations")
    plt.ylabel("Best Validation Macro-F1 So Far")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    output_path = RESULTS_DIR / f"task9_convergence_seed{seed}.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved: {output_path}")

# Save all convergence data
curves_df = pd.DataFrame(all_curves)
csv_path = RESULTS_DIR / "task9_convergence_unique_evaluations.csv"
curves_df.to_csv(csv_path, index=False)

print(f"\nSaved convergence data: {csv_path}")

print("\nUnique evaluation counts:")
print(
    curves_df.groupby(["Seed", "Algorithm"])["Unique_Evaluation"]
    .max()
    .unstack()
    .to_string()
)
