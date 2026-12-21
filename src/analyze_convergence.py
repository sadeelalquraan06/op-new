"""
Convergence analysis for OP-Project (GA single-point, GA uniform, PSO, SA).

Expected input layout:
results/part2/convergence_histories/
    ga_single_point/seed_7.csv
    ga_single_point/seed_21.csv
    ga_single_point/seed_42.csv
    ga_uniform/seed_7.csv
    ...
    pso/seed_7.csv
    sa/seed_7.csv

Each CSV must contain:
    step,best_fitness,step_type
`step` is a generation for GA and an iteration for PSO/SA; it is not
misrepresented as a count of model evaluations. `best_fitness` is best-so-far.
The script computes the first step where best_fitness is within 0.001
of the final best fitness.

It saves:
    results/part2/fresh_experiments/convergence/main_convergence_summary.csv
    results/part2/fresh_experiments/convergence/<algorithm>_fitness_curves.png

No optimization algorithm is run by this script.
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_ROOT = PROJECT_ROOT / "results" / "part2" / "convergence_histories"
OUTPUT_ROOT = (
    PROJECT_ROOT / "results" / "part2" / "fresh_experiments" / "convergence"
)

ALGORITHMS = {
    "ga_single_point": "GA - Single-point",
    "ga_uniform": "GA - Uniform",
    "pso": "PSO",
    "sa": "SA",
}
SEEDS = (7, 21, 42)
TOLERANCE = 0.001


def load_history(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"step", "best_fitness"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing columns {sorted(missing)}. "
            "Required columns: step,best_fitness"
        )

    df = df.copy()
    df["step"] = pd.to_numeric(df["step"], errors="raise")
    df["best_fitness"] = pd.to_numeric(df["best_fitness"], errors="raise")
    df = df.dropna(subset=["step", "best_fitness"])
    df = df.sort_values("step").drop_duplicates("step", keep="last")

    if df.empty:
        raise ValueError(f"No usable rows in {path}")

    return df


def analyze_one(path: Path, algorithm: str, seed: int) -> tuple[dict, pd.DataFrame]:
    df = load_history(path)
    final_best = float(df["best_fitness"].max())
    threshold = final_best - TOLERANCE

    reached = df.loc[df["best_fitness"] >= threshold]
    if reached.empty:
        first_step = None
    else:
        first_row = reached.iloc[0]
        first_step = int(first_row["step"])

    result = {
        "algorithm": algorithm,
        "seed": seed,
        "final_best_fitness": final_best,
        "threshold_best_minus_0.001": threshold,
        "first_step_within_0.001": first_step,
        "step_type": str(df["step_type"].iloc[0]) if "step_type" in df.columns else "unknown",
        "total_steps_recorded": int(len(df)),
    }
    return result, df


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = []

    for folder_name, display_name in ALGORITHMS.items():
        fig, ax = plt.subplots(figsize=(10, 6))
        plotted = 0

        for seed in SEEDS:
            csv_path = INPUT_ROOT / folder_name / f"seed_{seed}.csv"
            if not csv_path.exists():
                print(f"[MISSING] {csv_path}")
                continue

            try:
                summary, history = analyze_one(csv_path, display_name, seed)
            except Exception as exc:
                print(f"[ERROR] {csv_path}: {exc}")
                continue

            summaries.append(summary)
            ax.plot(
                history["step"],
                history["best_fitness"],
                label=f"Seed {seed}",
                linewidth=2,
            )
            plotted += 1
            print(
                f"[OK] {display_name}, seed={seed}: "
                f"final={summary['final_best_fitness']:.6f}, "
                f"first_step={summary['first_step_within_0.001']}"
            )

        if plotted:
            ax.set_title(f"{display_name} - Convergence")
            ax.set_xlabel("Generation / Iteration")
            ax.set_ylabel("Best-so-far Fitness")
            ax.grid(True, alpha=0.3)
            ax.legend()
            fig.tight_layout()
            output_plot = OUTPUT_ROOT / f"{folder_name}_fitness_curves.png"
            fig.savefig(output_plot, dpi=200)
            print(f"[SAVED] {output_plot}")
        plt.close(fig)

    if summaries:
        summary_df = pd.DataFrame(summaries)
        summary_path = OUTPUT_ROOT / "main_convergence_summary.csv"
        summary_df.to_csv(summary_path, index=False)
        print(f"\n[SAVED] {summary_path}")
        print(summary_df.to_string(index=False))
    else:
        print(
            "\nNo main-experiment histories were found. "
            "Create the input CSVs under:\n"
            f"{INPUT_ROOT}\n"
            "with columns step,best_fitness,step_type."
        )


if __name__ == "__main__":
    main()
