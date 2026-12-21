"""Export the recorded main-run JSON histories to a consistent CSV layout.

This script does NOT rerun any optimizer and does NOT invent evaluation counts.
The x-axis is named `step` because GA records generations while PSO/SA record
iterations. Each output CSV contains: step,best_fitness,step_type.

Input folders:
  results/part2/pop30_gen30/seed_{7,21,42}/ga_result.json
  results/part2/crossover_experiments/uniform/seed_{7,21,42}/ga_result.json
  results/part2/pso_pop30_iter30_lambda005/seed_{7,21,42}/pso_result.json
  results/part2/sa_30_30_lambda005/seed_{7,21,42}/sa_result.json

Output folder:
  results/part2/convergence_histories/<algorithm>/seed_<seed>.csv

Run from the project root:
    python .\\src\\prepare_convergence_histories.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "part2"
OUT = RESULTS / "convergence_histories"
SEEDS = (7, 21, 42)

SOURCES = {
    "ga_single_point": (RESULTS / "pop30_gen30", "ga_result.json", "gen", "best", "generation"),
    "ga_uniform": (RESULTS / "crossover_experiments" / "uniform", "ga_result.json", "gen", "best", "generation"),
    "pso": (RESULTS / "pso_pop30_iter30_lambda005", "pso_result.json", "iteration", "best_fitness", "iteration"),
    "sa": (RESULTS / "sa_30_30_lambda005", "sa_result.json", "iteration", "best_fitness", "iteration"),
}


def main() -> None:
    written = 0
    missing = 0
    for algorithm, (folder, filename, step_key, fitness_key, step_type) in SOURCES.items():
        for seed in SEEDS:
            source = folder / f"seed_{seed}" / filename
            if not source.exists():
                print(f"[MISSING] {source}")
                missing += 1
                continue
            with source.open("r", encoding="utf-8") as f:
                payload = json.load(f)
            history = payload.get("history")
            if not isinstance(history, list) or not history:
                print(f"[SKIP] No non-empty history in {source}")
                continue

            output_dir = OUT / algorithm
            output_dir.mkdir(parents=True, exist_ok=True)
            target = output_dir / f"seed_{seed}.csv"
            rows = []
            for index, item in enumerate(history, start=1):
                if step_key not in item or fitness_key not in item:
                    raise ValueError(
                        f"Unexpected history schema in {source}; expected "
                        f"'{step_key}' and '{fitness_key}', got {list(item)}"
                    )
                rows.append({
                    "step": int(item[step_key]),
                    "best_fitness": float(item[fitness_key]),
                    "step_type": step_type,
                })

            with target.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=["step", "best_fitness", "step_type"])
                writer.writeheader()
                writer.writerows(rows)
            written += 1
            print(f"[SAVED] {target} ({len(rows)} rows)")

    print(f"\nFinished: {written} history CSVs created; {missing} source files missing.")
    print(f"Output: {OUT}")
    if written == 0:
        print("No histories were created. Verify the input result folders first.")


if __name__ == "__main__":
    main()
