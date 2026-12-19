"""Aggregate the completed GA lambda and mutation sweeps.

Reads existing ga_result.json files only; it does not rerun experiments.
Writes per-run and mean/std summary CSVs under
results/part2/fresh_experiments/analysis/.

Run from the project root:
    python .\\src\\aggregate_lambda_mutation_results.py

Runtime is deliberately excluded from the summaries because the project
report records that verified per-parameter-sweep runtime tables were not
available.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results" / "part2" / "fresh_experiments"
OUT = BASE / "analysis"


def first_value(data: dict[str, Any], *keys: str, default=None):
    for key in keys:
        value = data.get(key)
        if value is not None:
            return value
    return default


def read_result(path: Path, parameter_name: str, parameter_value: float) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    config = data.get("ga_config") or data.get("config") or {}
    seed = first_value(data, "seed", "random_seed", default=config.get("random_seed"))
    if seed is None:
        # The folder name is seed_<integer>.
        try:
            seed = int(path.parent.name.split("_", 1)[1])
        except (IndexError, ValueError):
            seed = None

    macro_f1 = first_value(data, "best_macro_f1", "final_macro_f1", "macro_f1")
    fitness = first_value(data, "best_fitness", "final_fitness")
    selected_groups = first_value(
        data, "selected_group_count", "selected_groups_count",
        default=len(data.get("selected_group_names", [])) or None,
    )

    if macro_f1 is None or fitness is None or selected_groups is None:
        raise ValueError(
            f"Missing required metrics in {path}. Expected best_macro_f1, "
            "best_fitness, and selected_group_count (or selected_group_names)."
        )

    return {
        parameter_name: float(parameter_value),
        "seed": int(seed) if seed is not None else None,
        "best_macro_f1": float(macro_f1),
        "best_fitness": float(fitness),
        "selected_group_count": int(selected_groups),
        "source_file": str(path.relative_to(ROOT)),
    }


def collect_sweep(kind: str, parameter_name: str) -> pd.DataFrame:
    root = BASE / kind
    rows = []
    if not root.exists():
        print(f"[MISSING] {root}")
        return pd.DataFrame()

    for result_path in sorted(root.glob("**/ga_result.json")):
        # Expected parent layout: <parameter-folder>/seed_<seed>/ga_result.json
        parameter_folder = result_path.parent.parent.name
        prefix = "lambda_" if kind == "lambda" else "mutation_"
        if not parameter_folder.startswith(prefix):
            continue
        try:
            value = float(parameter_folder[len(prefix):])
            rows.append(read_result(result_path, parameter_name, value))
        except Exception as exc:
            print(f"[SKIP] {result_path}: {exc}")

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values([parameter_name, "seed"])


def summarize(df: pd.DataFrame, parameter_name: str) -> pd.DataFrame:
    if df.empty:
        return df
    return (
        df.groupby(parameter_name, as_index=False)
        .agg(
            runs=("best_macro_f1", "count"),
            mean_macro_f1=("best_macro_f1", "mean"),
            std_macro_f1=("best_macro_f1", "std"),
            mean_best_fitness=("best_fitness", "mean"),
            mean_selected_groups=("selected_group_count", "mean"),
        )
        .fillna({"std_macro_f1": 0.0})
    )


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sweeps = (
        ("lambda", "lambda"),
        ("mutation", "mutation_rate"),
    )
    for folder, parameter_name in sweeps:
        per_run = collect_sweep(folder, parameter_name)
        if per_run.empty:
            print(f"[NO DATA] No valid {folder} ga_result.json files found.")
            continue
        summary = summarize(per_run, parameter_name)
        per_run_path = OUT / f"{folder}_per_run.csv"
        summary_path = OUT / f"{folder}_summary.csv"
        per_run.to_csv(per_run_path, index=False)
        summary.to_csv(summary_path, index=False)
        print(f"[SAVED] {per_run_path}")
        print(f"[SAVED] {summary_path}")
        print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
