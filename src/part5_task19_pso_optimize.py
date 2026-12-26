"""Part 5 - Task 19: Hyperparameter Optimization (PSO) on XAI Dataset Using Clean
Out-of-Sample Validation SHAP Values (Train-Only Teacher).

Applies the winning optimization algorithm from Part 3 (Particle Swarm Optimization)
with the same objective (minimize 1 - Validation Macro-F1), same PSO settings
(8 particles x 8 iterations, W=0.7, C1=1.5, C2=1.5), and same ordered search space
(from optimize_rf_pso_depthfix.py) across seeds 7, 21, and 42.

Crucial methodological fix:
  - Validation objective is evaluated on results/part5/xai_val_clean_all_classes.csv
    (computed from a Part 3 PSO teacher RF fitted strictly on X_train ONLY),
    eliminating the in-sample validation optimism of Part 4's train+val teacher.
  - old_test and new remain completely untouched during optimization.
"""

from __future__ import annotations

import json
import time
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from part5_utils import KNOWN_LABELS, MODELS_DIR, OUT_DIR, load_all_xai_splits

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [7, 21, 42]
N_PARTICLES = 8
N_ITERATIONS = 8
W = 0.7
C1 = 1.5
C2 = 1.5

LOWER = np.array([50, 0, 2, 1], dtype=float)
UPPER = np.array([300, 6, 20, 10], dtype=float)
MAX_DEPTH_OPTIONS = [5, 10, 15, 20, 30, 40, None]


def decode_position(position: np.ndarray) -> Dict[str, int | None]:
    values = np.rint(position).astype(int)
    return {
        "n_estimators": int(np.clip(values[0], 50, 300)),
        "max_depth": MAX_DEPTH_OPTIONS[int(np.clip(values[1], 0, 6))],
        "min_samples_split": int(np.clip(values[2], 2, 20)),
        "min_samples_leaf": int(np.clip(values[3], 1, 10)),
    }


def run_pso_seed(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    evaluation_cache: Dict[Tuple[str, ...], Tuple[float, float, float]] = {}
    history = []

    def evaluate(position: np.ndarray) -> Tuple[float, float, float]:
        params = decode_position(position)
        cache_key = tuple(
            str(params[k])
            for k in ("n_estimators", "max_depth", "min_samples_split", "min_samples_leaf")
        )
        if cache_key in evaluation_cache:
            return evaluation_cache[cache_key]

        model = RandomForestClassifier(**params, random_state=seed, n_jobs=-1)
        t0 = time.perf_counter()
        model.fit(X_train, y_train)
        preds = model.predict(X_val)
        runtime = time.perf_counter() - t0

        macro_f1 = float(
            f1_score(y_val, preds, labels=KNOWN_LABELS, average="macro", zero_division=0)
        )
        objective = 1.0 - macro_f1
        evaluation_cache[cache_key] = (objective, macro_f1, runtime)
        return objective, macro_f1, runtime

    positions = rng.uniform(LOWER, UPPER, size=(N_PARTICLES, len(LOWER)))
    velocities = np.zeros_like(positions)

    personal_best_positions = positions.copy()
    personal_best_scores = np.full(N_PARTICLES, np.inf)

    global_best_position = None
    global_best_score = np.inf
    global_best_f1 = 0.0

    t_seed_start = time.perf_counter()
    for iteration in range(N_ITERATIONS):
        for particle in range(N_PARTICLES):
            objective, macro_f1, runtime = evaluate(positions[particle])
            params = decode_position(positions[particle])

            if objective < personal_best_scores[particle]:
                personal_best_scores[particle] = objective
                personal_best_positions[particle] = positions[particle].copy()

            if objective < global_best_score:
                global_best_score = objective
                global_best_position = positions[particle].copy()
                global_best_f1 = macro_f1

            history.append({
                "Seed": seed,
                "Iteration": iteration + 1,
                "Particle": particle + 1,
                "Evaluation": iteration * N_PARTICLES + particle + 1,
                "Objective": objective,
                "Macro_F1": macro_f1,
                "Best_So_Far_Macro_F1": global_best_f1,
                "Best_So_Far_Objective": global_best_score,
                "Runtime_Seconds": runtime,
                **params,
            })

        r1 = rng.random(positions.shape)
        r2 = rng.random(positions.shape)
        velocities = (
            W * velocities
            + C1 * r1 * (personal_best_positions - positions)
            + C2 * r2 * (global_best_position - positions)
        )
        positions = np.clip(positions + velocities, LOWER, UPPER)

    total_runtime = time.perf_counter() - t_seed_start
    best_params = decode_position(global_best_position)

    best_model = RandomForestClassifier(**best_params, random_state=seed, n_jobs=-1)
    best_model.fit(X_train, y_train)
    val_preds = best_model.predict(X_val)
    train_preds = best_model.predict(X_train)

    val_acc = float(accuracy_score(y_val, val_preds))
    val_prec = float(precision_score(y_val, val_preds, labels=KNOWN_LABELS, average="macro", zero_division=0))
    val_rec = float(recall_score(y_val, val_preds, labels=KNOWN_LABELS, average="macro", zero_division=0))
    train_f1 = float(f1_score(y_train, train_preds, labels=KNOWN_LABELS, average="macro", zero_division=0))

    pd.DataFrame(history).to_csv(OUT_DIR / f"task19_pso_seed{seed}_history.csv", index=False)

    best_result = {
        "algorithm": "Particle Swarm Optimization (XAI Dataset - Clean Val SHAP)",
        "objective": "1 - clean_validation_macro_f1",
        "best_objective": float(global_best_score),
        "best_validation_macro_f1": float(global_best_f1),
        "best_validation_accuracy": val_acc,
        "best_validation_macro_precision": val_prec,
        "best_validation_macro_recall": val_rec,
        "best_train_macro_f1": train_f1,
        "overfitting_gap_train_minus_val": float(train_f1 - global_best_f1),
        "best_hyperparameters": best_params,
        "particles": N_PARTICLES,
        "iterations": N_ITERATIONS,
        "unique_evaluations": int(len(evaluation_cache)),
        "total_particle_evaluations": int(len(history)),
        "total_runtime_seconds": float(total_runtime),
        "random_seed": seed,
    }
    (OUT_DIR / f"task19_pso_seed{seed}_best.json").write_text(
        json.dumps(best_result, indent=4), encoding="utf-8"
    )
    print(
        f"[Seed {seed}] Best Clean Val Macro-F1={global_best_f1:.5f} "
        f"(Train={train_f1:.5f}, Gap={train_f1 - global_best_f1:+.5f}) | "
        f"Unique={len(evaluation_cache)}/64 | Runtime={total_runtime:.1f}s | Params={best_params}",
        flush=True,
    )
    return best_result


def run_overfitting_sweep(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val_clean: np.ndarray,
    y_val_clean: np.ndarray,
    base_params: Dict[str, int | None],
) -> pd.DataFrame:
    """Mirror Part 3 task9_overfitting_analysis.csv using clean out-of-sample val SHAP."""
    rows = []
    configs = []
    for d in [5, 10, 15, 20, 30, 40, None]:
        configs.append(("max_depth", {**base_params, "max_depth": d}))
    for leaf in [1, 2, 5, 7, 8, 10]:
        configs.append(("min_samples_leaf", {**base_params, "min_samples_leaf": leaf}))
    for split in [2, 5, 10, 15, 20]:
        configs.append(("min_samples_split", {**base_params, "min_samples_split": split}))

    for exp_name, p in configs:
        t0 = time.perf_counter()
        clf = RandomForestClassifier(**p, random_state=42, n_jobs=-1).fit(X_train, y_train)
        rt = time.perf_counter() - t0
        tr_f1 = float(f1_score(y_train, clf.predict(X_train), labels=KNOWN_LABELS, average="macro", zero_division=0))
        va_f1 = float(f1_score(y_val_clean, clf.predict(X_val_clean), labels=KNOWN_LABELS, average="macro", zero_division=0))
        rows.append({
            "Experiment": exp_name,
            "n_estimators": p["n_estimators"],
            "max_depth": p["max_depth"],
            "min_samples_split": p["min_samples_split"],
            "min_samples_leaf": p["min_samples_leaf"],
            "Train_Macro_F1": tr_f1,
            "Validation_Macro_F1": va_f1,
            "Overfitting_Gap": tr_f1 - va_f1,
            "Runtime_Seconds": rt,
        })
    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "task19_overfitting_analysis.csv", index=False)
    return df


def main() -> None:
    xai = load_all_xai_splits(include_clean_val=True)
    X_train, y_train = xai["train"]["X"], xai["train"]["y"]
    X_val_clean, y_val_clean = xai["val_clean"]["X"], xai["val_clean"]["y"]
    X_val_p4, y_val_p4 = xai["val"]["X"], xai["val"]["y"]

    print("========== TASK 19: PSO OPTIMIZATION ON XAI (CLEAN OUT-OF-SAMPLE VAL SHAP) ==========")
    print(f"Train shape: {X_train.shape} | Clean Val shape: {X_val_clean.shape}")
    print(f"Seeds: {SEEDS} | Budget: {N_PARTICLES} particles x {N_ITERATIONS} iterations = {N_PARTICLES * N_ITERATIONS}")

    seed_results = []
    for seed in SEEDS:
        res = run_pso_seed(X_train, y_train, X_val_clean, y_val_clean, seed)
        seed_results.append(res)

    summary_rows = []
    for r in seed_results:
        summary_rows.append({
            "Seed": r["random_seed"],
            "Best_Validation_Macro_F1": r["best_validation_macro_f1"],
            "Best_Objective": r["best_objective"],
            "Best_Validation_Accuracy": r["best_validation_accuracy"],
            "Best_Train_Macro_F1": r["best_train_macro_f1"],
            "Overfitting_Gap": r["overfitting_gap_train_minus_val"],
            "Unique_Evaluations": r["unique_evaluations"],
            "Total_Runtime_Seconds": r["total_runtime_seconds"],
            "n_estimators": r["best_hyperparameters"]["n_estimators"],
            "max_depth": r["best_hyperparameters"]["max_depth"],
            "min_samples_split": r["best_hyperparameters"]["min_samples_split"],
            "min_samples_leaf": r["best_hyperparameters"]["min_samples_leaf"],
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "task19_pso_multiseed_summary.csv", index=False)

    # Select best overall configuration by clean out-of-sample validation Macro-F1
    best_overall = max(seed_results, key=lambda r: (r["best_validation_macro_f1"], -r["random_seed"]))
    best_params = best_overall["best_hyperparameters"]

    # Overfitting diagnostic sweep on clean out-of-sample val SHAP
    overfit_df = run_overfitting_sweep(X_train, y_train, X_val_clean, y_val_clean, best_params)

    # Fit and save final Task 19 models (seed=42)
    t0 = time.perf_counter()
    rf_train_only = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
    rf_train_only.fit(X_train, y_train)
    fit_train_s = time.perf_counter() - t0
    joblib.dump(rf_train_only, MODELS_DIR / "rf_xai_optimized_train_only.joblib", compress=3)

    X_train_val = np.concatenate([X_train, X_val_p4], axis=0)
    y_train_val = np.concatenate([y_train, y_val_p4], axis=0)
    t0 = time.perf_counter()
    rf_final = RandomForestClassifier(**best_params, random_state=42, n_jobs=-1)
    rf_final.fit(X_train_val, y_train_val)
    fit_trainval_s = time.perf_counter() - t0
    joblib.dump(rf_final, MODELS_DIR / "rf_xai_optimized.joblib", compress=3)

    overall_payload = {
        "validation_source": "results/part5/xai_val_clean_all_classes.csv (train-only teacher; out-of-sample)",
        "selected_from_seed": best_overall["random_seed"],
        "best_validation_macro_f1": best_overall["best_validation_macro_f1"],
        "best_objective": best_overall["best_objective"],
        "best_train_macro_f1": best_overall["best_train_macro_f1"],
        "overfitting_gap_train_minus_val": best_overall["overfitting_gap_train_minus_val"],
        "best_hyperparameters": best_params,
        "multiseed_mean_val_macro_f1": float(summary_df["Best_Validation_Macro_F1"].mean()),
        "multiseed_std_val_macro_f1": float(summary_df["Best_Validation_Macro_F1"].std(ddof=1)),
        "multiseed_mean_runtime_seconds": float(summary_df["Total_Runtime_Seconds"].mean()),
        "final_model_fit_train_only_seconds": float(fit_train_s),
        "final_model_fit_train_val_seconds": float(fit_trainval_s),
        "search_space": {
            "n_estimators": [50, 300],
            "max_depth": MAX_DEPTH_OPTIONS,
            "min_samples_split": [2, 20],
            "min_samples_leaf": [1, 10],
        },
        "pso_settings": {
            "particles": N_PARTICLES,
            "iterations": N_ITERATIONS,
            "W": W,
            "C1": C1,
            "C2": C2,
            "seeds": SEEDS,
        },
    }
    (OUT_DIR / "task19_pso_best_overall.json").write_text(
        json.dumps(overall_payload, indent=4), encoding="utf-8"
    )

    print("\n========== TASK 19 MULTI-SEED SUMMARY (CLEAN VAL) ==========")
    print(summary_df.round(5).to_string(index=False))
    print(
        f"\nMean +/- Std Clean Val Macro-F1: "
        f"{summary_df['Best_Validation_Macro_F1'].mean():.5f} +/- "
        f"{summary_df['Best_Validation_Macro_F1'].std(ddof=1):.5f}"
    )
    print(f"Selected Best Hyperparameters (from seed {best_overall['random_seed']}): {best_params}")
    print("\n========== TASK 19 OVERFITTING SWEEP (CLEAN VAL) ==========")
    print(overfit_df.round(5).to_string(index=False))
    print("\nSaved Task 19 results and models successfully.")


if __name__ == "__main__":
    main()
