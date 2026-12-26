"""Part 5 - Task 20: Comprehensive Multi-Seed Evaluation Across All Four Scenarios,
Size-Matched Controls, Clean-Val Unknown Calibration, and Bootstrap 95% CIs.

Evaluates 6 model configurations on the EXACT SAME untouched sampled test rows
(sample_index.csv: 16,263 old_test rows; 28,950 new rows = 28,705 known + 245 Recon):
  1. Original model                 : Default RF (100 trees), 192 feat, 100% train+val (89,277)
  2. Original (25% size-matched)    : Default RF (100 trees), 192 feat, 25% train+val (22,319)
  3. Optimized model                : Part 3 PSO RF, 11 GA feat, 100% train+val (89,277)
  4. Optimized (25% size-matched)   : Part 3 PSO RF, 11 GA feat, 25% train+val (22,319)
  5. XAI-based retrained model      : Task 18 Default RF, 55 SHAP, 25% train+val (22,319)
  6. XAI-based optimized model      : Task 19 Clean-Val PSO RF, 55 SHAP, 25% train+val (22,319)

Key methodological standards enforced:
  - Clean out-of-sample val SHAP (results/part5/xai_val_clean_all_classes.csv)
    used to calibrate the 5th-percentile unknown-detection threshold for XAI models.
  - Multi-seed evaluation (seeds 7, 21, 42) across EVERY scenario (old_test,
    2x2 P(X)/P(Y) decomposition, combined new, concept drift 15/30/45%, closed-set
    emerging, unknown detection), plus 5-repeat splits (seeds 42..46) for updated
    6-class emerging classifier.
  - Stratified 1,000-resample bootstrap 95% CIs for old_test metrics.
  - Zero duplicate scenario rows in task20_shift_scenarios_metrics.csv.
  - Misleading old_test 5th-percentile unknown-detection rows removed.
"""

from __future__ import annotations

import json
import time
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from part5_utils import (
    ALL_LABELS,
    EMERGING_LABEL,
    KNOWN_LABELS,
    MODELS_DIR,
    OUT_DIR,
    bootstrap_classification_cis,
    compute_classification_metrics,
    load_aligned_original_and_selected,
    load_all_xai_splits,
    load_label_map,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [7, 21, 42]
PRIMARY_SEED = 42
DECOMP_REPEATS = 20
DECOMP_B_TOTAL = 20_000
UPDATE_REPEATS = 5
BOOTSTRAP_N = 1000

PART3_PSO_PARAMS = {
    "n_estimators": 271,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
}
DEFAULT_RF_PARAMS = {
    "n_estimators": 100,
}


def load_task19_best_params() -> Dict[str, int | None]:
    path = OUT_DIR / "task19_pso_best_overall.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Run src/part5_task19_pso_optimize.py first to create {path}"
        )
    return json.loads(path.read_text(encoding="utf-8"))["best_hyperparameters"]


def proportions(y: np.ndarray, labels: np.ndarray = KNOWN_LABELS) -> np.ndarray:
    counts = np.array([(y == c).sum() for c in labels], dtype=float)
    return counts / counts.sum()


def run_shift_decomposition_one_seed(
    model_name: str,
    seed: int,
    y_old: np.ndarray,
    pred_old: np.ndarray,
    y_new_known: np.ndarray,
    pred_new_known: np.ndarray,
    id_to_name: Dict[int, str],
) -> Tuple[List[Dict], List[Dict]]:
    """2x2 decomposition separating P(Y) shift alone from P(X) shift alone for one seed."""
    p_old = proportions(y_old)
    p_new = proportions(y_new_known)

    by_class_old = {c: np.where(y_old == c)[0] for c in KNOWN_LABELS}
    by_class_new = {c: np.where(y_new_known == c)[0] for c in KNOWN_LABELS}

    def score_vec(yt: np.ndarray, yp: np.ndarray) -> Dict[str, float]:
        row = {
            "Accuracy": float(accuracy_score(yt, yp)),
            "Macro_Precision": float(
                precision_score(yt, yp, labels=KNOWN_LABELS, average="macro", zero_division=0)
            ),
            "Macro_Recall": float(
                recall_score(yt, yp, labels=KNOWN_LABELS, average="macro", zero_division=0)
            ),
            "Macro_F1": float(
                f1_score(yt, yp, labels=KNOWN_LABELS, average="macro", zero_division=0)
            ),
        }
        rec = recall_score(yt, yp, labels=KNOWN_LABELS, average=None, zero_division=0)
        f1s = f1_score(yt, yp, labels=KNOWN_LABELS, average=None, zero_division=0)
        for c, rv, fv in zip(KNOWN_LABELS, rec, f1s):
            row[f"Recall_{id_to_name[int(c)]}"] = float(rv)
            row[f"F1_{id_to_name[int(c)]}"] = float(fv)
        return row

    def summarize(code: str, name: str, rows: List[Dict], n_samples: int) -> Dict:
        df = pd.DataFrame(rows)
        out = {
            "Model": model_name,
            "Seed": seed,
            "Code": code,
            "Scenario": name,
            "Samples_per_Eval": int(n_samples),
            "Resample_Repeats": int(len(df)),
        }
        for col in df.columns:
            out[col] = float(df[col].mean())
        return out

    # A: old_test baseline
    res_a = summarize("A", "A - Baseline: old_test (old P(X), old P(Y))", [score_vec(y_old, pred_old)], len(y_old))

    # B: P(Y) shift only (old features resampled to new class proportions)
    rows_b = []
    for rep in range(DECOMP_REPEATS):
        rng = np.random.default_rng(1000 + rep)
        idx = np.concatenate([
            rng.choice(by_class_old[c], size=max(1, int(round(DECOMP_B_TOTAL * p_new[i]))), replace=True)
            for i, c in enumerate(KNOWN_LABELS)
        ])
        rows_b.append(score_vec(y_old[idx], pred_old[idx]))
    res_b = summarize("B", "B - P(Y) shift only (old features, new class mix)", rows_b, DECOMP_B_TOTAL)

    # C: P(X) shift only (new features undersampled to old class proportions)
    n_c = min(len(by_class_new[c]) / p_old[i] for i, c in enumerate(KNOWN_LABELS))
    sizes_c = [max(1, int(np.floor(n_c * p_old[i]))) for i in range(len(KNOWN_LABELS))]
    rows_c = []
    for rep in range(DECOMP_REPEATS):
        rng = np.random.default_rng(2000 + rep)
        idx = np.concatenate([
            rng.choice(by_class_new[c], size=sizes_c[i], replace=False)
            for i, c in enumerate(KNOWN_LABELS)
        ])
        rows_c.append(score_vec(y_new_known[idx], pred_new_known[idx]))
    res_c = summarize("C", "C - P(X) shift only (new features, old class mix)", rows_c, sum(sizes_c))

    # D: Combined shift (full sampled new known window)
    res_d = summarize("D", "D - Combined P(X) + P(Y) (full sampled new window)", [score_vec(y_new_known, pred_new_known)], len(y_new_known))

    effects = [
        {
            "Model": model_name,
            "Seed": seed,
            "Effect": "P(Y) shift alone (B - A)",
            "Delta_Macro_F1": res_b["Macro_F1"] - res_a["Macro_F1"],
            "Delta_Accuracy": res_b["Accuracy"] - res_a["Accuracy"],
            "Delta_Recall_DoS": res_b["Recall_DoS"] - res_a["Recall_DoS"],
        },
        {
            "Model": model_name,
            "Seed": seed,
            "Effect": "P(X) shift alone (C - A)",
            "Delta_Macro_F1": res_c["Macro_F1"] - res_a["Macro_F1"],
            "Delta_Accuracy": res_c["Accuracy"] - res_a["Accuracy"],
            "Delta_Recall_DoS": res_c["Recall_DoS"] - res_a["Recall_DoS"],
        },
        {
            "Model": model_name,
            "Seed": seed,
            "Effect": "P(Y) shift on new window (D - C)",
            "Delta_Macro_F1": res_d["Macro_F1"] - res_c["Macro_F1"],
            "Delta_Accuracy": res_d["Accuracy"] - res_c["Accuracy"],
            "Delta_Recall_DoS": res_d["Recall_DoS"] - res_c["Recall_DoS"],
        },
        {
            "Model": model_name,
            "Seed": seed,
            "Effect": "Combined P(X) + P(Y) (D - A)",
            "Delta_Macro_F1": res_d["Macro_F1"] - res_a["Macro_F1"],
            "Delta_Accuracy": res_d["Accuracy"] - res_a["Accuracy"],
            "Delta_Recall_DoS": res_d["Recall_DoS"] - res_a["Recall_DoS"],
        },
    ]
    return [res_a, res_b, res_c, res_d], effects


def agg_mean_std(df: pd.DataFrame, group_cols: List[str], metric_cols: List[str], order_col: str, order_vals: List[str]) -> pd.DataFrame:
    agg = df.groupby(group_cols, sort=False)[metric_cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b.capitalize()}" for a, b in agg.columns]
    agg = agg.reset_index()
    # Preserve exact model order
    cat = pd.Categorical(agg[order_col], categories=order_vals, ordered=True)
    agg = agg.assign(_ord=cat).sort_values(["_ord"] + [c for c in group_cols if c != order_col]).drop(columns="_ord").reset_index(drop=True)
    return agg


def main() -> None:
    _, id_to_name = load_label_map()
    xai = load_all_xai_splits(include_clean_val=True)
    aligned = load_aligned_original_and_selected(xai)
    task19_params = load_task19_best_params()

    print("========== TASK 20: MULTI-SEED EVALUATION + SIZE-MATCHED CONTROLS + BOOTSTRAP CIs ==========")
    print("Task 19 clean-val best PSO hyperparameters:", task19_params)
    print(f"Classifier seeds: {SEEDS} | Updated-classifier split repeats: {UPDATE_REPEATS} | Bootstrap resamples: {BOOTSTRAP_N}")

    # 6 model configurations (4 primary + 2 exact 25% size-matched controls)
    model_specs = [
        {
            "name": "Original model",
            "is_control": False,
            "params": DEFAULT_RF_PARAMS,
            "X_train_cal": aligned["orig"]["X_train_full"],
            "y_train_cal": aligned["orig"]["y_train_full"],
            "X_val_cal": aligned["orig"]["X_val_full"],
            "y_val_cal": aligned["orig"]["y_val_full"],
            "X_tv": np.concatenate([aligned["orig"]["X_train_full"], aligned["orig"]["X_val_full"]], axis=0),
            "y_tv": np.concatenate([aligned["orig"]["y_train_full"], aligned["orig"]["y_val_full"]], axis=0),
            "X_old_test": aligned["orig"]["X_old_test_sample"],
            "y_old_test": aligned["orig"]["y_old_test_sample"],
            "X_new": aligned["orig"]["X_new_sample"],
            "y_new": aligned["orig"]["y_new_sample"],
            "cal_note": "Full train (n=73404) -> Full val (n=15873)",
            "save_path": MODELS_DIR / "rf_original_baseline_full.joblib",
        },
        {
            "name": "Original (25% size-matched)",
            "is_control": True,
            "params": DEFAULT_RF_PARAMS,
            "X_train_cal": aligned["orig"]["X_train_sample"],
            "y_train_cal": aligned["orig"]["y_train_sample"],
            "X_val_cal": aligned["orig"]["X_val_sample"],
            "y_val_cal": aligned["orig"]["y_val_sample"],
            "X_tv": np.concatenate([aligned["orig"]["X_train_sample"], aligned["orig"]["X_val_sample"]], axis=0),
            "y_tv": np.concatenate([aligned["orig"]["y_train_sample"], aligned["orig"]["y_val_sample"]], axis=0),
            "X_old_test": aligned["orig"]["X_old_test_sample"],
            "y_old_test": aligned["orig"]["y_old_test_sample"],
            "X_new": aligned["orig"]["X_new_sample"],
            "y_new": aligned["orig"]["y_new_sample"],
            "cal_note": "25% sample train (n=18350) -> 25% sample val (n=3969)",
            "save_path": None,
        },
        {
            "name": "Optimized model",
            "is_control": False,
            "params": PART3_PSO_PARAMS,
            "X_train_cal": aligned["sel"]["X_train_full"],
            "y_train_cal": aligned["sel"]["y_train_full"],
            "X_val_cal": aligned["sel"]["X_val_full"],
            "y_val_cal": aligned["sel"]["y_val_full"],
            "X_tv": np.concatenate([aligned["sel"]["X_train_full"], aligned["sel"]["X_val_full"]], axis=0),
            "y_tv": np.concatenate([aligned["sel"]["y_train_full"], aligned["sel"]["y_val_full"]], axis=0),
            "X_old_test": aligned["sel"]["X_old_test_sample"],
            "y_old_test": aligned["sel"]["y_old_test_sample"],
            "X_new": aligned["sel"]["X_new_sample"],
            "y_new": aligned["sel"]["y_new_sample"],
            "cal_note": "Full train (n=73404) -> Full val (n=15873)",
            "save_path": MODELS_DIR / "rf_part3_optimized_full.joblib",
        },
        {
            "name": "Optimized (25% size-matched)",
            "is_control": True,
            "params": PART3_PSO_PARAMS,
            "X_train_cal": aligned["sel"]["X_train_sample"],
            "y_train_cal": aligned["sel"]["y_train_sample"],
            "X_val_cal": aligned["sel"]["X_val_sample"],
            "y_val_cal": aligned["sel"]["y_val_sample"],
            "X_tv": np.concatenate([aligned["sel"]["X_train_sample"], aligned["sel"]["X_val_sample"]], axis=0),
            "y_tv": np.concatenate([aligned["sel"]["y_train_sample"], aligned["sel"]["y_val_sample"]], axis=0),
            "X_old_test": aligned["sel"]["X_old_test_sample"],
            "y_old_test": aligned["sel"]["y_old_test_sample"],
            "X_new": aligned["sel"]["X_new_sample"],
            "y_new": aligned["sel"]["y_new_sample"],
            "cal_note": "25% sample train (n=18350) -> 25% sample val (n=3969)",
            "save_path": None,
        },
        {
            "name": "XAI-based retrained model",
            "is_control": False,
            "params": DEFAULT_RF_PARAMS,
            "X_train_cal": xai["train"]["X"],
            "y_train_cal": xai["train"]["y"],
            "X_val_cal": xai["val_clean"]["X"],
            "y_val_cal": xai["val_clean"]["y"],
            "X_tv": np.concatenate([xai["train"]["X"], xai["val"]["X"]], axis=0),
            "y_tv": np.concatenate([xai["train"]["y"], xai["val"]["y"]], axis=0),
            "X_old_test": xai["old_test"]["X"],
            "y_old_test": xai["old_test"]["y"],
            "X_new": xai["new"]["X"],
            "y_new": xai["new"]["y"],
            "cal_note": "xai_train (n=18350) -> clean out-of-sample xai_val_clean (n=3969)",
            "save_path": MODELS_DIR / "rf_xai_retrained.joblib",
        },
        {
            "name": "XAI-based optimized model",
            "is_control": False,
            "params": task19_params,
            "X_train_cal": xai["train"]["X"],
            "y_train_cal": xai["train"]["y"],
            "X_val_cal": xai["val_clean"]["X"],
            "y_val_cal": xai["val_clean"]["y"],
            "X_tv": np.concatenate([xai["train"]["X"], xai["val"]["X"]], axis=0),
            "y_tv": np.concatenate([xai["train"]["y"], xai["val"]["y"]], axis=0),
            "X_old_test": xai["old_test"]["X"],
            "y_old_test": xai["old_test"]["y"],
            "X_new": xai["new"]["X"],
            "y_new": xai["new"]["y"],
            "cal_note": "xai_train (n=18350) -> clean out-of-sample xai_val_clean (n=3969)",
            "save_path": MODELS_DIR / "rf_xai_optimized.joblib",
        },
    ]

    model_order = [s["name"] for s in model_specs]
    y_new_ref = xai["new"]["y"]
    known_mask = y_new_ref != EMERGING_LABEL
    emerging_mask = y_new_ref == EMERGING_LABEL

    drift_labels = {
        0: y_new_ref[known_mask],
        15: xai["new"]["y_drift_15"][known_mask],
        30: xai["new"]["y_drift_30"][known_mask],
        45: xai["new"]["y_drift_45"][known_mask],
    }

    old_test_seed_rows = []
    old_test_bootstrap_map: Dict[str, Dict[str, Tuple[float, float]]] = {}
    old_test_reports_s42 = []
    old_test_cms_s42 = []

    shift_seed_rows = []
    shift_reports_s42 = []

    decomp_seed_rows = []
    decomp_effect_seed_rows = []

    closed_set_seed_rows = []
    unknown_seed_rows = []
    unknown_cms_s42 = []

    updated_seed42_rows = []
    updated_seed42_reports = []
    updated_repeat_rows = []

    for spec in model_specs:
        name = spec["name"]
        print(f"\n==================== {name} ====================", flush=True)

        X_tr_cal, y_tr_cal = spec["X_train_cal"], spec["y_train_cal"]
        X_va_cal, y_va_cal = spec["X_val_cal"], spec["y_val_cal"]
        X_tv, y_tv = spec["X_tv"], spec["y_tv"]
        X_old, y_old = spec["X_old_test"], spec["y_old_test"]
        X_new, y_new = spec["X_new"], spec["y_new"]
        X_new_known, y_new_known = X_new[known_mask], y_new[known_mask]

        # ------------------------------------------------------------------
        # Multi-seed loop (seeds 7, 21, 42) across ALL non-update scenarios
        # ------------------------------------------------------------------
        for seed in SEEDS:
            t0 = time.perf_counter()
            clf_tv = RandomForestClassifier(**spec["params"], random_state=seed, n_jobs=-1)
            clf_tv.fit(X_tv, y_tv)
            train_time_s = time.perf_counter() - t0

            if seed == PRIMARY_SEED and spec["save_path"] is not None:
                joblib.dump(clf_tv, spec["save_path"], compress=3)

            # 1) Historical Old Test (n=16,263)
            tp = time.perf_counter()
            pred_old = clf_tv.predict(X_old)
            pred_old_s = time.perf_counter() - tp

            m_old, rep_old, cm_old = compute_classification_metrics(y_old, pred_old, labels=KNOWN_LABELS)
            m_old.update({
                "Model": name,
                "Seed": seed,
                "Is_Size_Matched_Control": spec["is_control"],
                "Features": int(X_tv.shape[1]),
                "Train_Samples": int(len(y_tv)),
                "Train_Time_Seconds": float(train_time_s),
                "Predict_Time_Seconds": float(pred_old_s),
            })
            old_test_seed_rows.append(m_old)

            if seed == PRIMARY_SEED:
                old_test_bootstrap_map[name] = bootstrap_classification_cis(
                    y_old, pred_old, labels=KNOWN_LABELS, n_bootstrap=BOOTSTRAP_N, seed=PRIMARY_SEED
                )
                rep_old.insert(0, "Model", name)
                old_test_reports_s42.append(rep_old)
                cm_old_reset = cm_old.reset_index(names="Actual_Class")
                cm_old_reset.insert(0, "Model", name)
                old_test_cms_s42.append(cm_old_reset)

            # 2) New Known Window (SINGLE combined/0%-flip row + 15/30/45% flips — NO duplicate rows!)
            tp = time.perf_counter()
            pred_new_all = clf_tv.predict(X_new)
            pred_new_s = time.perf_counter() - tp
            pred_new_known = pred_new_all[known_mask]

            scenario_list = [
                (
                    "Combined P(X)+P(Y) / Concept Drift 0% Reference",
                    drift_labels[0],
                    "Single evaluation on new known window (n=28705); serves as combined P(X)+P(Y) and 0% flip reference. Isolated P(X)/P(Y) are in task20_shift_decomposition_metrics.csv.",
                ),
                ("P(Y|X) - 15% Label Flip", drift_labels[15], "Synthetic concept drift (15% top-sttl cyclic label flip)"),
                ("P(Y|X) - 30% Label Flip", drift_labels[30], "Synthetic concept drift (30% top-sttl cyclic label flip)"),
                ("P(Y|X) - 45% Label Flip", drift_labels[45], "Synthetic concept drift (45% top-sttl cyclic label flip)"),
            ]
            for scen_name, y_target, note in scenario_list:
                m_s, rep_s, _ = compute_classification_metrics(y_target, pred_new_known, labels=KNOWN_LABELS)
                m_s.update({
                    "Model": name,
                    "Seed": seed,
                    "Scenario": scen_name,
                    "Train_Time_Seconds": float(train_time_s),
                    "Predict_Time_Seconds": float(pred_new_s),
                    "Notes": note,
                })
                shift_seed_rows.append(m_s)
                if seed == PRIMARY_SEED:
                    rep_s.insert(0, "Scenario", scen_name)
                    rep_s.insert(0, "Model", name)
                    shift_reports_s42.append(rep_s)

            # 3) 2x2 Shift Decomposition (A, B, C, D)
            d_rows, d_eff = run_shift_decomposition_one_seed(
                name, seed, y_old, pred_old, y_new_known, pred_new_known, id_to_name
            )
            decomp_seed_rows.extend(d_rows)
            decomp_effect_seed_rows.extend(d_eff)

            # 4a) Emerging Class - Closed-Set Behavior
            m_cs, _, _ = compute_classification_metrics(y_new, pred_new_all, labels=ALL_LABELS)
            recon_preds = pred_new_all[emerging_mask]
            recon_dist = {
                f"Recon_Pred_As_{id_to_name[int(c)]}": int((recon_preds == c).sum())
                for c in KNOWN_LABELS
            }
            closed_set_seed_rows.append({
                "Model": name,
                "Seed": seed,
                "Samples": int(len(y_new)),
                "Accuracy_6class": m_cs["Accuracy"],
                "Macro_F1_6class": m_cs["Macro_F1"],
                "Recall_Reconnaissance": m_cs["Recall_Reconnaissance"],
                **recon_dist,
            })

            # 4b) Emerging Class (i) - Unknown Detection (ONLY clean Val 5th-percentile protocol!)
            clf_cal = RandomForestClassifier(**spec["params"], random_state=seed, n_jobs=-1)
            clf_cal.fit(X_tr_cal, y_tr_cal)

            val_conf = clf_cal.predict_proba(X_va_cal).max(axis=1)
            val_thresh = float(np.percentile(val_conf, 5))

            new_conf = clf_cal.predict_proba(X_new).max(axis=1)
            y_true_unk = (y_new == EMERGING_LABEL).astype(int)
            unk_score = 1.0 - new_conf

            auroc = float(roc_auc_score(y_true_unk, unk_score))
            pr_auc = float(average_precision_score(y_true_unk, unk_score))

            y_pred_unk = (new_conf < val_thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true_unk, y_pred_unk, labels=[0, 1]).ravel()
            u_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            u_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            u_f1 = float(2 * u_prec * u_rec / (u_prec + u_rec)) if (u_prec + u_rec) > 0 else 0.0
            far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
            acc_u = float((tp + tn) / len(y_true_unk))

            unknown_seed_rows.append({
                "Model": name,
                "Seed": seed,
                "Is_Size_Matched_Control": spec["is_control"],
                "Calibration_Setup": spec["cal_note"],
                "Train_Samples": int(len(y_tr_cal)),
                "Val_Samples": int(len(y_va_cal)),
                "Test_Samples": int(len(y_true_unk)),
                "Threshold": val_thresh,
                "Actual_Unknown": int(y_true_unk.sum()),
                "Detected_Unknown_TP": int(tp),
                "False_Negative": int(fn),
                "False_Positive": int(fp),
                "True_Negative": int(tn),
                "Unknown_Precision": u_prec,
                "Unknown_Recall": u_rec,
                "Unknown_F1": u_f1,
                "Known_False_Alarm_Rate": far,
                "Accuracy": acc_u,
                "Unknown_AUROC": auroc,
                "Unknown_PR_AUC": pr_auc,
            })

            if seed == PRIMARY_SEED:
                unknown_cms_s42.append({
                    "Model": name,
                    "Calibration_Setup": spec["cal_note"],
                    "Threshold": val_thresh,
                    "TN_Known_as_Known": int(tn),
                    "FP_Known_as_Unknown": int(fp),
                    "FN_Unknown_as_Known": int(fn),
                    "TP_Unknown_as_Unknown": int(tp),
                })

        # ------------------------------------------------------------------
        # 4c) Emerging Class (ii) - Updated 6-Class Classifier (5 repeats: seeds 42..46)
        # ------------------------------------------------------------------
        X_unk_all = X_new[emerging_mask]
        y_unk_all = y_new[emerging_mask]
        unk_positions = np.arange(len(y_unk_all))

        for rep in range(UPDATE_REPEATS):
            split_seed = PRIMARY_SEED + rep
            sup_pos, test_pos = train_test_split(
                unk_positions, test_size=0.80, random_state=split_seed
            )
            X_upd_tr = np.concatenate([X_tv, X_unk_all[sup_pos]], axis=0)
            y_upd_tr = np.concatenate([y_tv, y_unk_all[sup_pos]], axis=0)
            X_upd_te = np.concatenate([X_new_known, X_unk_all[test_pos]], axis=0)
            y_upd_te = np.concatenate([y_new_known, y_unk_all[test_pos]], axis=0)

            t_u = time.perf_counter()
            clf_upd = RandomForestClassifier(**spec["params"], random_state=split_seed, n_jobs=-1)
            clf_upd.fit(X_upd_tr, y_upd_tr)
            upd_fit_s = time.perf_counter() - t_u

            pred_upd = clf_upd.predict(X_upd_te)
            m6, rep6, _ = compute_classification_metrics(y_upd_te, pred_upd, labels=ALL_LABELS)
            mf1_known5 = float(
                f1_score(y_upd_te, pred_upd, labels=KNOWN_LABELS, average="macro", zero_division=0)
            )
            row_u = {
                "Model": name,
                "Is_Size_Matched_Control": spec["is_control"],
                "Repeat": rep,
                "Split_Seed": split_seed,
                "Support_Recon_Samples": int(len(sup_pos)),
                "Heldout_Recon_Samples": int(len(test_pos)),
                "Known_Test_Samples": int(len(y_new_known)),
                "Accuracy_6class": m6["Accuracy"],
                "Macro_Precision_6class": m6["Macro_Precision"],
                "Macro_Recall_6class": m6["Macro_Recall"],
                "Macro_F1_6class": m6["Macro_F1"],
                "Macro_F1_Known5": mf1_known5,
                "Recon_Precision": m6["Precision_Reconnaissance"],
                "Recon_Recall": m6["Recall_Reconnaissance"],
                "Recon_F1": m6["F1_Reconnaissance"],
                "DoS_Recall": m6["Recall_DoS"],
                "DoS_F1": m6["F1_DoS"],
                "Fit_Time_Seconds": float(upd_fit_s),
            }
            updated_repeat_rows.append(row_u)

            if rep == 0:
                updated_seed42_rows.append(row_u)
                rep6.insert(0, "Model", name)
                updated_seed42_reports.append(rep6)
                if name.startswith("XAI"):
                    tag = "retrained" if "retrained" in name else "optimized"
                    joblib.dump(clf_upd, MODELS_DIR / f"rf_xai_{tag}_updated_6class.joblib", compress=3)

        # Print concise progress summary for this model
        ot_sub = pd.DataFrame([r for r in old_test_seed_rows if r["Model"] == name])
        sh_sub = pd.DataFrame([r for r in shift_seed_rows if r["Model"] == name])
        uk_sub = pd.DataFrame([r for r in unknown_seed_rows if r["Model"] == name])
        up_sub = pd.DataFrame([r for r in updated_repeat_rows if r["Model"] == name])
        ci_f1 = old_test_bootstrap_map[name]["Macro_F1"]
        c_new = sh_sub[sh_sub["Scenario"].str.startswith("Combined")]["Macro_F1"]
        c_d15 = sh_sub[sh_sub["Scenario"] == "P(Y|X) - 15% Label Flip"]["Macro_F1"]
        print(
            f"  OldTest F1: {ot_sub['Macro_F1'].mean():.4f} +/- {ot_sub['Macro_F1'].std(ddof=1):.4f} "
            f"(95% CI [{ci_f1[0]:.4f}, {ci_f1[1]:.4f}]) | NewKnown F1: {c_new.mean():.4f} +/- {c_new.std(ddof=1):.4f} | "
            f"Drift15 F1: {c_d15.mean():.4f} +/- {c_d15.std(ddof=1):.4f}",
            flush=True,
        )
        print(
            f"  Unknown (clean Val 5%): Thr={uk_sub['Threshold'].mean():.4f} | "
            f"Rec={uk_sub['Unknown_Recall'].mean():.4f} | Prec={uk_sub['Unknown_Precision'].mean():.4f} | "
            f"FAR={uk_sub['Known_False_Alarm_Rate'].mean():.4f} | AUROC={uk_sub['Unknown_AUROC'].mean():.4f}",
            flush=True,
        )
        print(
            f"  Updated 6-class (5-rep): F1(6)={up_sub['Macro_F1_6class'].mean():.4f} +/- {up_sub['Macro_F1_6class'].std(ddof=1):.4f} | "
            f"Recon Rec={up_sub['Recon_Recall'].mean():.4f} | Prec={up_sub['Recon_Precision'].mean():.4f} | "
            f"F1={up_sub['Recon_F1'].mean():.4f}",
            flush=True,
        )

    # ======================================================================
    # Aggregate Multi-Seed Summaries & Save All Outputs
    # ======================================================================
    old_seed_df = pd.DataFrame(old_test_seed_rows)
    old_seed_df.to_csv(OUT_DIR / "task20_old_test_per_seed.csv", index=False)

    old_metric_cols = [
        "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1",
        "Precision_Normal", "Recall_Normal", "F1_Normal",
        "Precision_Generic", "Recall_Generic", "F1_Generic",
        "Precision_Exploits", "Recall_Exploits", "F1_Exploits",
        "Precision_Fuzzers", "Recall_Fuzzers", "F1_Fuzzers",
        "Precision_DoS", "Recall_DoS", "F1_DoS",
        "Train_Time_Seconds", "Predict_Time_Seconds",
    ]
    old_agg = agg_mean_std(old_seed_df, ["Model"], old_metric_cols, "Model", model_order)
    # Attach metadata and stratified bootstrap 95% CIs (seed 42, n=1000 resamples)
    meta_old = old_seed_df.groupby("Model", sort=False)[["Is_Size_Matched_Control", "Features", "Train_Samples", "Samples"]].first().loc[model_order].reset_index()
    old_agg = meta_old.merge(old_agg, on="Model")
    old_agg["Seeds"] = len(SEEDS)
    for k in ("Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "Recall_DoS"):
        old_agg[f"{k}_CI95_Low"] = [old_test_bootstrap_map[m][k][0] for m in old_agg["Model"]]
        old_agg[f"{k}_CI95_High"] = [old_test_bootstrap_map[m][k][1] for m in old_agg["Model"]]

    old_agg.to_csv(OUT_DIR / "task20_old_test_comparison.csv", index=False)
    pd.concat(old_test_reports_s42).to_csv(OUT_DIR / "task20_old_test_classification_reports.csv")
    pd.concat(old_test_cms_s42).to_csv(OUT_DIR / "task20_old_test_confusion_matrices.csv", index=False)

    # Shift scenarios (NO duplicate rows; multi-seed mean +/- std)
    shift_seed_df = pd.DataFrame(shift_seed_rows)
    shift_seed_df.to_csv(OUT_DIR / "task20_shift_scenarios_per_seed.csv", index=False)

    scen_order = [
        "Combined P(X)+P(Y) / Concept Drift 0% Reference",
        "P(Y|X) - 15% Label Flip",
        "P(Y|X) - 30% Label Flip",
        "P(Y|X) - 45% Label Flip",
    ]
    shift_metric_cols = [
        "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1",
        "Recall_Normal", "Recall_Generic", "Recall_Exploits", "Recall_Fuzzers", "Recall_DoS",
        "F1_Normal", "F1_Generic", "F1_Exploits", "F1_Fuzzers", "F1_DoS",
        "Train_Time_Seconds", "Predict_Time_Seconds",
    ]
    shift_agg = shift_seed_df.groupby(["Scenario", "Model"], sort=False)[shift_metric_cols].agg(["mean", "std"])
    shift_agg.columns = [f"{a}_{b.capitalize()}" for a, b in shift_agg.columns]
    shift_agg = shift_agg.reset_index()
    notes_map = shift_seed_df.groupby("Scenario")["Notes"].first().to_dict()
    samples_map = shift_seed_df.groupby("Scenario")["Samples"].first().to_dict()
    shift_agg["Samples"] = shift_agg["Scenario"].map(samples_map)
    shift_agg["Seeds"] = len(SEEDS)
    shift_agg["Notes"] = shift_agg["Scenario"].map(notes_map)
    shift_agg["_so"] = pd.Categorical(shift_agg["Scenario"], categories=scen_order, ordered=True)
    shift_agg["_mo"] = pd.Categorical(shift_agg["Model"], categories=model_order, ordered=True)
    shift_agg = shift_agg.sort_values(["_so", "_mo"]).drop(columns=["_so", "_mo"]).reset_index(drop=True)
    shift_agg.to_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv", index=False)
    pd.concat(shift_reports_s42).to_csv(OUT_DIR / "task20_shift_scenarios_classification_reports.csv")

    # 2x2 Shift Decomposition (aggregated across 3 seeds, each averaging 20 resamples for B/C)
    decomp_seed_df = pd.DataFrame(decomp_seed_rows)
    decomp_seed_df.to_csv(OUT_DIR / "task20_shift_decomposition_per_seed.csv", index=False)
    decomp_metric_cols = [
        "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1",
        "Recall_Normal", "Recall_Generic", "Recall_Exploits", "Recall_Fuzzers", "Recall_DoS",
        "F1_Normal", "F1_Generic", "F1_Exploits", "F1_Fuzzers", "F1_DoS",
    ]
    decomp_agg = decomp_seed_df.groupby(["Model", "Code", "Scenario", "Samples_per_Eval"], sort=False)[decomp_metric_cols].agg(["mean", "std"])
    decomp_agg.columns = [f"{a}_{b.capitalize()}" for a, b in decomp_agg.columns]
    decomp_agg = decomp_agg.reset_index()
    decomp_agg["Seeds"] = len(SEEDS)
    decomp_agg["Resample_Repeats_Per_Seed"] = [DECOMP_REPEATS if c in ("B", "C") else 1 for c in decomp_agg["Code"]]
    decomp_agg["_mo"] = pd.Categorical(decomp_agg["Model"], categories=model_order, ordered=True)
    decomp_agg = decomp_agg.sort_values(["_mo", "Code"]).drop(columns="_mo").reset_index(drop=True)
    decomp_agg.to_csv(OUT_DIR / "task20_shift_decomposition_metrics.csv", index=False)

    eff_seed_df = pd.DataFrame(decomp_effect_seed_rows)
    eff_agg = eff_seed_df.groupby(["Model", "Effect"], sort=False)[["Delta_Macro_F1", "Delta_Accuracy", "Delta_Recall_DoS"]].agg(["mean", "std"])
    eff_agg.columns = [f"{a}_{b.capitalize()}" for a, b in eff_agg.columns]
    eff_agg = eff_agg.reset_index()
    eff_agg["_mo"] = pd.Categorical(eff_agg["Model"], categories=model_order, ordered=True)
    eff_agg = eff_agg.sort_values(["_mo"]).drop(columns="_mo").reset_index(drop=True)
    eff_agg.to_csv(OUT_DIR / "task20_shift_decomposition_effects.csv", index=False)

    # Emerging closed-set (3-seed mean)
    closed_seed_df = pd.DataFrame(closed_set_seed_rows)
    closed_agg = agg_mean_std(
        closed_seed_df,
        ["Model"],
        ["Accuracy_6class", "Macro_F1_6class", "Recall_Reconnaissance",
         "Recon_Pred_As_Normal", "Recon_Pred_As_Generic", "Recon_Pred_As_Exploits",
         "Recon_Pred_As_Fuzzers", "Recon_Pred_As_DoS"],
        "Model",
        model_order,
    )
    closed_agg.insert(1, "Samples", int(len(y_new_ref)))
    closed_agg.to_csv(OUT_DIR / "task20_emerging_closed_set.csv", index=False)

    # Unknown detection (ONLY clean Val 5th-percentile; all 6 models incl. 25% controls; 3 seeds!)
    unk_seed_df = pd.DataFrame(unknown_seed_rows)
    unk_seed_df.to_csv(OUT_DIR / "task20_unknown_detection_per_seed.csv", index=False)
    unk_metric_cols = [
        "Threshold", "Detected_Unknown_TP", "False_Negative", "False_Positive", "True_Negative",
        "Unknown_Precision", "Unknown_Recall", "Unknown_F1",
        "Known_False_Alarm_Rate", "Accuracy", "Unknown_AUROC", "Unknown_PR_AUC",
    ]
    unk_agg = agg_mean_std(unk_seed_df, ["Model"], unk_metric_cols, "Model", model_order)
    unk_meta = unk_seed_df.groupby("Model", sort=False)[["Is_Size_Matched_Control", "Calibration_Setup", "Train_Samples", "Val_Samples", "Test_Samples", "Actual_Unknown"]].first().loc[model_order].reset_index()
    unk_agg = unk_meta.merge(unk_agg, on="Model")
    unk_agg["Seeds"] = len(SEEDS)
    unk_agg.to_csv(OUT_DIR / "task20_unknown_detection_metrics.csv", index=False)
    pd.DataFrame(unknown_cms_s42).to_csv(OUT_DIR / "task20_unknown_detection_confusion_matrices.csv", index=False)

    # Updated 6-class classifier (5 repeats, all 6 models)
    upd42_df = pd.DataFrame(updated_seed42_rows)
    upd_rep_df = pd.DataFrame(updated_repeat_rows)
    upd_metric_cols = [
        "Accuracy_6class", "Macro_Precision_6class", "Macro_Recall_6class",
        "Macro_F1_6class", "Macro_F1_Known5", "Recon_Precision",
        "Recon_Recall", "Recon_F1", "DoS_Recall", "DoS_F1", "Fit_Time_Seconds",
    ]
    upd_agg = agg_mean_std(upd_rep_df, ["Model"], upd_metric_cols, "Model", model_order)
    upd_meta = upd_rep_df.groupby("Model", sort=False)[["Is_Size_Matched_Control", "Support_Recon_Samples", "Heldout_Recon_Samples", "Known_Test_Samples"]].first().loc[model_order].reset_index()
    upd_agg = upd_meta.merge(upd_agg, on="Model")
    upd_agg["Repeats"] = UPDATE_REPEATS

    upd42_df.to_csv(OUT_DIR / "task20_updated_classifier_seed42.csv", index=False)
    pd.concat(updated_seed42_reports).to_csv(OUT_DIR / "task20_updated_classifier_reports_seed42.csv")
    upd_rep_df.to_csv(OUT_DIR / "task20_updated_classifier_per_repeat.csv", index=False)
    upd_agg.to_csv(OUT_DIR / "task20_updated_classifier_multiseed.csv", index=False)

    # Master Table 1: Old Test (mean +/- std + 95% bootstrap CIs)
    master1 = old_agg[[
        "Model", "Is_Size_Matched_Control", "Features", "Train_Samples", "Samples",
        "Accuracy_Mean", "Accuracy_Std", "Accuracy_CI95_Low", "Accuracy_CI95_High",
        "Macro_Precision_Mean", "Macro_Precision_Std",
        "Macro_Recall_Mean", "Macro_Recall_Std",
        "Macro_F1_Mean", "Macro_F1_Std", "Macro_F1_CI95_Low", "Macro_F1_CI95_High",
        "Recall_DoS_Mean", "Recall_DoS_Std", "Recall_DoS_CI95_Low", "Recall_DoS_CI95_High",
        "Train_Time_Seconds_Mean", "Predict_Time_Seconds_Mean",
    ]].copy()
    master1.to_csv(OUT_DIR / "task20_master_summary_old_test.csv", index=False)

    # Dedicated consolidated size-matched control comparison across ALL scenarios
    ctrl_summary_rows = []
    for mname in model_order:
        r_ot = old_agg[old_agg["Model"] == mname].iloc[0]
        r_py = decomp_agg[(decomp_agg["Model"] == mname) & (decomp_agg["Code"] == "B")].iloc[0]
        r_px = decomp_agg[(decomp_agg["Model"] == mname) & (decomp_agg["Code"] == "C")].iloc[0]
        r_nw = shift_agg[(shift_agg["Model"] == mname) & (shift_agg["Scenario"].str.startswith("Combined"))].iloc[0]
        r_d15 = shift_agg[(shift_agg["Model"] == mname) & (shift_agg["Scenario"] == "P(Y|X) - 15% Label Flip")].iloc[0]
        r_d30 = shift_agg[(shift_agg["Model"] == mname) & (shift_agg["Scenario"] == "P(Y|X) - 30% Label Flip")].iloc[0]
        r_d45 = shift_agg[(shift_agg["Model"] == mname) & (shift_agg["Scenario"] == "P(Y|X) - 45% Label Flip")].iloc[0]
        r_uk = unk_agg[unk_agg["Model"] == mname].iloc[0]
        r_up = upd_agg[upd_agg["Model"] == mname].iloc[0]
        ctrl_summary_rows.append({
            "Model": mname,
            "Train_Samples": int(r_ot["Train_Samples"]),
            "Features": int(r_ot["Features"]),
            "OldTest_MacroF1_Mean": r_ot["Macro_F1_Mean"],
            "OldTest_MacroF1_Std": r_ot["Macro_F1_Std"],
            "PY_Only_MacroF1_Mean": r_py["Macro_F1_Mean"],
            "PX_Only_MacroF1_Mean": r_px["Macro_F1_Mean"],
            "CombinedNew_MacroF1_Mean": r_nw["Macro_F1_Mean"],
            "CombinedNew_MacroF1_Std": r_nw["Macro_F1_Std"],
            "Drift15_MacroF1_Mean": r_d15["Macro_F1_Mean"],
            "Drift30_MacroF1_Mean": r_d30["Macro_F1_Mean"],
            "Drift45_MacroF1_Mean": r_d45["Macro_F1_Mean"],
            "Unknown_Recall_Mean": r_uk["Unknown_Recall_Mean"],
            "Unknown_FAR_Mean": r_uk["Known_False_Alarm_Rate_Mean"],
            "Unknown_AUROC_Mean": r_uk["Unknown_AUROC_Mean"],
            "Updated6_MacroF1_Mean": r_up["Macro_F1_6class_Mean"],
            "Updated6_ReconPrec_Mean": r_up["Recon_Precision_Mean"],
            "Updated6_ReconRec_Mean": r_up["Recon_Recall_Mean"],
            "Updated6_ReconF1_Mean": r_up["Recon_F1_Mean"],
        })
    pd.DataFrame(ctrl_summary_rows).to_csv(OUT_DIR / "task20_sample_size_control.csv", index=False)

    # Master Table 2: Scenario-Specific Evaluation Table (all 6 models, mean +/- std, zero duplicates)
    scen_table_rows = []
    for code, label, note_txt in [
        ("C", "P(X) shift (isolated, old class mix)", "DoS recall (isolated P(X), 3 seeds x 20 resamples)"),
        ("B", "P(Y) shift (isolated, old features)", "DoS recall (isolated P(Y), 3 seeds x 20 resamples)"),
    ]:
        for mname in model_order:
            r = decomp_agg[(decomp_agg["Model"] == mname) & (decomp_agg["Code"] == code)].iloc[0]
            scen_table_rows.append({
                "Scenario": label,
                "Model": mname,
                "Samples": int(r["Samples_per_Eval"]),
                "Accuracy_Mean": r["Accuracy_Mean"],
                "Accuracy_Std": r["Accuracy_Std"],
                "Macro_F1_Mean": r["Macro_F1_Mean"],
                "Macro_F1_Std": r["Macro_F1_Std"],
                "Rare_or_Emerging_Recall_Mean": r["Recall_DoS_Mean"],
                "Rare_or_Emerging_Recall_Std": r["Recall_DoS_Std"],
                "Notes": note_txt,
            })

    for scen_key, label, note_txt in [
        ("Combined P(X)+P(Y) / Concept Drift 0% Reference", "Combined P(X)+P(Y) / 0% flip ref (new known)", "DoS recall (3 seeds, n=28705)"),
        ("P(Y|X) - 15% Label Flip", "P(Y|X) concept drift (15% label flip)", "DoS recall (3 seeds, n=28705)"),
        ("P(Y|X) - 30% Label Flip", "P(Y|X) concept drift (30% label flip)", "DoS recall (3 seeds, n=28705)"),
        ("P(Y|X) - 45% Label Flip", "P(Y|X) concept drift (45% label flip)", "DoS recall (3 seeds, n=28705)"),
    ]:
        for mname in model_order:
            r = shift_agg[(shift_agg["Model"] == mname) & (shift_agg["Scenario"] == scen_key)].iloc[0]
            scen_table_rows.append({
                "Scenario": label,
                "Model": mname,
                "Samples": int(r["Samples"]),
                "Accuracy_Mean": r["Accuracy_Mean"],
                "Accuracy_Std": r["Accuracy_Std"],
                "Macro_F1_Mean": r["Macro_F1_Mean"],
                "Macro_F1_Std": r["Macro_F1_Std"],
                "Rare_or_Emerging_Recall_Mean": r["Recall_DoS_Mean"],
                "Rare_or_Emerging_Recall_Std": r["Recall_DoS_Std"],
                "Notes": note_txt,
            })

    for mname in model_order:
        r = unk_agg[unk_agg["Model"] == mname].iloc[0]
        scen_table_rows.append({
            "Scenario": "Emerging class (i): Unknown detection (clean Val-5% thr)",
            "Model": mname,
            "Samples": int(r["Test_Samples"]),
            "Accuracy_Mean": r["Accuracy_Mean"],
            "Accuracy_Std": r["Accuracy_Std"],
            "Macro_F1_Mean": r["Unknown_F1_Mean"],
            "Macro_F1_Std": r["Unknown_F1_Std"],
            "Rare_or_Emerging_Recall_Mean": r["Unknown_Recall_Mean"],
            "Rare_or_Emerging_Recall_Std": r["Unknown_Recall_Std"],
            "Notes": f"Unknown F1 in Macro_F1 col; FAR={r['Known_False_Alarm_Rate_Mean']:.4f}; AUROC={r['Unknown_AUROC_Mean']:.4f}",
        })

    for mname in model_order:
        r = upd_agg[upd_agg["Model"] == mname].iloc[0]
        scen_table_rows.append({
            "Scenario": "Emerging class (ii): Updated 6-class (20% Recon support)",
            "Model": mname,
            "Samples": int(r["Known_Test_Samples"] + r["Heldout_Recon_Samples"]),
            "Accuracy_Mean": r["Accuracy_6class_Mean"],
            "Accuracy_Std": r["Accuracy_6class_Std"],
            "Macro_F1_Mean": r["Macro_F1_6class_Mean"],
            "Macro_F1_Std": r["Macro_F1_6class_Std"],
            "Rare_or_Emerging_Recall_Mean": r["Recon_Recall_Mean"],
            "Rare_or_Emerging_Recall_Std": r["Recon_Recall_Std"],
            "Notes": f"5-split mean; Recon Prec={r['Recon_Precision_Mean']:.4f}; Recon F1={r['Recon_F1_Mean']:.4f}",
        })

    scen_table_df = pd.DataFrame(scen_table_rows)
    scen_table_df.to_csv(OUT_DIR / "task20_scenario_specific_table.csv", index=False)

    config = {
        "task": "Task 20 - Multi-Seed Evaluation Across All Four Scenarios with Size-Matched Controls & Clean Val Calibration",
        "evaluation_rows_source": "xai_datasets/shap_stratified/sample_index.csv",
        "clean_val_shap_source": "results/part5/xai_val_clean_all_classes.csv",
        "old_test_samples": int(len(xai["old_test"]["y"])),
        "new_total_samples": int(len(y_new_ref)),
        "new_known_samples": int(known_mask.sum()),
        "new_emerging_samples": int(emerging_mask.sum()),
        "classifier_seeds": SEEDS,
        "bootstrap_resamples_old_test": BOOTSTRAP_N,
        "decomposition_repeats_per_seed": DECOMP_REPEATS,
        "updated_classifier_repeats": UPDATE_REPEATS,
        "updated_classifier_recon_support_fraction": 0.20,
        "models_evaluated": {
            s["name"]: {
                "features": int(s["X_tv"].shape[1]),
                "train_val_samples": int(len(s["y_tv"])),
                "is_size_matched_control": s["is_control"],
                "params": s["params"],
            }
            for s in model_specs
        },
    }
    (OUT_DIR / "task20_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n========== MASTER OLD-TEST TABLE (3-SEED MEAN +/- STD + 95% BOOTSTRAP CI) ==========")
    show_m1 = ["Model", "Train_Samples", "Accuracy_Mean", "Macro_F1_Mean", "Macro_F1_Std", "Macro_F1_CI95_Low", "Macro_F1_CI95_High", "Recall_DoS_Mean"]
    print(master1[show_m1].round(4).to_string(index=False))
    print("\n========== ALL-SCENARIO CONTROL SUMMARY ==========")
    print(pd.DataFrame(ctrl_summary_rows).round(4).to_string(index=False))
    print("\nSaved all updated Task 20 outputs to results/part5/ and models/part5/.")


if __name__ == "__main__":
    main()
