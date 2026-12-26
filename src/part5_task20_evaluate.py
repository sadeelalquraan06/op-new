"""Part 5 - Task 20: Evaluation of XAI-Based Classifiers Across All Four Scenarios
and Fair Apples-to-Apples Comparison Against Original and Part 3 Optimized Models.

Evaluates four models on the EXACT SAME untouched sampled test rows defined by
xai_datasets/shap_stratified/sample_index.csv (16,263 old_test rows and 28,950
new-period rows: 28,705 known + 245 Reconnaissance):
  1. Original model            : Default RF (100 trees) on all 192 features
  2. Optimized model (Part 3)  : PSO-tuned RF on 11 GA-selected features
  3. XAI-based retrained       : Default RF (100 trees) on 55 SHAP features (Task 18)
  4. XAI-based optimized       : PSO-tuned RF on 55 SHAP features (Task 19)

Also includes a sample-size control check (evaluating Original and Optimized RF
trained on the exact same 25% train+val rows used by XAI models) to separate
feature-representation effects from training-set size effects.

All outputs are written to results/part5/ and models/part5/ without modifying
any Part 1-4 files.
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
    compute_classification_metrics,
    load_aligned_original_and_selected,
    load_all_xai_splits,
    load_label_map,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
DECOMP_REPEATS = 20
DECOMP_B_TOTAL = 20_000  # proportional to sampled old_test size (16,263)
UPDATE_REPEATS = 5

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
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload["best_hyperparameters"]


def proportions(y: np.ndarray, labels: np.ndarray = KNOWN_LABELS) -> np.ndarray:
    counts = np.array([(y == c).sum() for c in labels], dtype=float)
    return counts / counts.sum()


def run_shift_decomposition(
    model_name: str,
    y_old: np.ndarray,
    pred_old: np.ndarray,
    y_new_known: np.ndarray,
    pred_new_known: np.ndarray,
    id_to_name: Dict[int, str],
) -> Tuple[List[Dict], List[Dict]]:
    """2x2 decomposition separating P(Y) shift alone from P(X) shift alone."""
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
            "Code": code,
            "Scenario": name,
            "Samples_per_Eval": int(n_samples),
            "Repeats": int(len(df)),
        }
        for col in df.columns:
            out[f"{col}_Mean"] = float(df[col].mean())
            out[f"{col}_Std"] = float(df[col].std(ddof=1)) if len(df) > 1 else 0.0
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
            "Effect": "P(Y) shift alone (B - A)",
            "Delta_Macro_F1": res_b["Macro_F1_Mean"] - res_a["Macro_F1_Mean"],
            "Delta_Accuracy": res_b["Accuracy_Mean"] - res_a["Accuracy_Mean"],
            "Delta_Recall_DoS": res_b["Recall_DoS_Mean"] - res_a["Recall_DoS_Mean"],
        },
        {
            "Model": model_name,
            "Effect": "P(X) shift alone (C - A)",
            "Delta_Macro_F1": res_c["Macro_F1_Mean"] - res_a["Macro_F1_Mean"],
            "Delta_Accuracy": res_c["Accuracy_Mean"] - res_a["Accuracy_Mean"],
            "Delta_Recall_DoS": res_c["Recall_DoS_Mean"] - res_a["Recall_DoS_Mean"],
        },
        {
            "Model": model_name,
            "Effect": "P(Y) shift on new window (D - C)",
            "Delta_Macro_F1": res_d["Macro_F1_Mean"] - res_c["Macro_F1_Mean"],
            "Delta_Accuracy": res_d["Accuracy_Mean"] - res_c["Accuracy_Mean"],
            "Delta_Recall_DoS": res_d["Recall_DoS_Mean"] - res_c["Recall_DoS_Mean"],
        },
        {
            "Model": model_name,
            "Effect": "Combined P(X) + P(Y) (D - A)",
            "Delta_Macro_F1": res_d["Macro_F1_Mean"] - res_a["Macro_F1_Mean"],
            "Delta_Accuracy": res_d["Accuracy_Mean"] - res_a["Accuracy_Mean"],
            "Delta_Recall_DoS": res_d["Recall_DoS_Mean"] - res_a["Recall_DoS_Mean"],
        },
    ]
    return [res_a, res_b, res_c, res_d], effects


def main() -> None:
    _, id_to_name = load_label_map()
    xai = load_all_xai_splits()
    aligned = load_aligned_original_and_selected(xai)
    task19_params = load_task19_best_params()

    print("========== TASK 20: FULL SCENARIO EVALUATION & 4-MODEL COMPARISON ==========")
    print("Task 19 best PSO hyperparameters:", task19_params)

    # Assemble model specifications
    # All 4 models are evaluated on the EXACT SAME sampled old_test (16,263) & new (28,950) rows
    model_specs = [
        {
            "name": "Original model",
            "short": "Original (192 feat)",
            "params": DEFAULT_RF_PARAMS,
            "X_train": aligned["orig_full"]["X_train"],
            "y_train": aligned["orig_full"]["y_train"],
            "X_val": aligned["orig_full"]["X_val"],
            "y_val": aligned["orig_full"]["y_val"],
            "X_old_test": aligned["orig_full"]["X_old_test_sample"],
            "y_old_test": aligned["orig_full"]["y_old_test_sample"],
            "X_new": aligned["orig_full"]["X_new_sample"],
            "y_new": aligned["orig_full"]["y_new_sample"],
            "save_path": MODELS_DIR / "rf_original_baseline_full.joblib",
        },
        {
            "name": "Optimized model",
            "short": "Optimized (Part 3, 11 feat)",
            "params": PART3_PSO_PARAMS,
            "X_train": aligned["sel_full"]["X_train"],
            "y_train": aligned["sel_full"]["y_train"],
            "X_val": aligned["sel_full"]["X_val"],
            "y_val": aligned["sel_full"]["y_val"],
            "X_old_test": aligned["sel_full"]["X_old_test_sample"],
            "y_old_test": aligned["sel_full"]["y_old_test_sample"],
            "X_new": aligned["sel_full"]["X_new_sample"],
            "y_new": aligned["sel_full"]["y_new_sample"],
            "save_path": MODELS_DIR / "rf_part3_optimized_full.joblib",
        },
        {
            "name": "XAI-based retrained model",
            "short": "XAI Retrained (Task 18, 55 SHAP)",
            "params": DEFAULT_RF_PARAMS,
            "X_train": xai["train"]["X"],
            "y_train": xai["train"]["y"],
            "X_val": xai["val"]["X"],
            "y_val": xai["val"]["y"],
            "X_old_test": xai["old_test"]["X"],
            "y_old_test": xai["old_test"]["y"],
            "X_new": xai["new"]["X"],
            "y_new": xai["new"]["y"],
            "save_path": MODELS_DIR / "rf_xai_retrained.joblib",
        },
        {
            "name": "XAI-based optimized model",
            "short": "XAI Optimized (Task 19, 55 SHAP)",
            "params": task19_params,
            "X_train": xai["train"]["X"],
            "y_train": xai["train"]["y"],
            "X_val": xai["val"]["X"],
            "y_val": xai["val"]["y"],
            "X_old_test": xai["old_test"]["X"],
            "y_old_test": xai["old_test"]["y"],
            "X_new": xai["new"]["X"],
            "y_new": xai["new"]["y"],
            "save_path": MODELS_DIR / "rf_xai_optimized.joblib",
        },
    ]

    y_new_ref = xai["new"]["y"]
    known_mask = y_new_ref != EMERGING_LABEL
    emerging_mask = y_new_ref == EMERGING_LABEL

    drift_labels = {
        0: y_new_ref[known_mask],
        15: xai["new"]["y_drift_15"][known_mask],
        30: xai["new"]["y_drift_30"][known_mask],
        45: xai["new"]["y_drift_45"][known_mask],
    }

    old_test_rows = []
    old_test_reports = []
    old_test_cms = []
    shift_rows = []
    shift_reports = []
    decomp_rows = []
    decomp_effects = []
    closed_set_rows = []
    unknown_rows = []
    unknown_cms = []
    updated_seed42_rows = []
    updated_seed42_reports = []
    updated_repeat_rows = []

    for spec in model_specs:
        name = spec["name"]
        print(f"\n==================== {name} ====================", flush=True)

        X_tr, y_tr = spec["X_train"], spec["y_train"]
        X_va, y_va = spec["X_val"], spec["y_val"]
        X_tv = np.concatenate([X_tr, X_va], axis=0)
        y_tv = np.concatenate([y_tr, y_va], axis=0)

        X_old, y_old = spec["X_old_test"], spec["y_old_test"]
        X_new, y_new = spec["X_new"], spec["y_new"]
        X_new_known, y_new_known = X_new[known_mask], y_new[known_mask]

        # ------------------------------------------------------------------
        # Fit final model on historical train+val (matching Part 3 Task 11)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        clf_tv = RandomForestClassifier(**spec["params"], random_state=SEED, n_jobs=-1)
        clf_tv.fit(X_tv, y_tv)
        train_time_s = time.perf_counter() - t0
        joblib.dump(clf_tv, spec["save_path"], compress=3)

        # ------------------------------------------------------------------
        # 1. Historical Test (old_test, 16,263 rows)
        # ------------------------------------------------------------------
        tp = time.perf_counter()
        pred_old = clf_tv.predict(X_old)
        pred_old_s = time.perf_counter() - tp

        m_old, rep_old, cm_old = compute_classification_metrics(y_old, pred_old, labels=KNOWN_LABELS)
        m_old.update({
            "Model": name,
            "Features": int(X_tv.shape[1]),
            "Train_Samples": int(len(y_tv)),
            "Train_Time_Seconds": float(train_time_s),
            "Predict_Time_Seconds": float(pred_old_s),
        })
        old_test_rows.append(m_old)
        rep_old.insert(0, "Model", name)
        old_test_reports.append(rep_old)
        cm_old_reset = cm_old.reset_index(names="Actual_Class")
        cm_old_reset.insert(0, "Model", name)
        old_test_cms.append(cm_old_reset)
        print(
            f"  Old Test: Acc={m_old['Accuracy']:.4f} | Macro-F1={m_old['Macro_F1']:.4f} | "
            f"DoS Recall={m_old['Recall_DoS']:.4f} | Fit={train_time_s:.2f}s"
        )

        # ------------------------------------------------------------------
        # 2. New Known Window (Combined P(X)+P(Y)) & Concept Drift 0/15/30/45%
        # ------------------------------------------------------------------
        tp = time.perf_counter()
        pred_new_all = clf_tv.predict(X_new)
        pred_new_s = time.perf_counter() - tp
        pred_new_known = pred_new_all[known_mask]

        for scen_name, y_target in [
            ("P(X) - Covariate Shift (Combined Window)", y_new_known),
            ("P(Y) - Label Distribution Shift (Combined Window)", y_new_known),
            ("P(Y|X) - 0% Label Flip", drift_labels[0]),
            ("P(Y|X) - 15% Label Flip", drift_labels[15]),
            ("P(Y|X) - 30% Label Flip", drift_labels[30]),
            ("P(Y|X) - 45% Label Flip", drift_labels[45]),
        ]:
            m_s, rep_s, _ = compute_classification_metrics(y_target, pred_new_known, labels=KNOWN_LABELS)
            m_s.update({
                "Model": name,
                "Scenario": scen_name,
                "Train_Time_Seconds": float(train_time_s),
                "Predict_Time_Seconds": float(pred_new_s),
            })
            shift_rows.append(m_s)
            rep_s.insert(0, "Scenario", scen_name)
            rep_s.insert(0, "Model", name)
            shift_reports.append(rep_s)

        print(
            f"  New Known: Acc={shift_rows[-6]['Accuracy']:.4f} | Macro-F1={shift_rows[-6]['Macro_F1']:.4f} | "
            f"Drift15 F1={shift_rows[-3]['Macro_F1']:.4f} | Drift30 F1={shift_rows[-2]['Macro_F1']:.4f} | "
            f"Drift45 F1={shift_rows[-1]['Macro_F1']:.4f}"
        )

        # ------------------------------------------------------------------
        # 3. 2x2 Shift Decomposition (isolating P(X) vs P(Y))
        # ------------------------------------------------------------------
        d_rows, d_eff = run_shift_decomposition(
            name, y_old, pred_old, y_new_known, pred_new_known, id_to_name
        )
        decomp_rows.extend(d_rows)
        decomp_effects.extend(d_eff)
        print(
            f"  Decomp: P(Y)-only F1={d_rows[1]['Macro_F1_Mean']:.4f} | "
            f"P(X)-only F1={d_rows[2]['Macro_F1_Mean']:.4f}"
        )

        # ------------------------------------------------------------------
        # 4a. Emerging Class - Closed-Set Behavior (Before Unknown Detection / Update)
        # ------------------------------------------------------------------
        m_cs, _, _ = compute_classification_metrics(y_new, pred_new_all, labels=ALL_LABELS)
        recon_preds = pred_new_all[emerging_mask]
        recon_dist = {
            f"Recon_Pred_As_{id_to_name[int(c)]}": int((recon_preds == c).sum())
            for c in KNOWN_LABELS
        }
        closed_set_rows.append({
            "Model": name,
            "Samples": int(len(y_new)),
            "Accuracy_6class": m_cs["Accuracy"],
            "Macro_F1_6class": m_cs["Macro_F1"],
            "Recall_Reconnaissance": m_cs["Recall_Reconnaissance"],
            **recon_dist,
        })

        # ------------------------------------------------------------------
        # 4b. Emerging Class (i) - Unknown Detection (Part 3 protocol + AUROC)
        # ------------------------------------------------------------------
        clf_cal = RandomForestClassifier(**spec["params"], random_state=SEED, n_jobs=-1)
        clf_cal.fit(X_tr, y_tr)

        val_conf = clf_cal.predict_proba(X_va).max(axis=1)
        val_thresh = float(np.percentile(val_conf, 5))

        old_conf = clf_cal.predict_proba(X_old).max(axis=1)
        old_thresh = float(np.percentile(old_conf, 5))

        new_conf = clf_cal.predict_proba(X_new).max(axis=1)
        y_true_unk = (y_new == EMERGING_LABEL).astype(int)
        unk_score = 1.0 - new_conf  # higher score = more likely unknown

        auroc = float(roc_auc_score(y_true_unk, unk_score))
        pr_auc = float(average_precision_score(y_true_unk, unk_score))

        for cal_label, thr in [
            ("Val 5th-percentile (Part 3 protocol)", val_thresh),
            ("Old-Test 5th-percentile (out-of-sample diagnostic)", old_thresh),
        ]:
            y_pred_unk = (new_conf < thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true_unk, y_pred_unk, labels=[0, 1]).ravel()
            u_prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
            u_rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
            u_f1 = float(2 * u_prec * u_rec / (u_prec + u_rec)) if (u_prec + u_rec) > 0 else 0.0
            far = float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0
            acc_u = float((tp + tn) / len(y_true_unk))

            unknown_rows.append({
                "Model": name,
                "Calibration": cal_label,
                "Threshold": thr,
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

            if cal_label.startswith("Val"):
                unknown_cms.append({
                    "Model": name,
                    "TN_Known_as_Known": int(tn),
                    "FP_Known_as_Unknown": int(fp),
                    "FN_Unknown_as_Known": int(fn),
                    "TP_Unknown_as_Unknown": int(tp),
                })

        print(
            f"  Unknown Det (Val-5%): Thr={val_thresh:.4f} | Rec={unknown_rows[-2]['Unknown_Recall']:.4f} | "
            f"Prec={unknown_rows[-2]['Unknown_Precision']:.4f} | FAR={unknown_rows[-2]['Known_False_Alarm_Rate']:.4f} | "
            f"AUROC={auroc:.4f}"
        )

        # ------------------------------------------------------------------
        # 4c. Emerging Class (ii) - Updated Classifier with Labeled Recon Examples
        #     (Exact same 20% support / 80% test splits across all 4 models!)
        # ------------------------------------------------------------------
        X_unk_all = X_new[emerging_mask]
        y_unk_all = y_new[emerging_mask]
        unk_positions = np.arange(len(y_unk_all))

        for rep in range(UPDATE_REPEATS):
            split_seed = SEED + rep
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

        sub_u = pd.DataFrame([r for r in updated_repeat_rows if r["Model"] == name])
        print(
            f"  Updated 6-class (5-rep mean): Acc={sub_u['Accuracy_6class'].mean():.4f} | "
            f"Macro-F1(6)={sub_u['Macro_F1_6class'].mean():.4f} +/- {sub_u['Macro_F1_6class'].std(ddof=1):.4f} | "
            f"Recon F1={sub_u['Recon_F1'].mean():.4f} (Rec={sub_u['Recon_Recall'].mean():.4f}, "
            f"Prec={sub_u['Recon_Precision'].mean():.4f})"
        )

    # ------------------------------------------------------------------
    # 5. Sample-Size Control Check: Original & Optimized RF trained ONLY
    #    on the exact same 25% sampled train+val rows (22,319 rows) as XAI
    # ------------------------------------------------------------------
    print("\n==================== SAMPLE-SIZE CONTROL CHECK (22,319 TRAIN+VAL ROWS) ====================")
    tr_idx = xai["train"]["row_index"]
    va_idx = xai["val"]["row_index"]
    control_rows = []
    for cname, src_key, cparams in [
        ("Original (192 feat, 25% train+val control)", "orig_full", DEFAULT_RF_PARAMS),
        ("Optimized (11 feat, 25% train+val control)", "sel_full", PART3_PSO_PARAMS),
    ]:
        X_c_tv = np.concatenate([aligned[src_key]["X_train"][tr_idx], aligned[src_key]["X_val"][va_idx]], axis=0)
        y_c_tv = np.concatenate([aligned[src_key]["y_train"][tr_idx], aligned[src_key]["y_val"][va_idx]], axis=0)
        t0 = time.perf_counter()
        clf_c = RandomForestClassifier(**cparams, random_state=SEED, n_jobs=-1).fit(X_c_tv, y_c_tv)
        c_fit = time.perf_counter() - t0
        m_ot, _, _ = compute_classification_metrics(
            aligned[src_key]["y_old_test_sample"],
            clf_c.predict(aligned[src_key]["X_old_test_sample"]),
            labels=KNOWN_LABELS,
        )
        p_new_c = clf_c.predict(aligned[src_key]["X_new_sample"][known_mask])
        m_nw, _, _ = compute_classification_metrics(y_new_ref[known_mask], p_new_c, labels=KNOWN_LABELS)
        m_d15, _, _ = compute_classification_metrics(drift_labels[15], p_new_c, labels=KNOWN_LABELS)
        control_rows.append({
            "Model": cname,
            "Train_Samples": int(len(y_c_tv)),
            "Features": int(X_c_tv.shape[1]),
            "OldTest_Accuracy": m_ot["Accuracy"],
            "OldTest_Macro_F1": m_ot["Macro_F1"],
            "NewKnown_Accuracy": m_nw["Accuracy"],
            "NewKnown_Macro_F1": m_nw["Macro_F1"],
            "Drift15_Macro_F1": m_d15["Macro_F1"],
            "Fit_Time_Seconds": float(c_fit),
        })
        print(
            f"  {cname}: OldTest F1={m_ot['Macro_F1']:.4f} | NewKnown F1={m_nw['Macro_F1']:.4f} | "
            f"Drift15 F1={m_d15['Macro_F1']:.4f}"
        )

    # ------------------------------------------------------------------
    # Save all detailed CSVs and Master Part 6-ready Tables
    # ------------------------------------------------------------------
    old_test_df = pd.DataFrame(old_test_rows)
    shift_df = pd.DataFrame(shift_rows)
    decomp_df = pd.DataFrame(decomp_rows)
    decomp_eff_df = pd.DataFrame(decomp_effects)
    closed_df = pd.DataFrame(closed_set_rows)
    unknown_df = pd.DataFrame(unknown_rows)
    upd42_df = pd.DataFrame(updated_seed42_rows)
    upd_rep_df = pd.DataFrame(updated_repeat_rows)
    ctrl_df = pd.DataFrame(control_rows)

    # Multi-seed summary for updated classifier
    upd_metric_cols = [
        "Accuracy_6class", "Macro_Precision_6class", "Macro_Recall_6class",
        "Macro_F1_6class", "Macro_F1_Known5", "Recon_Precision",
        "Recon_Recall", "Recon_F1", "DoS_Recall", "DoS_F1", "Fit_Time_Seconds",
    ]
    model_order = [s["name"] for s in model_specs]
    upd_agg = upd_rep_df.groupby("Model", sort=False)[upd_metric_cols].agg(["mean", "std"])
    upd_agg.columns = [f"{a}_{b.capitalize()}" for a, b in upd_agg.columns]
    upd_agg = upd_agg.loc[model_order].reset_index()

    old_test_df.to_csv(OUT_DIR / "task20_old_test_comparison.csv", index=False)
    pd.concat(old_test_reports).to_csv(OUT_DIR / "task20_old_test_classification_reports.csv")
    pd.concat(old_test_cms).to_csv(OUT_DIR / "task20_old_test_confusion_matrices.csv", index=False)

    shift_df.to_csv(OUT_DIR / "task20_shift_scenarios_metrics.csv", index=False)
    pd.concat(shift_reports).to_csv(OUT_DIR / "task20_shift_scenarios_classification_reports.csv")

    decomp_df.to_csv(OUT_DIR / "task20_shift_decomposition_metrics.csv", index=False)
    decomp_eff_df.to_csv(OUT_DIR / "task20_shift_decomposition_effects.csv", index=False)

    closed_df.to_csv(OUT_DIR / "task20_emerging_closed_set.csv", index=False)
    unknown_df.to_csv(OUT_DIR / "task20_unknown_detection_metrics.csv", index=False)
    pd.DataFrame(unknown_cms).to_csv(OUT_DIR / "task20_unknown_detection_confusion_matrices.csv", index=False)

    upd42_df.to_csv(OUT_DIR / "task20_updated_classifier_seed42.csv", index=False)
    pd.concat(updated_seed42_reports).to_csv(OUT_DIR / "task20_updated_classifier_reports_seed42.csv")
    upd_rep_df.to_csv(OUT_DIR / "task20_updated_classifier_per_repeat.csv", index=False)
    upd_agg.to_csv(OUT_DIR / "task20_updated_classifier_multiseed.csv", index=False)

    ctrl_df.to_csv(OUT_DIR / "task20_sample_size_control.csv", index=False)

    # Master Table 1 (Historical Old Test, matching PDF page 5 table)
    master1 = old_test_df[[
        "Model", "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1",
        "Recall_DoS", "Train_Time_Seconds", "Predict_Time_Seconds",
    ]].copy()
    master1.to_csv(OUT_DIR / "task20_master_summary_old_test.csv", index=False)

    # Master Table 2 (Scenario-Specific Evaluation Table, matching PDF pages 5-6)
    scen_table_rows = []
    # P(X) shift (isolated C from 2x2 decomposition)
    for mname in model_order:
        r = decomp_df[(decomp_df["Model"] == mname) & (decomp_df["Code"] == "C")].iloc[0]
        scen_table_rows.append({
            "Scenario": "P(X) shift (isolated, old class mix)",
            "Model": mname,
            "Accuracy": r["Accuracy_Mean"],
            "Macro_F1": r["Macro_F1_Mean"],
            "Rare_or_Emerging_Class_Recall": r["Recall_DoS_Mean"],
            "Rare_Class_Note": "DoS recall (isolated P(X), 20 repeats)",
        })
    # P(Y) shift (isolated B from 2x2 decomposition)
    for mname in model_order:
        r = decomp_df[(decomp_df["Model"] == mname) & (decomp_df["Code"] == "B")].iloc[0]
        scen_table_rows.append({
            "Scenario": "P(Y) shift (isolated, old features)",
            "Model": mname,
            "Accuracy": r["Accuracy_Mean"],
            "Macro_F1": r["Macro_F1_Mean"],
            "Rare_or_Emerging_Class_Recall": r["Recall_DoS_Mean"],
            "Rare_Class_Note": "DoS recall (isolated P(Y), 20 repeats)",
        })
    # Combined P(X)+P(Y) new window
    for mname in model_order:
        r = shift_df[(shift_df["Model"] == mname) & (shift_df["Scenario"] == "P(X) - Covariate Shift (Combined Window)")].iloc[0]
        scen_table_rows.append({
            "Scenario": "Combined P(X)+P(Y) (full sampled new window)",
            "Model": mname,
            "Accuracy": r["Accuracy"],
            "Macro_F1": r["Macro_F1"],
            "Rare_or_Emerging_Class_Recall": r["Recall_DoS"],
            "Rare_Class_Note": "DoS recall (combined new known window)",
        })
    # Concept drift 15%, 30%, 45%
    for lvl in (15, 30, 45):
        for mname in model_order:
            r = shift_df[(shift_df["Model"] == mname) & (shift_df["Scenario"] == f"P(Y|X) - {lvl}% Label Flip")].iloc[0]
            scen_table_rows.append({
                "Scenario": f"P(Y|X) concept drift ({lvl}% label flip)",
                "Model": mname,
                "Accuracy": r["Accuracy"],
                "Macro_F1": r["Macro_F1"],
                "Rare_or_Emerging_Class_Recall": r["Recall_DoS"],
                "Rare_Class_Note": f"DoS recall ({lvl}% flip)",
            })
    # Emerging class: (i) unknown detection (Val 5th-pct)
    for mname in model_order:
        r = unknown_df[(unknown_df["Model"] == mname) & (unknown_df["Calibration"].str.startswith("Val"))].iloc[0]
        scen_table_rows.append({
            "Scenario": "Emerging class (unknown detection, Val-5% thr)",
            "Model": mname,
            "Accuracy": r["Accuracy"],
            "Macro_F1": r["Unknown_F1"],
            "Rare_or_Emerging_Class_Recall": r["Unknown_Recall"],
            "Rare_Class_Note": f"Unknown (Recon) recall; AUROC={r['Unknown_AUROC']:.4f}; FAR={r['Known_False_Alarm_Rate']:.4f}",
        })
    # Emerging class: (ii) updated 6-class classifier (5-repeat mean)
    for mname in model_order:
        r = upd_agg[upd_agg["Model"] == mname].iloc[0]
        scen_table_rows.append({
            "Scenario": "Emerging class (updated 6-class, 20% Recon support)",
            "Model": mname,
            "Accuracy": r["Accuracy_6class_Mean"],
            "Macro_F1": r["Macro_F1_6class_Mean"],
            "Rare_or_Emerging_Class_Recall": r["Recon_Recall_Mean"],
            "Rare_Class_Note": f"Recon recall (5-rep mean); Recon F1={r['Recon_F1_Mean']:.4f}",
        })

    scen_table_df = pd.DataFrame(scen_table_rows)
    scen_table_df.to_csv(OUT_DIR / "task20_scenario_specific_table.csv", index=False)

    config = {
        "task": "Task 20 - Evaluation on Untouched Later Test Records Across All Four Scenarios",
        "evaluation_rows_source": "xai_datasets/shap_stratified/sample_index.csv",
        "old_test_samples": int(len(xai["old_test"]["y"])),
        "new_total_samples": int(len(y_new_ref)),
        "new_known_samples": int(known_mask.sum()),
        "new_emerging_samples": int(emerging_mask.sum()),
        "models_evaluated": {
            "Original model": {"features": 192, "params": DEFAULT_RF_PARAMS},
            "Optimized model": {"features": 11, "params": PART3_PSO_PARAMS},
            "XAI-based retrained model": {"features": 55, "params": DEFAULT_RF_PARAMS},
            "XAI-based optimized model": {"features": 55, "params": task19_params},
        },
        "decomposition_repeats": DECOMP_REPEATS,
        "updated_classifier_repeats": UPDATE_REPEATS,
        "updated_classifier_recon_support_fraction": 0.20,
        "random_seed": SEED,
    }
    (OUT_DIR / "task20_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n========== MASTER OLD-TEST TABLE ==========")
    print(master1.round(4).to_string(index=False))
    print("\n========== SCENARIO-SPECIFIC TABLE ==========")
    print(scen_table_df[["Scenario", "Model", "Accuracy", "Macro_F1", "Rare_or_Emerging_Class_Recall"]].round(4).to_string(index=False))
    print("\nSaved all Task 20 outputs to results/part5/ and models/part5/.")


if __name__ == "__main__":
    main()
