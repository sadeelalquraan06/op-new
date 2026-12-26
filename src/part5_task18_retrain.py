"""Part 5 - Task 18: Retrain Classifier Using XAI Attribution Features.

Trains a default Random Forest classifier (matching Part 3 Task 8 baseline
classifier family and defaults: n_estimators=100, random_state=42) on the
consistent 55-column all-classes SHAP dataset (xai_*_all_classes.csv) with
the original target labels.

Outputs (saved under results/part5/ and models/part5/ without touching Parts 1-4):
  - results/part5/task18_xai_retrained_metrics.csv
  - results/part5/task18_xai_retrained_multiseed.csv
  - results/part5/task18_xai_retrained_old_test_report.csv
  - results/part5/task18_xai_retrained_old_test_cm.csv
  - results/part5/task18_config.json
  - models/part5/rf_xai_retrained_train_only.joblib
  - models/part5/rf_xai_retrained.joblib
"""

from __future__ import annotations

import json
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from part5_utils import (
    KNOWN_LABELS,
    MODELS_DIR,
    OUT_DIR,
    compute_classification_metrics,
    load_aligned_original_and_selected,
    load_all_xai_splits,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [7, 21, 42]
DEFAULT_RF_PARAMS = {
    "n_estimators": 100,
    "random_state": 42,
    "n_jobs": -1,
}


def main() -> None:
    print("Loading and verifying XAI datasets (all-classes, 55 SHAP features)...")
    xai = load_all_xai_splits()
    # Cross-check exact alignment against arrays.npz, selected_data.npz, concept_drift.npz
    load_aligned_original_and_selected(xai)
    print("Alignment check passed across train, val, old_test, new, and concept drift labels.")

    X_train, y_train = xai["train"]["X"], xai["train"]["y"]
    X_val, y_val = xai["val"]["X"], xai["val"]["y"]
    X_old_test, y_old_test = xai["old_test"]["X"], xai["old_test"]["y"]

    X_train_val = np.concatenate([X_train, X_val], axis=0)
    y_train_val = np.concatenate([y_train, y_val], axis=0)

    print(f"XAI train shape:     {X_train.shape}")
    print(f"XAI val shape:       {X_val.shape}")
    print(f"XAI train+val shape: {X_train_val.shape}")
    print(f"XAI old_test shape:  {X_old_test.shape}")

    summary_rows = []

    # 1) Train-only model -> evaluate on train, val, and untouched old_test
    t0 = time.perf_counter()
    rf_train_only = RandomForestClassifier(**DEFAULT_RF_PARAMS)
    rf_train_only.fit(X_train, y_train)
    train_only_fit_s = time.perf_counter() - t0
    joblib.dump(rf_train_only, MODELS_DIR / "rf_xai_retrained_train_only.joblib", compress=3)

    for split_name, X_eval, y_eval in [
        ("Train (in-sample)", X_train, y_train),
        ("Validation (note: Part 4 teacher saw train+val)", X_val, y_val),
        ("Old Test (train-only XAI RF)", X_old_test, y_old_test),
    ]:
        tp = time.perf_counter()
        y_pred = rf_train_only.predict(X_eval)
        pred_s = time.perf_counter() - tp
        m, _, _ = compute_classification_metrics(y_eval, y_pred, labels=KNOWN_LABELS)
        m.update({
            "Model": "XAI-Based Retrained RF (train-only)",
            "Split": split_name,
            "Train_Time_Seconds": train_only_fit_s,
            "Predict_Time_Seconds": pred_s,
        })
        summary_rows.append(m)

    # 2) Final Task 18 model trained on historical train+val (matching Part 3 Task 11 protocol)
    t0 = time.perf_counter()
    rf_final = RandomForestClassifier(**DEFAULT_RF_PARAMS)
    rf_final.fit(X_train_val, y_train_val)
    final_fit_s = time.perf_counter() - t0
    joblib.dump(rf_final, MODELS_DIR / "rf_xai_retrained.joblib", compress=3)

    tp = time.perf_counter()
    y_pred_old = rf_final.predict(X_old_test)
    pred_old_s = time.perf_counter() - tp

    m_old, report_old, cm_old = compute_classification_metrics(
        y_old_test, y_pred_old, labels=KNOWN_LABELS
    )
    m_old.update({
        "Model": "XAI-Based Retrained RF (train+val)",
        "Split": "Old Test (untouched)",
        "Train_Time_Seconds": final_fit_s,
        "Predict_Time_Seconds": pred_old_s,
    })
    summary_rows.append(m_old)

    # 3) Multi-seed stability check (seeds 7, 21, 42)
    seed_rows = []
    for seed in SEEDS:
        params = {**DEFAULT_RF_PARAMS, "random_state": seed}
        t0 = time.perf_counter()
        m_tr = RandomForestClassifier(**params).fit(X_train, y_train)
        fit_tr_s = time.perf_counter() - t0
        val_m, _, _ = compute_classification_metrics(y_val, m_tr.predict(X_val), labels=KNOWN_LABELS)

        t0 = time.perf_counter()
        m_tv = RandomForestClassifier(**params).fit(X_train_val, y_train_val)
        fit_tv_s = time.perf_counter() - t0
        ot_m, _, _ = compute_classification_metrics(
            y_old_test, m_tv.predict(X_old_test), labels=KNOWN_LABELS
        )
        seed_rows.append({
            "Seed": seed,
            "Val_Accuracy_train_only": val_m["Accuracy"],
            "Val_Macro_F1_train_only": val_m["Macro_F1"],
            "OldTest_Accuracy_train_val": ot_m["Accuracy"],
            "OldTest_Macro_F1_train_val": ot_m["Macro_F1"],
            "OldTest_Recall_DoS": ot_m["Recall_DoS"],
            "Fit_Train_Seconds": fit_tr_s,
            "Fit_TrainVal_Seconds": fit_tv_s,
        })

    # Save outputs
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(OUT_DIR / "task18_xai_retrained_metrics.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(OUT_DIR / "task18_xai_retrained_multiseed.csv", index=False)
    report_old.to_csv(OUT_DIR / "task18_xai_retrained_old_test_report.csv")
    cm_old.to_csv(OUT_DIR / "task18_xai_retrained_old_test_cm.csv")

    config = {
        "task": "Task 18 - XAI-Based Classifier Retraining",
        "classifier": "RandomForestClassifier",
        "hyperparameters": DEFAULT_RF_PARAMS,
        "xai_source_files": [
            "xai_datasets/xai_train_all_classes.csv",
            "xai_datasets/xai_val_all_classes.csv",
            "xai_datasets/xai_old_test_all_classes.csv",
        ],
        "n_xai_features": int(X_train.shape[1]),
        "explanation_target": "All 5 known classes (consistent 55-feature SHAP vector per record)",
        "train_samples": int(len(y_train)),
        "val_samples": int(len(y_val)),
        "train_val_samples": int(len(y_train_val)),
        "old_test_samples": int(len(y_old_test)),
        "seeds_tested": SEEDS,
        "methodological_note": (
            "The Part 4 TreeSHAP explainer model was fitted on historical train+val "
            "(no old_test or new data). Therefore, validation scores on xai_val reflect "
            "in-sample teacher SHAP attributions and are optimistic; unbiased historical "
            "performance is reported on untouched xai_old_test."
        ),
    }
    (OUT_DIR / "task18_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print("\n========== TASK 18 SUMMARY ==========")
    cols = ["Model", "Split", "Accuracy", "Macro_Precision", "Macro_Recall", "Macro_F1", "Recall_DoS", "Train_Time_Seconds"]
    print(summary_df[cols].round(4).to_string(index=False))

    seed_df = pd.DataFrame(seed_rows)
    print("\n========== TASK 18 MULTI-SEED STABILITY ==========")
    print(seed_df.round(4).to_string(index=False))
    print(
        f"Old Test Macro-F1 mean +/- std: "
        f"{seed_df['OldTest_Macro_F1_train_val'].mean():.4f} +/- "
        f"{seed_df['OldTest_Macro_F1_train_val'].std(ddof=1):.4f}"
    )
    print("\nSaved Task 18 outputs to results/part5/ and models/part5/.")


if __name__ == "__main__":
    main()
