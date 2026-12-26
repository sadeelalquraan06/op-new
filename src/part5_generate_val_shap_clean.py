"""Part 5 - Generate Clean Out-of-Sample Validation SHAP Values (Train-Only Teacher).

Why this script exists
----------------------
In Part 4, the TreeSHAP teacher Random Forest was fitted on historical
train + val (89,277 rows), so xai_datasets/xai_val_all_classes.csv contains
in-sample teacher attributions (teacher Macro-F1 = 0.9165 instead of ~0.77-0.79).
Using those in-sample attributions for Task 19 PSO validation and Task 20
unknown-detection calibration biases hyperparameter selection and inflates the
5th-percentile confidence threshold.

Without modifying any Part 1-4 files, this script:
  1. Fits the exact same Part 3 PSO-tuned Random Forest architecture strictly on
     historical X_train, y_train ONLY (73,404 rows; zero validation rows seen).
  2. Computes exact TreeSHAP values for the exact same 3,969 sampled val rows
     (row_index matching xai_datasets/xai_val_all_classes.csv).
  3. Verifies SHAP additivity (base + sum(SHAP) == predict_proba) and exact
     column/row alignment with xai_datasets/xai_val_all_classes.csv.
  4. Saves the clean out-of-sample validation table to:
       results/part5/xai_val_clean_all_classes.csv
       results/part5/xai_val_clean_meta.json
       models/part5/rf_teacher_train_only.joblib
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

from part5_utils import (
    KNOWN_LABELS,
    MODELS_DIR,
    OUT_DIR,
    PART3_DIR,
    SPLITS_DIR,
    XAI_DIR,
    load_label_map,
)

OUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)

TEACHER_PATH = MODELS_DIR / "rf_teacher_train_only.joblib"
PART3_PSO_PARAMS = {
    "n_estimators": 271,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": 42,
    "n_jobs": -1,
}

_WORKER_EXPLAINER = None


def _init_worker(model_path: str) -> None:
    global _WORKER_EXPLAINER
    model = joblib.load(model_path)
    model.n_jobs = 1
    _WORKER_EXPLAINER = shap.TreeExplainer(model)


def _explain_chunk(rows: np.ndarray) -> np.ndarray:
    sv = _WORKER_EXPLAINER.shap_values(rows, check_additivity=False)
    if isinstance(sv, list):
        arr = np.stack(sv, axis=-1)
    else:
        arr = np.asarray(sv)
    return arr.astype(np.float32)


def main() -> None:
    t_all = time.perf_counter()
    _, id_to_name = load_label_map()

    data = np.load(PART3_DIR / "selected_data.npz")
    all_features = json.loads((SPLITS_DIR / "feature_names.json").read_text(encoding="utf-8"))
    features = [all_features[int(i)].replace("num__", "") for i in data["selected_indices"]]

    X_train, y_train = data["X_train"], data["y_train"]
    X_val_full, y_val_full = data["X_val"], data["y_val"]

    ref_val_df = pd.read_csv(XAI_DIR / "xai_val_all_classes.csv")
    val_row_idx = ref_val_df["row_index"].to_numpy(dtype=np.int64)
    X_val_sample = X_val_full[val_row_idx]
    y_val_sample = y_val_full[val_row_idx]

    # Verify exact label match with committed Part 4 val sample
    name_to_id, _ = load_label_map()
    if not np.array_equal(ref_val_df["label"].map(name_to_id).to_numpy(dtype=np.int64), y_val_sample):
        raise ValueError("Row alignment mismatch between selected_data.npz and xai_val_all_classes.csv")

    print("1) Fitting train-only Part 3 PSO teacher RF on X_train ONLY (73,404 rows)...", flush=True)
    t_fit = time.perf_counter()
    teacher = RandomForestClassifier(**PART3_PSO_PARAMS)
    teacher.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t_fit
    joblib.dump(teacher, TEACHER_PATH, compress=3)

    pred_full = teacher.predict(X_val_full)
    pred_sample = teacher.predict(X_val_sample)
    proba_sample = teacher.predict_proba(X_val_sample)

    full_val_acc = float(accuracy_score(y_val_full, pred_full))
    full_val_f1 = float(f1_score(y_val_full, pred_full, labels=KNOWN_LABELS, average="macro", zero_division=0))
    sample_val_acc = float(accuracy_score(y_val_sample, pred_sample))
    sample_val_f1 = float(f1_score(y_val_sample, pred_sample, labels=KNOWN_LABELS, average="macro", zero_division=0))

    print(
        f"   Teacher fit in {fit_seconds:.2f}s | Full val (n={len(y_val_full)}): "
        f"Acc={full_val_acc:.4f}, Macro-F1={full_val_f1:.4f} | "
        f"Sampled val (n={len(y_val_sample)}): Acc={sample_val_acc:.4f}, Macro-F1={sample_val_f1:.4f}",
        flush=True,
    )

    # Deduplicate identical feature rows (exact same optimization as Part 4)
    X_unique, inverse = np.unique(X_val_sample, axis=0, return_inverse=True)
    n_workers = min(8, max(1, (os.cpu_count() or 2) - 2))
    # Split into fine-grained batches so progress is visible
    batch_size = 100
    batches = [X_unique[i:i + batch_size] for i in range(0, len(X_unique), batch_size)]

    print(
        f"2) Computing exact TreeSHAP on {len(X_val_sample)} val rows "
        f"({len(X_unique)} unique rows) across {n_workers} workers ({len(batches)} batches)...",
        flush=True,
    )
    t_shap = time.perf_counter()
    explainer_ref = shap.TreeExplainer(teacher)
    expected_value = np.asarray(explainer_ref.expected_value, dtype=np.float64)

    results = []
    with ProcessPoolExecutor(
        max_workers=n_workers,
        initializer=_init_worker,
        initargs=(str(TEACHER_PATH),),
    ) as pool:
        for done, chunk_sv in enumerate(pool.map(_explain_chunk, batches), 1):
            results.append(chunk_sv)
            if done % 5 == 0 or done == len(batches):
                elapsed = time.perf_counter() - t_shap
                eta = elapsed / done * (len(batches) - done)
                print(
                    f"   Batch {done:02d}/{len(batches)} done | elapsed={elapsed:.1f}s | ETA={eta:.1f}s",
                    flush=True,
                )

    shap_seconds = time.perf_counter() - t_shap
    unique_values = np.concatenate(results, axis=0)
    values = unique_values[inverse.ravel()]  # (3969, 11, 5)

    # Verify additivity on every single validation row
    reconstructed = expected_value[None, :] + values.sum(axis=1)
    max_additivity_err = float(np.max(np.abs(reconstructed - proba_sample)))
    if not np.allclose(reconstructed, proba_sample, atol=1e-3):
        raise RuntimeError(f"SHAP additivity check failed! max_err={max_additivity_err}")
    print(f"   Additivity check PASSED (max abs error = {max_additivity_err:.2e})", flush=True)

    # Assemble exact same 58-column schema as xai_val_all_classes.csv
    shap_cols = [f"shap_{id_to_name[c]}_{f}" for c in range(values.shape[2]) for f in features]
    flat = values.transpose(0, 2, 1).reshape(len(X_val_sample), -1)
    out_df = pd.concat(
        [
            ref_val_df[["split", "row_index"]].reset_index(drop=True),
            pd.DataFrame(flat, columns=shap_cols),
            ref_val_df[["label"]].reset_index(drop=True),
        ],
        axis=1,
    )

    if list(out_df.columns) != list(ref_val_df.columns):
        raise ValueError("Output columns do not match xai_val_all_classes.csv exactly!")
    if int(out_df.isna().sum().sum()) != 0:
        raise ValueError("NaNs detected in clean validation SHAP table!")

    out_csv = OUT_DIR / "xai_val_clean_all_classes.csv"
    out_df.to_csv(out_csv, index=False)

    meta = {
        "purpose": "Out-of-sample TreeSHAP values for xai_val rows using a train-only Part 3 PSO teacher RF",
        "teacher_training_rows": int(len(y_train)),
        "teacher_saw_val": False,
        "teacher_params": PART3_PSO_PARAMS,
        "teacher_full_val_accuracy": full_val_acc,
        "teacher_full_val_macro_f1": full_val_f1,
        "teacher_sampled_val_accuracy": sample_val_acc,
        "teacher_sampled_val_macro_f1": sample_val_f1,
        "val_sample_rows": int(len(X_val_sample)),
        "val_unique_rows": int(len(X_unique)),
        "n_shap_features": int(len(shap_cols)),
        "max_additivity_error": max_additivity_err,
        "expected_value": expected_value.tolist(),
        "teacher_fit_seconds": float(fit_seconds),
        "shap_compute_seconds": float(shap_seconds),
        "total_seconds": float(time.perf_counter() - t_all),
        "workers_used": int(n_workers),
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "shap": shap.__version__,
            "joblib": joblib.__version__,
        },
    }
    (OUT_DIR / "xai_val_clean_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"3) Saved clean out-of-sample val SHAP to {out_csv} ({out_df.shape}) in {time.perf_counter() - t_all:.1f}s.")


if __name__ == "__main__":
    main()
