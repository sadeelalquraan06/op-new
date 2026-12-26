"""Shared data-loading, verification, and metric utilities for Part 5 (Tasks 18-21).

Reads the committed Part 1-4 artifacts in read-only mode without modifying any
earlier files. Ensures strict separation of SHAP features (55 shap_* columns)
from metadata/labels and verifies exact row alignment with arrays.npz,
selected_data.npz, and concept_drift.npz.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

ROOT = Path(__file__).resolve().parents[1]
XAI_DIR = ROOT / "xai_datasets"
SPLITS_DIR = ROOT / "datasets" / "splits"
PART3_DIR = ROOT / "results" / "part3"
OUT_DIR = ROOT / "results" / "part5"
MODELS_DIR = ROOT / "models" / "part5"

KNOWN_LABELS = np.array([0, 1, 2, 3, 4], dtype=int)
ALL_LABELS = np.array([0, 1, 2, 3, 4, 5], dtype=int)
EMERGING_LABEL = 5


def load_label_map() -> Tuple[Dict[str, int], Dict[int, str]]:
    """Return (name->id, id->name) mappings from Part 1 label_map.json."""
    raw = json.loads((SPLITS_DIR / "label_map.json").read_text(encoding="utf-8"))
    name_to_id = {str(k): int(v) for k, v in raw["label_map"].items()}
    id_to_name = {v: k for k, v in name_to_id.items()}
    return name_to_id, id_to_name


def load_xai_split(split: str) -> Dict[str, np.ndarray | List[str]]:
    """Load one split from xai_datasets/xai_<split>_all_classes.csv.

    Uses ONLY the 55 shap_* columns as input features (11 selected features x
    5 known classes), keeping the explanation target consistent across records.
    """
    assert split in {"train", "val", "old_test", "new"}, f"Unknown split: {split}"
    path = XAI_DIR / f"xai_{split}_all_classes.csv"
    df = pd.read_csv(path)

    shap_cols = [c for c in df.columns if c.startswith("shap_")]
    if len(shap_cols) != 55:
        raise ValueError(f"Expected 55 shap_* columns in {path.name}, got {len(shap_cols)}")

    # Ensure no non-SHAP or leakage column slipped into feature list
    forbidden = {"split", "row_index", "label", "explained_class",
                 "label_drift_15", "label_drift_30", "label_drift_45"}
    assert forbidden.isdisjoint(shap_cols), "Forbidden column found in SHAP features!"

    X = df[shap_cols].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite SHAP values detected in {path.name}")

    name_to_id, _ = load_label_map()
    y = df["label"].map(name_to_id).to_numpy(dtype=np.int64)
    if np.isnan(y).any():
        raise ValueError(f"Unmapped labels in {path.name}")

    row_index = df["row_index"].to_numpy(dtype=np.int64)

    out: Dict[str, np.ndarray | List[str]] = {
        "X": X,
        "y": y,
        "row_index": row_index,
        "feature_names": shap_cols,
    }

    if split == "new":
        for p in (15, 30, 45):
            col = f"label_drift_{p}"
            out[f"y_drift_{p}"] = df[col].map(name_to_id).to_numpy(dtype=np.int64)

    return out


def load_all_xai_splits() -> Dict[str, Dict[str, np.ndarray | List[str]]]:
    """Load and cross-verify train, val, old_test, and new XAI splits."""
    splits = {s: load_xai_split(s) for s in ("train", "val", "old_test", "new")}

    # Verify identical feature ordering across all splits
    ref_cols = splits["train"]["feature_names"]
    for s in ("val", "old_test", "new"):
        if splits[s]["feature_names"] != ref_cols:
            raise ValueError(f"Feature column mismatch between train and {s}")

    # Verify emerging class does NOT appear in train/val/old_test
    for s in ("train", "val", "old_test"):
        if EMERGING_LABEL in set(splits[s]["y"]):
            raise ValueError(f"Emerging class leaked into xai_{s}")

    return splits


def load_aligned_original_and_selected(
    xai_splits: Dict[str, Dict[str, np.ndarray | List[str]]]
) -> Dict[str, Dict[str, np.ndarray]]:
    """Load original 192-feature arrays and 11-feature selected arrays, aligned
    to the exact sampled rows of xai_datasets for fair apples-to-apples testing.

    Full historical train/val arrays are also provided so Baseline (Original)
    and Part 3 Optimized models are trained identically to Parts 1-3, then
    evaluated on the exact same test rows (old_test and new) as Part 5 XAI models.
    """
    arr = np.load(SPLITS_DIR / "arrays.npz")
    sel = np.load(PART3_DIR / "selected_data.npz")
    drift = np.load(SPLITS_DIR / "concept_drift.npz")

    # Alignment verification between xai_datasets and Part 1/3 arrays
    for s in ("train", "val", "old_test", "new"):
        idx = xai_splits[s]["row_index"]
        y_xai = xai_splits[s]["y"]
        if not np.array_equal(arr[f"y_{s}"][idx], y_xai):
            raise ValueError(f"Label mismatch between arrays.npz and xai_{s}")
        if not np.array_equal(sel[f"y_{s}"][idx], y_xai):
            raise ValueError(f"Label mismatch between selected_data.npz and xai_{s}")

    # Verify drift labels match concept_drift.npz on sampled new rows
    new_idx = xai_splits["new"]["row_index"]
    for p in (15, 30, 45):
        if not np.array_equal(drift[f"y_flip_{p}"][new_idx], xai_splits["new"][f"y_drift_{p}"]):
            raise ValueError(f"Concept drift {p}% label mismatch on sampled new rows")

    result: Dict[str, Dict[str, np.ndarray]] = {
        "orig_full": {
            "X_train": arr["X_train"],
            "y_train": arr["y_train"],
            "X_val": arr["X_val"],
            "y_val": arr["y_val"],
            "X_old_test_sample": arr["X_old_test"][xai_splits["old_test"]["row_index"]],
            "y_old_test_sample": arr["y_old_test"][xai_splits["old_test"]["row_index"]],
            "X_new_sample": arr["X_new"][new_idx],
            "y_new_sample": arr["y_new"][new_idx],
        },
        "sel_full": {
            "X_train": sel["X_train"],
            "y_train": sel["y_train"],
            "X_val": sel["X_val"],
            "y_val": sel["y_val"],
            "X_old_test_sample": sel["X_old_test"][xai_splits["old_test"]["row_index"]],
            "y_old_test_sample": sel["y_old_test"][xai_splits["old_test"]["row_index"]],
            "X_new_sample": sel["X_new"][new_idx],
            "y_new_sample": sel["y_new"][new_idx],
        },
    }
    return result


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: np.ndarray = KNOWN_LABELS,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Compute aggregate metrics, per-class classification report, and CM."""
    _, id_to_name = load_label_map()

    metrics = {
        "Samples": int(len(y_true)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro_Precision": float(
            precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "Macro_Recall": float(
            recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "Macro_F1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
    }

    per_prec = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_rec = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    per_f1 = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    for c, p_val, r_val, f_val in zip(labels, per_prec, per_rec, per_f1):
        cname = id_to_name[int(c)]
        metrics[f"Precision_{cname}"] = float(p_val)
        metrics[f"Recall_{cname}"] = float(r_val)
        metrics[f"F1_{cname}"] = float(f_val)

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=[id_to_name[int(c)] for c in labels],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).transpose()

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_df = pd.DataFrame(
        cm,
        index=[f"Actual_{id_to_name[int(c)]}" for c in labels],
        columns=[f"Predicted_{id_to_name[int(c)]}" for c in labels],
    )
    return metrics, report_df, cm_df
