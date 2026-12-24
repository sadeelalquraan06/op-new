"""Task 11 - baselines for the updated classifier.

evaluate_task11_updated_classifier.py trains ONE model (old data + 20% of the
labeled Reconnaissance examples) and reports its Macro-F1 (6 classes) with no
reference point. This script puts that number in context by evaluating, on
exactly the same held-out data, the models one would otherwise consider:

    M0  Old model                     train + val only (no adaptation)
    M1  Updated (current approach)    train + val + labeled Reconnaissance
    M2  Updated + new-window labels   M1 + a labeled sample of the NEW known
                                      classes (1%, 5%, 10%, 20% of the window)
    M3  New-sample only               labeled new-window sample (10%) +
                                      labeled Reconnaissance, no old data

Protocol (identical for all models, repeated for N_REPEATS split seeds):
  * Known new-window rows are split 50/50 (stratified): an adaptation pool
    and a held-out test half. Labeled samples for M2/M3 are drawn only from
    the pool, so no test row is ever used for training.
  * Reconnaissance rows are split 20% labeled support (as in the original
    script) / 80% test; the test part is thinned to the same 50% fraction as
    the known test half, so the Recon share of the test set matches the
    original evaluation (~0.7%).
  * Model: same Random Forest hyper-parameters as the other Task 11 scripts.
  * Reported: Macro-F1 over the 6 classes, Macro-F1 over the 5 known
    classes (so the effect on known classes is visible), per-class F1 and
    Reconnaissance precision / recall. Mean +/- std over the repeats.
"""
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part3"

N_REPEATS = 3
ADAPT_FRACTIONS = [0.01, 0.05, 0.10, 0.20]   # of the whole known new window
NEW_ONLY_FRACTION = 0.10
LABELS6 = np.array([0, 1, 2, 3, 4, 5])
LABELS5 = np.array([0, 1, 2, 3, 4])
NAMES = {0: "Normal", 1: "Generic", 2: "Exploits", 3: "Fuzzers", 4: "DoS", 5: "Recon"}

params = {
    "n_estimators": 271,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "n_jobs": -1,
}

D = np.load(OUT / "selected_data.npz")
X_base = np.concatenate([D["X_train"], D["X_val"]], axis=0)
y_base = np.concatenate([D["y_train"], D["y_val"]], axis=0)
X_new, y_new = D["X_new"], D["y_new"]

X_known, y_known = X_new[y_new != 5], y_new[y_new != 5]
X_unk, y_unk = X_new[y_new == 5], y_new[y_new == 5]


def fit(X, y, seed):
    return RandomForestClassifier(random_state=seed, **params).fit(X, y)


def score(y_true, y_pred):
    r = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_F1_6_classes": f1_score(y_true, y_pred, labels=LABELS6, average="macro", zero_division=0),
        "Macro_F1_known_5": f1_score(y_true, y_pred, labels=LABELS5, average="macro", zero_division=0),
        "Recon_Precision": precision_score(y_true, y_pred, labels=[5], average="macro", zero_division=0),
        "Recon_Recall": recall_score(y_true, y_pred, labels=[5], average="macro", zero_division=0),
    }
    per = f1_score(y_true, y_pred, labels=LABELS6, average=None, zero_division=0)
    for c, v in zip(LABELS6, per):
        r[f"F1_{NAMES[c]}"] = v
    return r


rows = []
t0 = time.time()
for rep in range(N_REPEATS):
    seed = 42 + rep

    # known new window: adaptation pool vs held-out test half (stratified)
    X_pool, X_kt, y_pool, y_kt = train_test_split(
        X_known, y_known, test_size=0.5, stratify=y_known, random_state=seed)

    # Recon: 20% labeled support (as in the original script), 80% test,
    # thinned to 50% to keep the test prevalence of the original evaluation
    X_sup, X_ut, y_sup, y_ut = train_test_split(
        X_unk, y_unk, test_size=0.80, random_state=seed)
    keep = np.random.default_rng(seed).choice(len(y_ut), size=len(y_ut) // 2, replace=False)
    X_ut, y_ut = X_ut[keep], y_ut[keep]

    X_test = np.concatenate([X_kt, X_ut], axis=0)
    y_test = np.concatenate([y_kt, y_ut], axis=0)

    def run(name, X_tr, y_tr, n_labeled_new):
        m = fit(X_tr, y_tr, seed)
        r = score(y_test, m.predict(X_test))
        r.update({"Model": name, "Repeat": rep, "Seed": seed,
                  "Train_Samples": len(y_tr), "Labeled_New_Known": n_labeled_new,
                  "Labeled_Recon": int(np.sum(y_tr == 5))})
        rows.append(r)
        print(f"rep{rep} {name:<42s} MF1(6)={r['Macro_F1_6_classes']:.4f} "
              f"MF1(known5)={r['Macro_F1_known_5']:.4f} ReconR={r['Recon_Recall']:.3f} "
              f"({time.time() - t0:.0f}s)", flush=True)

    run("M0 Old model (no adaptation)", X_base, y_base, 0)

    run("M1 Updated: old + labeled Recon (current)",
        np.concatenate([X_base, X_sup]), np.concatenate([y_base, y_sup]), 0)

    for frac in ADAPT_FRACTIONS:
        n = int(round(frac * len(y_known)))
        Xs, _, ys, _ = train_test_split(X_pool, y_pool, train_size=n, stratify=y_pool,
                                        random_state=seed)
        run(f"M2 Updated + {int(frac * 100)}% labeled new known",
            np.concatenate([X_base, Xs, X_sup]), np.concatenate([y_base, ys, y_sup]), n)

    n = int(round(NEW_ONLY_FRACTION * len(y_known)))
    Xs, _, ys, _ = train_test_split(X_pool, y_pool, train_size=n, stratify=y_pool,
                                    random_state=seed)
    run(f"M3 New-sample only ({int(NEW_ONLY_FRACTION * 100)}% new known + Recon)",
        np.concatenate([Xs, X_sup]), np.concatenate([ys, y_sup]), n)

raw = pd.DataFrame(rows)
raw.to_csv(OUT / "task11_updated_baselines_per_repeat.csv", index=False)

metric_cols = [c for c in raw.columns if c not in
               ("Model", "Repeat", "Seed", "Train_Samples", "Labeled_New_Known", "Labeled_Recon")]
order = list(dict.fromkeys(raw["Model"]))
agg = raw.groupby("Model", sort=False)[metric_cols].agg(["mean", "std"])
agg.columns = [f"{a}_{b.capitalize()}" for a, b in agg.columns]
agg = agg.loc[order].reset_index()
agg.insert(1, "Train_Samples", raw.groupby("Model", sort=False)["Train_Samples"].first().loc[order].values)
agg.insert(2, "Labeled_New_Known", raw.groupby("Model", sort=False)["Labeled_New_Known"].first().loc[order].values)
agg["Repeats"] = N_REPEATS
agg.to_csv(OUT / "task11_updated_baselines_metrics.csv", index=False)

config = {
    "model_parameters": {**{k: v for k, v in params.items() if k != "n_jobs"}, "random_state": "42 + repeat"},
    "repeats": N_REPEATS,
    "known_test_fraction": 0.5,
    "recon_support_fraction": 0.20,
    "recon_test_thinned_to": "50% of the 80% held-out part (keeps test prevalence)",
    "adaptation_fractions_of_known_window": ADAPT_FRACTIONS,
    "new_only_fraction": NEW_ONLY_FRACTION,
    "note": ("Test data differ from evaluate_task11_updated_classifier.py (which tests on the whole known "
             "window), so absolute numbers differ slightly; compare models within this file."),
}
with open(OUT / "task11_updated_baselines_config.json", "w") as f:
    json.dump(config, f, indent=2)

show = ["Model", "Labeled_New_Known", "Macro_F1_6_classes_Mean", "Macro_F1_6_classes_Std",
        "Macro_F1_known_5_Mean", "Recon_Recall_Mean", "Recon_Precision_Mean",
        "F1_Exploits_Mean", "F1_DoS_Mean"]
print("\n========== UPDATED-CLASSIFIER BASELINES ==========")
print(agg[show].round(4).to_string(index=False))
print("\nSaved: task11_updated_baselines_metrics.csv, task11_updated_baselines_per_repeat.csv, "
      "task11_updated_baselines_config.json")
