"""Task 11 - separate the effect of P(Y) (label shift) from P(X) (covariate shift).

Why this script exists
----------------------
evaluate_task11_shift_scenarios.py evaluates the model once on the full new
window, so its "P(X)" and "P(Y)" rows are the same evaluation (identical
metrics). They measure the COMBINED shift. Here the two effects are separated
with a 2 x 2 design built from data that already exists (no new data, the
model and its hyper-parameters are the same as in the other Task 11 scripts):

                         old class mix P(Y)          new class mix P(Y)
    old features P(X)    A: old_test (baseline)      B: old_test resampled to the
                                                        new class proportions
    new features P(X)    C: new window resampled     D: full new window
                            to the old proportions      (combined shift)

    effect of P(Y) shift alone (old X)  = B - A
    effect of P(X) shift alone (old P(Y)) = C - A
    effect of P(Y) on the new window    = D - C

Notes
-----
* B bootstraps (with replacement) the small classes of old_test, so rows are
  duplicated; C undersamples new_s without replacement. Each is repeated
  N_REPEATS times with different seeds and reported as mean +/- std.
* Only the 5 known classes are used (Reconnaissance, label 5, is excluded).
* Macro-F1 is computed over the 5 known labels.
* C measures everything that differs between the new and the old features at a
  fixed class mix: the P(X) shift plus any natural change in P(Y|X) that cannot
  be separated from it with real data (the synthetic label flips are evaluated
  separately in evaluate_task11_shift_scenarios.py).
"""
import json
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part3"

N_REPEATS = 20
B_TOTAL = 100_000          # size of the resampled old_test in scenario B
LABELS = np.array([0, 1, 2, 3, 4])
CLASS_NAMES = {0: "Normal", 1: "Generic", 2: "Exploits", 3: "Fuzzers", 4: "DoS"}

data = np.load(OUT / "selected_data.npz")
drift = np.load(ROOT / "datasets" / "splits" / "concept_drift.npz")
known_idx = drift["known_idx"]

X_final = np.concatenate([data["X_train"], data["X_val"]], axis=0)
y_final = np.concatenate([data["y_train"], data["y_val"]], axis=0)

X_old, y_old = data["X_old_test"], data["y_old_test"]
X_new, y_new = data["X_new"][known_idx], data["y_new"][known_idx]

# Same model / hyper-parameters as the other Task 11 scripts (Task 9, PSO seed 42)
params = {
    "n_estimators": 271,
    "max_depth": 30,
    "min_samples_split": 2,
    "min_samples_leaf": 1,
    "random_state": 42,
    "n_jobs": -1,
}
print("Training Random Forest (train + validation)...")
t0 = time.time()
model = RandomForestClassifier(**params).fit(X_final, y_final)
print(f"trained in {time.time() - t0:.1f}s")

pred_old = model.predict(X_old)
pred_new = model.predict(X_new)


def proportions(y):
    counts = np.array([(y == c).sum() for c in LABELS], dtype=float)
    return counts / counts.sum()


p_old = proportions(y_old)   # old_test is a complete stratified split -> old P(Y)
p_new = proportions(y_new)   # new window known-class mix (stratified 20% sample)

by_class_old = {c: np.where(y_old == c)[0] for c in LABELS}
by_class_new = {c: np.where(y_new == c)[0] for c in LABELS}


def score(y_true, y_pred):
    row = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro_F1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
    }
    per_class = f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)
    for c, v in zip(LABELS, per_class):
        row[f"F1_{CLASS_NAMES[c]}"] = v
    return row


def summarize(name, description, rows, n_samples):
    df = pd.DataFrame(rows)
    out = {"Scenario": name, "Description": description,
           "Samples_per_Evaluation": int(n_samples), "Repeats": len(df)}
    for col in df.columns:
        out[f"{col}_Mean"] = df[col].mean()
        out[f"{col}_Std"] = df[col].std(ddof=1) if len(df) > 1 else 0.0
    return out


results = []

# A: old features, old class mix (complete old_test, deterministic)
results.append(summarize(
    "A - Baseline: old_test (old P(X), old P(Y))",
    "Complete old_test, no resampling",
    [score(y_old, pred_old)], len(y_old)))

# B: old features, NEW class mix (bootstrap old_test)
rows_b = []
for seed in range(N_REPEATS):
    rng = np.random.default_rng(1000 + seed)
    idx = np.concatenate([
        rng.choice(by_class_old[c], size=int(round(B_TOTAL * p_new[i])), replace=True)
        for i, c in enumerate(LABELS)
    ])
    rows_b.append(score(y_old[idx], pred_old[idx]))
results.append(summarize(
    "B - P(Y) shift only: old_test resampled to the new class mix",
    "Old features, new class proportions (stratified bootstrap of old_test)",
    rows_b, B_TOTAL))

# C: NEW features, OLD class mix (undersample the new window)
n_c = min(len(by_class_new[c]) / p_old[i] for i, c in enumerate(LABELS))
sizes_c = [int(np.floor(n_c * p_old[i])) for i in range(len(LABELS))]
rows_c = []
for seed in range(N_REPEATS):
    rng = np.random.default_rng(2000 + seed)
    idx = np.concatenate([
        rng.choice(by_class_new[c], size=sizes_c[i], replace=False)
        for i, c in enumerate(LABELS)
    ])
    rows_c.append(score(y_new[idx], pred_new[idx]))
results.append(summarize(
    "C - P(X) shift only: new window resampled to the old class mix",
    "New features, old class proportions (stratified undersampling of the new window)",
    rows_c, sum(sizes_c)))

# D: new features, new class mix (full window, deterministic) - combined shift
results.append(summarize(
    "D - Combined P(X) + P(Y): full new window",
    "Complete new known-class window (same evaluation as the P(X) / P(Y) rows of the shift-scenarios file)",
    [score(y_new, pred_new)], len(y_new)))

summary = pd.DataFrame(results)
summary.to_csv(OUT / "task11_shift_decomposition_metrics.csv", index=False)

# Effects (differences of means)
m = {r["Scenario"][0]: r for r in results}
effects = pd.DataFrame([
    {"Effect": "P(Y) shift alone, old features (B - A)",
     "Delta_Macro_F1": m["B"]["Macro_F1_Mean"] - m["A"]["Macro_F1_Mean"],
     "Delta_Accuracy": m["B"]["Accuracy_Mean"] - m["A"]["Accuracy_Mean"]},
    {"Effect": "P(X) shift alone, old class mix (C - A)",
     "Delta_Macro_F1": m["C"]["Macro_F1_Mean"] - m["A"]["Macro_F1_Mean"],
     "Delta_Accuracy": m["C"]["Accuracy_Mean"] - m["A"]["Accuracy_Mean"]},
    {"Effect": "P(Y) shift on the new window (D - C)",
     "Delta_Macro_F1": m["D"]["Macro_F1_Mean"] - m["C"]["Macro_F1_Mean"],
     "Delta_Accuracy": m["D"]["Accuracy_Mean"] - m["C"]["Accuracy_Mean"]},
    {"Effect": "Combined P(X) + P(Y) (D - A)",
     "Delta_Macro_F1": m["D"]["Macro_F1_Mean"] - m["A"]["Macro_F1_Mean"],
     "Delta_Accuracy": m["D"]["Accuracy_Mean"] - m["A"]["Accuracy_Mean"]},
])
effects.to_csv(OUT / "task11_shift_decomposition_effects.csv", index=False)

config = {
    "model": "RandomForestClassifier",
    "model_parameters": params,
    "training_samples": int(len(y_final)),
    "repeats_for_resampled_scenarios": N_REPEATS,
    "scenario_B_total_samples": B_TOTAL,
    "scenario_C_samples_per_class": dict(zip([CLASS_NAMES[c] for c in LABELS], sizes_c)),
    "old_class_proportions": dict(zip([CLASS_NAMES[c] for c in LABELS], p_old.round(6).tolist())),
    "new_class_proportions": dict(zip([CLASS_NAMES[c] for c in LABELS], p_new.round(6).tolist())),
    "excluded_class": 5,
    "note": ("A and D are deterministic; B and C are averaged over resampling repeats "
             "(B duplicates rows of small classes, C undersamples). "
             "C also contains any natural P(Y|X) change, which cannot be separated from P(X) with real data."),
}
with open(OUT / "task11_shift_decomposition_config.json", "w") as f:
    json.dump(config, f, indent=2)

show = ["Scenario", "Samples_per_Evaluation", "Accuracy_Mean", "Macro_F1_Mean",
        "Macro_F1_Std", "F1_DoS_Mean"]
print("\n========== SHIFT DECOMPOSITION ==========")
print(summary[show].round(4).to_string(index=False))
print("\n========== EFFECTS ==========")
print(effects.round(4).to_string(index=False))
print("\nSaved:")
print("task11_shift_decomposition_metrics.csv")
print("task11_shift_decomposition_effects.csv")
print("task11_shift_decomposition_config.json")
