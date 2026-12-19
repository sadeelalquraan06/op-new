"""Compare candidate feature subsets with the SAME Random Forest settings used by the optimizers.

Every candidate is a list of the 41 original feature groups (the same grouping as the GA/PSO/SA runs).
Each candidate is evaluated with RandomForest(n_estimators=50, no class_weight, n_jobs=-1) for the five
classifier seeds 42, 7, 21, 100, 2026 on the validation split. Per-class F1 is stored as well, because the
weak class (DoS) is hidden by Macro-F1.

Usage (from the project root):
    python src/evaluate_candidate_sets.py
    python src/evaluate_candidate_sets.py --only Core-4 Consensus-6      # a subset of candidates
    python src/evaluate_candidate_sets.py --summary-only                 # rebuild CSV/plot from saved results

Output (default results/part2/feature_set_comparison/):
    <candidate>/result.json            one file per candidate (a finished candidate is skipped on re-run)
    candidate_summary.csv              mean/std Macro-F1, per-class F1, size, and the selection hint
    candidate_summary.png              mean +- std per candidate

Only the validation split is used. old_test and the new period are NOT touched.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

RF_SEEDS = [42, 7, 21, 100, 2026]

# --------------------------------------------------------------------------- candidates
OLD_11 = ["sbytes", "Dload", "Spkts", "Dpkts", "dwin", "smeansz", "dmeansz", "synack",
          "ct_flw_http_mthd", "ct_src_dport_ltm", "ct_dst_src_ltm"]
CORE_4 = ["sttl", "ct_srv_dst", "sbytes", "dmeansz"]
CONSENSUS_6 = CORE_4 + ["sloss", "smeansz"]
CONSENSUS_8 = CONSENSUS_6 + ["dbytes", "dloss"]
CONSENSUS_9 = CONSENSUS_8 + ["Spkts"]

CANDIDATES = {
    # earlier phase (pop 10, 10 generations, lambda 0.1)
    "Old-11": OLD_11,
    # features chosen in most of the 9 later runs (GA/PSO/SA x seeds 7, 21, 42)
    "Core-4": CORE_4,
    "Consensus-6": CONSENSUS_6,
    "Consensus-8": CONSENSUS_8,
    "Consensus-9": CONSENSUS_9,
    # features chosen in at least 2 of the 3 GA (uniform crossover, lambda 0.05) runs
    "GA-Consensus-11": ["sbytes", "dbytes", "sttl", "sloss", "dloss", "ct_srv_dst", "Spkts", "swin",
                        "smeansz", "Djit", "dmeansz"],
    # best subset of single runs (lambda 0.05)
    "GA-seed7": ["Djit", "Dpkts", "Spkts", "ackdat", "ct_srv_dst", "ct_state_ttl", "dbytes", "dloss",
                 "dwin", "sbytes", "sloss", "smeansz", "sttl", "swin"],
    "GA-seed21": ["ct_srv_dst", "dbytes", "dloss", "dmeansz", "sbytes", "sloss", "smeansz", "sttl",
                  "swin", "synack"],
    "GA-seed42": ["Djit", "Spkts", "ct_srv_dst", "dbytes", "dloss", "dmeansz", "sbytes", "sloss",
                  "sttl", "trans_depth"],
    "PSO-seed42": ["Dintpkt", "Spkts", "ackdat", "ct_dst_ltm", "ct_flw_http_mthd", "ct_ftp_cmd",
                   "ct_src_dport_ltm", "ct_srv_dst", "dbytes", "dloss", "dmeansz", "is_sm_ips_ports",
                   "sbytes", "sloss", "smeansz", "sttl"],
    "SA-seed42": ["Dload", "Sjit", "ct_flw_http_mthd", "ct_srv_dst", "dmeansz", "dwin", "sbytes", "sloss",
                  "smeansz", "state", "sttl", "swin", "tcprtt", "trans_depth"],
    # reference: no feature selection
    "All-41": None,
}


def build_groups(feature_names):
    groups = {}
    for index, name in enumerate(feature_names):
        if name.startswith("num__"):
            group = name.split("__", 1)[1]
        elif name.startswith("cat__proto_"):
            group = "proto"
        elif name.startswith("cat__state_"):
            group = "state"
        elif name.startswith("cat__service_"):
            group = "service"
        else:
            raise ValueError(f"Unknown feature name: {name}")
        groups.setdefault(group, []).append(index)
    assert len(groups) == 41, f"Expected 41 groups, found {len(groups)}"
    return {k: np.asarray(v, dtype=int) for k, v in groups.items()}


def evaluate_candidate(name, group_names, groups, X_train, y_train, X_val, y_val, class_names,
                       seeds, rf_estimators):
    names = list(groups.keys()) if group_names is None else group_names
    missing = [g for g in names if g not in groups]
    assert not missing, f"{name}: unknown groups {missing}"
    assert len(set(names)) == len(names), f"{name}: duplicated groups"
    columns = np.concatenate([groups[g] for g in names])
    labels = np.unique(y_train)
    runs = []
    for seed in seeds:
        start = time.perf_counter()
        model = RandomForestClassifier(n_estimators=rf_estimators, random_state=seed, n_jobs=-1)
        model.fit(X_train[:, columns], y_train)
        pred = model.predict(X_val[:, columns])
        per_class = f1_score(y_val, pred, labels=labels, average=None, zero_division=0)
        runs.append({
            "seed": seed,
            "macro_f1": float(per_class.mean()),
            "macro_f1_sklearn": float(f1_score(y_val, pred, average="macro", zero_division=0)),
            "per_class_f1": {class_names[int(l)]: float(v) for l, v in zip(labels, per_class)},
            "seconds": time.perf_counter() - start,
        })
    macro = np.array([r["macro_f1"] for r in runs])
    return {
        "candidate": name,
        "n_groups": len(names),
        "n_encoded_columns": int(len(columns)),
        "groups": sorted(names) if group_names is not None else "all 41 groups",
        "rf_estimators": rf_estimators,
        "seeds": list(seeds),
        "mean_macro_f1": float(macro.mean()),
        "std_macro_f1": float(macro.std(ddof=1)),
        "runs": runs,
    }


def build_summary(out_dir, class_names):
    rows = []
    for path in sorted(out_dir.glob("*/result.json")):
        r = json.loads(path.read_text())
        row = {"candidate": r["candidate"], "n_groups": r["n_groups"],
               "n_encoded_columns": r["n_encoded_columns"],
               "mean_macro_f1": r["mean_macro_f1"], "std_macro_f1": r["std_macro_f1"],
               "min_macro_f1": min(x["macro_f1"] for x in r["runs"]),
               "max_macro_f1": max(x["macro_f1"] for x in r["runs"])}
        for c in class_names:
            row[f"f1_{c}"] = float(np.mean([x["per_class_f1"][c] for x in r["runs"]]))
        row["mean_seconds_per_fit"] = float(np.mean([x["seconds"] for x in r["runs"]]))
        rows.append(row)
    if not rows:
        print("No results found in", out_dir)
        return None
    df = pd.DataFrame(rows).sort_values("mean_macro_f1", ascending=False).reset_index(drop=True)
    best = df.iloc[0]
    threshold = best.mean_macro_f1 - best.std_macro_f1
    df["within_1std_of_best"] = df.mean_macro_f1 >= threshold
    pool = df[(df.within_1std_of_best) & (df.candidate != "All-41")]
    pick = pool.sort_values(["n_groups", "n_encoded_columns", "mean_macro_f1"],
                            ascending=[True, True, False]).iloc[0].candidate
    df["suggested_smallest_within_1std"] = df.candidate == pick
    df.to_csv(out_dir / "candidate_summary.csv", index=False)

    show = df[["candidate", "n_groups", "n_encoded_columns", "mean_macro_f1", "std_macro_f1",
               "f1_DoS", "within_1std_of_best", "suggested_smallest_within_1std"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nBest mean = {best.candidate} ({best.mean_macro_f1:.4f} +- {best.std_macro_f1:.4f}); "
          f"threshold = {threshold:.4f}")
    print(f"Smallest candidate within 1 std of the best: {pick}  (a hint, not the decision)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = df.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.2, 0.42 * len(d) + 1.4), dpi=200)
    colors = ["#257de0" if w else "#b9b9b9" for w in d.within_1std_of_best]
    ax.barh(d.candidate, d.mean_macro_f1, xerr=d.std_macro_f1, color=colors, height=0.62,
            error_kw={"ecolor": "#444444", "lw": 1, "capsize": 2})
    lo = max(0.0, float(d.mean_macro_f1.min() - 0.02))
    ax.set_xlim(lo, float(d.mean_macro_f1.max() + 0.02))
    for y, (m, s_, g) in enumerate(zip(d.mean_macro_f1, d.std_macro_f1, d.n_groups)):
        ax.text(m + s_ + 0.0012, y, f"{m:.4f}  ({g} groups)", va="center", fontsize=7.5, color="#191919")
    ax.axvline(threshold, color="#f47230", lw=1, ls="--")
    ax.set_xlabel("Validation Macro-F1, mean +- std over 5 Random Forest seeds")
    ax.set_title("Candidate feature subsets (blue = within 1 std of the best mean)", loc="left",
                 fontsize=9.5, fontweight="bold")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "candidate_summary.png", facecolor="white")
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="datasets/splits")
    ap.add_argument("--output-dir", default="results/part2/feature_set_comparison")
    ap.add_argument("--only", nargs="+", default=None, help="candidate names to run")
    ap.add_argument("--seeds", nargs="+", type=int, default=RF_SEEDS)
    ap.add_argument("--rf-estimators", type=int, default=50)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args()

    data_dir, out_dir = Path(args.data_dir), Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    label_map = json.loads((data_dir / "label_map.json").read_text())["label_map"]
    class_names = {v: k for k, v in label_map.items()}
    ordered = [class_names[i] for i in sorted(class_names) if class_names[i] != "Reconnaissance"]

    if not args.summary_only:
        data = np.load(data_dir / "arrays.npz")
        X_train, y_train, X_val, y_val = data["X_train"], data["y_train"], data["X_val"], data["y_val"]
        feature_names = json.loads((data_dir / "feature_names.json").read_text())
        assert X_train.shape[1] == len(feature_names)
        groups = build_groups(feature_names)
        print(f"Train {X_train.shape}, validation {X_val.shape}, {len(groups)} groups, seeds {args.seeds}")
        names = args.only or list(CANDIDATES)
        unknown = [n for n in names if n not in CANDIDATES]
        assert not unknown, f"Unknown candidates {unknown}; choose from {list(CANDIDATES)}"
        for name in names:
            target = out_dir / name / "result.json"
            if target.exists() and not args.force:
                print(f"[skip] {name} (already done)")
                continue
            start = time.perf_counter()
            res = evaluate_candidate(name, CANDIDATES[name], groups, X_train, y_train, X_val, y_val,
                                     class_names, args.seeds, args.rf_estimators)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(json.dumps(res, indent=2))
            print(f"[done] {name}: {res['n_groups']} groups / {res['n_encoded_columns']} columns | "
                  f"Macro-F1 {res['mean_macro_f1']:.4f} +- {res['std_macro_f1']:.4f} | "
                  f"{time.perf_counter() - start:.0f}s")
    build_summary(out_dir, ordered)


if __name__ == "__main__":
    main()
