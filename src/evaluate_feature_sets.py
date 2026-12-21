
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# =====================================================
# 1. Configuration
# =====================================================

RF_SEEDS = [42, 7, 21, 100, 2026]

N_ESTIMATORS = 50
CLASS_WEIGHT = "balanced_subsample"

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "datasets" / "splits"

RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "part2"
    / "feature_set_comparison"
)

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. Load Data
# =====================================================

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

with open(DATA_DIR / "feature_names.json", encoding="utf-8") as f:
    feature_names = json.load(f)

assert X_train.shape[1] == len(feature_names)

print("Train shape:", X_train.shape)
print("Validation shape:", X_val.shape)


# =====================================================
# 3. Reconstruct Original Feature Groups
# =====================================================

groups = {}

for i, name in enumerate(feature_names):

    if name.startswith("num__"):
        group_name = name.split("__", 1)[1]

    elif name.startswith("cat__proto_"):
        group_name = "proto"

    elif name.startswith("cat__state_"):
        group_name = "state"

    elif name.startswith("cat__service_"):
        group_name = "service"

    else:
        raise ValueError(f"Unknown feature name: {name}")

    groups.setdefault(group_name, []).append(i)


print("Original groups:", len(groups))

assert len(groups) == 41


# =====================================================
# 4. Define Four Feature Sets
# =====================================================

feature_sets = {

    "Core-4": [
        "sttl",
        "ct_srv_dst",
        "sbytes",
        "dmeansz"
    ],

    "Consensus-6": [
        "sttl",
        "ct_srv_dst",
        "sbytes",
        "dmeansz",
        "sloss",
        "smeansz"
    ],

    "Consensus-8": [
        "sttl",
        "ct_srv_dst",
        "sbytes",
        "dmeansz",
        "sloss",
        "smeansz",
        "dbytes",
        "dloss"
    ],

    "Best-Run-Seed7-Original": [
        "sbytes",
        "dbytes",
        "sttl",
        "sloss",
        "dloss",
        "smeansz",
        "dmeansz",
        "synack",
        "ct_srv_dst"
    ]
}


# Check that all requested features exist
for set_name, features in feature_sets.items():

    for feature in features:

        if feature not in groups:
            raise ValueError(
                f"{feature} not found in feature groups"
            )


# =====================================================
# 5. Evaluate Each Feature Set
# =====================================================

classes = np.unique(y_train)

all_results = []

summary = {}

for set_name, selected_features in feature_sets.items():

    selected_columns = np.concatenate([
        np.asarray(groups[feature], dtype=int)
        for feature in selected_features
    ])

    print("\n" + "=" * 55)
    print("Feature Set:", set_name)
    print("Original features:", len(selected_features))
    print("Encoded columns:", len(selected_columns))
    print("Features:", selected_features)
    print("=" * 55)

    macro_scores = []
    per_class_scores = []

    for seed in RF_SEEDS:

        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            class_weight=CLASS_WEIGHT,
            random_state=seed,
            n_jobs=-1
        )

        model.fit(
            X_train[:, selected_columns],
            y_train
        )

        predictions = model.predict(
            X_val[:, selected_columns]
        )

        class_f1 = f1_score(
            y_val,
            predictions,
            labels=classes,
            average=None,
            zero_division=0
        )

        macro_f1 = float(class_f1.mean())

        macro_scores.append(macro_f1)
        per_class_scores.append(class_f1.tolist())

        print(
            f"RF Seed {seed} | "
            f"Macro-F1: {macro_f1:.5f} | "
            f"DoS F1: {class_f1[-1]:.5f}"
        )

        all_results.append({
            "feature_set": set_name,
            "rf_seed": seed,
            "macro_f1": macro_f1,
            "per_class_f1": {
                str(int(c)): float(v)
                for c, v in zip(classes, class_f1)
            },
            "original_feature_count": len(selected_features),
            "encoded_column_count": len(selected_columns)
        })

    mean_f1 = float(np.mean(macro_scores))
    std_f1 = float(np.std(macro_scores, ddof=1))

    mean_class_f1 = np.mean(
        per_class_scores,
        axis=0
    )

    summary[set_name] = {
        "features": selected_features,
        "original_feature_count": len(selected_features),
        "encoded_column_count": len(selected_columns),
        "macro_f1_scores": macro_scores,
        "mean_macro_f1": mean_f1,
        "std_macro_f1": std_f1,
        "standard_error": std_f1 / np.sqrt(len(RF_SEEDS)),
        "mean_per_class_f1": {
            str(int(c)): float(v)
            for c, v in zip(classes, mean_class_f1)
        }
    }

    print("-" * 55)
    print(f"Mean Macro-F1: {mean_f1:.5f}")
    print(f"Std Macro-F1:  {std_f1:.5f}")
    print(f"DoS mean F1:   {mean_class_f1[-1]:.5f}")


# =====================================================
# 6. Save Results
# =====================================================

with open(
    RESULTS_DIR / "feature_set_comparison.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4,
        ensure_ascii=False
    )


pd.DataFrame(all_results).to_csv(
    RESULTS_DIR / "feature_set_comparison.csv",
    index=False
)


# =====================================================
# 7. Final Summary
# =====================================================

print("\n\n========== FINAL COMPARISON ==========")

for name, result in summary.items():

    print(
        f"{name:25s} | "
        f"Features: {result['original_feature_count']:2d} | "
        f"Macro-F1: {result['mean_macro_f1']:.5f} "
        f"+/- {result['std_macro_f1']:.5f} | "
        f"DoS F1: "
        f"{result['mean_per_class_f1']['4']:.5f}"
    )

print("\nResults saved to:", RESULTS_DIR)
