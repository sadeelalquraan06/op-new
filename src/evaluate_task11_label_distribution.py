import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/part3"

# Source: Part 1 label-shift analysis (results/part1/label_shift_py.csv).
# Old counts are the FULL old-period counts (before the Normal cap that was
# applied to train/val), and new counts are the FULL new-period counts.
# NOTE: do NOT rebuild "old" from train + val + old_test: Normal is capped in
# train/val (60,000 / 13,000) but not in old_test, which understates the
# Normal share of the old period (92.4% instead of 98.23%) and shrinks the
# measured shift (chi2 = 22,885 / V = 0.206 instead of 190,556 / 0.275).
SOURCE = ROOT / "results/part1/label_shift_py.csv"
CLASS_NAMES = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS"]

part1 = pd.read_csv(SOURCE, nrows=len(CLASS_NAMES)).set_index("attack_cat")
part1 = part1.loc[CLASS_NAMES]

# Emerging class (Reconnaissance, label 5) is excluded: known classes only.
known_labels = [0, 1, 2, 3, 4]

counts = pd.DataFrame({
    "Old_Count": part1["old_count"].astype(int).values,
    "New_Count": part1["new_count"].astype(int).values
}, index=known_labels)

counts.index.name = "Class_Label"

percentages = counts.div(counts.sum(axis=0), axis=1) * 100

chi2, p_value, dof, expected = chi2_contingency(counts.values)

n = counts.values.sum()
cramers_v = np.sqrt(
    chi2 / (n * (min(counts.shape) - 1))
)

counts.to_csv(OUT / "task11_label_distribution_counts.csv")
percentages.to_csv(OUT / "task11_label_distribution_percentages.csv")

summary = {
    "Chi_Square": float(chi2),
    "P_Value": float(p_value),
    "Degrees_of_Freedom": int(dof),
    "Cramers_V": float(cramers_v),
    "Old_Known_Samples": int(counts["Old_Count"].sum()),
    "New_Known_Samples": int(counts["New_Count"].sum()),
    "Excluded_Label": 5,
    "Source": "results/part1/label_shift_py.csv (full old/new counts, before the Normal cap)",
    "Method": "Chi-square test of independence on class counts (5 known classes, Reconnaissance excluded)",
    "P_Value_Note": "0.0 means below numerical precision, not exactly zero"
}

with open(OUT / "task11_label_distribution_test.json", "w") as f:
    json.dump(summary, f, indent=2)

print("========== LABEL DISTRIBUTION ==========")
print(counts)
print("\n========== PERCENTAGES ==========")
print(percentages.round(2))
print("\n========== CHI-SQUARE TEST ==========")
for key, value in summary.items():
    print(f"{key}: {value}")

print("\nSaved:")
print("task11_label_distribution_counts.csv")
print("task11_label_distribution_percentages.csv")
print("task11_label_distribution_test.json")
