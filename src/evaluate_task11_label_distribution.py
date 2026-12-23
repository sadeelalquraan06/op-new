import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.stats import chi2_contingency

ROOT = Path(__file__).resolve().parents[1]
DATA = np.load(ROOT / "results/part3/selected_data.npz")

y_old = np.concatenate([
    DATA["y_train"],
    DATA["y_val"],
    DATA["y_old_test"]
])

y_new = DATA["y_new"]

# Exclude emerging class (label 5), evaluated separately
known_labels = [0, 1, 2, 3, 4]

counts = pd.DataFrame({
    "Old_Count": [(y_old == label).sum() for label in known_labels],
    "New_Count": [(y_new == label).sum() for label in known_labels]
}, index=known_labels)

counts.index.name = "Class_Label"

percentages = counts.div(counts.sum(axis=0), axis=1) * 100

chi2, p_value, dof, expected = chi2_contingency(counts.values)

n = counts.values.sum()
cramers_v = np.sqrt(
    chi2 / (n * (min(counts.shape) - 1))
)

OUT = ROOT / "results/part3"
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
    "Method": "Chi-square test of independence on class counts"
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
