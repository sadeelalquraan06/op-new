
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "datasets" / "splits"
RESULT_DIR = ROOT / "results" / "part3"

SOURCE_PATH = DATA_DIR / "arrays.npz"
FEATURE_NAMES_PATH = DATA_DIR / "feature_names.json"
CANDIDATE_PATH = (
    ROOT / "results" / "part2" / "feature_set_comparison"
    / "GA-Consensus-11" / "result.json"
)

SELECTED_NAMES = [
    "sbytes", "dbytes", "sttl", "sloss", "dloss",
    "ct_srv_dst", "Spkts", "swin", "smeansz", "Djit", "dmeansz"
]

OUTPUT_JSON = RESULT_DIR / "selected_final.json"
OUTPUT_NPZ = RESULT_DIR / "selected_data.npz"


# 1. Check required files
for path in [SOURCE_PATH, FEATURE_NAMES_PATH, CANDIDATE_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 2. Read feature information
feature_names = json.loads(FEATURE_NAMES_PATH.read_text())
candidate = json.loads(CANDIDATE_PATH.read_text())

if candidate["candidate"] != "GA-Consensus-11":
    raise ValueError("Wrong candidate.")

# 3. Find selected encoded indices
selected_encoded_names = [f"num__{name}" for name in SELECTED_NAMES]
selected_indices = []

for name in selected_encoded_names:
    if name not in feature_names:
        raise ValueError(f"Feature not found: {name}")
    selected_indices.append(feature_names.index(name))

if len(set(selected_indices)) != 11:
    raise ValueError("Invalid or duplicate feature indices.")

# 4. Load original datasets
data = np.load(SOURCE_PATH)

splits = ["train", "val", "old_test", "new"]
reduced = {}

for split in splits:
    X = data[f"X_{split}"]
    y = data[f"y_{split}"]

    if X.shape[1] != len(feature_names):
        raise ValueError(f"Unexpected columns in {split}.")

    reduced[f"X_{split}"] = X[:, selected_indices]
    reduced[f"y_{split}"] = y.copy()

    if reduced[f"X_{split}"].shape != (len(y), 11):
        raise ValueError(f"Shape error in {split}.")

# 5. Save selection metadata
metadata = {
    "candidate": "GA-Consensus-11",
    "selected_group_names": SELECTED_NAMES,
    "selected_encoded_names": selected_encoded_names,
    "selected_encoded_indices": selected_indices,
    "n_selected_features": 11,
    "validation_mean_macro_f1": candidate["mean_macro_f1"],
    "validation_std_macro_f1": candidate["std_macro_f1"]
}

OUTPUT_JSON.write_text(json.dumps(metadata, indent=4))

# 6. Save all four reduced datasets
np.savez_compressed(
    OUTPUT_NPZ,
    **reduced,
    selected_indices=np.array(selected_indices, dtype=int)
)

# 7. Print verification
print("Final selection:", metadata["candidate"])
print("Selected indices:", selected_indices)

for key, value in reduced.items():
    print(key, value.shape)

print("Saved:", OUTPUT_JSON)
print("Saved:", OUTPUT_NPZ)
print("Original arrays were not modified.")
print("No model evaluation was performed.")
