"""
Part 1 - Data preparation and shift scenarios (UNSW-NB15)

Runs top to bottom (Google Colab or locally). Every section below is one step.

Expected input : datasets/raw/UNSW-NB15_1..4.csv and datasets/raw/NUSW-NB15_features.csv
Main outputs   : datasets/interim/*.parquet, datasets/splits/* (splits, arrays.npz,
                 concept_drift.npz, label_map.json, feature_names.json),
                 models/preprocessor.joblib, results/part1/ks_px.csv
"""

# ======================================================================
# STEP 0: Imports
# ======================================================================
import os
import sys
import json

import numpy as np
import pandas as pd
import joblib
from scipy.stats import chi2_contingency, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# ======================================================================
# STEP 1 (Task 1): Project folder, sub-folders and config file
# ======================================================================
# On Google Colab: mount Drive and work inside opt_project.
# Locally: run the script from the project root folder.
try:
    from google.colab import drive
    drive.mount('/content/drive')
    PROJECT = "/content/drive/MyDrive/opt_project"
except ImportError:
    PROJECT = os.getcwd()

os.makedirs(PROJECT, exist_ok=True)
os.chdir(PROJECT)

for p in ['datasets/raw', 'datasets/interim', 'datasets/splits', 'src', 'models', 'results/part1', 'xai_datasets']:
    os.makedirs(p, exist_ok=True)
print(sorted(os.listdir('.')))

# Shared config (the whole team must use the same SEED)
# Written only if missing, so the Part 2 settings already in config.py are kept.
if not os.path.exists("src/config.py"):
    with open("src/config.py", "w") as f:
        f.write(
            'SEED = 42\n'
            'RAW_DIR = "datasets/raw"\n'
            'INTERIM_DIR = "datasets/interim"\n'
            'SPLITS_DIR = "datasets/splits"\n'
            'TIME_COL = "Stime"\n'
            'LABEL_COL = "attack_cat"\n'
        )

sys.path.append("src")
from config import SEED  # noqa: E402


# ======================================================================
# STEP 2: Check the raw files
# ======================================================================
for f in sorted(os.listdir('datasets/raw')):
    print(f, round(os.path.getsize(f'datasets/raw/{f}') / 1e6, 1), "MB")


# ======================================================================
# STEP 3: Read column names from the features file
# ======================================================================
feat = pd.read_csv("datasets/raw/NUSW-NB15_features.csv", encoding="latin-1")
print(feat.shape)
print(feat.columns.tolist())
print(feat.to_string())

# Remove spaces (for example "ct_src_ ltm" becomes "ct_src_ltm")
names = [n.strip().replace(" ", "") for n in feat["Name"]]
print(len(names))
print(names)


# ======================================================================
# STEP 4 (Task 2): Read and merge the four raw files
# ======================================================================
text_cols = ["srcip", "sport", "dstip", "dsport", "proto", "state", "service", "attack_cat"]

dfs = []
for i in range(1, 5):
    d = pd.read_csv(
        f"datasets/raw/UNSW-NB15_{i}.csv",
        header=None,
        names=names,
        dtype={c: str for c in text_cols},
        low_memory=False,
    )
    d["src_file"] = i  # remember which file each row came from
    print(i, d.shape)
    dfs.append(d)

df = pd.concat(dfs, ignore_index=True)
del dfs
print("Total:", df.shape)


# ======================================================================
# STEP 5: Sort by time and find the gap between the two runs
# ======================================================================
df["Stime"] = pd.to_numeric(df["Stime"])
df["Ltime"] = pd.to_numeric(df["Ltime"])

# Time range of each file
r = df.groupby("src_file")["Stime"].agg(["min", "max"])
r["min_dt"] = pd.to_datetime(r["min"], unit="s")
r["max_dt"] = pd.to_datetime(r["max"], unit="s")
print(r[["min_dt", "max_dt"]])

# Global sort by time
df = df.sort_values("Stime").reset_index(drop=True)

# Largest gap between consecutive records
gaps = df["Stime"].diff()
i = gaps.idxmax()
print("Largest gap:", round(gaps.max() / 86400, 1), "days")
print("Last record before the gap:", pd.to_datetime(df.loc[i - 1, "Stime"], unit="s"))
print("First record after the gap:", pd.to_datetime(df.loc[i, "Stime"], unit="s"))
print("old:", i, "| new:", len(df) - i)

# How many rows of each file fall in old (False) and new (True)
print(pd.crosstab(df.index >= i, df["src_file"]))


# ======================================================================
# STEP 6: Clean labels, define old/new runs, class counts, save merged data
# ======================================================================
# 1) Clean attack_cat
df["attack_cat"] = df["attack_cat"].fillna("Normal").str.strip()
df["attack_cat"] = df["attack_cat"].replace({"Backdoor": "Backdoors"})
print(sorted(df["attack_cat"].unique()))

# 2) Define the run from the gap
cutoff = df.loc[i, "Stime"]
df["run"] = np.where(df["Stime"] >= cutoff, "new", "old")

# 3) Class counts in each run
ct = pd.crosstab(df["attack_cat"], df["run"])
ct["old_%"] = (ct["old"] / ct["old"].sum() * 100).round(2)
ct["new_%"] = (ct["new"] / ct["new"].sum() * 100).round(2)
print(ct[["old", "new", "old_%", "new_%"]])

# 4) Attack ratio in each run
print(df.groupby("run")["Label"].apply(lambda s: round((s.astype(int) == 1).mean() * 100, 2)))

# 5) Convert numeric columns that were read as text, then save the merged data
skip = text_cols + ["src_file", "run"]
for c in [c for c in df.columns if c not in skip]:
    if not pd.api.types.is_numeric_dtype(df[c]):
        before = df[c].isna().sum()
        df[c] = pd.to_numeric(df[c], errors="coerce")
        print(c, "new NaN values:", df[c].isna().sum() - before)

df.to_parquet("datasets/interim/unsw_all.parquet", index=False)
print("Saved")


# ======================================================================
# STEP 7: Investigate the empty values in ct_ftp_cmd, is_ftp_login, ct_flw_http_mthd
# (diagnostic checks; they document why the fill value is 0)
# ======================================================================
# Raw values of ct_ftp_cmd (column index 39) in each file
raw = pd.read_csv("datasets/raw/UNSW-NB15_1.csv", header=None, usecols=[39], dtype=str)[39]
print(raw.map(repr).value_counts().head(8))

for k in [2, 3, 4]:
    s = pd.read_csv(f"datasets/raw/UNSW-NB15_{k}.csv", header=None, usecols=[39], dtype=str)[39]
    print(k, s.map(repr).value_counts().head(4).to_dict())

# Are the empty values tied to one run?
print(pd.crosstab(df["run"], df["ct_ftp_cmd"].isna()))

# All columns with NaN, per run
na = df.isna().groupby(df["run"]).sum().T
print(na[(na["old"] > 0) | (na["new"] > 0)])

# Value distribution in old versus the non-empty values in new
for c in ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"]:
    print(c)
    print("  old:", df.loc[df["run"] == "old", c].value_counts().head(5).to_dict())
    print("  new (non-NaN):", df.loc[(df["run"] == "new") & df[c].notna(), c].value_counts().head(5).to_dict())


# ======================================================================
# STEP 8 (Task 4): Fill the three columns with 0 (a fixed constant) and save
# ======================================================================
for c in ["ct_flw_http_mthd", "is_ftp_login", "ct_ftp_cmd"]:
    df[c] = df[c].fillna(0)

print(df.isna().sum().sum(), "remaining NaN values")
df.to_parquet("datasets/interim/unsw_clean.parquet", index=False)


# ======================================================================
# STEP 9: Choose the classes, save the label map, separate main and rare classes
# ======================================================================
KEEP = ["Normal", "Generic", "Exploits", "Fuzzers", "DoS", "Reconnaissance"]
EMERGING = "Reconnaissance"
RARE = ["Analysis", "Backdoors", "Shellcode", "Worms"]

# Fixed number for each class (names only, nothing computed from the data)
label_map = {c: i for i, c in enumerate(KEEP)}
with open("datasets/splits/label_map.json", "w") as f:
    json.dump({"label_map": label_map, "emerging": EMERGING, "rare": RARE}, f, indent=2)

main = df[df["attack_cat"].isin(KEEP)].copy()
rare = df[df["attack_cat"].isin(RARE)].copy()

# Make sure no row was lost
assert len(main) + len(rare) == len(df)
print("main:", len(main), "| rare:", len(rare), "| all:", len(df))

main.to_parquet("datasets/splits/main_6classes.parquet", index=False)
rare.to_parquet("datasets/splits/rare_classes.parquet", index=False)

print(label_map)
print(pd.crosstab(main["attack_cat"], main["run"]))


# ======================================================================
# STEP 10 (Task 5): Split old into train / val / old_test (stratified, 70/15/15)
# ======================================================================
old = main[main["run"] == "old"]
new = main[main["run"] == "new"]

# The emerging class is kept out of train/val/old_test
old_recon = old[old["attack_cat"] == EMERGING]
old_known = old[old["attack_cat"] != EMERGING]

train, temp = train_test_split(old_known, test_size=0.30,
                               stratify=old_known["attack_cat"], random_state=SEED)
val, old_test = train_test_split(temp, test_size=0.50,
                                 stratify=temp["attack_cat"], random_state=SEED)

splits = {"train": train, "val": val, "old_test": old_test,
          "new": new, "old_recon_excluded": old_recon}
for name, d in splits.items():
    d.to_parquet(f"datasets/splits/{name}.parquet", index=False)
    print(name, len(d))

print(pd.crosstab(train["attack_cat"], "train"))
print(pd.crosstab(val["attack_cat"], "val"))
print(pd.crosstab(old_test["attack_cat"], "old_test"))


# ======================================================================
# STEP 11: Working samples (smaller train/val/new; old_test stays complete)
# ======================================================================
def cap_normal(d, n):
    """Keep n random Normal rows and all rows of the other classes."""
    normal = d[d["attack_cat"] == "Normal"].sample(n=n, random_state=SEED)
    rest = d[d["attack_cat"] != "Normal"]
    return pd.concat([normal, rest]).sample(frac=1, random_state=SEED)


train_s = cap_normal(train, 60000)
val_s = cap_normal(val, 13000)
new_s = new.groupby("attack_cat", group_keys=False).sample(frac=0.2, random_state=SEED)

train_s.to_parquet("datasets/splits/train_s.parquet", index=False)
val_s.to_parquet("datasets/splits/val_s.parquet", index=False)
new_s.to_parquet("datasets/splits/new_s.parquet", index=False)

for name, d in {"train_s": train_s, "val_s": val_s, "new_s": new_s}.items():
    print(name, len(d))
    print(d["attack_cat"].value_counts().to_dict())


# ======================================================================
# STEP 12 (Task 4): Preprocessing pipeline, fitted on train_s only
# ======================================================================
DROP = ["srcip", "sport", "dstip", "dsport", "Stime", "Ltime", "Label", "attack_cat", "src_file", "run"]
CAT = ["proto", "state", "service"]
NUM = [c for c in train_s.columns if c not in DROP + CAT]
assert len(NUM) == 38, len(NUM)


def clean(d):
    X = d[CAT + NUM].copy()
    X[NUM] = X[NUM].replace([np.inf, -np.inf], np.nan)
    return X


pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                      ("sc", StandardScaler())]), NUM),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT),
])

# fit on train_s only
pre.fit(clean(train_s))
joblib.dump(pre, "models/preprocessor.joblib")

feature_names = pre.get_feature_names_out().tolist()
print("Number of columns after transform:", len(feature_names))


# transform the other parts
def tf(d):
    return pre.transform(clean(d)).astype(np.float32)


y = lambda d: d["attack_cat"].map(label_map).to_numpy()  # noqa: E731

np.savez_compressed("datasets/splits/arrays.npz",
                    X_train=tf(train_s), y_train=y(train_s),
                    X_val=tf(val_s), y_val=y(val_s),
                    X_old_test=tf(old_test), y_old_test=y(old_test),
                    X_new=tf(new_s), y_new=y(new_s))

with open("datasets/splits/feature_names.json", "w") as f:
    json.dump(feature_names, f)

# Audit: categories that appear in new but were never seen in train_s
for c in CAT:
    unseen = set(new_s[c].unique()) - set(train_s[c].unique())
    print(c, "new categories in new:", sorted(unseen)[:10], "| count:", len(unseen))

# How many new_s rows are affected by unseen 'state' categories
unseen_state = sorted(set(new_s["state"].unique()) - set(train_s["state"].unique()))
m = new_s["state"].isin(unseen_state)
print(m.sum(), round(m.mean() * 100, 3), "%")
print(new_s.loc[m, "attack_cat"].value_counts().to_dict())


# ======================================================================
# STEP 13 (Task 5): Scenario P(Y) - label distribution shift (chi-square, Cramer's V)
# ======================================================================
old_full = pd.concat([train, val, old_test])
cats = [c for c in KEEP if c != EMERGING]  # Reconnaissance is absent from old by design
tab = pd.DataFrame({
    "old": old_full["attack_cat"].value_counts().reindex(cats),
    "new": new["attack_cat"].value_counts().reindex(cats),
})
chi2, p, dof, _ = chi2_contingency(tab.values)
V = (chi2 / (tab.values.sum() * (min(tab.shape) - 1))) ** 0.5

print((tab / tab.sum() * 100).round(2))
print("chi2 =", round(chi2), "| p =", p, "| Cramer's V =", round(V, 3))


# ======================================================================
# STEP 14 (Task 5): Scenario P(X) - covariate shift (KS statistic per numeric feature)
# ======================================================================
def ks_table(a, b):
    out = {}
    for c in NUM:
        out[c] = ks_2samp(a[c].replace([np.inf, -np.inf], np.nan).dropna(),
                          b[c].replace([np.inf, -np.inf], np.nan).dropna()).statistic
    return pd.Series(out)


ks_all = ks_table(train_s, new_s)
ks_normal = ks_table(train_s[train_s.attack_cat == "Normal"],
                     new_s[new_s.attack_cat == "Normal"])

res = pd.DataFrame({"KS_all": ks_all, "KS_normal": ks_normal}).round(3)
print(res.sort_values("KS_normal", ascending=False).head(10))
print("Mean KS:", res.mean().round(3).to_dict())
res.to_csv("results/part1/ks_px.csv")


# ======================================================================
# STEP 15 (Task 5): Scenario P(Y|X) - simulated concept drift (label flipping)
# ======================================================================
arr = np.load("datasets/splits/arrays.npz")
Xtr, ytr = arr["X_train"], arr["y_train"]
Xn, yn = arr["X_new"], arr["y_new"]
feature_names = json.load(open("datasets/splits/feature_names.json"))

# Most important numeric feature, from a model trained on train only
rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
num_idx = [i for i, n in enumerate(feature_names) if n.startswith("num__")]
top = num_idx[int(np.argmax(rf.feature_importances_[num_idx]))]
print("Flip column:", feature_names[top])

# Flip the labels
known = np.where(yn != 5)[0]                  # without Reconnaissance (label 5)
order = known[np.argsort(-Xn[known, top])]    # highest value first
scen = {}
for p in [0, 15, 30, 45]:
    y2 = yn.copy()
    k = int(len(known) * p / 100)
    y2[order[:k]] = (y2[order[:k]] + 1) % 5   # next label in the cycle 0..4
    scen[p] = y2
    print(p, "% ->", k, "records flipped")

np.savez_compressed("datasets/splits/concept_drift.npz", known_idx=known,
                    **{f"y_flip_{p}": v for p, v in scen.items()})

# Evidence that drift exists: label agreement with the 5 nearest train neighbours
rng = np.random.RandomState(SEED)
sample = rng.choice(known, 5000, replace=False)
nb = NearestNeighbors(n_neighbors=5, n_jobs=-1).fit(Xtr).kneighbors(Xn[sample])[1]
for p in scen:
    print(p, "% neighbour agreement:", round((ytr[nb] == scen[p][sample][:, None]).mean(), 3))


# ======================================================================
# STEP 16: Leakage audit
# ======================================================================
# 1) No row is shared between any two parts
sets = {"train_s": train_s, "val_s": val_s, "old_test": old_test,
        "new_s": new_s, "old_recon": old_recon, "rare": rare}
set_names = list(sets)
for a in range(len(set_names)):
    for b in range(a + 1, len(set_names)):
        n = len(sets[set_names[a]].index.intersection(sets[set_names[b]].index))
        assert n == 0, (set_names[a], set_names[b], n)
print("1) No overlap between the parts")

# 2) Time: every old record is earlier than every new record
old_all = pd.concat([train_s, val_s, old_test, old_recon])
assert old_all["Stime"].max() < new_s["Stime"].min()
print("2) All old records are before all new records")

# 3) The emerging class is not in train / val / old_test
for k in ["train_s", "val_s", "old_test"]:
    assert EMERGING not in set(sets[k]["attack_cat"]), k
print("3) The emerging class is outside train/val/old_test")

# 4) The preprocessor was fitted on train_s only
imp = pre.named_transformers_["num"].named_steps["imp"]
sc = pre.named_transformers_["num"].named_steps["sc"]
Xt = clean(train_s)[NUM]
print("4) median from train:", np.allclose(imp.statistics_, Xt.median().values))
print("   mean from train:", np.allclose(sc.mean_, Xt.fillna(Xt.median()).mean().values))

print("Part 1 data preparation finished")
