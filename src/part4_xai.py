"""Part 4 (Tasks 14-17) - TreeSHAP explanations of the Part 3 PSO-tuned Random Forest.

This file is Part4.ipynb converted to a plain script so it can be run from a clean
clone (no Google Colab / Drive needed). The three notebook cells are the three stages
below; the code inside each stage is the notebook code, with only the Colab/Drive lines
removed and paths taken relative to the repository root.

Usage (from anywhere):
    python src/part4_xai.py teacher   # fit the teacher RF on train+val  -> models/rf_pso_best.joblib
    python src/part4_xai.py shap      # TreeSHAP on the stratified sample -> xai_datasets/shap_stratified/
    python src/part4_xai.py tables    # XAI tables + importance plots     -> xai_datasets/, results/part4/
    python src/part4_xai.py           # all three stages, in order
The shap stage is the slow one (the notebook run reported about 2 hours on Colab).
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
STAGES = sys.argv[1:] or ["teacher", "shap", "tables"]

if "teacher" in STAGES:
    import numpy as np, joblib
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score

    data = np.load("results/part3/selected_data.npz")
    #train on the old
    X = np.concatenate([data["X_train"], data["X_val"]])
    y = np.concatenate([data["y_train"], data["y_val"]])

    model = RandomForestClassifier(
        n_estimators=271, max_depth=30,
        min_samples_split=2, min_samples_leaf=1,
        random_state=42, n_jobs=-1
    )
    model.fit(X, y)
    joblib.dump(model, "models/rf_pso_best.joblib", compress=3)

    #testing if it is the same result in part3
    pred = model.predict(data["X_old_test"])
    print("Accuracy:", accuracy_score(data["y_old_test"], pred))
    print("Macro-F1:", f1_score(data["y_old_test"], pred, average="macro"))

if "shap" in STAGES:
    import os, json, time
    import numpy as np, pandas as pd, joblib, shap
    import multiprocessing as mp

    OUT = "xai_datasets/shap_stratified"
    CHUNK = 1000
    os.makedirs(OUT, exist_ok=True)

    model = joblib.load("models/rf_pso_best.joblib")
    data = np.load("results/part3/selected_data.npz")
    label_map = json.load(open("datasets/splits/label_map.json"))["label_map"]
    names = {number: name for name, number in label_map.items()}

    # Choosing a Stratified Sample
    rng = np.random.default_rng(42)

    plan = {
        "train":    lambda n: round(n * 0.25),
        "val":      lambda n: round(n * 0.25),
        "old_test": lambda n: round(n * 0.10),
        "new":      lambda n: round(n * 0.10),
    }

    parts = []
    for split, how_many in plan.items():
        y = data["y_" + split]
        chosen = []
        for c in np.unique(y):
            rows = np.where(y == c)[0]
            chosen.append(rng.choice(rows, how_many(len(rows)), replace=False))
        chosen = np.sort(np.concatenate(chosen))
        parts.append(pd.DataFrame({"split": split, "row_index": chosen, "label": y[chosen]}))

    meta = pd.concat(parts, ignore_index=True)
    meta["class"] = meta["label"].map(names)
    meta.to_csv(f"{OUT}/sample_index.csv", index=False)
    print(pd.crosstab(meta["class"], meta["split"], margins=True))

    # 2.Calculate SHAP
    X_all = np.concatenate([data["X_" + p["split"].iloc[0]][p["row_index"]] for p in parts])
    X_unique, inverse = np.unique(X_all, axis=0, return_inverse=True)
    n_chunks = int(np.ceil(len(X_unique) / CHUNK))
    print("Sample rows:", len(X_all), "| Unique rows:", len(X_unique), "| Chunks:", n_chunks)

    explainer = shap.TreeExplainer(model)

    test = X_unique[:3]
    check = explainer.expected_value + explainer.shap_values(test, check_additivity=False).sum(axis=1)
    print("SHAP check:", np.allclose(check, model.predict_proba(test), atol=1e-4))

    def explain(rows):
        return explainer.shap_values(rows, check_additivity=False).astype(np.float32)

    path = lambda i: f"{OUT}/part_{i:04d}.npy"
    todo = [i for i in range(n_chunks) if not os.path.exists(path(i))]
    print("Already done:", n_chunks - len(todo), "| Remaining:", len(todo))

    workers = os.cpu_count()
    start = time.time()
    with mp.get_context("fork").Pool(workers) as pool:
        for done, i in enumerate(todo, 1):
            rows = X_unique[i * CHUNK:(i + 1) * CHUNK]
            values = np.concatenate(pool.map(explain, np.array_split(rows, workers)))
            np.save(f"{OUT}/tmp.npy", values)
            os.replace(f"{OUT}/tmp.npy", path(i))
            left = (time.time() - start) / done * (len(todo) - done) / 60
            print(f"chunk {i + 1}/{n_chunks} saved | about {left:.0f} minutes left", flush=True)


    unique_values = np.concatenate([np.load(path(i)) for i in range(n_chunks)])
    shap_all = unique_values[inverse.ravel()]
    np.savez_compressed(f"{OUT}/shap_values.npz", values=shap_all,
                        expected_value=explainer.expected_value)
    print("DONE", shap_all.shape)

if "tables" in STAGES:
    import os, json
    import numpy as np, pandas as pd, joblib, shap
    import matplotlib.pyplot as plt

    IN, OUT, FIG = "xai_datasets/shap_stratified", "xai_datasets", "results/part4"
    os.makedirs(FIG, exist_ok=True)

    model = joblib.load("models/rf_pso_best.joblib")
    data = np.load("results/part3/selected_data.npz")
    drift = np.load("datasets/splits/concept_drift.npz")
    label_map = json.load(open("datasets/splits/label_map.json"))["label_map"]
    names = {number: name for name, number in label_map.items()}
    all_features = json.load(open("datasets/splits/feature_names.json"))
    features = [all_features[i].replace("num__", "") for i in data["selected_indices"]]

    meta = pd.read_csv(f"{IN}/sample_index.csv")
    saved = np.load(f"{IN}/shap_values.npz")
    values, base = saved["values"], saved["expected_value"]   # (records, features, classes)
    in_split = lambda s: (meta["split"] == s).to_numpy()
    splits = ["train", "val", "old_test", "new"]

    X = np.zeros((len(meta), len(features)), dtype=data["X_train"].dtype)
    for s in splits:
        X[in_split(s)] = data["X_" + s][meta.loc[in_split(s), "row_index"]]

    # checking if according to the right example
    proba = model.predict_proba(X)
    print("Alignment check:", np.allclose(base + values.sum(axis=1), proba, atol=1e-3))
    pred = proba.argmax(axis=1)

    # XAI tables
    main = pd.DataFrame(values[np.arange(len(meta)), :, pred], columns=[f"shap_{f}" for f in features])
    full = pd.DataFrame(values.transpose(0, 2, 1).reshape(len(meta), -1),
                        columns=[f"shap_{names[c]}_{f}" for c in range(values.shape[2]) for f in features])

    for s in splits:
        m = in_split(s)
        info = meta.loc[m, ["split", "row_index"]]
        labels = pd.DataFrame({"label": meta.loc[m, "label"].map(names)})
        if s == "new":
            for p in [15, 30, 45]:
                flipped = drift[f"y_flip_{p}"][meta.loc[m, "row_index"]]
                labels[f"label_drift_{p}"] = [names[v] for v in flipped]
        explained = pd.Series([names[c] for c in pred[m]], index=info.index, name="explained_class")
        pd.concat([info, main[m], explained, labels], axis=1).to_csv(f"{OUT}/xai_{s}.csv", index=False)
        pd.concat([info, full[m], labels], axis=1).to_csv(f"{OUT}/xai_{s}_all_classes.csv", index=False)
        print("saved", s, m.sum(), "rows")

    open(f"{OUT}/README.txt", "w").write("""Part 4: XAI (TreeSHAP) on the PSO-tuned Random Forest (fitted on historical train+val).
Stratified sample: 25% of train and val, 10% of old_test and new.
xai_<split>.csv              : SHAP values for the predicted class (see explained_class).
xai_<split>_all_classes.csv  : SHAP values for all 5 known classes (same target for every record, use for Task 18).
Use only the shap_* columns as inputs; 'label' is the target.
label_drift_15/30/45 (new only): concept-drift labels from Part 1.
Reconnaissance (emerging class) appears only in 'new'.
The model saw train and val, so scores on them are optimistic: report on old_test and new.
Compare with the original model on the same rows (split + row_index).
""")

    # the most important features
    importance = pd.DataFrame({s: np.abs(values[in_split(s)]).mean(axis=(0, 2)) for s in splits}, index=features)
    importance["all"] = np.abs(values).mean(axis=(0, 2))
    importance = importance.sort_values("all", ascending=False)
    importance.to_csv(f"{FIG}/feature_importance.csv")
    print(importance.round(4))

    per_class = pd.DataFrame({names[c]: np.abs(values[(meta["label"] == c).to_numpy(), :, c]).mean(axis=0)
                              for c in range(values.shape[2])}, index=features)
    per_class.to_csv(f"{FIG}/importance_per_class.csv")

    # Plotting the visuals
    def save(name):
        plt.tight_layout()
        plt.savefig(f"{FIG}/{name}.png", dpi=200, bbox_inches="tight")
        plt.show()
        plt.close("all")

    importance["all"][::-1].plot.barh(title="Mean |SHAP| (all records)")
    save("importance_overall")

    importance[["old_test", "new"]][::-1].plot.barh(title="Feature importance: old vs new data")
    save("importance_old_vs_new")

    # example of one new attack and the Model predicted it right
    good = np.where(in_split("new") & (meta["label"] != label_map["Normal"]).to_numpy() & (meta["label"].to_numpy() == pred))[0]
    i = good[0] if len(good) else 0
    example = shap.Explanation(values=values[i, :, pred[i]], base_values=base[pred[i]], data=X[i], feature_names=features)
    shap.plots.waterfall(example, max_display=11, show=False)
    plt.title(f"One record, predicted: {names[pred[i]]}")
    save("waterfall_example")

    print("DONE")
