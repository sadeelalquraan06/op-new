"""Scalability experiment for grouped GA (uniform crossover), binary PSO and SA.

For every requested training-set fraction the three algorithms run with the
SAME settings that were used in the main comparison (lambda = 0.05, 41 feature
groups, Random Forest with 50 trees, population/particles 30, 30 generations or
iterations, SA with 900 iterations). Only the size of the training set changes;
the validation set is always the full validation split.

Usage from the project root:
    python src/scalability_experiments.py                       # 10%, 25%, 50%
    python src/scalability_experiments.py --fractions 0.1 0.25 0.5 1.0
    python src/scalability_experiments.py --algorithms ga       # one algorithm only
    python src/scalability_experiments.py --summary-only        # rebuild CSV/plot

Notes
  * Runs that already have a result JSON are skipped, so the script can be
    stopped and started again (useful on Colab). Use --force to rerun.
  * Runtime = optimization loop only (random initialisation, search, final
    bookkeeping). Data loading, the train subsampling and the all-features
    baseline are NOT timed. The boundary is identical for the three algorithms.
  * The random-number calls follow the original scripts, so at fraction 1.0 the
    results should reproduce the original seed-42 runs (same selected groups).
  * Only the training and validation splits are used; test splits are untouched.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

# ---------------------------------------------------------------------------
# Fixed configuration (identical to the main GA / PSO / SA comparison)
# ---------------------------------------------------------------------------
LAMBDA = 0.05
RF_ESTIMATORS = 50

GA_POPULATION = 30
GA_GENERATIONS = 30
GA_TOURNAMENT = 3
GA_CROSSOVER_RATE = 0.8
GA_MUTATION_RATE = 0.02
GA_ELITE = 2

PSO_PARTICLES = 30
PSO_ITERATIONS = 30
PSO_W_MAX, PSO_W_MIN = 0.9, 0.4
PSO_C1 = PSO_C2 = 1.5
PSO_V_MAX = 4.0

SA_ITERATIONS = 900
SA_T_START, SA_T_END = 1.0, 0.001

ALGORITHMS = ("ga", "pso", "sa")
ALGO_LABEL = {"ga": "GA (uniform)", "pso": "PSO", "sa": "SA"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.10, 0.25, 0.50],
                   help="Training-set fractions to run (default: 0.10 0.25 0.50).")
    p.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=list(ALGORITHMS))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output-dir", type=Path, default=ROOT / "results" / "part2" / "scalability")
    p.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "splits")
    p.add_argument("--force", action="store_true", help="Rerun even if a result already exists.")
    p.add_argument("--summary-only", action="store_true", help="Only rebuild the summary CSV and plot.")
    # Budget overrides are meant for quick smoke tests only.
    p.add_argument("--generations", type=int, default=GA_GENERATIONS)
    p.add_argument("--iterations", type=int, default=PSO_ITERATIONS,
                   help="PSO iterations.")
    p.add_argument("--sa-iterations", type=int, default=SA_ITERATIONS)
    p.add_argument("--rf-estimators", type=int, default=RF_ESTIMATORS)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Data and feature groups
# ---------------------------------------------------------------------------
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
    names = list(groups.keys())
    indices = [np.asarray(groups[n], dtype=int) for n in names]
    assert len(names) == 41, f"Expected 41 groups, found {len(names)}"
    assert sum(len(i) for i in indices) == len(feature_names)
    return names, indices


class Problem:
    """Fitness = Macro-F1 - lambda * (selected groups / 41), with caching."""

    def __init__(self, X_train, y_train, X_val, y_val, group_indices, seed, rf_estimators):
        self.X_train, self.y_train = X_train, y_train
        self.X_val, self.y_val = X_val, y_val
        self.group_indices = group_indices
        self.n_groups = len(group_indices)
        self.seed = seed
        self.rf_estimators = rf_estimators
        self.cache = {}
        self.requests = 0

    def columns(self, position):
        chosen = np.flatnonzero(np.asarray(position) == 1)
        return chosen, np.concatenate([self.group_indices[i] for i in chosen])

    def evaluate(self, position):
        self.requests += 1
        key = tuple(int(v) for v in position)
        if key in self.cache:
            return self.cache[key]
        chosen, cols = self.columns(position)
        if len(chosen) == 0:
            return -1.0, 0.0
        model = RandomForestClassifier(n_estimators=self.rf_estimators,
                                       random_state=self.seed, n_jobs=-1)
        model.fit(self.X_train[:, cols], self.y_train)
        pred = model.predict(self.X_val[:, cols])
        f1 = f1_score(self.y_val, pred, average="macro", zero_division=0)
        fitness = f1 - LAMBDA * len(chosen) / self.n_groups
        self.cache[key] = (float(fitness), float(f1))
        return self.cache[key]


# ---------------------------------------------------------------------------
# The three optimisers (same logic and RNG order as the original scripts)
# ---------------------------------------------------------------------------
def run_ga(problem, seed, generations):
    rng = np.random.default_rng(seed)
    n = problem.n_groups
    pop = rng.integers(0, 2, size=(GA_POPULATION, n), dtype=np.int8)
    for chrom in pop:
        if chrom.sum() == 0:
            chrom[int(rng.integers(0, n))] = 1
    fit = np.asarray([problem.evaluate(c)[0] for c in pop])
    best_i = int(np.argmax(fit))
    best_chrom, best_fit = pop[best_i].copy(), float(fit[best_i])
    history = [{"step": 1, "best_fitness": best_fit, "step_type": "generation"}]

    for gen in range(2, generations + 1):
        parents = []
        for _ in range(GA_POPULATION):
            comp = rng.choice(GA_POPULATION, size=GA_TOURNAMENT, replace=False)
            parents.append(pop[comp[int(np.argmax(fit[comp]))]].copy())
        parents = np.asarray(parents, dtype=np.int8)

        offspring = []
        for i in range(0, GA_POPULATION, 2):
            p1, p2 = parents[i], parents[i + 1]
            if rng.random() < GA_CROSSOVER_RATE:
                mask = rng.random(n) < 0.5
                c1, c2 = np.where(mask, p1, p2), np.where(mask, p2, p1)
                c1, c2 = c1.astype(np.int8), c2.astype(np.int8)
            else:
                c1, c2 = p1.copy(), p2.copy()
            offspring.extend((c1, c2))
        offspring = np.asarray(offspring, dtype=np.int8)

        for child in offspring:
            m = rng.random(n) < GA_MUTATION_RATE
            child[m] = 1 - child[m]
            if child.sum() == 0:
                child[int(rng.integers(0, n))] = 1

        new_fit = np.asarray([problem.evaluate(c)[0] for c in offspring])
        elite = np.argsort(fit)[-GA_ELITE:]
        worst = np.argsort(new_fit)[:GA_ELITE]
        offspring[worst] = pop[elite].copy()
        new_fit[worst] = fit[elite].copy()

        gi = int(np.argmax(new_fit))
        if float(new_fit[gi]) > best_fit:
            best_fit, best_chrom = float(new_fit[gi]), offspring[gi].copy()
        history.append({"step": gen, "best_fitness": best_fit, "step_type": "generation"})
        pop, fit = offspring.copy(), new_fit.copy()
    return best_chrom, history


def run_pso(problem, seed, iterations):
    rng = np.random.default_rng(seed)
    n = problem.n_groups
    pos = rng.integers(0, 2, size=(PSO_PARTICLES, n))
    for i in range(PSO_PARTICLES):
        if pos[i].sum() == 0:
            pos[i, rng.integers(0, n)] = 1
    vel = rng.uniform(-1, 1, size=(PSO_PARTICLES, n))
    pbest_pos = pos.copy()
    pbest_fit = np.full(PSO_PARTICLES, -np.inf)
    gbest_pos, gbest_fit = None, -np.inf
    for i in range(PSO_PARTICLES):
        f, _ = problem.evaluate(pos[i])
        pbest_fit[i] = f
        if f > gbest_fit:
            gbest_fit, gbest_pos = f, pos[i].copy()
    history = [{"step": 1, "best_fitness": float(gbest_fit), "step_type": "iteration"}]

    for it in range(2, iterations + 1):
        w = PSO_W_MAX - (PSO_W_MAX - PSO_W_MIN) * (it - 2) / max(iterations - 1, 1)
        for i in range(PSO_PARTICLES):
            r1, r2 = rng.random(n), rng.random(n)
            vel[i] = (w * vel[i] + PSO_C1 * r1 * (pbest_pos[i] - pos[i])
                      + PSO_C2 * r2 * (gbest_pos - pos[i]))
            vel[i] = np.clip(vel[i], -PSO_V_MAX, PSO_V_MAX)
            prob = 1.0 / (1.0 + np.exp(-np.clip(vel[i], -50, 50)))
            pos[i] = (rng.random(n) < prob).astype(int)
            if pos[i].sum() == 0:
                pos[i, rng.integers(0, n)] = 1
            f, _ = problem.evaluate(pos[i])
            if f > pbest_fit[i]:
                pbest_fit[i], pbest_pos[i] = f, pos[i].copy()
            if f > gbest_fit:
                gbest_fit, gbest_pos = f, pos[i].copy()
        history.append({"step": it, "best_fitness": float(gbest_fit), "step_type": "iteration"})
    return gbest_pos, history


def run_sa(problem, seed, iterations):
    rng = np.random.default_rng(seed)
    n = problem.n_groups
    cur = rng.integers(0, 2, size=n)
    if cur.sum() == 0:
        cur[rng.integers(0, n)] = 1
    cur_fit, _ = problem.evaluate(cur)
    best, best_fit = cur.copy(), cur_fit
    history = []
    for it in range(1, iterations + 1):
        progress = (it - 1) / max(iterations - 1, 1)
        temp = SA_T_START * (SA_T_END / SA_T_START) ** progress
        nb = cur.copy()
        flip = rng.integers(0, n)
        nb[flip] = 1 - nb[flip]
        if nb.sum() == 0:
            nb[flip] = 1
        nb_fit, _ = problem.evaluate(nb)
        delta = nb_fit - cur_fit
        if delta > 0:
            accept = True
        else:
            accept = rng.random() < np.exp(np.clip(delta / max(temp, 1e-12), -700, 0))
        if accept:
            cur, cur_fit = nb.copy(), nb_fit
        if cur_fit > best_fit:
            best, best_fit = cur.copy(), cur_fit
        history.append({"step": it, "best_fitness": float(best_fit), "step_type": "iteration"})
    return best, history


# ---------------------------------------------------------------------------
# One run, summary and plot
# ---------------------------------------------------------------------------
def fraction_label(fraction):
    return f"frac_{int(round(fraction * 100)):03d}"


def run_one(algo, fraction, args, data, group_names, group_indices):
    out_dir = args.output_dir / algo / fraction_label(fraction)
    result_path = out_dir / "result.json"
    if result_path.exists() and not args.force:
        print(f"[skip] {ALGO_LABEL[algo]} @ {fraction:.0%}: result already exists")
        return

    X_train, y_train, X_val, y_val = data
    if fraction < 1.0:
        X_sub, _, y_sub, _ = train_test_split(
            X_train, y_train, train_size=fraction, stratify=y_train, random_state=args.seed)
    else:
        X_sub, y_sub = X_train, y_train

    problem = Problem(X_sub, y_sub, X_val, y_val, group_indices, args.seed, args.rf_estimators)

    base = RandomForestClassifier(n_estimators=args.rf_estimators, random_state=args.seed, n_jobs=-1)
    base.fit(X_sub, y_sub)
    baseline_f1 = f1_score(y_val, base.predict(X_val), average="macro", zero_division=0)

    print(f"[run ] {ALGO_LABEL[algo]} @ {fraction:.0%} | train rows = {len(y_sub)} | seed = {args.seed}")
    start = time.perf_counter()
    if algo == "ga":
        best, history = run_ga(problem, args.seed, args.generations)
    elif algo == "pso":
        best, history = run_pso(problem, args.seed, args.iterations)
    else:
        best, history = run_sa(problem, args.seed, args.sa_iterations)
    runtime = time.perf_counter() - start

    best_fit, best_f1 = problem.evaluate(best)  # cached, not retrained
    chosen, cols = problem.columns(best)
    unique = len(problem.cache)
    result = {
        "algorithm": ALGO_LABEL[algo],
        "fraction": fraction,
        "train_rows": int(len(y_sub)),
        "validation_rows": int(len(y_val)),
        "seed": args.seed,
        "runtime_seconds": float(runtime),
        "runtime_per_unique_evaluation_seconds": float(runtime / max(unique, 1)),
        "unique_evaluations": int(unique),
        "evaluation_requests": int(problem.requests),
        "best_macro_f1": float(best_f1),
        "best_fitness": float(best_fit),
        "baseline_all_features_macro_f1": float(baseline_f1),
        "selected_group_count": int(len(chosen)),
        "selected_encoded_count": int(len(cols)),
        "selected_group_names": [group_names[i] for i in chosen],
        "selected_group_indices": [int(i) for i in chosen],
        "config": {
            "lambda": LAMBDA, "rf_estimators": args.rf_estimators,
            "generations": args.generations, "iterations_pso": args.iterations,
            "iterations_sa": args.sa_iterations,
        },
        "timing_scope": "optimization loop only; excludes data loading, subsampling and the all-features baseline",
        "history": history,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"[done] {ALGO_LABEL[algo]} @ {fraction:.0%}: F1={best_f1:.4f}, groups={len(chosen)}, "
          f"time={runtime:.1f}s, unique evals={unique}")


def build_summary(output_dir):
    import csv
    rows = []
    for path in sorted(output_dir.glob("*/frac_*/result.json")):
        with open(path, encoding="utf-8") as f:
            r = json.load(f)
        rows.append({k: r[k] for k in (
            "algorithm", "fraction", "train_rows", "seed", "runtime_seconds",
            "runtime_per_unique_evaluation_seconds", "unique_evaluations",
            "best_macro_f1", "best_fitness", "baseline_all_features_macro_f1",
            "selected_group_count", "selected_encoded_count")})
    if not rows:
        print("No results found - nothing to summarise.")
        return
    rows.sort(key=lambda r: (r["algorithm"], r["fraction"]))
    csv_path = output_dir / "scalability_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Summary saved: {csv_path}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed - skipping the plot.")
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for label in sorted({r["algorithm"] for r in rows}):
        sel = [r for r in rows if r["algorithm"] == label]
        x = [r["train_rows"] for r in sel]
        axes[0].plot(x, [r["runtime_seconds"] / 60 for r in sel], marker="o", label=label)
        axes[1].plot(x, [r["runtime_per_unique_evaluation_seconds"] for r in sel], marker="o", label=label)
        axes[2].plot(x, [r["best_macro_f1"] for r in sel], marker="o", label=label)
    axes[0].set_ylabel("Total runtime (minutes)")
    axes[1].set_ylabel("Seconds per unique evaluation")
    axes[2].set_ylabel("Best validation Macro-F1")
    for ax in axes:
        ax.set_xlabel("Training rows")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Scalability of GA, PSO and SA with training-set size (seed 42)")
    fig.tight_layout()
    png_path = output_dir / "scalability_plot.png"
    fig.savefig(png_path, dpi=150)
    print(f"Plot saved: {png_path}")


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        data_npz = np.load(args.data_dir / "arrays.npz")
        data = (data_npz["X_train"], data_npz["y_train"], data_npz["X_val"], data_npz["y_val"])
        with open(args.data_dir / "feature_names.json", encoding="utf-8") as f:
            feature_names = json.load(f)
        assert data[0].shape[1] == len(feature_names)
        group_names, group_indices = build_groups(feature_names)
        print(f"Train {data[0].shape}, validation {data[2].shape}, {len(group_names)} feature groups")
        for fraction in sorted(args.fractions):
            for algo in args.algorithms:
                run_one(algo, fraction, args, data, group_names, group_indices)
    build_summary(args.output_dir)


if __name__ == "__main__":
    main()
