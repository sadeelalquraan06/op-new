"""Grouped Genetic Algorithm crossover comparison.

Usage from the project root:
    python .\\src\\grouped_ga_crossover_experiment.py single_point 7
    python .\\src\\grouped_ga_crossover_experiment.py two_point 7
    python .\\src\\grouped_ga_crossover_experiment.py uniform 7

Each run writes to results/part2/crossover_experiments/<type>/seed_<seed>/.
Only the training and validation splits are used; test splits are untouched.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# ---------------------------------------------------------------------
# Fixed experimental configuration (held constant across crossover types)
# ---------------------------------------------------------------------
LAMBDA = 0.05
POPULATION_SIZE = 30
NUM_GENERATIONS = 30
TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8
MUTATION_RATE = 0.02
ELITE_SIZE = 2
N_ESTIMATORS = 50


def parse_args():
    parser = argparse.ArgumentParser(description="Compare grouped-GA crossover operators.")
    parser.add_argument("crossover_type", choices=["single_point", "two_point", "uniform"])
    parser.add_argument("seed", type=int, choices=[7, 21, 42])
    return parser.parse_args()


def make_children(parent1, parent2, crossover_type, rng):
    """Return two children using the requested crossover operator."""
    n_genes = len(parent1)

    if crossover_type == "single_point":
        point = int(rng.integers(1, n_genes))
        child1 = np.concatenate((parent1[:point], parent2[point:]))
        child2 = np.concatenate((parent2[:point], parent1[point:]))

    elif crossover_type == "two_point":
        # Two distinct internal cut points; exchange the segment between them.
        points = np.sort(rng.choice(np.arange(1, n_genes), size=2, replace=False))
        left, right = int(points[0]), int(points[1])
        child1 = parent1.copy()
        child2 = parent2.copy()
        child1[left:right] = parent2[left:right]
        child2[left:right] = parent1[left:right]

    elif crossover_type == "uniform":
        # Each gene independently comes from either parent.
        mask = rng.random(n_genes) < 0.5
        child1 = np.where(mask, parent1, parent2)
        child2 = np.where(mask, parent2, parent1)

    else:  # guarded by argparse, retained for safe reuse
        raise ValueError(f"Unsupported crossover type: {crossover_type}")

    return child1.astype(np.int8), child2.astype(np.int8)


def main():
    args = parse_args()
    crossover_type = args.crossover_type
    random_seed = args.seed

    start_time = time.perf_counter()
    project_dir = Path(__file__).resolve().parents[1]
    data_dir = project_dir / "datasets" / "splits"

    data = np.load(data_dir / "arrays.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    with open(data_dir / "feature_names.json", "r", encoding="utf-8") as file:
        feature_names = json.load(file)

    n_features = X_train.shape[1]
    if len(feature_names) != n_features:
        raise ValueError("feature_names.json does not match the encoded feature count.")
    if POPULATION_SIZE % 2 != 0:
        raise ValueError("Population size must be even.")
    if not 0 < ELITE_SIZE < POPULATION_SIZE:
        raise ValueError("ELITE_SIZE must be between 1 and POPULATION_SIZE - 1.")

    # Group encoded columns into the same 41 original feature groups as the main GA.
    groups = {}
    for index, name in enumerate(feature_names):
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
        groups.setdefault(group_name, []).append(index)

    group_names = list(groups.keys())
    group_indices = [np.asarray(groups[name], dtype=int) for name in group_names]
    n_groups = len(group_names)

    if n_groups != 41:
        raise AssertionError(f"Expected 41 original feature groups, found {n_groups}.")
    if sum(len(indices) for indices in group_indices) != n_features:
        raise AssertionError("Feature grouping did not account for every encoded column.")

    rng = np.random.default_rng(random_seed)
    cache = {}
    evaluation_count = 0

    # Baseline: all encoded features.
    baseline_model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        random_state=random_seed,
        n_jobs=-1,
    )
    baseline_model.fit(X_train, y_train)
    baseline_predictions = baseline_model.predict(X_val)
    baseline_f1 = f1_score(y_val, baseline_predictions, average="macro", zero_division=0)

    def evaluate(chromosome):
        nonlocal evaluation_count
        key = tuple(int(value) for value in chromosome)
        if key in cache:
            return cache[key]

        selected_group_ids = np.flatnonzero(chromosome == 1)
        if len(selected_group_ids) == 0:
            raise ValueError("Chromosome must select at least one feature group.")

        selected_column_ids = np.concatenate([group_indices[i] for i in selected_group_ids])
        model = RandomForestClassifier(
            n_estimators=N_ESTIMATORS,
            random_state=random_seed,
            n_jobs=-1,
        )
        model.fit(X_train[:, selected_column_ids], y_train)
        predictions = model.predict(X_val[:, selected_column_ids])
        macro_f1 = f1_score(y_val, predictions, average="macro", zero_division=0)
        penalty = LAMBDA * (len(selected_group_ids) / n_groups)
        fitness = macro_f1 - penalty

        evaluation_count += 1
        cache[key] = (float(fitness), float(macro_f1))
        return cache[key]

    # Initial population (same RNG initialization protocol for each operator/seed).
    population = rng.integers(0, 2, size=(POPULATION_SIZE, n_groups), dtype=np.int8)
    for chromosome in population:
        if chromosome.sum() == 0:
            chromosome[int(rng.integers(0, n_groups))] = 1

    fitness_scores = np.asarray([evaluate(chromosome)[0] for chromosome in population])
    best_index = int(np.argmax(fitness_scores))
    global_best_chromosome = population[best_index].copy()
    global_best_fitness = float(fitness_scores[best_index])

    history = [{
        "gen": 1,
        "best": float(fitness_scores.max()),
        "mean": float(fitness_scores.mean()),
        "n_groups": int(population[int(np.argmax(fitness_scores))].sum()),
    }]

    # Main GA loop.
    for generation in range(2, NUM_GENERATIONS + 1):
        parents = []
        for _ in range(POPULATION_SIZE):
            competitors = rng.choice(POPULATION_SIZE, size=TOURNAMENT_SIZE, replace=False)
            winner = competitors[int(np.argmax(fitness_scores[competitors]))]
            parents.append(population[winner].copy())
        parents = np.asarray(parents, dtype=np.int8)

        offspring = []
        for i in range(0, POPULATION_SIZE, 2):
            parent1, parent2 = parents[i], parents[i + 1]
            if rng.random() < CROSSOVER_RATE:
                child1, child2 = make_children(parent1, parent2, crossover_type, rng)
            else:
                child1, child2 = parent1.copy(), parent2.copy()
            offspring.extend((child1, child2))
        offspring = np.asarray(offspring, dtype=np.int8)

        # Bit-flip mutation, with a safeguard against empty chromosomes.
        for child in offspring:
            mutation_mask = rng.random(n_groups) < MUTATION_RATE
            child[mutation_mask] = 1 - child[mutation_mask]
            if child.sum() == 0:
                child[int(rng.integers(0, n_groups))] = 1

        new_fitness_scores = np.asarray([evaluate(chromosome)[0] for chromosome in offspring])

        # Preserve the best ELITE_SIZE members of the previous generation.
        elite_indices = np.argsort(fitness_scores)[-ELITE_SIZE:]
        worst_indices = np.argsort(new_fitness_scores)[:ELITE_SIZE]
        offspring[worst_indices] = population[elite_indices].copy()
        new_fitness_scores[worst_indices] = fitness_scores[elite_indices].copy()

        generation_best_index = int(np.argmax(new_fitness_scores))
        generation_best_fitness = float(new_fitness_scores[generation_best_index])
        if generation_best_fitness > global_best_fitness:
            global_best_fitness = generation_best_fitness
            global_best_chromosome = offspring[generation_best_index].copy()

        history.append({
            "gen": generation,
            "best": float(new_fitness_scores.max()),
            "mean": float(new_fitness_scores.mean()),
            "n_groups": int(offspring[generation_best_index].sum()),
        })

        population = offspring.copy()
        fitness_scores = new_fitness_scores.copy()

        print(
            f"[{crossover_type} | seed {random_seed}] Generation {generation}/{NUM_GENERATIONS} "
            f"best fitness={generation_best_fitness:.5f}, "
            f"global best={global_best_fitness:.5f}"
        )

    selected_group_indices = np.flatnonzero(global_best_chromosome == 1)
    selected_group_names = [group_names[index] for index in selected_group_indices]
    selected_indices = np.concatenate([group_indices[index] for index in selected_group_indices])
    best_feature_names = [feature_names[index] for index in selected_indices]
    final_fitness, final_f1 = evaluate(global_best_chromosome)

    elapsed_seconds = time.perf_counter() - start_time

    results_dir = (
        project_dir / "results" / "part2" / "crossover_experiments"
        / crossover_type / f"seed_{random_seed}"
    )
    results_dir.mkdir(parents=True, exist_ok=True)

    ga_results = {
        "crossover_type": crossover_type,
        "selected_group_indices": selected_group_indices.tolist(),
        "selected_group_names": selected_group_names,
        "selected_encoded_indices": selected_indices.tolist(),
        "selected_encoded_names": best_feature_names,
        "baseline_macro_f1": float(baseline_f1),
        "best_macro_f1": float(final_f1),
        "best_fitness": float(final_fitness),
        "selected_group_count": int(len(selected_group_names)),
        "original_group_count": int(n_groups),
        "selected_encoded_column_count": int(len(selected_indices)),
        "original_encoded_column_count": int(n_features),
        "evaluation_count_unique": int(evaluation_count),
        "runtime_seconds": float(elapsed_seconds),
        "ga_config": {
            "population_size": POPULATION_SIZE,
            "generations": NUM_GENERATIONS,
            "tournament_size": TOURNAMENT_SIZE,
            "crossover_rate": CROSSOVER_RATE,
            "crossover_type": crossover_type,
            "mutation_rate": MUTATION_RATE,
            "elite_size": ELITE_SIZE,
            "lambda": LAMBDA,
            "random_seed": random_seed,
            "classifier": "RandomForestClassifier",
            "n_estimators": N_ESTIMATORS,
            "evaluation_metric": "Macro-F1",
            "chromosome_length": n_groups,
            "selection_unit": "Original feature groups",
        },
        "history": history,
    }

    with open(results_dir / "ga_result.json", "w", encoding="utf-8") as file:
        json.dump(ga_results, file, indent=4, ensure_ascii=False)

    np.savez_compressed(
        results_dir / "selected_data.npz",
        X_train=X_train[:, selected_indices],
        y_train=y_train,
        X_val=X_val[:, selected_indices],
        y_val=y_val,
        selected_indices=selected_indices,
        selected_group_indices=selected_group_indices,
    )

    # Separate lightweight runtime record for easy aggregation later.
    with open(results_dir / "runtime.json", "w", encoding="utf-8") as file:
        json.dump({
            "crossover_type": crossover_type,
            "seed": random_seed,
            "runtime_seconds": float(elapsed_seconds),
            "evaluation_count_unique": int(evaluation_count),
        }, file, indent=4)

    print("\n========== RUN COMPLETED ==========")
    print(f"Crossover: {crossover_type}")
    print(f"Seed: {random_seed}")
    print(f"Baseline Macro-F1: {baseline_f1:.5f}")
    print(f"Best Macro-F1: {final_f1:.5f}")
    print(f"Best Fitness: {final_fitness:.5f}")
    print(f"Selected groups: {len(selected_group_names)}/{n_groups}")
    print(f"Selected encoded columns: {len(selected_indices)}/{n_features}")
    print(f"Unique evaluations: {evaluation_count}")
    print(f"Runtime: {elapsed_seconds:.2f} seconds")
    print(f"Saved to: {results_dir}")


if __name__ == "__main__":
    main()
