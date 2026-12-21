import numpy as np
import json
import sys
import time
import csv
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score


# =====================================================
# 1. Project Paths and Configuration
# =====================================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "datasets" / "splits"
RESULTS_DIR = PROJECT_DIR / "results" / "part2"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LAMBDA = 0.05
MUTATION_RATE = float(sys.argv[2]) if len(sys.argv) > 2 else 1 / 41

POPULATION_SIZE =30
NUM_GENERATIONS = 30

TOURNAMENT_SIZE = 3
CROSSOVER_RATE = 0.8
ELITE_SIZE = 2

RANDOM_SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42

START_TIME = time.perf_counter()
# =====================================================
# 2. Load Preprocessed Data
# =====================================================

data = np.load(DATA_DIR / "arrays.npz")

X_train = data["X_train"]
y_train = data["y_train"]

X_val = data["X_val"]
y_val = data["y_val"]

with open(DATA_DIR / "feature_names.json", "r") as f:
    feature_names = json.load(f)

N_FEATURES = X_train.shape[1]

assert len(feature_names) == N_FEATURES

assert POPULATION_SIZE % 2 == 0, (
    "Population size must be even for this crossover implementation."
)

assert ELITE_SIZE < POPULATION_SIZE

print("Data loaded successfully!")
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Number of encoded features:", N_FEATURES)
print("Number of feature names:", len(feature_names))
print("Classes:", np.unique(y_train))


# =====================================================
# 3. Group Encoded Features into Original Features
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


# Convert groups into lists for the Genetic Algorithm

group_names = list(groups.keys())

group_indices = [
    np.array(groups[name])
    for name in group_names
]

N_GROUPS = len(group_names)

if not 0.0 <= MUTATION_RATE <= 1.0:
    raise ValueError("MUTATION_RATE must be between 0 and 1.")


# Verify grouping

assert N_GROUPS == 41
assert sum(len(indices) for indices in group_indices) == N_FEATURES

print("\n========== FEATURE GROUPS ==========")

for name, indices in zip(group_names, group_indices):
    print(f"{name}: {len(indices)} columns")

print("\nTotal Original Features:", N_GROUPS)
print("Total Encoded Columns:", N_FEATURES)
print("Grouping checks passed!")


# =====================================================
# 4. Baseline: Random Forest Using All Features
# =====================================================

baseline_model = RandomForestClassifier(
    n_estimators=50,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

baseline_model.fit(X_train, y_train)

baseline_predictions = baseline_model.predict(X_val)

baseline_f1 = f1_score(
    y_val,
    baseline_predictions,
    average="macro",
    zero_division=0
)

print("\n========== BASELINE RESULTS ==========")
print("Number of Features:", N_FEATURES)
print("Baseline Macro-F1:", round(baseline_f1, 4))


# =====================================================
# 5. Fitness Evaluation with Cache
# =====================================================

cache = {}


def evaluate(chromosome, seed=RANDOM_SEED):

    key = (tuple(chromosome), seed)

    if key in cache:
        return cache[key]

    # Find selected groups
    selected_group_indices = np.where(chromosome == 1)[0]

    if len(selected_group_indices) == 0:
        raise ValueError("Chromosome must select at least one group.")

    # Expand selected groups into encoded column indices
    selected_indices = np.concatenate([
        group_indices[i] for i in selected_group_indices
    ])

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=50,
        random_state=seed,
        n_jobs=-1
    )

    model.fit(
        X_train[:, selected_indices],
        y_train
    )

    predictions = model.predict(
        X_val[:, selected_indices]
    )

    f1 = f1_score(
        y_val,
        predictions,
        average="macro",
        zero_division=0
    )

    # Penalize the number of selected original features
    penalty = LAMBDA * (
        len(selected_group_indices) / N_GROUPS
    )

    fitness = f1 - penalty

    cache[key] = (fitness, f1)

    return fitness, f1


# =====================================================
# 6. Create Initial Population
# =====================================================

rng = np.random.default_rng(RANDOM_SEED)

population = rng.integers(
    low=0,
    high=2,
    size=(POPULATION_SIZE, N_GROUPS)
)

# Make sure every chromosome selects at least one group
for chromosome in population:

    if chromosome.sum() == 0:
        chromosome[rng.integers(0, N_GROUPS)] = 1


print("\n========== INITIAL POPULATION ==========")
print("Population Shape:", population.shape)

for i, chromosome in enumerate(population):
    selected = [
        group_names[j]
        for j in range(N_GROUPS)
        if chromosome[j] == 1
    ]

    print(f"\nIndividual {i + 1}")
    print("Chromosome:", "".join(map(str, chromosome)))
    print("Genes:", chromosome.tolist())
    print("Selected Groups:", int(chromosome.sum()))
    print("Selected Feature Names:", selected)


# =====================================================
# 7. Evaluate Initial Population
# =====================================================

fitness_scores = []

print("\n========== INITIAL POPULATION EVALUATION ==========")

for i, chromosome in enumerate(population):

    fitness, f1 = evaluate(chromosome)
    fitness_scores.append(fitness)

    selected_count = int(chromosome.sum())
    penalty = LAMBDA * (selected_count / N_GROUPS)

    print(f"\nIndividual {i + 1}")
    print("Chromosome:", "".join(map(str, chromosome)))
    print("Selected Groups:", selected_count)
    print("Macro-F1:", round(f1, 4))
    print("Penalty:", round(penalty, 4))
    print("Fitness:", round(fitness, 4))

fitness_scores = np.array(fitness_scores)

best_index = np.argmax(fitness_scores)

global_best_chromosome = population[best_index].copy()
global_best_fitness = fitness_scores[best_index]

print("\nBest Initial Chromosome:", best_index + 1)
print("Best Initial Fitness:", round(global_best_fitness, 4))


# =====================================================
# 8. Initialize GA History
# =====================================================

def calculate_mean_hamming_distance(population):
    distances = []

    for i in range(len(population)):
        for j in range(i + 1, len(population)):
            distance = np.sum(population[i] != population[j])
            distances.append(distance)

    return float(np.mean(distances))


history = []

history.append({
    "gen": 1,
    "best": float(fitness_scores.max()),
    "mean": float(fitness_scores.mean()),
    "n_groups": int(
        population[np.argmax(fitness_scores)].sum()
    ),
    "hamming_distance": calculate_mean_hamming_distance(population)
})

print("\nGeneration 1")
print("Best Fitness:", round(global_best_fitness, 4))
print(
    "Selected Groups:",
    int(global_best_chromosome.sum())
)


# =====================================================
# 9. Run Genetic Algorithm
# =====================================================

for generation in range(2, NUM_GENERATIONS + 1):

    # -----------------------------
    # Selection: Tournament
    # -----------------------------

    print(f"\n========== SELECTION: GENERATION {generation} ==========")

    parents = []
    parent_indices = []

    for i in range(POPULATION_SIZE):

        competitors = rng.choice(
            POPULATION_SIZE,
            size=TOURNAMENT_SIZE,
            replace=False
        )

        competitors_fitness = fitness_scores[competitors]
        winner_index = competitors[np.argmax(competitors_fitness)]

        print(f"\nTournament {i + 1}")
        for competitor in competitors:
            print(
                f"Individual {competitor + 1} | "
                f"Fitness: {fitness_scores[competitor]:.4f}"
            )

        print("Winner: Individual", winner_index + 1)

        parents.append(population[winner_index].copy())
        parent_indices.append(winner_index)

    parents = np.array(parents)

    print("\nSelected Parents:")
    for i, parent in enumerate(parents):
        print(
            f"Parent {i + 1} (Individual {parent_indices[i] + 1}): "
            f"{''.join(map(str, parent))}"
        )

    # -----------------------------
    # Crossover: Single Point
    # -----------------------------

    print(f"\n========== CROSSOVER: GENERATION {generation} ==========")

    offspring = []

    for i in range(0, POPULATION_SIZE, 2):

        parent1 = parents[i]
        parent2 = parents[i + 1]

        print(f"\nParent Pair {i // 2 + 1}")
        print("Parent 1:", ''.join(map(str, parent1)))
        print("Parent 2:", ''.join(map(str, parent2)))

        if rng.random() < CROSSOVER_RATE:

            point = rng.integers(1, N_GROUPS)

            child1 = np.concatenate([parent1[:point], parent2[point:]])
            child2 = np.concatenate([parent2[:point], parent1[point:]])

            print("Crossover Applied: YES")
            print("Crossover Point:", point)
            print("Child 1 composition: Parent 1 before cut + Parent 2 after cut")
            print("Child 2 composition: Parent 2 before cut + Parent 1 after cut")

        else:

            child1 = parent1.copy()
            child2 = parent2.copy()

            print("Crossover Applied: NO")
            print("Children are copies of their respective parents.")

        print("Child 1:", ''.join(map(str, child1)))
        print("Child 2:", ''.join(map(str, child2)))

        offspring.append(child1)
        offspring.append(child2)

    offspring = np.array(offspring)

    # -----------------------------
    # Mutation
    # -----------------------------

    print(f"\n========== MUTATION: GENERATION {generation} ==========")
    print(f"Mutation probability per gene: {MUTATION_RATE:.5f}")

    for i, child in enumerate(offspring):

        before = child.copy()
        mutation_mask = rng.random(N_GROUPS) < MUTATION_RATE
        mutated_indices = np.where(mutation_mask)[0]

        child[mutation_mask] = 1 - child[mutation_mask]

        forced_index = None
        if child.sum() == 0:
            forced_index = rng.integers(0, N_GROUPS)
            child[forced_index] = 1

        print(f"\nChild {i + 1}")
        print("Before Mutation:", ''.join(map(str, before)))

        if len(mutated_indices) == 0:
            print("Mutation: No genes changed.")
        else:
            print("Mutation changes:")
            for gene_index in mutated_indices:
                print(
                    f"Gene {gene_index + 1}: "
                    f"{before[gene_index]} -> {child[gene_index]}"
                )

        if forced_index is not None:
            print(
                "Empty chromosome correction: "
                f"Gene {forced_index + 1} changed to 1"
            )

        print("After Mutation:", ''.join(map(str, child)))

    # -----------------------------
    # Evaluate Offspring
    # -----------------------------

    print(f"\n========== OFFSPRING EVALUATION: GENERATION {generation} ==========")

    new_fitness_scores = []

    for i, chromosome in enumerate(offspring):
        fitness, f1 = evaluate(chromosome)
        new_fitness_scores.append(fitness)
        print(
            f"Child {i + 1} | Selected Groups: {int(chromosome.sum())} | "
            f"Macro-F1: {f1:.4f} | Fitness: {fitness:.4f}"
        )

    new_fitness_scores = np.array(new_fitness_scores)

    # -----------------------------
    # Elitism: Keep Best 2 from Previous Population
    # -----------------------------

    print(f"\n========== ELITISM: GENERATION {generation} ==========")

    elite_indices = np.argsort(fitness_scores)[-ELITE_SIZE:]
    elites = population[elite_indices].copy()
    elite_fitness = fitness_scores[elite_indices].copy()

    worst_indices = np.argsort(new_fitness_scores)[:ELITE_SIZE]

    print("Best individuals carried forward:")
    for index, elite in zip(elite_indices, elites):
        print(
            f"Previous Individual {index + 1} | "
            f"Fitness: {fitness_scores[index]:.4f} | "
            f"Chromosome: {''.join(map(str, elite))}"
        )

    print("Replacing offspring positions:", (worst_indices + 1).tolist())

    offspring[worst_indices] = elites
    new_fitness_scores[worst_indices] = elite_fitness

    # -----------------------------
    # Display New Generation
    # -----------------------------

    print(f"\n========== NEW GENERATION {generation} ==========")

    for i, chromosome in enumerate(offspring):
        print(
            f"Individual {i + 1} | "
            f"Fitness: {new_fitness_scores[i]:.4f} | "
            f"Genes: {''.join(map(str, chromosome))} | "
            f"Selected Groups: {int(chromosome.sum())}"
        )

    # -----------------------------
    # Update Global Best
    # -----------------------------

    generation_best_index = np.argmax(new_fitness_scores)
    generation_best_fitness = new_fitness_scores[generation_best_index]

    if generation_best_fitness > global_best_fitness:
        global_best_fitness = generation_best_fitness
        global_best_chromosome = offspring[generation_best_index].copy()

    # -----------------------------
    # Record Generation History
    # -----------------------------

    history.append({
        "gen": generation,
        "best": float(new_fitness_scores.max()),
        "mean": float(new_fitness_scores.mean()),
        "n_groups": int(offspring[generation_best_index].sum()),
        "hamming_distance": calculate_mean_hamming_distance(offspring)
    })

    # -----------------------------
    # Move to Next Generation
    # -----------------------------

    population = offspring.copy()
    fitness_scores = new_fitness_scores.copy()

    print(f"\nGeneration {generation} Summary")
    print("Best Fitness:", round(generation_best_fitness, 4))
    print("Selected Groups:", int(offspring[generation_best_index].sum()))
    print("Global Best Fitness:", round(global_best_fitness, 4))


# 10. Final Result
# =====================================================

selected_group_indices = np.where(
    global_best_chromosome == 1
)[0]

# Get selected original feature names
selected_group_names = [
    group_names[index]
    for index in selected_group_indices
]

# Expand selected groups into encoded column indices
selected_indices = np.concatenate([
    group_indices[index]
    for index in selected_group_indices
])

# Get encoded feature names
best_feature_names = [
    feature_names[index]
    for index in selected_indices
]

# Re-evaluate the final global-best chromosome so the exact Macro-F1 and
# fitness values are available for the JSON output. The evaluation uses only
# X_train/y_train and X_val/y_val; the final test set is not used here.
final_fitness, final_f1 = evaluate(global_best_chromosome)


print("\n========== FINAL RESULT ==========")

print("Global Best Macro-F1:", round(final_f1, 4))
print("Global Best Fitness:", round(final_fitness, 4))

print("Selected Original Features:", len(selected_group_names))

print("Selected Encoded Columns:", len(selected_indices))

print("\nSelected Original Feature Groups:")

for name in selected_group_names:
    print(name)

print("\nSelected Encoded Columns:")

for name in best_feature_names:
    print(name)


# =====================================================
# 11. Create Output Directory
# =====================================================

SEED_RESULTS_DIR = (
    PROJECT_DIR
    / "results"
    / "part2"
    / "fresh_experiments"
    / "mutation_hamming"
    / f"mutation_{MUTATION_RATE:.5f}"
    / f"seed_{RANDOM_SEED}"
)

SEED_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

print("Saving results for seed:", RANDOM_SEED)
print("Output directory:", SEED_RESULTS_DIR)


# =====================================================
# 12. Save GA Results to JSON
# =====================================================

runtime_seconds = time.perf_counter() - START_TIME
runtime_minutes = runtime_seconds / 60.0

# Save generation-by-generation convergence history.
convergence_path = SEED_RESULTS_DIR / "convergence.csv"
with open(convergence_path, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=["gen", "best", "mean", "n_groups", "hamming_distance"])
    writer.writeheader()
    writer.writerows(history)

# Append one measured runtime/result row to the experiment-wide log.
mutation_root = PROJECT_DIR / "results" / "part2" / "fresh_experiments" / "mutation_hamming"
mutation_root.mkdir(parents=True, exist_ok=True)
runtime_log_path = mutation_root / "mutation_hamming_runtime_log.csv"
runtime_fields = [
    "mutation_rate", "seed", "baseline_macro_f1", "best_macro_f1",
    "best_fitness", "selected_group_count", "runtime_seconds",
    "runtime_minutes", "output_directory"
]
write_header = not runtime_log_path.exists() or runtime_log_path.stat().st_size == 0
with open(runtime_log_path, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=runtime_fields)
    if write_header:
        writer.writeheader()
    writer.writerow({
        "mutation_rate": MUTATION_RATE,
        "seed": RANDOM_SEED,
        "baseline_macro_f1": float(baseline_f1),
        "best_macro_f1": float(final_f1),
        "best_fitness": float(final_fitness),
        "selected_group_count": int(len(selected_group_names)),
        "runtime_seconds": round(runtime_seconds, 4),
        "runtime_minutes": round(runtime_minutes, 4),
        "output_directory": str(SEED_RESULTS_DIR.relative_to(PROJECT_DIR))
    })

print(f"Runtime: {runtime_seconds:.2f} seconds ({runtime_minutes:.2f} minutes)")
print("Convergence CSV:", convergence_path)
print("Runtime log:", runtime_log_path)

ga_results = {

    "selected_group_indices": selected_group_indices.tolist(),

    "selected_group_names": selected_group_names,

    "selected_encoded_indices": selected_indices.tolist(),

    "selected_encoded_names": best_feature_names,

    "baseline_macro_f1": float(baseline_f1),

    "best_macro_f1": float(final_f1),

    "best_fitness": float(final_fitness),

    "selected_group_count": int(len(selected_group_names)),

    "original_group_count": int(N_GROUPS),

    "selected_encoded_column_count": int(len(selected_indices)),

    "original_encoded_column_count": int(N_FEATURES),

    "ga_config": {
        "population_size": POPULATION_SIZE,
        "generations": NUM_GENERATIONS,
        "tournament_size": TOURNAMENT_SIZE,
        "crossover_rate": CROSSOVER_RATE,
        "mutation_rate": MUTATION_RATE,
        "elite_size": ELITE_SIZE,
        "lambda": LAMBDA,
        "random_seed": RANDOM_SEED,
        "classifier": "RandomForestClassifier",
        "n_estimators": 50,
        "evaluation_metric": "Macro-F1",
        "chromosome_length": N_GROUPS,
        "selection_unit": "Original feature groups"
    },

    "runtime_seconds": float(runtime_seconds),
    "runtime_minutes": float(runtime_minutes),
    "history": history
}

with open(SEED_RESULTS_DIR / "ga_result.json", "w") as f:

    json.dump(
        ga_results,
        f,
        indent=4,
        ensure_ascii=False
    )


# =====================================================
# 13. Save Selected Feature Dataset
# =====================================================

X_train_selected = X_train[:, selected_indices]
X_val_selected = X_val[:, selected_indices]

np.savez_compressed(
    SEED_RESULTS_DIR / "selected_data.npz",

    X_train=X_train_selected,
    y_train=y_train,

    X_val=X_val_selected,
    y_val=y_val,

    selected_indices=selected_indices,
    selected_group_indices=selected_group_indices
)


# =====================================================
# 14. Saving Summary
# =====================================================

print("\n========== SAVING COMPLETED ==========")

print("Results saved in:", SEED_RESULTS_DIR)
print("GA results: ga_result.json")
print("Selected dataset: selected_data.npz")
print("Convergence history: convergence.csv")
print("Runtime log: mutation_hamming_runtime_log.csv")
print(f"Mutation rate: {MUTATION_RATE:.5f}")
print(f"Runtime: {runtime_seconds:.2f} seconds")

print("\nSelected Original Groups:", len(selected_group_names))
print("Selected Encoded Columns:", len(selected_indices))

print("\nSelected Training Shape:", X_train_selected.shape)
print("Selected Validation Shape:", X_val_selected.shape)

print("\nGA execution completed successfully!")
