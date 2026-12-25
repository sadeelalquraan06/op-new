"""Task 9 re-run with max_depth ordered [5, ..., 40, None] (None = unlimited depth last).
Outputs go to results/part3/task9_depth_fix/ so the original Task 9 results are untouched."""
import json
import sys
import time
import numpy as np
import pandas as pd
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "results" / "part3"
OUTPUT_DIR = PROJECT_DIR / "results" / "part3" / "task9_depth_fix"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 42
data = np.load(DATA_DIR / "selected_data.npz")

X_train, y_train = data["X_train"], data["y_train"]
X_val, y_val = data["X_val"], data["y_val"]

POPULATION_SIZE = 8
GENERATIONS = 8
ELITE_SIZE = 1
MUTATION_RATE = 0.2

rng = np.random.default_rng(SEED)

LOWER = np.array([50, 0, 2, 1])
UPPER = np.array([300, 6, 20, 10])

DEPTH_OPTIONS = [5, 10, 15, 20, 30, 40, None]  # None (unlimited depth) LAST so the integer index is ordered by depth

cache = {}
history = []

def decode(individual):
    return {
        "n_estimators": int(individual[0]),
        "max_depth": DEPTH_OPTIONS[int(individual[1])],
        "min_samples_split": int(individual[2]),
        "min_samples_leaf": int(individual[3])
    }

def evaluate(individual):
    params = decode(individual)
    key = tuple(str(params[k]) for k in params)

    if key in cache:
        return cache[key]

    model = RandomForestClassifier(
        **params,
        random_state=SEED,
        n_jobs=-1
    )

    start = time.time()
    model.fit(X_train, y_train)
    predictions = model.predict(X_val)
    runtime = time.time() - start

    macro_f1 = f1_score(
        y_val, predictions,
        average="macro",
        zero_division=0
    )

    objective = 1 - macro_f1
    cache[key] = (objective, macro_f1, runtime)
    return cache[key]

def tournament_selection(population, scores, k=3):
    candidates = rng.choice(
        len(population), size=k, replace=False
    )
    winner = min(candidates, key=lambda i: scores[i])
    return population[winner].copy()

def crossover(parent1, parent2):
    mask = rng.random(len(parent1)) < 0.5
    return np.where(mask, parent1, parent2)

def mutate(individual):
    child = individual.copy()
    for gene in range(len(child)):
        if rng.random() < MUTATION_RATE:
            child[gene] = rng.integers(
                LOWER[gene], UPPER[gene] + 1
            )
    return child

population = np.array([
    rng.integers(LOWER, UPPER + 1)
    for _ in range(POPULATION_SIZE)
])

print("Starting GA Hyperparameter Optimization")
print("Seed:", SEED)
print("Training shape:", X_train.shape)
print("Validation shape:", X_val.shape)
print("Population:", POPULATION_SIZE)
print("Generations:", GENERATIONS)

best_individual = None
best_objective = float("inf")
best_f1 = 0.0

for generation in range(GENERATIONS):
    scores = []
    print(f"\n========== Generation {generation + 1} ==========")

    for i, individual in enumerate(population):
        objective, macro_f1, runtime = evaluate(individual)
        scores.append(objective)
        params = decode(individual)

        history.append({
            "Generation": generation + 1,
            "Individual": i + 1,
            "Objective": objective,
            "Macro_F1": macro_f1,
            "Runtime_Seconds": runtime,
            **params
        })

        if objective < best_objective:
            best_objective = objective
            best_f1 = macro_f1
            best_individual = individual.copy()

        print(
            f"Individual {i + 1}: "
            f"Macro-F1={macro_f1:.5f}, "
            f"Objective={objective:.5f}"
        )

    print("Best Macro-F1 so far:", round(best_f1, 5))

    ranked = np.argsort(scores)
    new_population = [
        population[i].copy()
        for i in ranked[:ELITE_SIZE]
    ]

    while len(new_population) < POPULATION_SIZE:
        parent1 = tournament_selection(population, scores)
        parent2 = tournament_selection(population, scores)
        child = mutate(crossover(parent1, parent2))
        new_population.append(child)

    population = np.array(new_population)

best_params = decode(best_individual)

history_file = OUTPUT_DIR / f"task9_ga_seed{SEED}_history.csv"
best_file = OUTPUT_DIR / f"task9_ga_seed{SEED}_best.json"

pd.DataFrame(history).to_csv(history_file, index=False)

result = {
    "algorithm": "Genetic Algorithm",
    "objective": "1 - validation_macro_f1",
    "best_objective": float(best_objective),
    "best_validation_macro_f1": float(best_f1),
    "best_hyperparameters": best_params,
    "population_size": POPULATION_SIZE,
    "generations": GENERATIONS,
    "total_candidate_evaluations": len(history),
    "unique_evaluations": len(cache),
    "random_seed": SEED
}

with open(best_file, "w", encoding="utf-8") as f:
    json.dump(result, f, indent=4)

print("\n========== BEST GA RESULT ==========")
print(json.dumps(result, indent=4))
print("\nSaved:", history_file)
print("Saved:", best_file)
