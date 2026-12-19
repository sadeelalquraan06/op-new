SEED = 42
RAW_DIR = "datasets/raw"
INTERIM_DIR = "datasets/interim"
SPLITS_DIR = "datasets/splits"
TIME_COL = "Stime"
LABEL_COL = "attack_cat"

# =====================================================
# Part 2 - Genetic Algorithm Configuration
# =====================================================

GA_SEED = SEED

GA_POPULATION_SIZE = 30
GA_NUM_GENERATIONS = 30
GA_TOURNAMENT_SIZE = 3

GA_CROSSOVER_RATE = 0.8
GA_ELITE_SIZE = 2

# Actual mutation rate = GA_MUTATION_FACTOR / chromosome_length
GA_MUTATION_FACTOR = 2

GA_PATIENCE = 7
GA_MIN_IMPROVEMENT = 1e-4

# Part 2 - Fitness Model Configuration
RF_N_ESTIMATORS = 50
RF_CLASS_WEIGHT = "balanced_subsample"
