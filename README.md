# Optimization Algorithms for Data Distribution Shifts and Emerging Classes

## Project Overview

This project investigates how optimization algorithms can support
machine-learning adaptation under data distribution shifts and emerging
classes. The work focuses on evaluating feature-selection strategies and
comparing optimization methods using the UNSW-NB15 intrusion-detection
dataset.

The project considers changes in the data distribution, including:

-   **Covariate shift**: changes in the feature distribution, (P(X)).
-   **Label distribution shift**: changes in the class distribution,
    (P(Y)).
-   **Concept drift**: changes in the relationship between features and
    labels, (P(Y `\mid `{=tex}X)).
-   **Emerging classes**: classes that are absent during training but
    appear during evaluation.

## Dataset and Preprocessing

The experiments use the **UNSW-NB15** dataset.

The Part 1 preprocessing pipeline handles numerical and categorical
features. Numerical features are imputed and standardized, while
categorical features are imputed and one-hot encoded. Therefore, feature
values used in the experiments are **standardized/encoded outputs of the
Part 1 preprocessor**, not raw CSV values.

The selected feature indices and their ordering must remain consistent
when applying a feature-selection result to evaluation datasets.

## Optimization Methods

The Part 2 experiments include the following methods:

-   **Grouped Genetic Algorithm (Grouped GA)** for feature-group
    selection.
-   **Particle Swarm Optimization (PSO)**.
-   **Simulated Annealing (SA)**.

The GA experiments investigate configuration choices such as crossover,
mutation, and the regularization parameter lambda. Experiments use
multiple random seeds to examine consistency across runs.

## Experimental Analysis

The experiments include:

-   Convergence analysis across random seeds.
-   Comparison of lambda settings.
-   Comparison of mutation rates.
-   Mutation experiments using Hamming Distance.
-   Evaluation of GA, PSO, and SA.
-   Feature-set evaluation and baseline comparisons.

### Selected experiment summaries

The following values are the mean Macro-F1 results from the recorded
three-run summaries:

  Experiment                                    Setting   Mean Macro-F1   Standard deviation
  -------------------------- -------------------------- --------------- --------------------
  Lambda comparison            (`\lambda `{=tex}= 0.05)         0.78537              0.00090
  Mutation-rate comparison         Mutation rate = 0.02         0.78568              0.00058

These are results from separate experiment groups. They should not be
interpreted as a jointly tested configuration.

## Results and Visualizations

Convergence plots and experiment comparison figures are stored under:

``` text
results/part2/fresh_experiments/
```

The visualization set includes:

-   `all_lambda_convergence.png`
-   `ga_singlepoint_convergence.png`
-   `ga_uniform_convergence.png`
-   `lambda_0.05_convergence.png`
-   `pso_convergence.png`
-   `sa_convergence.png`
-   `mutation_macro_f1.png`
-   `mutation_runtime.png`

Additional experiment outputs include JSON result files, convergence CSV
files, runtime logs, and analysis summaries. Large intermediate `.npz`
files are not required for the basic presentation of results and may be
kept outside the repository unless needed for reproducibility.

## Repository Structure

The repository is organized around source code and experiment outputs.
The structure below is a guide; update it to match the files actually
committed:

``` text
.
├── src/
│   ├── grouped_ga_*.py
│   ├── grouped_pso_*.py
│   ├── grouped_sa_*.py
│   ├── evaluate_*.py
│   └── analysis and utility scripts
└── results/
    └── part2/
        └── fresh_experiments/
            ├── convergence/
            ├── mutation/
            ├── mutation_hamming/
            ├── lambda/
            └── analysis/
```

## Running the Experiments

The exact command depends on the selected experiment script and its
configuration. From the repository root, run the relevant Python script,
for example:

``` powershell
python src/grouped_ga_improved.py
```

Check the configuration and input-data paths in the selected script
before running it. Some scripts may depend on preprocessing outputs
generated in Part 1.

## Reproducibility Notes

-   Record the random seed used for each run.
-   Keep the preprocessing pipeline consistent between training,
    validation, and testing.
-   Apply selected encoded feature indices in the same order used during
    model training and validation.
-   Report per-class metrics, including recall, in addition to aggregate
    metrics when evaluating classification performance.
-   Clearly distinguish Macro-F1 from the GA fitness value when
    interpreting convergence plots.

## Notes

This README describes the project and the experiment groups currently
identified. Add exact installation requirements, complete run commands,
final evaluation tables, and citations to the relevant result files once
the repository contents and final experiment set have been confirmed.
