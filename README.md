# Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI

Group project for *Optimization Theory and Algorithms for AI* (Dr. Ahmed Bataineh).
Dataset: **UNSW-NB15** (network intrusion detection).

## 1. What the project does

A Random Forest intrusion detector is trained on an *old* capture period and then
evaluated on a *new* period where the data has changed. The project

1. measures the shift (Part 1),
2. selects a small feature subset with GA, PSO and SA (Part 2),
3. tunes and evaluates the classifier under covariate shift P(X), label shift P(Y),
   concept drift P(Y|X) and an emerging class, and compares GD, SGD and Newton-CG (Part 3),
4. explains the model with TreeSHAP (Part 4),
5. retrains on the SHAP attributions and tests whether this helps (Part 5),
6. summarizes everything in the final report (Part 6, report only).

Classes: 5 known (Normal, Generic, Exploits, Fuzzers, DoS) plus **Reconnaissance** as the
emerging class that only appears in the new period. Four rare classes (Analysis, Backdoors,
Shellcode, Worms; 6,691 records) are excluded.

## 2. Repository layout

```text
src/            all scripts (run from the repository root)
datasets/splits/   preprocessed arrays and label maps produced by Part 1 (committed)
results/part1..part5/   result tables, JSON files and figures per part (committed)
models/         saved models and the Part 1 preprocessor
xai_datasets/   Part 4 SHAP tables (see xai_datasets/README.txt)
reports/        reports (see the note in section 6)
requirements.txt
Part4.ipynb     original Part 4 notebook (the script src/part4_xai.py is its plain-script version)
```

## 3. Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for the Part 5 runs. Use them: with other
scikit-learn versions some numbers (for example the MLP in Task 8 and the PSO tuning in
Part 5) change slightly.

Every command below is run **from the repository root**.

## 4. What is already in the repository

The preprocessed data (`datasets/splits/`), the final feature selection
(`results/part3/selected_data.npz`, `selected_final.json`) and all result files are committed.
So **Parts 2 to 5 can be reproduced without the raw data**, and the heavy runs do not need to be
repeated to read the results. Only Part 1 needs the raw UNSW-NB15 CSV files, which are not in
the repository (place them in `datasets/raw/`).

Run times below are approximate and taken from the stored runtimes. Steps marked **heavy** take
from one hour to several hours; their outputs are already committed.

## 5. Running each part

### Part 1: data preparation and shift analysis (Tasks 1 to 5)

```bash
python src/part1_data_prep.py      # needs datasets/raw/ (not in the repo)
python src/evaluate_baseline.py    # Random Forest baseline on all 192 encoded features
```

Outputs: `datasets/splits/`, `models/preprocessor.joblib`, `results/part1/` (KS statistics,
label shift). The baseline Macro-F1 is 0.7468 ± 0.0021 (5 seeds). `part1_data_prep.py` creates
`src/config.py` only if it does not exist, so the Part 2 settings in that file are kept.

### Part 2: feature selection with GA, PSO and SA (Tasks 6 and 7)

Features are grouped into 41 original-feature groups (the encoded columns of one original
feature move together). Fitness = Macro-F1 minus lambda × (selected groups / 41).

```bash
python src/grouped_ga_uniform.py                       # GA, uniform crossover (heavy)
python src/grouped_pso_30_30.py --seed 42              # PSO, 30 particles x 30 iterations (heavy)
python src/grouped_sa_30_30.py --seed 42               # SA, 900 iterations (heavy)
python src/grouped_ga_crossover_experiment.py          # GA tuning experiments (heavy)
python src/grouped_ga_lambda_experiment.py
python src/grouped_ga_mutation_experiment.py           # also records Hamming-distance diversity
python src/aggregate_lambda_mutation_results.py
python src/prepare_convergence_histories.py            # then:
python src/analyze_convergence.py
python src/evaluate_feature_sets.py                    # feature-set comparison
python src/evaluate_candidate_sets.py                  # candidate subsets, 5 classifier seeds
python src/scalability_experiments.py                  # optional (heavy)
python src/prepare_final_selection.py                  # writes results/part3/selected_data.npz
```

Final subset used by Parts 3 to 5: **GA-Consensus-11** (features chosen in at least 2 of 3 GA
runs): sbytes, dbytes, sttl, sloss, dloss, ct_srv_dst, Spkts, swin, smeansz, Djit, dmeansz.
Seeds used in the main comparison: 7, 21, 42. GA, PSO and SA and the tuning experiments each
run for hours in total; use the committed results in `results/part2/` instead of re-running.

`evaluate_ga_seed42.py`, `evaluate_pso_seed42.py`, `evaluate_sa_seed42.py` and
`evaluate_uniform_seed42.py` evaluate the saved seed-42 subsets on the test splits.

### Part 3: classifiers, shift scenarios, GD/SGD/Newton-CG (Tasks 8 to 13)

All scripts read `results/part3/selected_data.npz`.

```bash
python src/compare_models_task8.py                     # Task 8, model comparison
python src/optimize_rf_ga.py 7                         # Task 9, seed as argument (7, 21, 42)
python src/optimize_rf_pso.py 7                        #   each run takes about 1 to 2 minutes
python src/optimize_rf_sa.py 7
python src/compare_optimizers_task9.py
python src/compare_stability_task9.py
python src/evaluate_task9_best_models.py
python src/analyze_overfitting_task9.py
python src/plot_convergence_task9.py
python src/evaluate_task11_old_test.py                 # Task 11
python src/evaluate_task11_label_distribution.py
python src/evaluate_task11_shift_scenarios.py
python src/evaluate_task11_shift_decomposition.py
python src/evaluate_task11_unknown_detection.py
python src/evaluate_task11_updated_classifier.py
python src/evaluate_task11_updated_baselines.py
python src/compare_gd_sgd_newton_task12.py             # Task 12
python src/task13_gradient_settings.py                 # Task 13
python src/plot_task13_results.py
```

`optimize_rf_*_depthfix.py` are re-runs with the `max_depth` option order fixed; they write to
`results/part3/task9_depth_fix/` and were used only as a check (differences in mean Macro-F1 are
at most 0.002). The reported Task 9 numbers come from the original scripts.

### Part 4: TreeSHAP explanations (Tasks 14 to 17)

```bash
python src/part4_xai.py teacher    # teacher RF on train+val
python src/part4_xai.py shap       # TreeSHAP on the stratified sample (heavy, about 2 hours)
python src/part4_xai.py tables     # XAI tables and importance plots
# or all three stages: python src/part4_xai.py
```

Outputs: `xai_datasets/`, `results/part4/`. The tables cover a stratified sample of 67,532
records (25% of train and val, 10% of old_test and new), because exact TreeSHAP on all 541,390
records would take about 18 hours. The instructor accepted the sample.

### Part 5: retraining on XAI features (Tasks 18 to 21)

Run in this order:

```bash
python src/part5_generate_val_shap_clean.py   # SHAP for validation from a train-only teacher
python src/part5_task18_retrain.py            # Task 18
python src/part5_task19_pso_optimize.py       # Task 19, PSO tuning
python src/part5_task20_evaluate.py           # Task 20, evaluation
python src/part5_plots.py                     # Task 21, figures
```

Result tables are in `results/part5/` and the report is `reports/Part5_Tasks18-21_Report.md`.

## 6. Reports

The submitted report is the final document handed in with the project. Older report files in
`reports/` were written before the final feature subset and the later fixes, so some of their
numbers and wording are outdated. Use the result files in `results/` as the source of truth.

## 7. Main results (validation or old test unless stated)

| Item | Result |
|---|---|
| Baseline RF, 192 encoded features (Part 1) | Macro-F1 0.7468 ± 0.0021 |
| Final subset GA-Consensus-11 (Part 2) | validation Macro-F1 0.7799 ± 0.0014 (all 41 features: 0.7466) |
| Tuned RF, mean of GA/PSO/SA (Part 3) | validation Macro-F1 0.781 to 0.785 |
| Old test, tuned RF | Macro-F1 0.741 |
| New period, no adaptation | Macro-F1 0.658 |
| Unknown-class detection | recall 0.73, precision 0.12 |
| Most important feature (Part 4) | sttl, about 49% of mean abs SHAP |

## 8. Known limitations

- DoS is the weakest class (F1 about 0.30 on old test).
- GA received much more tuning than PSO and SA, so the optimizer comparison is not fully equal.
- The three optimizers in Task 9 used different numbers of unique evaluations.
- SHAP tables cover a stratified sample, not every record.
- Heavy optimizer and SHAP runs were not repeated for the final submission; the committed
  results are the reported ones.
- Some values (for example the Task 8 MLP) can differ slightly on other platforms.

## 9. Team

Part 1: Samira Aldamen. Part 2: Lana. Part 3: Sadeel Alquraan. Part 4: Abdulrahman Najeeb.
Part 5: abdalaziiz192006 (GitHub). Part 6: final report.
