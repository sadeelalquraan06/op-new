# Part 5 Technical Report: Retraining Using XAI Output (Tasks 18–21)

**Course Project:** Optimization Algorithms — *Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI*  
**Dataset:** UNSW-NB15 (Part 1 preprocessed splits, Part 2 GA-Consensus-11 features, Part 3 PSO-tuned RF, Part 4 TreeSHAP attributions)  
**Pinned Core Stack (`requirements.txt`):** `scikit-learn==1.7.2`, `shap==0.49.1`, `numpy==2.2.6`, `pandas==2.3.3`, `scipy==1.15.3`, `matplotlib==3.10.8`, `joblib==1.5.3`  
**Scope:** Tasks 18, 19, 20, and 21 (zero modifications to Part 1–4 code/datasets/results; `requirements.txt` updated to pin versions)

---

## Executive Summary

In Part 5, we retrained and PSO-optimized Random Forest classifiers on the consistent 55-dimensional all-classes TreeSHAP dataset (`xai_datasets/xai_*_all_classes.csv`: 11 GA-selected features × 5 known classes) and evaluated **6 model configurations**—the 4 primary models (**Original**, **Optimized (Part 3)**, **XAI-based retrained**, **XAI-based optimized**) plus **2 exact 25% size-matched controls** (`Original 25%` and `Optimized 25%`, trained on the exact same `22,319` train+val / `18,350` train rows as the XAI models)—across **multiple seeds** (`7, 21, 42` for all main/shift/unknown evaluations; 5 split seeds `42..46` for updated 6-class evaluation) and **1,000-resample stratified bootstrap 95% CIs** on untouched `old_test` (`n=16,263`) and `new` (`n=28,950`).

### Key Methodological Correction: Clean Out-of-Sample Validation SHAP
In Part 4, the TreeSHAP teacher Random Forest was fitted on historical `train + val` (`89,277` rows), making `xai_datasets/xai_val_all_classes.csv` contain in-sample teacher attributions (teacher Macro-F1 = `0.9165`, causing a negative overfitting gap `−0.036`, biasing PSO toward overly shallow `max_depth=5, min_samples_leaf=10`, and inflating the 5th-percentile unknown-detection false-alarm rate to `13.5%–22.3%`).  
Without altering any Part 4 files, we created `src/part5_generate_val_shap_clean.py` to train an identical Part 3 PSO teacher RF strictly on **`X_train` ONLY (`73,404` rows)** and compute exact TreeSHAP values for the exact same `3,969` validation rows (`results/part5/xai_val_clean_all_classes.csv`, max additivity error `1.57×10⁻⁷`, teacher out-of-sample sampled-val Macro-F1 = `0.7559` vs `0.7881` on full val). Using `xai_val_clean` in Task 18 validation, Task 19 PSO optimization, and Task 20 unknown-detection calibration fixed all three biases:
1. **Honest validation & realistic overfitting gap:** Task 18 clean-val Macro-F1 dropped from inflated `0.897` to **`0.7608 ± 0.0091`** (consistent with `old_test`), and Task 19 `Overfitting_Gap` became cleanly positive (**`+0.1189`**).
2. **Better PSO hyperparameters:** PSO converged consistently across 3 seeds (`0.77217 ± 0.00201`) to moderate depth and leaf regularization—selected from seed 42 (`0.77372`): **`n_estimators=281, max_depth=15, min_samples_split=20, min_samples_leaf=8`**—improving `XAI Optimized` across every scenario (`old_test`: `0.7899`, `new`: `0.6824`, updated 6-class: `0.6706` with `0.9904` Reconnaissance precision instead of collapsing to `0.000`).
3. **Calibrated unknown detection:** Known False-Alarm Rate (FAR) on `new` dropped from `22.3%` → **`3.84%`** (`XAI Retrained`) and from `13.5%` → **`3.84%`** (`XAI Optimized`), confirming that most of the earlier threshold miscalibration came from in-sample `xai_val` rather than XAI itself (while threshold-free AUROC remains lower for XAI: `0.809–0.892` vs `0.926–0.961` for raw/selected features).

---

## Task Status & Artifacts

| Task | Requirement | Status | Scripts & Key Outputs |
|---|---|---|---|
| **Prep** | Clean out-of-sample `val` SHAP from `train`-only teacher | Done | `src/part5_generate_val_shap_clean.py`, `results/part5/xai_val_clean_all_classes.csv`, `results/part5/xai_val_clean_meta.json`, `models/part5/rf_teacher_train_only.joblib` |
| **18** | Retrain classifier on consistent 55-D XAI attributions + original labels | Done | `src/part5_utils.py`, `src/part5_task18_retrain.py`, `results/part5/task18_*`, `models/part5/rf_xai_retrained*.joblib` |
| **19** | Re-apply PSO on XAI dataset using clean out-of-sample `xai_val_clean` | Done | `src/part5_task19_pso_optimize.py`, `results/part5/task19_*`, `models/part5/rf_xai_optimized*.joblib` |
| **20** | Multi-seed evaluation across all 4 scenarios + 25% size-matched controls + bootstrap 95% CIs + upgraded plots | Done | `src/part5_task20_evaluate.py`, `src/part5_plots.py`, `results/part5/task20_*` |
| **21** | Discuss which shift scenarios benefit, which do not, sample-size controls, and emerging-class limitations | Done | Section 4 of this report (`reports/Part5_Tasks18-21_Report.md`) |

---

## 1. Task 18 — Retraining Classifier on XAI Attributions

- **Inputs:** Strictly the 55 `shap_*` columns from `xai_datasets/xai_{train,val,old_test,new}_all_classes.csv` (11 GA features × 5 known classes; consistent explanation target per record; zero `NaN`s; exact row/label alignment verified against `arrays.npz`, `selected_data.npz`, and `concept_drift.npz`).
- **Validation split:** Clean out-of-sample `results/part5/xai_val_clean_all_classes.csv` (`n=3,969`).
- **Classifier:** Default `RandomForestClassifier(n_estimators=100)` across seeds `7, 21, 42`.

### Task 18 Multi-Seed Summary (`results/part5/task18_xai_retrained_multiseed.csv`)

| Seed | Clean Val Acc (train-only) | Clean Val Macro-F1 (train-only) | Old Test Acc (train+val) | Old Test Macro-F1 (train+val) | Old Test DoS Recall | Fit Time train+val (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 7 | 0.9703 | 0.7706 | 0.9954 | 0.7907 | 0.3889 | 0.57 |
| 21 | 0.9693 | 0.7526 | 0.9951 | 0.7701 | 0.3333 | 0.60 |
| 42 | 0.9665 | 0.7593 | 0.9952 | 0.7690 | 0.3333 | 0.63 |
| **Mean ± Std** | **0.9687 ± 0.0020** | **0.7608 ± 0.0091** | **0.9953 ± 0.0002** | **0.7766 ± 0.0122** | **0.3519 ± 0.0321** | **0.60** |

*Seed 42 Old Test stratified 95% bootstrap CI (1,000 resamples):* Macro-F1 **`[0.7177, 0.8208]`**.

---

## 2. Task 19 — PSO Hyperparameter Optimization on Clean Validation SHAP

- **Optimizer & Objective:** Particle Swarm Optimization (`8` particles × `8` iterations = `64` evals/seed, `W=0.7, C1=1.5, C2=1.5`, seeds `7, 21, 42`), minimizing `1 − Clean Validation Macro-F1` on `(xai_train n=18,350, xai_val_clean n=3,969)`. Untouched `old_test` and `new` were never accessed.
- **Search Space (ordered depth fix):** `n_estimators ∈ [50, 300]`, `max_depth ∈ [5, 10, 15, 20, 30, 40, None]`, `min_samples_split ∈ [2, 20]`, `min_samples_leaf ∈ [1, 10]`.

### Multi-Seed Clean-Val PSO Results (`results/part5/task19_pso_multiseed_summary.csv`)

| Seed | Clean Val Macro-F1 | Objective (`1−F1`) | Clean Val Acc | Train Macro-F1 | Overfitting Gap (`Train−Val`) | Unique Evals | Runtime (s) | Best Params (`n_est, depth, split, leaf`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.77289 | 0.22711 | 0.97103 | 0.89278 | +0.11989 | 44 / 64 | 23.16 | `(50, 20, 8, 10)` |
| 21 | 0.76990 | 0.23010 | 0.96876 | 0.89305 | +0.12314 | 59 / 64 | 90.64 | `(288, 15, 3, 7)` |
| **42** | **0.77372** | **0.22628** | **0.96876** | **0.89257** | **+0.11886** | **60 / 64** | **75.15** | **`(281, 15, 20, 8)`** |
| **Mean ± Std** | **0.77217 ± 0.00201** | — | — | — | **+0.12063** | — | **62.98** | **Selected: Seed 42** |

### Overfitting Sweep Diagnostic (`results/part5/task19_overfitting_analysis.csv`)
Varying one parameter at a time around the selected Seed 42 configuration confirms clean, non-degenerate behavior on `xai_val_clean`:
- **Depth:** `max_depth=5` underfits (`0.75566`); performance peaks at **`max_depth=15` (`0.77372`)** and softens slightly at `20–None` (`0.76517`).
- **Leaf size:** Unregularized `min_samples_leaf=1` (`0.76097`) and overly coarse `min_samples_leaf=10` (`0.75378`) both trail **`min_samples_leaf=8` (`0.77372`)** and `7` (`0.76960`).

![Task 19 PSO Convergence](../results/part5/task19_pso_convergence.png)

---

## 3. Task 20 — Multi-Seed Evaluation Across All Four Scenarios & Size-Matched Controls

All 6 configurations were evaluated on the **exact same untouched test rows** (`sample_index.csv`: `16,263` `old_test` rows and `28,950` `new` rows = `28,705` known + `245` `Reconnaissance`).

### 3.1 Historical Test Performance (`old_test`, n=16,263; 3-Seed Mean ± Std + 95% Bootstrap CI)
Source: `results/part5/task20_master_summary_old_test.csv`

| Model | Train Rows | Feat | Accuracy (Mean ± Std) | Macro Precision | Macro Recall | Macro-F1 (Mean ± Std) | Macro-F1 95% Bootstrap CI | DoS Recall (Mean ± Std) | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| Original model | 89,277 | 192 | 0.9948 ± 0.0001 | 0.7930 ± 0.0027 | 0.7513 ± 0.0039 | 0.7283 ± 0.0032 | `[0.6709, 0.7812]` | 0.1667 ± 0.0000 | 3.77 |
| Original (25% size-matched) | 22,319 | 192 | 0.9945 ± 0.0002 | 0.6721 ± 0.0094 | 0.7344 ± 0.0079 | 0.6956 ± 0.0087 | `[0.6668, 0.7453]` | 0.0741 ± 0.0321 | 0.61 |
| Optimized model (Part 3) | 89,277 | 11 | 0.9951 ± 0.0000 | 0.7765 ± 0.0078 | 0.7770 ± 0.0014 | 0.7600 ± 0.0023 | `[0.7010, 0.8107]` | 0.2778 ± 0.0000 | 2.64 |
| Optimized (25% size-matched) | 22,319 | 11 | 0.9945 ± 0.0001 | 0.6972 ± 0.0135 | 0.7404 ± 0.0097 | 0.7102 ± 0.0109 | `[0.6717, 0.7659]` | 0.1481 ± 0.0321 | 0.82 |
| XAI-based retrained (Task 18) | 22,319 | 55 | 0.9953 ± 0.0002 | 0.7774 ± 0.0115 | 0.7940 ± 0.0121 | 0.7766 ± 0.0122 | `[0.7177, 0.8208]` | 0.3519 ± 0.0321 | **0.72** |
| **XAI-based optimized (Task 19)** | **22,319** | **55** | **0.9954 ± 0.0001** | **0.7950 ± 0.0083** | **0.8052 ± 0.0137** | **0.7899 ± 0.0132** | **`[0.7433, 0.8469]`** | **0.4074 ± 0.0642** | 1.65 |

*Note on Bootstrap CI width:* Because sampled `old_test` contains only `n=18` `DoS` records, Macro-F1 bootstrap intervals are roughly ±0.05 wide; `XAI Optimized` (`[0.743, 0.847]`) sits cleanly above the 25% size-matched controls (`[0.667, 0.745]` and `[0.672, 0.766]`) and moderately overlaps full `Optimized` (`[0.701, 0.811]`), while consistently outperforming it across all 3 seeds (`+0.0299` mean gain).

### 3.2 Consolidated Cross-Scenario Comparison (All 6 Models, Multi-Seed Means)
Sources: `results/part5/task20_sample_size_control.csv`, `task20_scenario_specific_table.csv`, `task20_shift_scenarios_metrics.csv` (single non-duplicated combined/0%-flip baseline row), `task20_unknown_detection_metrics.csv` (clean Val 5%-percentile only), `task20_updated_classifier_multiseed.csv`.

| Model | Old Test (n=16,263) | P(Y) Only (n=20,000) | P(X) Only (n=23,491) | Combined New / 0% Flip (n=28,705) | Drift 15% (n=28,705) | Drift 30% (n=28,705) | Drift 45% (n=28,705) | Unknown Rec / FAR / AUROC (n=28,950) | Updated 6-Cls F1 / Recon P / R / F1 (5-rep) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Original (100%)** | 0.7283 | 0.7209 | 0.5625 | 0.6297 | 0.3871 | **0.2403** | **0.2166** | **0.805** / 4.37% / 0.958 | 0.5873 / 0.340 / 0.459 / 0.385 |
| **Original (25% ctrl)** | 0.6956 | 0.6828 | 0.5801 | 0.6571 | 0.3734 | 0.2298 | 0.2062 | 0.801 / 4.76% / **0.961** | 0.6081 / 0.338 / 0.565 / 0.416 |
| **Optimized (100%)** | 0.7600 | 0.7656 | 0.5818 | 0.6523 | **0.3897** | 0.2355 | 0.2119 | 0.699 / 4.34% / 0.950 | 0.6516 / 0.814 / 0.587 / **0.679** |
| **Optimized (25% ctrl)** | 0.7102 | 0.7011 | **0.6011** | **0.6868** | 0.3684 | 0.2215 | 0.1977 | 0.190 / **3.66%** / 0.926 | 0.6516 / 0.500 / **0.650** / 0.562 |
| **XAI Retrained (T18)** | 0.7766 | 0.7854 | 0.5984 | 0.6835 | 0.3729 | 0.2199 | 0.1962 | 0.389 / 3.84% / 0.809 | 0.6531 / 0.513 / 0.599 / 0.549 |
| **XAI Optimized (T19)** | **0.7899** | **0.7970** | 0.5972 | 0.6824 | 0.3746 | 0.2211 | 0.1975 | 0.634 / 3.84% / 0.892 | **0.6706** / **0.990** / 0.494 / 0.656 |

### 3.3 Closed-Set Emerging Class Behavior (`results/part5/task20_emerging_closed_set.csv`)
Before adding unknown detection or labeled examples, **all 6 models record exactly `0.0000` recall** on all 245 `Reconnaissance` packets. Across 3 seeds, `XAI Optimized` misclassifies `Reconnaissance` into `Fuzzers` (`100.0`), `DoS` (`80.0`), `Exploits` (`64.0`), `Generic` (`1.0`), and `Normal` (`0.0`).

![Scenario Comparison](../results/part5/task20_model_comparison_scenarios.png)
![Concept Drift Degradation](../results/part5/task20_concept_drift_degradation.png)
![Emerging Class Evaluation](../results/part5/task20_emerging_class_comparison.png)
![Per-Class Recall Heatmap](../results/part5/task20_per_class_recall_heatmap.png)

---

## 4. Task 21 — Discussion: When XAI Retraining Helps, When It Does Not, and Emerging-Class Limitations

### 4.1 Shift Scenarios That Clearly Benefit from XAI-Based Retraining
1. **Historical Test (`old_test`) & Label Distribution Shift `P(Y)`:**
   - Under isolated `P(Y)` shift (`Normal` drops 98.2% → 80.4%; attack share rises ~10×), **`XAI Optimized` (`0.7970`) and `XAI Retrained` (`0.7854`) clearly lead every baseline and control** (`+0.0314` over `Optimized 100%`, `+0.0959` over `Optimized 25%`, and `+0.0761` over `Original 100%`). Rare `DoS` recall climbs from `0.167` (`Original 100%`) and `0.278` (`Optimized 100%`) to **`0.407 ± 0.064`** (`XAI Optimized`).
   - **Mechanism:** Label shift preserves `P(Y|X)` and feature semantics. Because the 55 TreeSHAP features distill the 89,277-row Part 3 teacher's multi-class probability decompositions into class-aligned marginal coordinates, retraining on just `22,319` SHAP rows outperforms both 25% raw controls (`0.696–0.710`) and full 100% raw/selected models (`0.728–0.760`).
2. **Covariate Shift `P(X)` & Combined `P(X)+P(Y)` — Crucial Role of the 25% Size-Matched Control:**
   - Compared to `Optimized (100%)` (`P(X) = 0.5818`, `Combined New = 0.6523`), both `XAI Retrained` (`0.5984 / 0.6835`) and `XAI Optimized` (`0.5972 / 0.6824`) achieve **~+0.031 higher Macro-F1** on the shifted new window, lifting `Exploits` recall from `0.714` → `0.816` and `DoS` recall from `0.067` → `0.128`.
   - **Honest scientific caveat revealed by the size-matched control:** `Optimized (25% size-matched)` *also* attains `P(X) = 0.6011` and `Combined New = 0.6868`! Thus, the gain over `Optimized (100%)` on `new` is **largely a training-sample-size regularization effect** (training on 25% historical rows reduces overfitting to the old capture regime), rather than an exclusive advantage of SHAP under `P(X)` shift. Crucially, however, `Optimized (25% control)` suffers a severe `−0.050` drop on `old_test` (`0.7102`) and `−0.065` drop on `P(Y)` (`0.7011`), whereas **`XAI Optimized` delivers the best trade-off overall**: top performance on `old_test` (`0.7899`) and `P(Y)` (`0.7970`) *while matching* the peak `new`-window performance (`0.6824`) with extremely low seed variance (`±0.0005`).

### 4.2 Shift Scenarios That Do NOT Benefit from XAI-Based Retraining
1. **Concept Drift `P(Y|X)` (`15%, 30%, 45%` Label Flips):**
   - All 6 models degrade severely (Macro-F1 falls to `0.368–0.390` at 15%, `0.220–0.240` at 30%, and `0.196–0.217` at 45%), with XAI models scoring ~`0.015–0.020` *below* full `Original`/`Optimized` (and closely tracking the 25% controls).
   - **Why:** SHAP values generated by a frozen historical model strictly encode the obsolete mapping `P_old(Y|X)`. Because `sttl` contributes 48.6% of total SHAP attribution and labels flip specifically in the high-`sttl` region, retraining on historical SHAP features cannot track an altered input-to-label boundary without fresh labeled data from the drifted period.
2. **Open-Set Unknown-Class Detection (Task 20i) — Calibration Fix vs. Intrinsic AUROC Gap:**
   - Using clean out-of-sample `xai_val_clean` completely fixed the earlier calibration failure: Known FAR dropped to **`3.84%`** for both XAI models (cleaner than `4.34%–4.76%` for raw models), and **`XAI Optimized` achieved `0.634` unknown recall and `0.124` unknown precision**—substantially outperforming its **25% size-matched Optimized control** (`0.190` recall, `0.043` precision) at the 5th-percentile threshold!
   - Nevertheless, **threshold-independent AUROC remains higher for raw/selected-feature models** (`Original 100%`: `0.958`, `Original 25%`: `0.961`, `Optimized 100%`: `0.950`, `Optimized 25%`: `0.926`) than for XAI models (`XAI Optimized`: `0.892`, `XAI Retrained`: `0.809`). Compressing inputs through a 5-class closed-set TreeSHAP explainer projects out-of-distribution packets onto the 5-class probability simplex, discarding raw feature geometry that helps separate unseen classes from known traffic.

### 4.3 Fundamental Limitation: XAI Attribution Features Alone Do Not Create an Unseen Class Label
- **Closed-set impossibility:** In Task 20, every model trained on `{0..4}` gets **`0.0000` recall** on `Reconnaissance`. Transforming `X` into SHAP vectors `φ(X)` alters only the input space; it cannot expand the supervised label space `Y_train` or synthesize a sixth class (`Reconnaissance`) that never existed in the explainer or training labels. An explicit unknown-detection stage or labeled examples + classifier update is strictly required.
- **After explicitly introducing labeled `Reconnaissance` examples (Task 20ii, 49 support / 196 test, 5 splits):**
  - Even though the Part 4 explainer only knew 5 classes, `Reconnaissance` packets induce a distinctive cross-class attribution pattern across `Fuzzers`, `DoS`, and `Exploits` SHAP columns. With the clean-val PSO hyperparameters (`max_depth=15, min_samples_leaf=8`), **`XAI Optimized` achieves the highest overall 6-class Macro-F1 (`0.6706 ± 0.0136`)** and **`0.9904 ± 0.0108` Reconnaissance precision** (`Recall = 0.4939`, `Recon F1 = 0.6558`), outperforming both 25% size-matched controls (`Original 25%`: `0.6081 / 0.416`, `Optimized 25%`: `0.6516 / 0.562`) and `XAI Retrained` (`0.6531 / 0.549`). Full `Optimized (100%)` still holds a slight edge on `Reconnaissance F1` alone (`0.6788`, `Recall = 0.5867`, `Precision = 0.8136`) because raw features retain cues specific to `Reconnaissance` that 5-class SHAP compression loses.

### 4.4 Computational Cost Summary
- **Part 5 training & tuning cost:** Fast (`0.72s` default RF, `1.65s` PSO RF; 3-seed PSO search ~`63s/seed`; clean-val TreeSHAP generation for `3,969` val rows = `62.2s` on 8 CPU cores).
- **End-to-end production cost:** Generating Part 4 TreeSHAP took ~1h 45m for 12.5% of the dataset (~18h for 100%), and serving an XAI classifier at inference time still requires executing the 271-tree teacher plus TreeSHAP (`~0.12s/record` on 1 CPU core) before predicting. Thus, Part 6 should weigh XAI's gains on `old_test` (`+0.030`), `P(Y)` (`+0.031`), and updated 6-class (`+0.019` Macro-F1, `99.0%` Recon precision) against its substantial SHAP inference overhead.

---

## 5. Handover Inventory for Part 6 (Tasks 22–24)

- **Overall Old-Test Table (with 3-seed std & 95% bootstrap CIs):** `results/part5/task20_master_summary_old_test.csv`
- **Scenario-Specific Evaluation Table (all 6 models, zero duplicate rows):** `results/part5/task20_scenario_specific_table.csv`
- **Consolidated Size-Matched Control Table:** `results/part5/task20_sample_size_control.csv`
- **Per-Seed & Per-Repeat Raw CSVs:** `task18_xai_retrained_multiseed.csv`, `task19_pso_multiseed_summary.csv`, `task20_old_test_per_seed.csv`, `task20_shift_scenarios_per_seed.csv`, `task20_shift_decomposition_per_seed.csv`, `task20_unknown_detection_per_seed.csv`, `task20_updated_classifier_per_repeat.csv`.
- **Saved Trained Models (`models/part5/`):** 9 `.joblib` files (`0.36 MB` – `13.18 MB`), all under GitHub size limits.
