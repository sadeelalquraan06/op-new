# Part 5 Technical Report: Retraining Using XAI Output (Tasks 18–21)

**Course Project:** Optimization Algorithms — *Adaptation to Data Distribution Shifts and Emerging Classes Using Optimization Algorithms and XAI*  
**Dataset:** UNSW-NB15 (Part 1 preprocessed splits, Part 2 GA-Consensus-11 features, Part 3 PSO-tuned RF, Part 4 TreeSHAP attributions)  
**Scope:** Tasks 18, 19, 20, and 21 (zero modifications to any Part 1–4 artifacts)

---

## Executive Summary

In Part 5, we retrained and PSO-optimized Random Forest classifiers using the 55-dimensional consistent TreeSHAP attribution dataset (`xai_datasets/xai_*_all_classes.csv`, representing 11 GA-selected features × 5 known classes) produced in Part 4, and evaluated all four project models—**Original (192 features)**, **Optimized (Part 3, 11 GA features)**, **XAI-based retrained (Task 18, 55 SHAP features)**, and **XAI-based optimized (Task 19, 55 SHAP features + PSO)**—on the **exact same untouched test records** (`16,263` historical `old_test` rows and `28,950` `new`-period rows: `28,705` known + `245` emerging `Reconnaissance` rows).

### Headline Findings
1. **Historical Test (`old_test`), Isolated `P(Y)` Shift, Isolated `P(X)` Shift, and Combined Shift (`P(X)+P(Y)`):** XAI-based retraining **clearly benefits** these scenarios. On untouched `old_test`, Macro-F1 rose from `0.7251` (Original) and `0.7573` (Part 3 Optimized) to **`0.7690`** (XAI Retrained) and **`0.7745`** (XAI Optimized), while `DoS` recall doubled from `0.1667` to `0.3333`. On the shifted `new` known window, **XAI Retrained** achieved the highest Macro-F1 (**`0.6831`**, +0.0320 over Optimized and +0.0554 over Original) and highest isolated `P(X)`-only Macro-F1 (**`0.5989`**) and `P(Y)`-only Macro-F1 (**`0.7780`**).
2. **Concept Drift `P(Y|X)` (15%, 30%, 45% Label Flips):** XAI-based retraining **does NOT benefit** concept drift. All four models collapse sharply (Macro-F1 drops to `0.37–0.39` at 15%, `0.22–0.24` at 30%, and `0.20–0.22` at 45%), with XAI models scoring ~0.02 lower than raw/selected-feature models because frozen historical SHAP values faithfully encode the stale `P_old(Y|X)` mapping.
3. **Emerging Class (`Reconnaissance`):**
   - **Closed-set limitation:** All four models obtain **`0.0000` recall** on `Reconnaissance` before unknown detection or model updating—directly demonstrating that **XAI attribution features alone cannot create a previously unseen class label**.
   - **Unknown-class detection (Task 20i):** Raw-feature models (`Original` AUROC `0.9576`, `Optimized` AUROC `0.9529`, FAR `~4.3%`) outperform XAI models (`XAI Retrained` AUROC `0.7693`, FAR `22.3%`; `XAI Optimized` AUROC `0.9111`, FAR `13.5%`). Regularization from Task 19 PSO substantially improves XAI probability calibration (+0.1418 AUROC over default XAI RF), but 5-class SHAP compression reduces OOD separability compared to raw features.
   - **Updated 6-class classifier (Task 20ii):** After adding 20% labeled `Reconnaissance` examples (49 rows, 5-split mean), **XAI Retrained** achieves the highest overall 6-class Macro-F1 (**`0.6531`**) and highest `Reconnaissance` recall (**`0.5990`**, F1 `0.5491`), closely rivaling **Part 3 Optimized** (6-class Macro-F1 `0.6516`, `Reconnaissance` F1 **`0.6788`** with higher precision `0.8136`). Crucially, **XAI Optimized** (`max_depth=5, min_samples_leaf=10`) suffers **complete emerging-class collapse (`Reconnaissance` recall = `0.0000`)** because its strong 5-class historical regularization prevents leaves from isolating a `0.22%` newly added class (`49 / 22,368` rows).

---

## Task Status & Produced Artifacts

| Task | Requirement | Status | Code & Key Outputs |
|---|---|---|---|
| **18** | Retrain classifier on consistent XAI attributions and original labels | Done | `src/part5_utils.py`, `src/part5_task18_retrain.py`, `results/part5/task18_*`, `models/part5/rf_xai_retrained*.joblib` |
| **19** | Re-apply selected optimization algorithm (PSO) to tune XAI classifier | Done | `src/part5_task19_pso_optimize.py`, `results/part5/task19_*`, `models/part5/rf_xai_optimized*.joblib` |
| **20** | Evaluate on untouched test data across all 4 scenarios (incl. unknown detection & updated 6-class classifier) | Done | `src/part5_task20_evaluate.py`, `src/part5_plots.py`, `results/part5/task20_*` |
| **21** | Discuss which shift scenarios benefit, which do not, and emerging-class limitation of XAI features | Done | Section 4 of this report (`reports/Part5_Tasks18-21_Report.md`) |

---

## 1. Task 18 — Retraining Classifier on XAI Attributions

### Design & Leakage Verification
- **Input tables:** `xai_datasets/xai_{train,val,old_test,new}_all_classes.csv` (strictly the **55 `shap_*` columns**: 11 GA-selected features × 5 known classes). We explicitly excluded `xai_<split>.csv` (which explains only the per-record predicted class `explained_class`, violating consistent explanation targets) and excluded all metadata/label columns (`split`, `row_index`, `label`, `label_drift_*`).
- **Alignment & integrity audit:** Automated checks in `src/part5_utils.py` confirmed:
  1. Zero `NaN` or non-finite values across all 67,532 sampled records.
  2. Exact label match between `xai_*_all_classes.csv`, `datasets/splits/arrays.npz`, `results/part3/selected_data.npz`, and `datasets/splits/concept_drift.npz` on every `row_index`.
  3. Zero presence of `Reconnaissance` (label `5`) in `xai_train`, `xai_val`, or `xai_old_test`.
- **Classifier:** `RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)` — matching the winning classifier family and default baseline configuration from Part 3 Task 8.

### Task 18 Results (`results/part5/task18_xai_retrained_metrics.csv`)

| Model Fit | Evaluation Split | Samples | Accuracy | Macro Precision | Macro Recall | Macro-F1 | DoS Recall | Fit Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Train-only (`xai_train`) | Train (in-sample) | 18,350 | 0.9868 | 0.9338 | 0.8777 | 0.8965 | 0.5441 | 0.45 |
| Train-only (`xai_train`) | Validation (`xai_val`)* | 3,969 | 0.9834 | 0.9006 | 0.8943 | 0.8974 | 0.7500 | 0.45 |
| Train-only (`xai_train`) | Old Test (untouched) | 16,263 | 0.9952 | 0.7714 | 0.7841 | 0.7690 | 0.3333 | 0.45 |
| **Train+Val (`xai_train+val`)** | **Old Test (untouched)** | **16,263** | **0.9952** | **0.7680** | **0.7870** | **0.7690** | **0.3333** | **0.57** |

- **3-Seed Stability (`7, 21, 42`) on Untouched `old_test`:** Macro-F1 = **`0.7766 ± 0.0122`** (Seed 7: `0.7907`, Seed 21: `0.7701`, Seed 42: `0.7690`).
- **\*Methodological Transparency Note on `xai_val`:** As documented in `xai_datasets/README.txt`, the Part 4 TreeSHAP teacher Random Forest was fitted on historical `train + val` (no `old_test` or `new` data). Consequently, `xai_val` contains in-sample teacher attributions (teacher Macro-F1 on `xai_val` is `0.9165`), making validation scores on `xai_val` optimistic (`0.8974`). Unbiased generalization is therefore judged strictly on untouched `old_test` and `new`.

---

## 2. Task 19 — Hyperparameter Optimization (PSO) on the XAI Dataset

### Optimization Setup
To remain strictly consistent with Part 3 (where PSO achieved the highest mean and best validation Macro-F1 in Task 9), we re-applied **Particle Swarm Optimization** (`src/part5_task19_pso_optimize.py`) with:
- **Objective (Task 10):** Minimize `1 − Validation Macro-F1` on `(xai_train, xai_val)` only (`old_test` and `new` untouched).
- **PSO settings:** 8 particles × 8 iterations = 64 evaluations per seed, `W = 0.7`, `C1 = 1.5`, `C2 = 1.5`, repeated across **3 seeds (`7, 21, 42`)**.
- **Search space (ordered depth fix from Part 3):** `n_estimators ∈ [50, 300]`, `max_depth ∈ [5, 10, 15, 20, 30, 40, None]`, `min_samples_split ∈ [2, 20]`, `min_samples_leaf ∈ [1, 10]`.

### Multi-Seed PSO Results (`results/part5/task19_pso_multiseed_summary.csv`)

| Seed | Best Val Macro-F1 | Best Objective | Val Accuracy | Train Macro-F1 | Unique Evals | Runtime (s) | Best Hyperparameters (`n_est, depth, split, leaf`) |
|---:|---:|---:|---:|---:|---:|---:|---|
| 7 | 0.90434 | 0.09566 | 0.98438 | 0.89059 | 30 / 64 | 31.86 | `(299, 40, 13, 10)` |
| 21 | 0.90520 | 0.09480 | 0.98438 | 0.89239 | 58 / 64 | 35.26 | `(85, 30, 8, 10)` |
| **42** | **0.91806** | **0.08194** | **0.98690** | **0.88185** | **57 / 64** | **46.02** | **`(174, 5, 20, 10)`** |
| **Mean ± Std** | **0.90920 ± 0.00769** | — | — | — | — | **37.71** | **Selected: Seed 42 configuration** |

### Key Optimization Insight (SHAP Space vs. Raw Feature Space)
Every PSO seed independently converged to **`min_samples_leaf = 10`** (the upper regularization bound), and the best seed selected **`max_depth = 5, min_samples_split = 20, min_samples_leaf = 10`**. This is the exact opposite of Part 3 (where PSO chose deep, unregularized trees: `max_depth = 30, min_samples_split = 2, min_samples_leaf = 1`). Because TreeSHAP decomposes the teacher forest's class probabilities additively (`base_c + sum_j SHAP_{c,j} = P_teacher(Y=c|X)`), the 55-D attribution space is already strongly structured and near-linearly separable for the 5 historical classes; shallow, strongly regularized trees avoid memorizing residual teacher errors (overfitting sweep in `results/part5/task19_overfitting_analysis.csv` confirms `max_depth=5` beats `max_depth=10..None` on validation: `0.9181` vs `0.9019`).

![PSO Convergence](../results/part5/task19_pso_convergence.png)

---

## 3. Task 20 — Evaluation on Untouched Test Records Across All Four Scenarios

All four models were evaluated on the **exact same sampled test rows** (`xai_datasets/shap_stratified/sample_index.csv`: `16,263` `old_test` rows and `28,950` `new` rows).

### 3.1 Historical Test Performance (`old_test`, 16,263 rows)

| Model | Features | Accuracy | Macro Precision | Macro Recall | Macro-F1 | DoS Recall | Train Time (s) | Predict Time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original model | 192 | 0.9947 | 0.7907 | 0.7470 | 0.7251 | 0.1667 | 3.61 | 0.06 |
| Optimized model (Part 3) | 11 | 0.9951 | 0.7675 | 0.7754 | 0.7573 | 0.2778 | 2.47 | 0.08 |
| XAI-based retrained model (Task 18) | 55 | 0.9952 | 0.7680 | 0.7870 | 0.7690 | 0.3333 | **0.65** | **0.05** |
| **XAI-based optimized model (Task 19)** | **55** | **0.9954** | **0.7781** | **0.7921** | **0.7745** | **0.3333** | **0.93** | **0.07** |

*Sample-size control check (`results/part5/task20_sample_size_control.csv`):* When `Original` and `Optimized` are restricted to the same 25% training sample (`22,319` rows) used by the XAI models, their `old_test` Macro-F1 drops to `0.7046` and `0.7187`. In contrast, the XAI models reach `0.7690` and `0.7745` using only 22,319 rows because the 55 SHAP features distill knowledge from the full 89,277-row Part 3 teacher model.

### 3.2 Scenario-Specific Performance Across All Four Shifts (`results/part5/task20_scenario_specific_table.csv`)

| Scenario | Model | Accuracy | Macro-F1 | Rare / Emerging Recall | Notes |
|---|---|---:|---:|---:|---|
| **P(X) shift (isolated, old class mix)** | Original model | 0.9732 | 0.5602 | 0.0250 | DoS recall (20 repeats) |
| | Optimized model | 0.9750 | 0.5824 | 0.0712 | DoS recall (20 repeats) |
| | **XAI-based retrained model** | **0.9758** | **0.5989** | **0.1212** | **Best on isolated P(X)** |
| | XAI-based optimized model | 0.9726 | 0.5806 | 0.0673 | DoS recall (20 repeats) |
| **P(Y) shift (isolated, old features)** | Original model | 0.9756 | 0.7149 | 0.1729 | DoS recall (20 repeats) |
| | Optimized model | 0.9799 | 0.7636 | 0.2882 | DoS recall (20 repeats) |
| | **XAI-based retrained model** | 0.9803 | **0.7780** | **0.3514** | **Best on isolated P(Y)** |
| | XAI-based optimized model | **0.9807** | 0.7778 | **0.3514** | Tied at top on P(Y) |
| **Combined P(X)+P(Y) (new known window)** | Original model | 0.9579 | 0.6277 | 0.0296 | DoS recall (28,705 rows) |
| | Optimized model | 0.9608 | 0.6511 | 0.0724 | DoS recall (28,705 rows) |
| | **XAI-based retrained model** | **0.9647** | **0.6831** | **0.1250** | **+0.0320 Macro-F1 vs Opt** |
| | XAI-based optimized model | 0.9620 | 0.6662 | 0.0789 | +0.0151 Macro-F1 vs Opt |
| **P(Y\|X) concept drift (15% flip)** | Original model | 0.8518 | 0.3879 | 0.0146 | DoS recall |
| | **Optimized model** | **0.8528** | **0.3949** | 0.0388 | Highest at 15% flip |
| | XAI-based retrained model | 0.8496 | 0.3729 | **0.0485** | Drops −0.3102 from 0% |
| | XAI-based optimized model | 0.8479 | 0.3718 | 0.0413 | Drops −0.2944 from 0% |
| **P(Y\|X) concept drift (30% flip)** | Original model | **0.7103** | **0.2407** | 0.0103 | Severe collapse |
| | Optimized model | 0.7092 | 0.2396 | 0.0181 | Severe collapse |
| | XAI-based retrained model | 0.7055 | 0.2199 | **0.0233** | Severe collapse |
| | XAI-based optimized model | 0.7058 | 0.2189 | 0.0155 | Severe collapse |
| **P(Y\|X) concept drift (45% flip)** | Original model | **0.5609** | **0.2171** | 0.0103 | Severe collapse |
| | Optimized model | 0.5599 | 0.2159 | 0.0181 | Severe collapse |
| | XAI-based retrained model | 0.5562 | 0.1963 | **0.0233** | Severe collapse |
| | XAI-based optimized model | 0.5564 | 0.1952 | 0.0155 | Severe collapse |
| **Emerging class (i): Unknown detection** | **Original model** | **0.9550** | **0.2305** (Unk F1) | **0.7959** | Thr=0.720, FAR=4.4%, AUROC=0.9576 |
| *(Val 5th-percentile threshold)* | Optimized model | 0.9545 | 0.2071 (Unk F1) | 0.7020 | Thr=0.816, FAR=4.3%, AUROC=0.9529 |
| | XAI-based retrained model | 0.7765 | 0.0505 (Unk F1) | 0.7020 | Thr=0.990, FAR=22.3%, AUROC=0.7693 |
| | XAI-based optimized model | 0.8634 | 0.0757 (Unk F1) | 0.6612 | Thr=0.903, FAR=13.5%, AUROC=0.9111 |
| **Emerging class (ii): Updated 6-class** | Original model | 0.9542 | 0.5873 ± 0.0082 | 0.4592 | Recon Prec=0.3396, F1=0.3854 |
| *(20% Recon support, 5-split mean)* | Optimized model | 0.9586 | 0.6516 ± 0.0063 | 0.5867 | **Recon Prec=0.8136, F1=0.6788** |
| | **XAI-based retrained model** | **0.9604** | **0.6531 ± 0.0116** | **0.5990** | Recon Prec=0.5130, F1=0.5491 |
| | XAI-based optimized model | 0.9555 | 0.5419 ± 0.0052 | 0.0000 | **Collapsed (Recon F1=0.0000)** |

### 3.3 Closed-Set Emerging Class Behavior (`results/part5/task20_emerging_closed_set.csv`)
Before adding unknown detection or labeled examples, all 245 `Reconnaissance` rows in `new` are **100% misclassified** into known classes (`Recall_Reconnaissance = 0.0000` for every model). For the XAI models, `Reconnaissance` traffic is absorbed almost exclusively into `Fuzzers` (100–101 rows), `DoS` (74–80 rows), and `Exploits` (64–69 rows), with `0` rows misclassified as `Normal`.

![Scenario Comparison](../results/part5/task20_model_comparison_scenarios.png)
![Concept Drift](../results/part5/task20_concept_drift_degradation.png)
![Emerging Class](../results/part5/task20_emerging_class_comparison.png)
![Per-Class Recall](../results/part5/task20_per_class_recall_heatmap.png)

---

## 4. Task 21 — Discussion: When XAI-Based Retraining Helps, When It Does Not, and Emerging-Class Limitations

### 4.1 Shift Scenarios That BENEFIT from XAI-Based Retraining
1. **Historical In-Distribution (`old_test`) & Label Distribution Shift `P(Y)`:**
   - Under isolated `P(Y)` shift (where `Normal` falls from 98.2% to 80.4% and attack share increases ~10×), both `XAI Retrained` (`0.7780`) and `XAI Optimized` (`0.7778`) outperform `Optimized` (`0.7636`) and `Original` (`0.7149`), lifting rare `DoS` recall from `0.1729` (Original) and `0.2882` (Optimized) to **`0.3514`**.
   - **Why it works:** Label shift does **not** alter `P(Y|X)` or the underlying feature-to-class attribution mechanism. The 55-D TreeSHAP representation aggregates 271 trees' multi-class marginal contributions into clean, class-aligned coordinates, denoising minority-class boundaries (`DoS`, `Fuzzers`, `Exploits`) and making retraining both stronger and ~3–5× faster (`0.65–0.93s` vs `2.47–3.61s`).
2. **Covariate Shift `P(X)` and Combined `P(X)+P(Y)` Shift (for `XAI Retrained`):**
   - `XAI Retrained` delivers the highest isolated `P(X)` Macro-F1 (**`0.5989`** vs `0.5824` Optimized and `0.5602` Original) and the highest combined-window Macro-F1 (**`0.6831`** vs `0.6511` Optimized and `0.6277` Original), driven primarily by big recall gains on **`Exploits`** (`0.817` vs `0.689` Optimized) and **`DoS`** (`0.125` vs `0.072` Optimized).
   - **Nuance & Honest Control Observation:** Our 2×2 decomposition confirms `P(X)` shift remains the primary cause of degradation for *every* model (`ΔMacro-F1 ≈ −0.165 to −0.194`), because natural capture-rate changes in UNSW-NB15 shift feature distributions substantially. Furthermore, our sample-size control (`task20_sample_size_control.csv`) shows that training `Optimized` on 25% of `train+val` also achieves `0.6856` on `new` (at the cost of dropping `old_test` down to `0.7187`), whereas `XAI Retrained` improves **both** `old_test` (`0.7690`) and `new` (`0.6831`) simultaneously.
   - **Why `XAI Optimized` slightly trailed `XAI Retrained` on `P(X)` shift (`0.5806` vs `0.5989`):** PSO selected `max_depth=5, min_samples_leaf=10` on `xai_val` (where teacher SHAP values were in-sample and unusually clean). Under real out-of-sample covariate shift `P(X)`, that aggressive pruning slightly underfitted minority-class (`DoS`) attribution regions.

### 4.2 Shift Scenarios That DO NOT BENEFIT from XAI-Based Retraining
1. **Concept Drift `P(Y|X)` (15%, 30%, 45% Label Flips):**
   - Neither `XAI Retrained` nor `XAI Optimized` mitigates concept drift; in fact, both lose ~0.02 Macro-F1 relative to `Original`/`Optimized` across all flip rates (`0.372` vs `0.395` at 15%; `0.219` vs `0.240` at 30%; `0.195` vs `0.216` at 45%).
   - **Root cause:** TreeSHAP values are computed from a **frozen historical classifier** fitted on `P_old(Y|X)`. Because `sttl` accounts for 48.6% of total SHAP magnitude and our concept-drift scenario flips labels specifically in the high-`sttl` region, the SHAP attributions faithfully encode the *obsolete* `P_old(Y|X)` decision rule. Retraining on historical SHAP attributions cannot invent or track a changed input-to-label relationship without new labeled feedback from the drifted period.
2. **Open-Set Unknown-Class Detection (Task 20i):**
   - Both XAI models underperform raw/selected-feature models for unknown-class detection, both at the validation 5th-percentile threshold (`FAR = 22.3%` for `XAI Retrained` and `13.5%` for `XAI Optimized` vs `4.3%` for `Original`/`Optimized`) and threshold-independently (`AUROC = 0.7693` and `0.9111` vs `0.9576` and `0.9529`).
   - **Two compounding causes:** (a) **Calibration optimism:** Because the Part 4 teacher RF saw `val`, `xai_val` attributions are over-sharp, pushing `XAI Retrained`'s 5th-percentile threshold to `0.9900` (flagging 22.3% of shifted known traffic as unknown). (b) **Information bottleneck:** Projecting unseen `Reconnaissance` packets through a 5-class closed-set explainer forces their attributions into the 5-class probability simplex, hiding out-of-distribution feature geometry that raw-feature trees retain. Notably, Task 19 regularization (`max_depth=5, min_samples_leaf=10`) largely mitigates overconfidence, boosting XAI unknown AUROC from `0.7693` to `0.9111`.

### 4.3 Fundamental Limitation: XAI Attribution Features Alone Cannot Create a Previously Unseen Class Label
- **Closed-set impossibility:** In Task 20, every model trained on historical data (`{Normal, Generic, Exploits, Fuzzers, DoS}`) achieves **exactly `0.0000` recall** on `Reconnaissance` before explicit updating. Replacing raw features `X` with SHAP vectors `φ(X)` changes only the *input representation*, not the supervised label space `Y_train = {0, 1, 2, 3, 4}`. Furthermore, the SHAP vectors themselves are computed with respect to the **5 known class outputs** (`shap_Normal_*` through `shap_DoS_*`), so no attribution column exists for `Reconnaissance`. Thus, **XAI attributions alone can never synthesize or predict a previously unseen class label**—a separate open-set/unknown-detection mechanism or explicit labeled examples + model updating is mandatory.
- **What happens *after* explicitly introducing labeled `Reconnaissance` examples (Task 20ii):**
  - Interestingly, the 5-class SHAP vectors of `Reconnaissance` still form a recognizable "cross-class confusion signature" (simultaneous pushes toward `Fuzzers`, `DoS`, and `Exploits`), enabling `XAI Retrained` (default deep RF) to achieve **`0.5990` Reconnaissance recall** and the **highest overall 6-class Macro-F1 (`0.6531`)** once 49 labeled examples are provided. However, its `Reconnaissance` precision (`0.5130`, F1 `0.5491`) remains well below `Part 3 Optimized` (`0.8136`, F1 `0.6788`) because the 5-class SHAP projection discards raw feature cues unique to `Reconnaissance`.
  - **Crucial hyperparameter-transfer caveat:** Reusing 5-class PSO hyperparameters (`max_depth=5, min_samples_leaf=10`) directly during class-incremental updating caused **`XAI Optimized` to achieve `0.0000` Reconnaissance recall**, because 49 examples (`0.22%` of training data) cannot form majority leaves under depth-5 / min-leaf-10 constraints. Updating a classifier for a rare emerging class therefore requires relaxing regularization, applying class weights, or re-optimizing hyperparameters on the expanded 6-class dataset.

### 4.4 Computational Cost Perspective
- **Retraining cost (Part 5):** Training on the 55-D sampled SHAP dataset is very fast (`0.65s` default RF, `0.93s` PSO-tuned RF; entire 3-seed PSO search takes `~113s`).
- **End-to-end cost (Part 4 + Part 5):** Computing exact TreeSHAP in Part 4 required **~1 hour 45 minutes** for just 12.5% of the dataset (and would require ~18 hours for 100%). Moreover, at inference time in production, an XAI-based classifier still requires running the Part 3 teacher model *plus* TreeSHAP (`~0.12s/record` on 1 CPU core) before predicting. Therefore, despite modest gains on `old_test` (+0.017 Macro-F1) and `new` known data (+0.032 Macro-F1), XAI-based retraining carries a substantial inference-latency and preprocessing overhead that must be weighed in Part 6.

---

## 5. Handover to Part 6 (Tasks 22–24)

All Part 6 tables can be directly populated from the committed `results/part5/` CSVs:
- **Overall Model Comparison Table (PDF page 5):** `results/part5/task20_master_summary_old_test.csv`
- **Scenario-Specific Evaluation Table (PDF pages 5–6):** `results/part5/task20_scenario_specific_table.csv`
- **Full Per-Class Recall/Precision/F1 Reports:** `results/part5/task20_old_test_classification_reports.csv`, `task20_shift_scenarios_classification_reports.csv`, `task20_updated_classifier_reports_seed42.csv`
- **Best Hyperparameters:**
  - Part 3 Optimized RF: `n_estimators=271, max_depth=30, min_samples_split=2, min_samples_leaf=1`
  - Part 5 XAI-Optimized RF: `n_estimators=174, max_depth=5, min_samples_split=20, min_samples_leaf=10`
- **Saved Trained Models:** `models/part5/rf_original_baseline_full.joblib`, `rf_part3_optimized_full.joblib`, `rf_xai_retrained.joblib`, `rf_xai_optimized.joblib`, `rf_xai_retrained_updated_6class.joblib`, `rf_xai_optimized_updated_6class.joblib`.
