Part 4: XAI (TreeSHAP) on the PSO-tuned Random Forest (fitted on historical train+val).
Stratified sample: 25% of train and val, 10% of old_test and new.
xai_<split>.csv              : SHAP values for the predicted class (see explained_class).
xai_<split>_all_classes.csv  : SHAP values for all 5 known classes (same target for every record, use for Task 18).
Use only the shap_* columns as inputs; 'label' is the target.
label_drift_15/30/45 (new only): concept-drift labels from Part 1.
Reconnaissance (emerging class) appears only in 'new'.
The model saw train and val, so scores on them are optimistic: report on old_test and new.
Compare with the original model on the same rows (split + row_index).
