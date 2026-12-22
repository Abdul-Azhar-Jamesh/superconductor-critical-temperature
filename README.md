# Predicting Superconducting Critical Temperature

Predicts superconducting critical temperature (K) from elemental composition and chemical descriptors. Compares Random Forest, XGBoost and an ANN with composition-aware grouped validation and SHAP explanations, so the test set contains compositions the model has not seen.

## Results

XGBoost was selected by grouped cross-validation (MAE 5.78 K). On the held-out set: MAE 5.82 K, R2 0.912.

## Tech

Python, XGBoost, scikit-learn, SHAP

---

# Predicting superconducting critical temperature

Abdul Azhar Jamesh

Given the elemental composition and chemical descriptors of a material, this project predicts its superconducting critical temperature in kelvin and uses SHAP to explain the selected model. In the saved experiment, XGBoost had the lowest mean cross-validation MAE (5.78 K). Its held-out MAE was 5.82 K and its held-out R² was 0.912. See the [three-model comparison](outputs/composition_aware/model_comparison.csv).

## Reproduce the experiment

From the repository root, create a Python environment and install the dependencies. Download the [UCI Superconductivity Data](https://doi.org/10.24432/C53P47) by Kam Hamidieh and place the extracted `train.csv` and `unique_m.csv` directly in `data/`. The two files must retain their original row order.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe main.py
```

`main.py` uses `src/trainer.py` to compare Random Forest, XGBoost, and ANN on superconducting critical temperature (Kelvin). The previous PyTorch ANN module and `src/preprocessor.py` are legacy and are not used by this entry point. Models are not selected on test performance.

## Evaluation

- Both CSV files are required. Their row counts and target alignment are checked.
- Element counts from `unique_m.csv` are normalized to fractions and rounded to eight decimal places. Proportional compositions belong to the same group. Groups sharing identical descriptor vectors are also connected, so neither repeated compositions nor identical feature rows cross partitions.
- A fixed-seed group shuffle reserves 20% of groups for testing; the percentage of rows may differ. Five-fold GroupKFold is applied only to the remaining training groups.
- Median imputation and min-max scaling are fitted inside each fold through a scikit-learn Pipeline. The dataset currently has no missing cells; median imputation provides a simple fallback.
- The model with lowest mean grouped CV MAE is selected before test evaluation. All three candidates are evaluated on the same test set for reporting. No test data is used for early stopping or fitting.
- Duplicate observations are retained because identical compositions may have different measured targets. Metrics weight observations equally. These splits evaluate unseen compositions, not necessarily unseen chemical families.

## Outputs

New results are in `outputs/composition_aware/`; previous outputs are preserved.

- `model_comparison.csv`, `cv_fold_metrics.csv`: aggregate and per-fold scores.
- `split_assignments.csv`: original row IDs, groups, test/train assignments, and validation fold IDs (test rows use -1).
- Model-specific prediction CSVs: held-out predictions and targets.
- Correlation heatmap and importance CSV: computed on training data only.
- Model comparison chart.
- SHAP importance bar, beeswarm, and single-prediction waterfall plots.
- `shap_feature_importance.csv`, `shap_vs_correlation.csv`, `shap_values.csv`, `shap_predictions.csv`.
- `run_metadata.json`: selected model, versions, split definition, and explanation validation.

SHAP explains up to 200 reproducibly sampled held-out rows for the CV-selected model. For tree models, training path counts define the reference distribution; ANN uses a sampled training background. Additivity is checked against pipeline predictions. Plots display original feature units; contributions and base predictions are in Kelvin. Importance summarizes the sampled test rows. Correlated descriptors can share or redistribute attribution; explanations do not establish physical causation.

Complete pipelines are saved under `saved_models/composition_aware/`. Load with joblib and call `predict` on raw descriptor columns in the original training order. These models do not use the old standalone preprocessor artifact. Formula-to-descriptor approximation in the legacy data loader is not part of the validated workflow.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Tests cover proportional composition grouping, identical-descriptor grouping, and preprocessing isolation from held-out extrema. A full run additionally asserts zero group overlap in every split and validates SHAP additivity.

## ANN benchmark

ANN uses sklearn MLPRegressor with two hidden layers (128, 64). Within each outer training fold, a separate 10% group holdout selects the epoch count by validation MSE (maximum 200 epochs, patience 20). Its imputer/scaler learn only from inner training rows. A fresh network and preprocessing pipeline are then fitted on the complete outer training fold for that fixed epoch count. Final fitting repeats this procedure using only the outer training partition. The outer validation folds and final test set do not guide early stopping. `ann_training_assignments.csv` records every inner split and selected epoch count. ANN is eligible for CV-based model selection; if selected, SHAP uses permutation explanations with a 50-row training background.

## ANN tuning

Run `.\.venv\Scripts\python.exe tune_ann.py` for a small four-candidate search: original ANN plus standardized, regularized, wider, and deeper alternatives. The search uses a fixed composition-disjoint validation holdout drawn from the training partition only. Each candidate has its own inner group holdout for epoch selection. Candidate selection uses validation MAE, never test scores. The original results and ANN artifact are archived before tuning.

The chosen configuration is saved to `ann_config.json`, which `main.py` loads on future runs. `ann_tuning_results.csv` and `ann_tuning_assignments.csv` record the search. After selection, the full three-model evaluation runs again on the original splits. Its CV scores are post-selection diagnostics, not an unbiased nested estimate of the tuning procedure. The existing test set has already been reported in earlier experiments; repeated reporting should not be presented as a new untouched external validation.

ANN feature scaling is selected by configuration; tree models retain min-max scaling. The configured maximum epochs may exceed the original 200; inner early stopping still uses patience 20. The tuning runner caps numerical-library threads at two to avoid CPU oversubscription.

The full 82-by-82 correlation matrix is exported as `01b_full_correlation_matrix.png`, `.pdf`, and `.csv` alongside the focused heatmap. It uses training rows only, retains full feature names, and shows both halves. Cell numbers are available in the CSV to avoid overcrowding the figure.

Full-feature SHAP bar, beeswarm, and waterfall plots are also saved as `03b_shap_mean_bar_all_features`, `04b_shap_beeswarm_all_features`, and `05b_shap_waterfall_all_features` in PNG and PDF formats. They display all 81 features from the same explanation sample and selected model as the focused plots; the waterfall explains the first sampled prediction.
