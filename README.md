# Predicting Superconducting Critical Temperature

Predicts a material's superconducting critical temperature (in kelvin) from its elemental composition and chemical descriptors. It compares Random Forest, XGBoost and an ANN (a small neural network) using composition-aware grouped validation, so the test set contains compositions the models have not seen. SHAP is used to explain the selected model.

## Results

Saved experiment in `outputs/composition_aware/` (21,263 rows: 17,063 train / 4,200 test, 15,164 composition groups, zero group overlap):

| Model | Grouped CV MAE (K) | Held-out MAE (K) | Held-out R² |
| --- | --- | --- | --- |
| Random Forest | 5.81 | 5.78 | 0.908 |
| **XGBoost (selected by CV)** | **5.78** | **5.82** | **0.912** |
| ANN | 7.06 | 7.33 | 0.881 |

XGBoost was selected because it had the lowest grouped cross-validation MAE (5.78 K), before test scores were looked at. On the held-out set its MAE was 5.82 K and R² was 0.912. Random Forest's held-out MAE (5.78 K) was slightly lower; it was not selected because selection uses CV, not test performance. Full numbers: [`model_comparison.csv`](outputs/composition_aware/model_comparison.csv) and `cv_fold_metrics.csv`.

## Tech

Python, scikit-learn, XGBoost, SHAP, pandas, NumPy, matplotlib, seaborn, joblib.

## Run it

Download the [UCI Superconductivity Data](https://doi.org/10.24432/C53P47) by Kam Hamidieh and place the extracted `train.csv` and `unique_m.csv` directly in `data/`, keeping their original row order. The data files are not in this repo (`.gitignore` excludes `data/*.csv`).

PowerShell, from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe main.py
```

bash:

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt
./.venv/bin/python -m unittest discover -s tests
./.venv/bin/python main.py
```

`main.py` runs `src/trainer.py`: it loads the data, builds composition groups, runs 5-fold grouped CV for all three models, selects by CV MAE, evaluates on the held-out set, saves plots/CSVs to `outputs/composition_aware/` and fitted pipelines to `saved_models/composition_aware/` (created by the run; not committed). Numerical-library threads are capped at 2.

Optional: `tune_ann.py` runs a small ANN search (4 candidates: the original plus three standardized variants) on a validation holdout inside the training partition only, writes the winner to `ann_config.json`, then reruns the full evaluation. The current `ann_config.json` is `standard_deeper` — hidden layers (128, 64, 32), standard scaling, max 350 epochs — and `main.py` loads it when present. Without it, the ANN default is (128, 64) with min-max scaling and max 200 epochs.

## How evaluation works

- Both CSVs are required; row counts and target alignment are checked.
- Element counts from `unique_m.csv` are normalised to fractions (rounded to 8 decimal places). Proportional compositions share a group, and groups with identical descriptor vectors are merged, so neither repeated compositions nor identical feature rows cross partitions.
- A fixed-seed (42) group shuffle reserves 20% of groups for testing; the row percentage may differ. Five-fold GroupKFold runs only on the remaining training groups.
- Median imputation and scaling are fitted inside each fold through a scikit-learn Pipeline (min-max for the tree models; the ANN scaler comes from `ann_config.json`). The dataset currently has no missing cells; median imputation is a fallback.
- The model with the lowest mean grouped CV MAE is selected before test evaluation. All three are then scored on the same test set for reporting. No test data is used for fitting or early stopping.
- ANN epoch count is chosen on an inner 10% group holdout (patience 20), then the network is refit on all supplied training rows for that fixed epoch count.
- Duplicate observations are kept, because identical compositions can have different measured targets; metrics weight rows equally. This tests unseen compositions, not necessarily unseen chemical families.

## Outputs

In `outputs/composition_aware/`:

- `model_comparison.csv`, `cv_fold_metrics.csv` — aggregate and per-fold scores.
- `split_assignments.csv` — row IDs, groups, train/test assignment, validation fold (test rows use -1).
- `Random_Forest_predictions.csv`, `XGBoost_predictions.csv`, `ANN_predictions.csv` — held-out predictions.
- `01_correlation_heatmap.png`, `01b_full_correlation_matrix.*` (81 features + target, training rows only), `correlation_feature_importance.csv`.
- `02_model_comparison.png` — test MAE/RMSE chart.
- SHAP plots `03`–`05` (focused, top 15) and `03b`–`05b` (all 81 features, PNG + PDF), plus `shap_feature_importance.csv`, `shap_vs_correlation.csv`, `shap_values.csv`, `shap_predictions.csv`.
- `ann_training_assignments.csv`, `ann_tuning_results.csv`, `ann_tuning_assignments.csv` — ANN inner-split and tuning records.
- `run_metadata.json` — selected model, versions, split definition, SHAP additivity check.

SHAP explains up to 200 reproducibly sampled held-out rows for the CV-selected model. For tree models the reference is training tree path counts; if the ANN were selected it would use permutation SHAP with a 50-row training background. Additivity is checked against pipeline predictions. Contributions are in kelvin. Correlated descriptors can share attribution; SHAP explains the model, not physical causation.

Fitted pipelines are saved by a run under `saved_models/composition_aware/`; load with joblib and call `predict` on raw descriptor columns in the original training order.

## Tests

4 tests in `tests/test_validation.py`: proportional-composition and identical-descriptor grouping, preprocessing isolation from held-out extrema, ANN inner-split exclusion/refit, and tuned-ANN scaling/parameters. A full run also asserts zero group overlap in every split and validates SHAP additivity.

## Project structure

```
main.py               Entry point: run the full experiment
tune_ann.py           Optional ANN search; writes ann_config.json, reruns main
ann_config.json       Selected ANN configuration loaded by main.py
requirements.txt      Dependencies (minimum versions)
data/                 You add train.csv + unique_m.csv here (not committed)
src/
  trainer.py          Grouping, pipelines, CV, selection, SHAP, outputs
  correlation_analyzer.py  Correlation heatmap / full matrix (used by trainer)
  shap_plots.py       Full-feature SHAP plot export (used by trainer)
  legacy/             data_loader.py, preprocessor.py — earlier approach,
                      not used by main.py or tune_ann.py
tests/                test_validation.py (4 tests)
outputs/composition_aware/  Saved results: CSVs, plots, run_metadata.json
saved_models/         Fitted pipelines, created by a run (gitignored)
```

## Limitations

- Composition-disjoint splits do not guarantee unseen chemical families.
- The ANN was tuned on a holdout inside the training partition, so the reported CV scores after tuning are post-selection diagnostics, not an unbiased nested estimate. The test set has been reported in earlier experiments; it is not a fresh untouched external validation.
- SHAP importance summarises a 200-row sample of the test set and does not establish causation.
- `requirements.txt` sets minimum versions only; the saved run used scikit-learn 1.8.0, XGBoost 3.4.1 and SHAP 0.52.0 (see `run_metadata.json`), so exact reproduction needs those versions.
- No formula-to-prediction path is part of the validated workflow; the formula helpers in `src/legacy/data_loader.py` are from the earlier approach.
