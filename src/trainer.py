"""Composition-disjoint evaluation; preprocessing is fitted inside every fold."""
import json
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from xgboost import XGBRegressor
from src.correlation_analyzer import CorrelationAnalyzer

SEED = 42
TARGET = "critical_temp"


def composition_groups(X, materials):
    """Connect proportional elemental compositions AND identical descriptors.

    The row-aligned elemental table is used instead of parsing formula strings.
    Eight decimal places remove floating-point normalization noise.
    """
    if len(X) != len(materials):
        raise ValueError("Dataset rows are not aligned")
    elements = materials.drop(columns=[TARGET, "material"]).to_numpy(dtype=float)
    if not np.isfinite(elements).all() or (elements < 0).any() or (elements.sum(axis=1) <= 0).any():
        raise ValueError("Invalid elemental compositions")
    normalized = np.round(elements / elements.sum(axis=1, keepdims=True), 8)
    parent = list(range(len(X)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for keys in (map(tuple, normalized), X.itertuples(index=False, name=None)):
        seen = {}
        for i, key in enumerate(keys):
            if key in seen:
                parent[find(i)] = find(seen[key])
            else:
                seen[key] = i
    return np.array([find(i) for i in range(len(X))])


def scores(y, pred):
    mse = mean_squared_error(y, pred)
    return dict(MAE=float(mean_absolute_error(y, pred)), MSE=float(mse),
                RMSE=float(np.sqrt(mse)), R2=float(r2_score(y, pred)))


def pipelines(ann_config=None):
    models = {
        "Random Forest": RandomForestRegressor(n_estimators=150, max_depth=16,
            min_samples_split=4, min_samples_leaf=2, random_state=SEED, n_jobs=-1),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=7, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.85, random_state=SEED,
            n_jobs=-1, tree_method="hist"),
        "ANN": MLPRegressor(hidden_layer_sizes=(128, 64), learning_rate_init=0.003,
            max_iter=200, early_stopping=False, random_state=SEED),
    }
    if ann_config:
        params = dict(ann_config["parameters"])
        params["hidden_layer_sizes"] = tuple(params["hidden_layer_sizes"])
        models["ANN"].set_params(**params)
    return {name: make_pipeline(SimpleImputer(strategy="median"),
            StandardScaler() if name == "ANN" and ann_config and ann_config["scaler"] == "standard" else MinMaxScaler(), model)
            for name, model in models.items()}


def fit_candidate(pipeline, X, y, groups, audit=None, stage="final", max_epochs=None, patience=20):
    """Choose ANN epoch count on an inner group split, then refit on all supplied rows.

    Outer validation/test rows never enter this function. Inner preprocessing is
    fitted only on inner training rows. Refit uses the selected fixed epoch count.
    """
    if not isinstance(pipeline[-1], MLPRegressor):
        return pipeline.fit(X, y)
    if max_epochs is None:
        max_epochs = pipeline[-1].max_iter
    inner_train, inner_val = next(GroupShuffleSplit(n_splits=1, test_size=0.1,
        random_state=SEED).split(X, y, groups))
    assert not set(groups[inner_train]) & set(groups[inner_val])
    preprocessing = clone(pipeline[:-1])
    Xt = preprocessing.fit_transform(X.iloc[inner_train])
    Xv = preprocessing.transform(X.iloc[inner_val])
    network = clone(pipeline[-1])
    best_loss, best_epoch, stale = float("inf"), 1, 0
    for epoch in range(1, max_epochs + 1):
        network.partial_fit(Xt, y.iloc[inner_train])
        loss = mean_squared_error(y.iloc[inner_val], network.predict(Xv))
        if loss < best_loss - 1e-4:
            best_loss, best_epoch, stale = loss, epoch, 0
        else:
            stale += 1
        if stale >= patience:
            break
    pipeline[-1].set_params(max_iter=best_epoch, tol=0.0, n_iter_no_change=best_epoch + 1)
    with warnings.catch_warnings():
        # A fixed epoch budget intentionally stops without convergence criteria.
        warnings.simplefilter("ignore", ConvergenceWarning)
        pipeline.fit(X, y)
    if audit is not None:
        for role, indices in [("fit", inner_train), ("early_stopping", inner_val)]:
            audit.extend(dict(stage=stage, row_id=int(X.index[i]), group=int(groups[i]),
                              role=role, selected_epochs=best_epoch) for i in indices)
    print(f"ANN {stage}: selected {best_epoch} epochs (searched {epoch})", flush=True)
    return pipeline


def explain(pipeline, X_train, X_test, y_test, correlation, output, sample_size=200):
    import shap
    sample = X_test.sample(n=min(sample_size, len(X_test)), random_state=SEED)
    transformed = pd.DataFrame(pipeline[:-1].transform(sample), columns=X_train.columns, index=sample.index)
    # Training path counts define the reference distribution; no test background.
    is_ann = isinstance(pipeline[-1], MLPRegressor)
    if is_ann:
        background = pipeline[:-1].transform(X_train.sample(n=min(50, len(X_train)), random_state=SEED))
        explainer = shap.Explainer(pipeline[-1].predict, background,
            algorithm="permutation", feature_names=list(X_train.columns), seed=SEED)
        values = explainer(transformed, max_evals=2 * X_train.shape[1] + 1)
    else:
        explainer = shap.TreeExplainer(pipeline[-1], feature_perturbation="tree_path_dependent")
        values = explainer(transformed)
    predictions = pipeline.predict(sample)
    reconstructed = np.asarray(values.base_values) + values.values.sum(axis=1)
    np.testing.assert_allclose(reconstructed, predictions, rtol=1e-4, atol=1e-3)
    # Display original units: min-max transformation preserves feature identity.
    values.data = sample.to_numpy()
    for plot, filename in [(shap.plots.bar, "03_shap_mean_bar.png"),
                           (shap.plots.beeswarm, "04_shap_beeswarm.png")]:
        plot(values, max_display=15, show=False)
        plt.savefig(output / filename, bbox_inches="tight", dpi=150)
        plt.close("all")
    shap.plots.waterfall(values[0], max_display=15, show=False)
    plt.savefig(output / "05_shap_waterfall_single_prediction.png", bbox_inches="tight", dpi=150)
    plt.close("all")
    from src.shap_plots import export_full_shap
    export_full_shap(values, output)
    importance = pd.DataFrame({"feature": X_train.columns,
        "mean_abs_shap_kelvin": np.abs(values.values).mean(axis=0)})
    importance["shap_rank"] = importance.mean_abs_shap_kelvin.rank(ascending=False, method="min")
    importance = importance.sort_values("shap_rank")
    importance.to_csv(output / "shap_feature_importance.csv", index=False)
    comparison = importance.merge(correlation, on="feature")
    comparison.to_csv(output / "shap_vs_correlation.csv", index=False)
    pd.DataFrame(values.values, index=sample.index, columns=sample.columns).rename_axis("row_id").to_csv(output / "shap_values.csv")
    pd.DataFrame({"row_id": sample.index, "actual_kelvin": y_test.loc[sample.index],
                  "predicted_kelvin": predictions, "base_kelvin": values.base_values}).to_csv(output / "shap_predictions.csv", index=False)
    return dict(samples=len(sample), reference="50 training rows" if is_ann else "training tree path counts",
                perturbation="permutation" if is_ann else "tree_path_dependent", max_additivity_error=float(np.max(np.abs(reconstructed-predictions))))


def run(root: Path):
    output = root / "outputs" / "composition_aware"
    saved = root / "saved_models" / "composition_aware"
    output.mkdir(parents=True, exist_ok=True)
    saved.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(root / "data" / "train.csv")
    materials = pd.read_csv(root / "data" / "unique_m.csv")
    if not np.allclose(df[TARGET], materials[TARGET], rtol=0, atol=1e-10):
        raise ValueError("Target columns differ: cannot safely align compositions")
    X, y = df.drop(columns=TARGET), df[TARGET]
    if not np.isfinite(y).all():
        raise ValueError("Targets must be finite")
    groups = composition_groups(X, materials)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(X, y, groups))
    assert not set(groups[train]) & set(groups[test])
    folds = list(GroupKFold(n_splits=5).split(X.iloc[train], y.iloc[train], groups[train]))
    assignments = pd.DataFrame({"row_id": X.index, "material": materials.material,
        "group": groups, "partition": "test", "validation_fold": -1})
    assignments.loc[train, "partition"] = "train"
    for fold, (tr, val) in enumerate(folds, 1):
        assert not set(groups[train[tr]]) & set(groups[train[val]])
        assignments.loc[train[val], "validation_fold"] = fold
    assignments.to_csv(output / "split_assignments.csv", index=False)
    print(f"Rows: {len(X)}; groups: {len(set(groups))}; train: {len(train)}; test: {len(test)}", flush=True)
    config_path = root / "ann_config.json"
    ann_config = json.loads(config_path.read_text()) if config_path.exists() else None
    candidates = pipelines(ann_config)
    cv_rows = []
    ann_audit = []
    for name, pipeline in candidates.items():
        for fold, (tr, val) in enumerate(folds, 1):
            model = clone(pipeline)
            fit_candidate(model, X.iloc[train[tr]], y.iloc[train[tr]], groups[train[tr]],
                          ann_audit, stage=f"cv_{fold}")
            metrics = scores(y.iloc[train[val]], model.predict(X.iloc[train[val]]))
            cv_rows.append(dict(Model=name, Fold=fold, **metrics))
            print(f"{name}, fold {fold}: MAE={metrics['MAE']:.4f}", flush=True)
    cv = pd.DataFrame(cv_rows)
    cv.to_csv(output / "cv_fold_metrics.csv", index=False)
    means = cv.groupby("Model").MAE.mean()
    best = means.idxmin()  # Select before inspecting the held-out test scores.
    results = []
    fitted = {}
    for name, pipeline in candidates.items():
        start = time.time()
        fit_candidate(pipeline, X.iloc[train], y.iloc[train], groups[train], ann_audit)
        prediction = pipeline.predict(X.iloc[test])
        metrics = scores(y.iloc[test], prediction)
        rows = cv[cv.Model == name]
        results.append(dict(Model=name, **{"Test_"+k: v for k,v in metrics.items()},
            CV_MAE_Mean=rows.MAE.mean(), CV_MAE_Std=rows.MAE.std(ddof=0),
            CV_MSE_Mean=rows.MSE.mean(), CV_MSE_Std=rows.MSE.std(ddof=0),
            Train_Time_s=time.time()-start, Selected_by_CV=name == best))
        joblib.dump(pipeline, saved / (name.replace(" ", "_") + ".joblib"))
        pd.DataFrame({"row_id": test, "group": groups[test], "actual_kelvin": y.iloc[test].to_numpy(),
            "predicted_kelvin": prediction}).to_csv(output / (name.replace(" ", "_")+"_predictions.csv"), index=False)
        fitted[name] = pipeline
    pd.DataFrame(ann_audit).to_csv(output / "ann_training_assignments.csv", index=False)
    table = pd.DataFrame(results)
    table.to_csv(output / "model_comparison.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric in zip(axes, ["MAE", "RMSE"]):
        ax.bar(table.Model, table["Test_"+metric])
        ax.set_ylabel(f"Test {metric} (Kelvin)")
    fig.tight_layout()
    fig.savefig(output / "02_model_comparison.png", dpi=150)
    plt.close(fig)
    analysis = CorrelationAnalyzer().fit(df.iloc[train])
    analysis.plot_heatmap(df.iloc[train], output_path=str(output / "01_correlation_heatmap.png"))
    analysis.export_full_matrix(str(output))
    correlation = analysis.get_ranked_correlation_df()
    correlation.to_csv(output / "correlation_feature_importance.csv", index=False)
    print(f"Selected by CV: {best}. Computing SHAP...", flush=True)
    explanation = explain(fitted[best], X.iloc[train], X.iloc[test], y.iloc[test], correlation, output)
    import sklearn, xgboost, shap
    metadata = dict(seed=SEED, target=TARGET, feature_names=list(X.columns), selected_model=best,
        selection="lowest training GroupKFold mean MAE", train_rows=len(train), test_rows=len(test),
        groups=len(set(groups)), group_overlap=0, group_definition="normalized elemental fractions rounded to 8 decimals, connected with identical feature rows",
        preprocessing="median imputation then model-specific scaling fitted inside each fold",
        ann_configuration=ann_config,
        ann_training="inner 10% group holdout selects epochs by MSE, patience 20, configured epoch limit; refit all training rows at selected epoch count",
        shap=explanation, versions=dict(sklearn=sklearn.__version__, xgboost=xgboost.__version__, shap=shap.__version__),
        limitations=["Composition-disjoint evaluation does not guarantee unseen material families.",
            "Repeated measurements are retained; reported metrics weight rows equally.",
            "SHAP explains model predictions, not causal effects; descriptors are correlated.",
            "SHAP global importance uses a fixed sample of up to 200 test rows."])
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)
    print(f"Outputs: {output}", flush=True)
