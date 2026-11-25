"""Small training-only ANN search; never select using test predictions."""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from threadpoolctl import threadpool_limits
from src.trainer import SEED, TARGET, composition_groups, pipelines, fit_candidate, scores, run


def main():
    root = Path(__file__).resolve().parent
    output = root / 'outputs' / 'composition_aware'
    archive = root / 'outputs' / ('before_ann_tuning_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    shutil.copytree(output, archive)
    shutil.copy2(root / 'saved_models/composition_aware/ANN.joblib', archive / 'ANN.joblib')
    df = pd.read_csv(root / 'data/train.csv')
    material = pd.read_csv(root / 'data/unique_m.csv')
    X, y = df.drop(columns=TARGET), df[TARGET]
    groups = composition_groups(X, material)
    train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(X,y,groups))
    fit, val = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=137).split(X.iloc[train],y.iloc[train],groups[train]))
    fit, val = train[fit], train[val]
    assert not set(groups[fit]) & set(groups[val])
    assert not (set(fit) | set(val)) & set(test)
    assignment = pd.DataFrame({'row_id': train, 'role': 'fit'})
    assignment.loc[assignment.row_id.isin(val), 'role'] = 'tuning_validation'
    assignment.to_csv(output / 'ann_tuning_assignments.csv', index=False)
    configs = [
        dict(name='original', scaler='minmax', parameters=dict(hidden_layer_sizes=[128,64], learning_rate_init=.003, alpha=.0001, batch_size='auto', max_iter=200)),
        dict(name='standard_regularized', scaler='standard', parameters=dict(hidden_layer_sizes=[128,64], learning_rate_init=.001, alpha=.01, batch_size=128, max_iter=350)),
        dict(name='standard_wider', scaler='standard', parameters=dict(hidden_layer_sizes=[256,128], learning_rate_init=.001, alpha=.01, batch_size=128, max_iter=350)),
        dict(name='standard_deeper', scaler='standard', parameters=dict(hidden_layer_sizes=[128,64,32], learning_rate_init=.001, alpha=.1, batch_size=128, max_iter=350)),
    ]
    results = []
    for config in configs:
        model = pipelines(config)['ANN']
        fit_candidate(model, X.iloc[fit], y.iloc[fit], groups[fit], stage=config['name'])
        metrics = scores(y.iloc[val],model.predict(X.iloc[val]))
        results.append(dict(Candidate=config['name'], Selected_epochs=model[-1].max_iter, **metrics))
        pd.DataFrame(results).to_csv(output / 'ann_tuning_results.csv',index=False)
        print(f"TUNING {config['name']}: MAE={metrics['MAE']:.4f}",flush=True)
    selected = min(results,key=lambda r:r['MAE'])['Candidate']
    config = next(c for c in configs if c['name']==selected)
    config['selection'] = 'lowest MAE on a fixed composition-disjoint holdout inside the training partition'
    config['validation_note'] = 'Subsequent five-fold CV is post-selection, not a nested estimate of hyperparameter-search performance. Test scores were not used for selection.'
    config['baseline_archive'] = str(archive.relative_to(root))
    (root/'ann_config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    print(f'Selected ANN configuration: {selected}',flush=True)
    run(root)

if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
