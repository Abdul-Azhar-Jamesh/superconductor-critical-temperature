import unittest
import numpy as np
import pandas as pd
from sklearn.base import clone
from src.trainer import composition_groups, pipelines, fit_candidate

class ValidationTests(unittest.TestCase):
    def test_proportional_compositions_and_descriptor_collisions_stay_together(self):
        X = pd.DataFrame({'feature': [10., 20., 20., 40.]})
        m = pd.DataFrame({'H': [1., 2., 0., 1.], 'O': [1., 2., 1., 0.],
                          'material': ['HO', 'H2O2', 'O', 'H'], 'critical_temp': [1.,2.,3.,4.]})
        g = composition_groups(X, m)
        self.assertEqual(g[0], g[1])
        self.assertEqual(g[1], g[2])
        self.assertNotEqual(g[2], g[3])

    def test_preprocessing_does_not_learn_from_validation_extremes(self):
        X = pd.DataFrame({'a': [0., 2., np.nan], 'b': [1., 2., 3.]})
        for pipeline in pipelines().values():
            preprocessing = clone(pipeline[:-1])
            preprocessing.fit(X)
            validation = pd.DataFrame({'a': [100., np.nan], 'b': [4., 5.]})
            transformed = preprocessing.transform(validation)
            self.assertEqual(preprocessing[0].statistics_[0], 1.)
            self.assertEqual(preprocessing[1].data_max_[0], 2.)
            self.assertEqual(transformed[0, 0], 50.)
            self.assertEqual(transformed[1, 0], .5)

    def test_ann_inner_split_excludes_outer_holdout_and_refits_all_training(self):
        X = pd.DataFrame({'a': np.arange(40.), 'b': np.arange(40.) ** 2}, index=np.arange(100, 140))
        y = pd.Series(np.arange(40.), index=X.index)
        groups = np.repeat(np.arange(20), 2)
        audit = []
        model = pipelines()['ANN']
        fit_candidate(model, X.iloc[:32], y.iloc[:32], groups[:32], audit,
                      max_epochs=3, patience=2)
        records = pd.DataFrame(audit)
        self.assertEqual(set(records.row_id), set(X.index[:32]))
        self.assertTrue(set(records.row_id).isdisjoint(X.index[32:]))
        self.assertEqual(records.groupby('group').role.nunique().max(), 1)
        self.assertEqual(model[1].data_max_[0], 31.)
        self.assertEqual(model[-1].n_iter_, records.selected_epochs.iloc[0])
        self.assertTrue(np.isfinite(model.predict(X.iloc[32:])).all())

    def test_tuned_ann_uses_configured_scaling_and_parameters(self):
        config = dict(scaler='standard', parameters=dict(hidden_layer_sizes=[16, 8],
                      alpha=.01, max_iter=7))
        candidates = pipelines(config)
        ann = candidates['ANN']
        self.assertEqual(type(ann[1]).__name__, 'StandardScaler')
        self.assertEqual(ann[-1].hidden_layer_sizes, (16, 8))
        self.assertEqual(ann[-1].max_iter, 7)
        self.assertFalse(ann[-1].early_stopping)
        self.assertEqual(type(candidates['Random Forest'][1]).__name__, 'MinMaxScaler')

if __name__ == '__main__':
    unittest.main()
