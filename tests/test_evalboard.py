"""Tests for chronological splitting, imbalance-aware models and evaluation metrics."""
import unittest
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

from evalboard.data import FEATURES, PCA_FEATURES, add_features, temporal_split
from evalboard.evaluate import CostModel, counts_at, metrics_at, select_index, threshold_grid
from evalboard.models import MODEL_SPECS


class DataTests(unittest.TestCase):
    def test_temporal_split_and_feature_engineering(self):
        frame = pd.DataFrame(np.zeros((100, 28)), columns=PCA_FEATURES)
        frame["Time"] = np.arange(100) * 3600
        frame["Amount"] = 20.0
        frame["Class"] = np.r_[np.zeros(95), np.ones(5)]
        enriched = add_features(frame)
        self.assertTrue(set(FEATURES) <= set(enriched.columns))
        split = temporal_split(enriched)
        self.assertEqual([len(split.train), len(split.val), len(split.test)], [60, 20, 20])
        self.assertLess(split.train.Time.max(), split.val.Time.min())
        self.assertLess(split.val.Time.max(), split.test.Time.min())


class MetricTests(unittest.TestCase):
    def test_known_precision_recall_f1(self):
        y = np.array([1, 1, 0, 0])
        scores = np.array([.9, .1, .8, .2])
        counts = counts_at(y, scores, np.array([10, 30, 4, 4]), np.array([.5]))
        m = metrics_at(counts, 0)
        self.assertEqual((m["tp"], m["fp"], m["tn"], m["fn"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["precision"], .5)
        self.assertAlmostEqual(m["recall"], .5)
        self.assertAlmostEqual(m["f1"], .5)

    def test_threshold_selection_uses_validation_counts(self):
        scores = np.array([.98, .7, .4, .2, .1])
        y = np.array([1, 1, 0, 0, 0])
        grid = threshold_grid(scores, 12)
        counts = counts_at(y, scores, np.ones(5), grid)
        i = select_index("max_f1", grid, counts, CostModel())
        self.assertAlmostEqual(metrics_at(counts, i)["f1"], 1.0)


class ModelTests(unittest.TestCase):
    def test_all_models_fit_and_score(self):
        X, y = make_classification(n_samples=180, n_features=31, n_informative=6,
                                   weights=[0.85, 0.15], random_state=11)
        for spec in MODEL_SPECS.values():
            model = spec.build(42).fit(X, y)
            probabilities = model.predict_proba(X[:8])[:, 1]
            self.assertEqual(len(probabilities), 8)
            self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())


if __name__ == "__main__":
    unittest.main()
