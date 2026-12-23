from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TARGET_CLASSES
from metrics import bootstrap_ci, cross_fitted_macro_f1, eval_with_thresholds, tune_thresholds

N = len(TARGET_CLASSES)


def make_data(docs: int = 40, per_doc: int = 10, signal: float = 0.4, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = (rng.random((docs * per_doc, N)) < 0.2).astype(int)
    probs = np.clip(rng.random(labels.shape) * 0.5 + labels * signal, 0, 1)
    return probs, labels, np.repeat([f"doc{i}" for i in range(docs)], per_doc)


class ThresholdTest(unittest.TestCase):
    def test_threshold_above_old_080_limit_is_reachable(self):
        labels = np.zeros((10, N), dtype=int)
        labels[:5] = 1
        probs = np.where(labels == 1, 0.93, 0.85)
        thresholds = tune_thresholds(probs, labels)
        self.assertEqual(eval_with_thresholds(probs, labels, thresholds)["macro_f1"], 1.0)

    def test_per_class_scores_use_class_names(self):
        probs, labels, _ = make_data()
        result = eval_with_thresholds(probs, labels, dict.fromkeys(TARGET_CLASSES, 0.5))
        self.assertEqual(list(result["per_class_f1"]), TARGET_CLASSES)

    def test_hand_computed_f1(self):
        labels = np.zeros((4, N), dtype=int)
        labels[:2] = 1
        probs = np.zeros((4, N))
        probs[[0, 2]] = 0.9  # one hit, one miss, one false alarm: F1 = 0.5
        result = eval_with_thresholds(probs, labels, dict.fromkeys(TARGET_CLASSES, 0.5))
        self.assertEqual(result["macro_f1"], 0.5)


class CrossFitTest(unittest.TestCase):
    def test_noise_scores_no_better_than_its_in_sample_score(self):
        probs, labels, groups = make_data(signal=0.0)
        in_sample = eval_with_thresholds(probs, labels, tune_thresholds(probs, labels))["macro_f1"]
        self.assertLess(cross_fitted_macro_f1(probs, labels, groups), in_sample)

    def test_separable_data_scores_one(self):
        probs, labels, groups = make_data(signal=0.5)
        self.assertGreater(cross_fitted_macro_f1(np.where(labels, 0.9, 0.1), labels, groups), 0.999)


class BootstrapTest(unittest.TestCase):
    def test_interval_contains_the_point_estimate(self):
        probs, labels, groups = make_data(signal=0.3)
        thresholds = tune_thresholds(probs, labels)
        low, high = bootstrap_ci(probs, labels, thresholds, groups, rounds=200)
        point = eval_with_thresholds(probs, labels, thresholds)["macro_f1"]
        self.assertLess(low, point)
        self.assertGreater(high, point)


if __name__ == "__main__":
    unittest.main()
