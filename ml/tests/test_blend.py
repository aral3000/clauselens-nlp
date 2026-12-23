from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from blend import choose_blend
from config import TARGET_CLASSES
from predictions import load_probs, save_predictions

N = len(TARGET_CLASSES)


class PredictionFileTest(unittest.TestCase):
    def test_rows_follow_the_requested_items_not_the_file_order(self):
        items = [{"id": f"d::c{i}"} for i in range(3)]
        probs = np.arange(3 * N, dtype=float).reshape(3, N)
        with tempfile.TemporaryDirectory() as tmp:
            save_predictions(Path(tmp), items, probs, items, probs + 100)
            got = load_probs(Path(tmp), "test", [items[2], items[0]])
        np.testing.assert_allclose(got, (probs + 100)[[2, 0]])

    def test_missing_item_is_an_error(self):
        items = [{"id": "d::c0"}]
        with tempfile.TemporaryDirectory() as tmp:
            save_predictions(Path(tmp), items, np.zeros((1, N)), items, np.zeros((1, N)))
            with self.assertRaises(KeyError):
                load_probs(Path(tmp), "val", [{"id": "other::c0"}])


class ChooseBlendTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.labels = (rng.random((600, N)) < 0.2).astype(int)
        self.groups = np.repeat([f"doc{i}" for i in range(60)], 10)
        self.noise = lambda: rng.normal(0, 0.45, self.labels.shape)
        self.good = lambda: np.clip(0.3 + 0.4 * self.labels + self.noise(), 0, 1)

    def test_two_independent_models_are_mixed(self):
        choice = choose_blend({"a": self.good()}, self.good(), self.labels, self.groups)
        self.assertGreater(choice["deberta_weight"], 0.0)
        self.assertLess(choice["deberta_weight"], 1.0)

    def test_better_candidate_is_chosen(self):
        useless = np.random.default_rng(2).random(self.labels.shape)
        choice = choose_blend({"useless": useless, "good": self.good()}, useless, self.labels, self.groups)
        self.assertEqual(choice["candidate"], "good")

    def test_useless_deberta_gets_no_weight_but_best_one_is_still_named(self):
        rng = np.random.default_rng(3)
        perfect = np.where(self.labels, 0.9, 0.1)
        weak = np.clip(0.5 + 0.05 * self.labels + rng.normal(0, 0.3, self.labels.shape), 0, 1)
        choice = choose_blend({"random": rng.random(self.labels.shape), "weak": weak}, perfect, self.labels, self.groups)
        self.assertEqual((choice["candidate"], choice["deberta_weight"]), ("weak", 0.0))


if __name__ == "__main__":
    unittest.main()
