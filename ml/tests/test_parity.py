"""Run with: python -m unittest discover -s ml/tests"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from parity import check_parity, relative_logit_error, select_parity_texts

REF = np.array([[4.0, -4.0], [-4.0, 4.0], [3.0, -3.0], [-3.0, 3.0]])


class RelativeLogitErrorTest(unittest.TestCase):
    def test_identical_logits_have_zero_error(self):
        self.assertEqual(relative_logit_error(REF, REF.copy()), 0.0)

    def test_model_that_ignores_its_input_scores_one(self):
        constant = np.tile(REF.mean(axis=0), (len(REF), 1))
        self.assertAlmostEqual(relative_logit_error(REF, constant), 1.0)

    def test_nan_output_counts_as_infinite_error(self):
        broken = REF.copy()
        broken[0, 0] = np.nan
        self.assertEqual(relative_logit_error(REF, broken), float("inf"))

    def test_mismatched_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            relative_logit_error(REF, REF[:, :1])

    def test_reference_without_variation_is_rejected(self):
        with self.assertRaises(ValueError):
            relative_logit_error(np.ones((4, 2)), np.ones((4, 2)))


class CheckParityTest(unittest.TestCase):
    def test_small_rounding_noise_passes_and_returns_error(self):
        self.assertAlmostEqual(check_parity(REF, REF + 0.35, max_error=0.5), 0.1)

    def test_collapsed_model_raises(self):
        with self.assertRaisesRegex(RuntimeError, "INT8"):
            check_parity(REF, np.zeros_like(REF) - 5.0, max_error=0.5)


class SelectParityTextsTest(unittest.TestCase):
    def test_rare_positives_fill_half_of_the_sample(self):
        items = [{"text": f"neg{i}", "labels": [0, 0]} for i in range(90)]
        items += [{"text": f"pos{i}", "labels": [0, 1]} for i in range(10)]
        texts = select_parity_texts(items, 8)
        self.assertEqual(len(texts), 8)
        self.assertEqual(sum(t.startswith("pos") for t in texts), 4)


if __name__ == "__main__":
    unittest.main()
