from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import blend
from blend import choose_blend
from config import TARGET_CLASSES
from metrics import tune_thresholds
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


class ReportTest(unittest.TestCase):
    """The test split may only be scored: thresholds, model and weight come from validation."""

    def test_changing_the_test_split_changes_no_choice(self):
        rng = np.random.default_rng(4)
        val_labels = (rng.random((200, N)) < 0.3).astype(int)
        val_probs = np.clip(0.25 + 0.3 * val_labels + rng.normal(0, 0.1, val_labels.shape), 0, 1)
        same, shifted = (self.run_blend(val_labels, val_probs, shift) for shift in (0.0, 0.4))
        for split in ("test", "test_full"):
            for name in ("blend", "deberta", "tfidf"):
                self.assertEqual(same[split][name]["thresholds"], shifted[split][name]["thresholds"])
                self.assertEqual(same[split][name]["thresholds"], tune_thresholds(val_probs, val_labels))
        self.assertEqual(same["deberta_weight"], shifted["deberta_weight"])
        self.assertNotEqual(same["test"]["blend"]["macro_f1"], shifted["test"]["blend"]["macro_f1"])

    def test_report_states_the_gain_over_tfidf(self):
        labels = (np.random.default_rng(5).random((200, N)) < 0.3).astype(int)
        report = self.run_blend(labels, np.where(labels, 0.9, 0.1), 0.0)
        self.assertEqual(report["test"]["blend_gain_over_tfidf_ci95"], [0.0, 0.0])

    def run_blend(self, labels: np.ndarray, probs: np.ndarray, test_shift: float) -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = {s: [{"id": f"{s}{i}", "doc_title": f"{s}{i // 10}", "labels": row.tolist()} for i, row in enumerate(labels)] for s in ("val", "test")}
            for split, rows in items.items():
                for suffix in ("", "_full"):
                    (root / f"{split}{suffix}.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            for model in ("deberta", "tfidf"):
                (root / model).mkdir()
                save_predictions(root / model, items["val"], probs, items["test"], np.clip(probs + test_shift, 0, 1))
            argv = ["blend.py", "--data-dir", tmp, "--candidates", str(root / "deberta"), "--tfidf-dir", str(root / "tfidf"), "--out-file", str(root / "r.json")]
            with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                blend.main()
            return json.loads((root / "r.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
