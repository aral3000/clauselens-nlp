from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TARGET_CLASSES
from tfidf_model import build_model


class TfidfModelTest(unittest.TestCase):
    def test_each_class_gets_its_own_probability_column(self):
        texts, labels = [], []
        for i in range(12):
            for c in range(len(TARGET_CLASSES)):
                texts.append(f"keyword{c} clause wording number{i}")
                labels.append([int(c == k) for k in range(len(TARGET_CLASSES))])
        model = build_model().fit(texts, labels)
        probs = model.predict_proba(["keyword3 clause wording"])
        self.assertEqual(probs.shape, (1, len(TARGET_CLASSES)))
        self.assertEqual(int(probs[0].argmax()), 3)


if __name__ == "__main__":
    unittest.main()
