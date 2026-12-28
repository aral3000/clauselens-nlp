from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import TARGET_CLASSES
from export_web import export_model
from tfidf_model import build_model


class ExportWebTest(unittest.TestCase):
    def test_exported_files_give_the_same_probabilities_as_the_model(self):
        texts, labels = [], []
        for i in range(12):
            for c in range(len(TARGET_CLASSES)):
                texts.append(f"keyword{c} clause wording number{i}")
                labels.append([int(c == k) for k in range(len(TARGET_CLASSES))])
        model = build_model().fit(texts, labels)
        cutoffs = {name: 0.5 for name in TARGET_CLASSES}

        with tempfile.TemporaryDirectory() as tmp:
            export_model(model, cutoffs, Path(tmp))
            meta = json.loads((Path(tmp) / "model.json").read_text(encoding="utf-8"))
            terms = (Path(tmp) / "vocab.txt").read_text(encoding="utf-8").split("\n")
            raw = (Path(tmp) / "weights.dat").read_bytes()

        n = meta["terms"]
        idf = np.frombuffer(raw, dtype="<f4", count=n)
        coef = np.frombuffer(raw, dtype="<i2", offset=4 * n).reshape(len(TARGET_CLASSES), n)
        self.assertEqual(meta["classes"], TARGET_CLASSES)
        self.assertEqual(terms, sorted(model[0].vocabulary_, key=model[0].vocabulary_.get))

        counts = np.zeros(n)
        for term in ("keyword3", "clause", "wording", "keyword3 clause", "clause wording"):
            counts[terms.index(term)] = 1
        x = counts * idf
        x /= np.linalg.norm(x)
        logits = (coef * np.array(meta["scale"])[:, None]) @ x + np.array(meta["intercept"])
        expected = model.predict_proba(["keyword3 clause wording"])[0]
        np.testing.assert_allclose(1 / (1 + np.exp(-logits)), expected, atol=1e-3)


if __name__ == "__main__":
    unittest.main()
