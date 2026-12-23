from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import prepare_cuad


def fake_docs() -> dict:
    docs = {}
    for d in range(40):
        paras = [f"Contract {d} paragraph {p} has enough characters to be kept as a chunk." for p in range(30)]
        text = "\n\n".join(paras)
        start = text.index(paras[d % 30])
        docs[f"doc{d}"] = {"context": text, "spans": [(start, start + 50, d % 2)]}
    return docs


class FullSplitTest(unittest.TestCase):
    def test_full_splits_keep_every_negative_and_contain_the_sampled_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["prepare_cuad.py", "--out-dir", tmp]
            with mock.patch.object(prepare_cuad, "load_cuad_docs", lambda _: fake_docs()), mock.patch.object(sys, "argv", argv):
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare_cuad.main()
            for split in ("val", "test"):
                full = [json.loads(x) for x in (Path(tmp) / f"{split}_full.jsonl").open(encoding="utf-8")]
                sampled = [json.loads(x) for x in (Path(tmp) / f"{split}.jsonl").open(encoding="utf-8")]
                self.assertEqual(len(full), 30 * len({x["doc_title"] for x in full}))
                self.assertLess(len(sampled), len(full))
                self.assertLessEqual({x["id"] for x in sampled}, {x["id"] for x in full})


if __name__ == "__main__":
    unittest.main()
