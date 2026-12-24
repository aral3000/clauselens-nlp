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
from config import TARGET_CLASSES


def fake_docs() -> dict:
    docs = {}
    for d in range(40):
        paras = [f"Contract {d} paragraph {p} has enough characters to be kept as a chunk." for p in range(30)]
        text = "\n\n".join(paras)
        start = text.index(paras[d % 30])
        docs[f"doc{d}"] = {"context": text, "spans": [(start, start + 50, d % 2)]}
    return docs


class CategoryMappingTest(unittest.TestCase):
    def test_cuad_categories_map_to_the_eight_classes(self):
        expected = {
            "Uncapped Liability": "Uncapped Liability",
            "Renewal Term": "Auto-Renewal / Renewal Term",
            "Notice Period To Terminate Renewal": "Auto-Renewal / Renewal Term",
            "Termination For Convenience": "Termination for Convenience",
            "Non-Compete": "Non-Compete / Exclusivity",
            "Exclusivity": "Non-Compete / Exclusivity",
            "Ip Ownership Assignment": "IP Ownership Assignment",
            "Liquidated Damages": "Liquidated Damages",
            "Audit Rights": "Audit Rights",
            "Governing Law": "Governing Law",
        }
        question = 'Highlight the parts (if any) of this contract related to "{}" that should be reviewed by a lawyer.'
        self.assertEqual({k: prepare_cuad.extract_target_class(question.format(k)) for k in expected}, expected)
        self.assertEqual(set(expected.values()), set(TARGET_CLASSES))
        for other in ("Cap On Liability", "Parties", "Expiration Date", "Anti-Assignment"):
            self.assertIsNone(prepare_cuad.extract_target_class(question.format(other)), other)


class FullSplitTest(unittest.TestCase):
    def test_written_files_share_no_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["prepare_cuad.py", "--out-dir", tmp]
            with mock.patch.object(prepare_cuad, "load_cuad_docs", lambda _: fake_docs()), mock.patch.object(sys, "argv", argv):
                with contextlib.redirect_stdout(io.StringIO()):
                    prepare_cuad.main()
            docs = {s: {json.loads(x)["doc_title"] for x in (Path(tmp) / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()} for s in ("train", "val", "test", "val_full", "test_full")}
            stats = json.loads((Path(tmp) / "dataset_stats.json").read_text(encoding="utf-8"))
        for held_out in ("val", "test", "val_full", "test_full"):
            self.assertTrue(docs[held_out])
            self.assertFalse(docs["train"] & docs[held_out], held_out)
        self.assertFalse(docs["val_full"] & docs["test_full"])
        self.assertEqual(sum(stats["contracts"].values()), 40)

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
