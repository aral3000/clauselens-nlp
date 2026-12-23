"""The Kaggle run must keep weights and reports even when a later step fails."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import kaggle_phase1


def option(cmd: list[str], name: str) -> str:
    return cmd[cmd.index(name) + 1]


class OutputsSurviveTest(unittest.TestCase):
    def run_until(self, failing_script: str, work: Path) -> list[list[str]]:
        repo, commands = work / "clauselens-nlp", []

        def fake_run(cmd, cwd=None):
            commands.append(cmd)
            if failing_script in cmd:
                raise RuntimeError("step failed")
            if "--output-dir" in cmd:
                out = repo / option(cmd, "--output-dir")
                out.mkdir(parents=True)
                (out / "model.safetensors").write_bytes(out.name.encode())
            if "--onnx-int8-dir" in cmd:
                (repo / option(cmd, "--onnx-int8-dir")).mkdir(parents=True)
            if "ml/blend.py" in cmd:
                chosen = cmd[cmd.index("--candidates") + 2]
                out = repo / option(cmd, "--out-file")
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps({"model_dir": chosen}))

        with mock.patch.multiple(kaggle_phase1, WORK=work, REPO_DIR=repo, run=fake_run):
            with self.assertRaisesRegex(RuntimeError, "step failed"):
                kaggle_phase1.main()
        return commands

    def test_both_fp32_models_survive_a_failed_blend(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_until("ml/blend.py", Path(tmp))
            saved = sorted(p.parent.name for p in Path(tmp).glob("deberta-*/model.safetensors"))
            self.assertEqual(saved, ["deberta-all", "deberta-r8"])

    def test_report_survives_a_failed_export(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_until("ml/export_onnx_int8.py", Path(tmp))
            self.assertTrue((Path(tmp) / "blend_report.json").exists())

    def test_export_uses_the_model_chosen_by_the_blend(self):
        with tempfile.TemporaryDirectory() as tmp:
            commands = self.run_until("ml/export_nli_onnx.py", Path(tmp))
            export = next(c for c in commands if "ml/export_onnx_int8.py" in c)
            blend = next(c for c in commands if "ml/blend.py" in c)
            self.assertEqual(option(export, "--model-dir"), blend[blend.index("--candidates") + 2])


if __name__ == "__main__":
    unittest.main()
