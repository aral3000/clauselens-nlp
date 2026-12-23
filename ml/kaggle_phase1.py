"""Kaggle T4 script for the full Phase 1 run (kernel: clauselens-nlp-phase-1)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

WORK = Path("/kaggle/working")
REPO_DIR = WORK / "clauselens-nlp"
DATA = "ml/data/processed"
DATA_ALL = "ml/data/processed_all"
TFIDF = "ml/artifacts/tfidf"
BLEND_REPORT = "ml/eval_reports/blend_report.json"
# (output dir, data dir, epochs): 8 negatives per positive, then every negative.
MODELS = [
    ("ml/artifacts/deberta-r8", DATA, "4"),
    ("ml/artifacts/deberta-all", DATA_ALL, "3"),
]


def run(cmd: list[str], cwd: Path | None = None) -> None:
    print(f"\n>>> RUN: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd=str(cwd) if cwd else None)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed ({res.returncode}): {' '.join(cmd)}")


def run_ml(script: str, *args: str) -> None:
    run([sys.executable, f"ml/{script}", *args], cwd=REPO_DIR)


def keep_dir(path: str) -> None:
    """Copy a result to the kernel output right away: later steps can fail, and GPU time is limited."""
    shutil.copytree(REPO_DIR / path, WORK / Path(path).name, dirs_exist_ok=True)


def main() -> None:
    run(["nvidia-smi"])
    if REPO_DIR.exists():
        shutil.rmtree(REPO_DIR)
    run(["git", "clone", "https://github.com/aral3000/clauselens-nlp.git", str(REPO_DIR)])

    # Reuse Kaggle's preinstalled CUDA PyTorch/transformers; only add ONNX Runtime + small utilities.
    run([
        sys.executable, "-m", "pip", "install", "-q",
        "onnx>=1.16,<2.0",
        "onnxruntime>=1.19,<1.23",
        "huggingface_hub>=0.25",
        "psutil>=5.9",
        "sentencepiece>=0.2",
        "protobuf>=4.25",
    ])

    # Both runs share the same contract split and the same val/test files; only the training negatives differ.
    run_ml("prepare_cuad.py", "--out-dir", DATA, "--max-neg-ratio", "8")
    run_ml("prepare_cuad.py", "--out-dir", DATA_ALL, "--max-neg-ratio", "0")

    run_ml("tfidf_model.py", "--train-file", f"{DATA_ALL}/train.jsonl", "--data-dir", DATA, "--output-dir", TFIDF)
    keep_dir(TFIDF)

    for out_dir, data_dir, epochs in MODELS:
        run_ml(
            "train_deberta.py",
            "--model-name", "microsoft/deberta-v3-base",
            "--data-dir", data_dir,
            "--epochs", epochs,
            "--batch-size", "8",
            "--grad-accum", "2",
            "--lr", "2e-5",
            "--max-length", "384",
            "--loss", "bce",
            "--output-dir", out_dir,
        )
        keep_dir(out_dir)

    run_ml("blend.py", "--candidates", *[m[0] for m in MODELS], "--tfidf-dir", TFIDF, "--data-dir", DATA, "--out-file", BLEND_REPORT)
    shutil.copy2(REPO_DIR / BLEND_REPORT, WORK / "blend_report.json")
    model_dir = json.loads((WORK / "blend_report.json").read_text(encoding="utf-8"))["model_dir"]

    run_ml(
        "export_onnx_int8.py",
        "--model-dir", model_dir,
        "--onnx-fp32-dir", "ml/artifacts/deberta-cuad-onnx-fp32",
        "--onnx-int8-dir", "ml/artifacts/deberta-cuad-onnx-int8",
        "--parity-file", f"{DATA}/val.jsonl",
    )
    shutil.make_archive(str(WORK / "clauselens-deberta-int8"), "zip", REPO_DIR / "ml/artifacts/deberta-cuad-onnx-int8")

    run_ml("export_nli_onnx.py", "--onnx-fp32-dir", "ml/artifacts/nli-onnx-fp32", "--onnx-int8-dir", "ml/artifacts/nli-onnx-int8")
    shutil.make_archive(str(WORK / "clauselens-nli-int8"), "zip", REPO_DIR / "ml/artifacts/nli-onnx-int8")

    run_ml(
        "benchmark.py",
        "--fp32-dir", model_dir,
        "--onnx-fp32-dir", "ml/artifacts/deberta-cuad-onnx-fp32",
        "--onnx-int8-dir", "ml/artifacts/deberta-cuad-onnx-int8",
        "--blend-file", BLEND_REPORT,
        "--tfidf-dir", TFIDF,
        "--test-file", f"{DATA}/test.jsonl",
        "--out-file", str(WORK / "benchmark_summary.json"),
        "--latency-samples", "100",
    )
    shutil.copy2(REPO_DIR / DATA / "dataset_stats.json", WORK / "dataset_stats.json")

    # Delete the cloned scratch repo so Kaggle only exposes the final outputs.
    shutil.rmtree(REPO_DIR, ignore_errors=True)
    print("OUTPUT FILES:", sorted(p.name for p in WORK.iterdir()))


if __name__ == "__main__":
    main()
