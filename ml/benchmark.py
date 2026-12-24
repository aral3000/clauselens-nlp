"""Fair CPU benchmark comparing PyTorch FP32 vs ONNX FP32 vs ONNX INT8."""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from collections.abc import Callable
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from blend import mix
from metrics import eval_with_thresholds, latency_summary, phase1_gate
from predictions import load_jsonl

Blend = Callable[[np.ndarray, list[str]], np.ndarray]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def dir_model_size_mb(path: Path, ext: str) -> float:
    return round(sum(p.stat().st_size for p in path.rglob(f"*{ext}") if "optimized" not in p.parts) / 1e6, 2)


def cpu_name() -> str:
    info = Path("/proc/cpuinfo")
    names = [line.split(":", 1)[1].strip() for line in info.read_text().splitlines() if line.startswith("model name")] if info.exists() else []
    return names[0] if names else platform.processor() or platform.machine()


def code_version() -> str:
    """Commit of this repository, marked -dirty when files were changed after it."""
    res = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=Path(__file__).parent, capture_output=True, text=True)
    return res.stdout.strip() or "unknown"


def time_passes(predict: Callable[[dict], object], feeds: list[dict], passes: int) -> list[list[float]]:
    """Milliseconds per segment, per pass. Tokenization is done beforehand and not timed."""
    out = []
    for _ in range(passes):
        times = []
        for feed in feeds:
            t0 = time.perf_counter()
            predict(feed)
            times.append((time.perf_counter() - t0) * 1000.0)
        out.append(times)
    return out


def score(probs: np.ndarray, items: list[dict], labels: np.ndarray, blend: Blend, thresholds: dict, deberta_thresholds: dict) -> dict:
    return {
        **eval_with_thresholds(blend(probs, [ex["text"] for ex in items]), labels, thresholds),
        "deberta_only_macro_f1": eval_with_thresholds(probs, labels, deberta_thresholds)["macro_f1"],
    }


def benchmark_pytorch(model_dir: Path, model_variant: str, tokenizer, items: list[dict], labels: np.ndarray, thresholds: dict, deberta_thresholds: dict, blend: Blend, max_length: int, latency_samples: int, passes: int) -> dict:
    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to("cpu").eval()

    # Warm-up
    warm = tokenizer(items[0]["text"], return_tensors="pt", truncation=True, max_length=max_length)
    with torch.no_grad():
        for _ in range(3):
            model(**warm)

    # Full test-set quality eval (batched)
    all_probs = []
    bs = 16
    with torch.no_grad():
        for i in range(0, len(items), bs):
            batch_txt = [ex["text"] for ex in items[i : i + bs]]
            enc = tokenizer(batch_txt, return_tensors="pt", truncation=True, padding=True, max_length=max_length)
            logits = model(**enc).logits.numpy()
            all_probs.append(sigmoid(logits))
    probs = np.vstack(all_probs)
    metrics = score(probs, items, labels, blend, thresholds, deberta_thresholds)

    # DeBERTa latency, one segment at a time
    feeds = [tokenizer(ex["text"], return_tensors="pt", truncation=True, max_length=max_length) for ex in items[:latency_samples]]
    with torch.no_grad():
        times_ms = time_passes(lambda feed: model(**feed), feeds, passes)

    size_mb = dir_model_size_mb(model_dir, ".safetensors")
    if size_mb == 0:
        size_mb = dir_model_size_mb(model_dir, ".bin")
    return {
        "model_variant": model_variant,
        "precision": "PYTORCH_FP32",
        **metrics,
        **latency_summary(times_ms),
        "model_size_mb": size_mb,
    }


def benchmark_onnx(onnx_dir: Path, model_variant: str, precision_label: str, tokenizer, items: list[dict], labels: np.ndarray, thresholds: dict, deberta_thresholds: dict, blend: Blend, max_length: int, latency_samples: int, passes: int) -> dict:
    onnx_files = sorted(p for p in onnx_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx file in {onnx_dir}")
    onnx_path = onnx_files[0]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in session.get_inputs()}

    def to_feed(texts: list[str]) -> dict[str, np.ndarray]:
        enc = tokenizer(texts, return_tensors="np", truncation=True, padding=True, max_length=max_length)
        return {k: v for k, v in enc.items() if k in input_names}

    # Warm-up
    warm_feed = to_feed([items[0]["text"]])
    for _ in range(5):
        session.run(None, warm_feed)

    # Full test-set quality eval (batched)
    all_probs = []
    bs = 16
    for i in range(0, len(items), bs):
        feed = to_feed([ex["text"] for ex in items[i : i + bs]])
        logits = session.run(None, feed)[0]
        all_probs.append(sigmoid(logits))
    probs = np.vstack(all_probs)
    metrics = score(probs, items, labels, blend, thresholds, deberta_thresholds)

    # DeBERTa latency, one segment at a time
    feeds = [to_feed([ex["text"]]) for ex in items[:latency_samples]]
    times_ms = time_passes(lambda feed: session.run(None, feed), feeds, passes)

    size_mb = round(onnx_path.stat().st_size / 1e6, 2)
    return {
        "model_variant": model_variant,
        "precision": precision_label,
        **metrics,
        **latency_summary(times_ms),
        "model_size_mb": size_mb,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32-dir", default="ml/artifacts/deberta-cuad-fp32")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/deberta-cuad-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/deberta-cuad-onnx-int8")
    parser.add_argument("--blend-file", default="", help="blend_report.json; scores every variant blended with the TF-IDF model. Latency always covers DeBERTa only.")
    parser.add_argument("--tfidf-dir", default="ml/artifacts/tfidf")
    parser.add_argument("--test-file", default="ml/data/processed/test.jsonl")
    parser.add_argument("--out-file", default="ml/eval_reports/benchmark_summary.json")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--latency-samples", type=int, default=100)
    parser.add_argument("--latency-passes", type=int, default=3)
    args = parser.parse_args()

    fp32_dir = Path(args.fp32_dir)
    if args.blend_file:
        report = json.loads(Path(args.blend_file).read_text(encoding="utf-8"))
        weight, thresholds = report["deberta_weight"], report["test"]["blend"]["thresholds"]
        deberta_thresholds = report["test"]["deberta"]["thresholds"]
        tfidf = joblib.load(Path(args.tfidf_dir) / "model.joblib")

        def blend(probs: np.ndarray, texts: list[str]) -> np.ndarray:
            return mix(probs, tfidf.predict_proba(texts), weight)
    else:
        weight, thresholds = 1.0, json.loads((fp32_dir / "thresholds.json").read_text(encoding="utf-8"))
        deberta_thresholds = thresholds

        def blend(probs: np.ndarray, texts: list[str]) -> np.ndarray:
            return probs
    cfg = json.loads((fp32_dir / "config.json").read_text(encoding="utf-8")) if (fp32_dir / "config.json").exists() else {}
    model_variant = str(cfg.get("_name_or_path") or "deberta-v3").split("/")[-1]
    items = load_jsonl(Path(args.test_file))
    labels = np.array([ex["labels"] for ex in items], dtype=int)
    tokenizer = AutoTokenizer.from_pretrained(str(fp32_dir))

    n_lat = min(args.latency_samples, len(items))
    print(f"Benchmarking {model_variant} on {len(items)} test segments ({args.latency_passes} latency passes over {n_lat} segments)...")

    pt_res = benchmark_pytorch(fp32_dir, model_variant, tokenizer, items, labels, thresholds, deberta_thresholds, blend, args.max_length, n_lat, args.latency_passes)
    onnx_fp32_res = benchmark_onnx(Path(args.onnx_fp32_dir), model_variant, "ONNX_FP32", tokenizer, items, labels, thresholds, deberta_thresholds, blend, args.max_length, n_lat, args.latency_passes)
    onnx_int8_res = benchmark_onnx(Path(args.onnx_int8_dir), model_variant, "ONNX_INT8", tokenizer, items, labels, thresholds, deberta_thresholds, blend, args.max_length, n_lat, args.latency_passes)

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "cpu": cpu_name(),
            "cpu_count": os.cpu_count(),
            "packages": {name: version(name) for name in ("torch", "transformers", "onnx", "onnxruntime", "scikit-learn", "numpy")},
            "code_version": code_version(),
        },
        "test_segments": len(items),
        "latency_samples": n_lat,
        "latency_passes": args.latency_passes,
        "deberta_weight": weight,
        "variants": [pt_res, onnx_fp32_res, onnx_int8_res],
        "phase1_gate": phase1_gate(pt_res, onnx_int8_res),
    }

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
