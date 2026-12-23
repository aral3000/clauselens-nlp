"""Fair CPU benchmark comparing PyTorch FP32 vs ONNX FP32 vs ONNX INT8."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import psutil
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from blend import mix
from metrics import eval_with_thresholds
from predictions import load_jsonl

Blend = Callable[[np.ndarray, list[str]], np.ndarray]


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def dir_model_size_mb(path: Path, ext: str) -> float:
    return round(sum(p.stat().st_size for p in path.rglob(f"*{ext}") if "optimized" not in p.parts) / 1e6, 2)


def latency_summary(times_ms: list[float]) -> dict[str, float]:
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "mean_ms": round(float(arr.mean()), 2),
    }


def benchmark_pytorch(model_dir: Path, model_variant: str, tokenizer, items: list[dict], labels: np.ndarray, thresholds: dict, blend: Blend, max_length: int, latency_samples: int) -> dict:
    proc = psutil.Process(os.getpid())
    gc.collect()
    base_rss = proc.memory_info().rss

    model = AutoModelForSequenceClassification.from_pretrained(str(model_dir)).to("cpu").eval()
    peak_rss = max(base_rss, proc.memory_info().rss)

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
            peak_rss = max(peak_rss, proc.memory_info().rss)
    probs = np.vstack(all_probs)
    metrics = eval_with_thresholds(blend(probs, [ex["text"] for ex in items]), labels, thresholds)

    # Single-segment CPU latency
    times_ms = []
    with torch.no_grad():
        for ex in items[:latency_samples]:
            enc = tokenizer(ex["text"], return_tensors="pt", truncation=True, max_length=max_length)
            t0 = time.perf_counter()
            blend(sigmoid(model(**enc).logits.numpy()), [ex["text"]])
            times_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = dir_model_size_mb(model_dir, ".safetensors")
    if size_mb == 0:
        size_mb = dir_model_size_mb(model_dir, ".bin")
    return {
        "model_variant": model_variant,
        "precision": "PYTORCH_FP32",
        **metrics,
        **latency_summary(times_ms),
        "model_size_mb": size_mb,
        "peak_ram_rss_mb": round(peak_rss / 1e6, 2),
    }


def benchmark_onnx(onnx_dir: Path, model_variant: str, precision_label: str, tokenizer, items: list[dict], labels: np.ndarray, thresholds: dict, blend: Blend, max_length: int, latency_samples: int) -> dict:
    proc = psutil.Process(os.getpid())
    gc.collect()
    base_rss = proc.memory_info().rss

    onnx_files = sorted(p for p in onnx_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx file in {onnx_dir}")
    onnx_path = onnx_files[0]

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(str(onnx_path), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    input_names = {inp.name for inp in session.get_inputs()}
    peak_rss = max(base_rss, proc.memory_info().rss)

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
        peak_rss = max(peak_rss, proc.memory_info().rss)
    probs = np.vstack(all_probs)
    metrics = eval_with_thresholds(blend(probs, [ex["text"] for ex in items]), labels, thresholds)

    # Single-segment CPU latency
    times_ms = []
    for ex in items[:latency_samples]:
        feed = to_feed([ex["text"]])
        t0 = time.perf_counter()
        blend(sigmoid(session.run(None, feed)[0]), [ex["text"]])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    size_mb = round(onnx_path.stat().st_size / 1e6, 2)
    return {
        "model_variant": model_variant,
        "precision": precision_label,
        **metrics,
        **latency_summary(times_ms),
        "model_size_mb": size_mb,
        "peak_ram_rss_mb": round(peak_rss / 1e6, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fp32-dir", default="ml/artifacts/deberta-cuad-fp32")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/deberta-cuad-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/deberta-cuad-onnx-int8")
    parser.add_argument("--blend-file", default="", help="blend_report.json; adds the TF-IDF model to every variant, latency included.")
    parser.add_argument("--tfidf-dir", default="ml/artifacts/tfidf")
    parser.add_argument("--test-file", default="ml/data/processed/test.jsonl")
    parser.add_argument("--out-file", default="ml/eval_reports/benchmark_summary.json")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--latency-samples", type=int, default=100)
    args = parser.parse_args()

    fp32_dir = Path(args.fp32_dir)
    if args.blend_file:
        report = json.loads(Path(args.blend_file).read_text(encoding="utf-8"))
        weight, thresholds = report["deberta_weight"], report["test"]["blend"]["thresholds"]
        tfidf = joblib.load(Path(args.tfidf_dir) / "model.joblib")

        def blend(probs: np.ndarray, texts: list[str]) -> np.ndarray:
            return mix(probs, tfidf.predict_proba(texts), weight)
    else:
        weight, thresholds = 1.0, json.loads((fp32_dir / "thresholds.json").read_text(encoding="utf-8"))

        def blend(probs: np.ndarray, texts: list[str]) -> np.ndarray:
            return probs
    cfg = json.loads((fp32_dir / "config.json").read_text(encoding="utf-8")) if (fp32_dir / "config.json").exists() else {}
    model_variant = str(cfg.get("_name_or_path") or "deberta-v3").split("/")[-1]
    items = load_jsonl(Path(args.test_file))
    labels = np.array([ex["labels"] for ex in items], dtype=int)
    tokenizer = AutoTokenizer.from_pretrained(str(fp32_dir))

    n_lat = min(args.latency_samples, len(items))
    print(f"Benchmarking {model_variant} on {len(items)} test segments ({n_lat} latency runs on CPU)...")

    pt_res = benchmark_pytorch(fp32_dir, model_variant, tokenizer, items, labels, thresholds, blend, args.max_length, n_lat)
    onnx_fp32_res = benchmark_onnx(Path(args.onnx_fp32_dir), model_variant, "ONNX_FP32", tokenizer, items, labels, thresholds, blend, args.max_length, n_lat)
    onnx_int8_res = benchmark_onnx(Path(args.onnx_int8_dir), model_variant, "ONNX_INT8", tokenizer, items, labels, thresholds, blend, args.max_length, n_lat)

    speedup_pct = round((1.0 - onnx_int8_res["p95_ms"] / max(pt_res["p95_ms"], 1e-6)) * 100.0, 2)
    f1_drop_pp = round((pt_res["macro_f1"] - onnx_int8_res["macro_f1"]) * 100.0, 2)

    gate = {
        "macro_f1_min_0_80": onnx_int8_res["macro_f1"] >= 0.80,
        "latency_reduction_pct": speedup_pct,
        "latency_reduction_min_40pct": speedup_pct >= 40.0,
        "f1_drop_pp": f1_drop_pp,
        "f1_drop_max_1_5pp": f1_drop_pp <= 1.5,
    }
    gate["all_passed"] = bool(gate["macro_f1_min_0_80"] and gate["latency_reduction_min_40pct"] and gate["f1_drop_max_1_5pp"])

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": platform.python_version(),
            "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count(),
        },
        "test_segments": len(items),
        "latency_samples": n_lat,
        "deberta_weight": weight,
        "variants": [pt_res, onnx_fp32_res, onnx_int8_res],
        "phase1_gate": gate,
    }

    out_path = Path(args.out_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
