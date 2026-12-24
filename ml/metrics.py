"""Threshold tuning, Macro-F1, latency and goal checks shared by training, blending and benchmarking."""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np

from config import TARGET_CLASSES

THRESHOLD_GRID = np.linspace(0.05, 0.95, 37)


def per_class_f1(labels: np.ndarray, preds: np.ndarray) -> np.ndarray:
    labels, preds = labels.astype(bool), preds.astype(bool)
    hits = (labels & preds).sum(axis=0)
    total = labels.sum(axis=0) + preds.sum(axis=0)
    return np.divide(2.0 * hits, total, out=np.zeros(labels.shape[1]), where=total > 0)


def _tune(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    scores = np.stack([per_class_f1(labels, probs >= t) for t in THRESHOLD_GRID])
    return THRESHOLD_GRID[scores.argmax(axis=0)]


def _as_array(thresholds: dict[str, float]) -> np.ndarray:
    return np.array([thresholds[name] for name in TARGET_CLASSES])


def apply_thresholds(probs: np.ndarray, thresholds: dict[str, float]) -> np.ndarray:
    return probs >= _as_array(thresholds)


def tune_thresholds(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {name: round(float(t), 4) for name, t in zip(TARGET_CLASSES, _tune(probs, labels))}


def eval_with_thresholds(probs: np.ndarray, labels: np.ndarray, thresholds: dict[str, float]) -> dict:
    scores = per_class_f1(labels, apply_thresholds(probs, thresholds))
    return {
        "macro_f1": round(float(scores.mean()), 4),
        "per_class_f1": {name: round(float(s), 4) for name, s in zip(TARGET_CLASSES, scores)},
    }


def cross_fitted_macro_f1(probs: np.ndarray, labels: np.ndarray, groups: np.ndarray, folds: int = 5, seed: int = 0) -> float:
    """Score each contract with thresholds tuned on other contracts, so tuning cannot inflate the result."""
    docs = np.random.default_rng(seed).permutation(np.unique(groups))
    preds = np.zeros(labels.shape, dtype=bool)
    for held_out_docs in np.array_split(docs, folds):
        held_out = np.isin(groups, held_out_docs)
        preds[held_out] = probs[held_out] >= _tune(probs[~held_out], labels[~held_out])
    return float(per_class_f1(labels, preds).mean())


def _resampled_rows(groups: np.ndarray, rounds: int, seed: int) -> Iterator[np.ndarray]:
    """Row indices for each bootstrap round, drawing whole contracts with replacement."""
    rng = np.random.default_rng(seed)
    docs = np.unique(groups)
    rows = {doc: np.flatnonzero(groups == doc) for doc in docs}
    for _ in range(rounds):
        yield np.concatenate([rows[doc] for doc in rng.choice(docs, len(docs))])


def _interval(scores: list[float]) -> list[float]:
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]


def bootstrap_ci(probs: np.ndarray, labels: np.ndarray, thresholds: dict[str, float], groups: np.ndarray, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% Macro-F1 interval from resampling whole contracts."""
    preds = apply_thresholds(probs, thresholds)
    return _interval([per_class_f1(labels[idx], preds[idx]).mean() for idx in _resampled_rows(groups, rounds, seed)])


def bootstrap_gain_ci(preds: np.ndarray, base_preds: np.ndarray, labels: np.ndarray, groups: np.ndarray, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% interval of the Macro-F1 gain over a baseline, scoring both models on the same resampled contracts."""
    return _interval([
        per_class_f1(labels[idx], preds[idx]).mean() - per_class_f1(labels[idx], base_preds[idx]).mean()
        for idx in _resampled_rows(groups, rounds, seed)
    ])


def latency_summary(passes_ms: list[list[float]]) -> dict[str, float]:
    """Percentiles over segments, using each segment's median time across passes to dampen noise."""
    per_segment = np.median(np.asarray(passes_ms, dtype=np.float64), axis=0)
    p50, p95, p99 = np.percentile(per_segment, [50, 95, 99])
    return {
        "p50_ms": round(float(p50), 2),
        "p95_ms": round(float(p95), 2),
        "p99_ms": round(float(p99), 2),
        "mean_ms": round(float(per_segment.mean()), 2),
    }


def phase1_gate(pytorch: dict, int8: dict) -> dict:
    """Compare the INT8 result with the three Phase 1 goals."""
    latency_reduction = round((1.0 - int8["p95_ms"] / pytorch["p95_ms"]) * 100.0, 2)
    f1_drop = round((pytorch["macro_f1"] - int8["macro_f1"]) * 100.0, 2)
    gate = {
        "macro_f1_min_0_80": int8["macro_f1"] >= 0.80,
        "latency_reduction_pct": latency_reduction,
        "latency_reduction_min_40pct": latency_reduction >= 40.0,
        "f1_drop_pp": f1_drop,
        "f1_drop_max_1_5pp": f1_drop <= 1.5,
    }
    gate["all_passed"] = gate["macro_f1_min_0_80"] and gate["latency_reduction_min_40pct"] and gate["f1_drop_max_1_5pp"]
    return gate
