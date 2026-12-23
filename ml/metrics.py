"""Threshold tuning and Macro-F1 scoring shared by training, blending and benchmarking."""

from __future__ import annotations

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


def tune_thresholds(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    return {name: round(float(t), 4) for name, t in zip(TARGET_CLASSES, _tune(probs, labels))}


def eval_with_thresholds(probs: np.ndarray, labels: np.ndarray, thresholds: dict[str, float]) -> dict:
    scores = per_class_f1(labels, probs >= _as_array(thresholds))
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


def bootstrap_ci(probs: np.ndarray, labels: np.ndarray, thresholds: dict[str, float], groups: np.ndarray, rounds: int = 1000, seed: int = 0) -> list[float]:
    """95% Macro-F1 interval from resampling whole contracts."""
    preds = probs >= _as_array(thresholds)
    rng = np.random.default_rng(seed)
    docs = np.unique(groups)
    rows = {doc: np.flatnonzero(groups == doc) for doc in docs}
    scores = []
    for _ in range(rounds):
        idx = np.concatenate([rows[doc] for doc in rng.choice(docs, len(docs))])
        scores.append(per_class_f1(labels[idx], preds[idx]).mean())
    return [round(float(v), 4) for v in np.percentile(scores, [2.5, 97.5])]
