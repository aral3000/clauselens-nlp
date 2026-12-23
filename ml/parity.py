"""Detect INT8 models whose outputs no longer follow their FP32 source."""

from __future__ import annotations

import numpy as np


def relative_logit_error(ref: np.ndarray, cand: np.ndarray) -> float:
    """Mean logit error relative to the spread of `ref`: 0 = identical, 1 = no better than a constant output."""
    ref, cand = np.asarray(ref, dtype=np.float64), np.asarray(cand, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(f"Logit shapes differ: {ref.shape} vs {cand.shape}")
    spread = np.abs(ref - ref.mean(axis=0)).mean()
    if not spread > 0:
        raise ValueError("Reference logits do not vary; use more diverse parity texts.")
    if not np.isfinite(cand).all():
        return float("inf")
    return float(np.abs(cand - ref).mean() / spread)


def check_parity(ref: np.ndarray, cand: np.ndarray, max_error: float = 0.5) -> float:
    error = relative_logit_error(ref, cand)
    if error > max_error:
        raise RuntimeError(f"INT8 model diverged from FP32: relative logit error {error:.3f} > {max_error}")
    return error


def select_parity_texts(items: list[dict], n: int = 64) -> list[str]:
    """Take up to half the sample from positive segments, which are rare in CUAD."""
    pos = [ex["text"] for ex in items if any(ex["labels"])]
    neg = [ex["text"] for ex in items if not any(ex["labels"])]
    chosen = pos[: n // 2]
    return chosen + neg[: n - len(chosen)]
