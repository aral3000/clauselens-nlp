"""Store class probabilities by segment id, so models can be compared without rerunning them."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_predictions(out_dir: Path, val_items: list[dict], val_probs: np.ndarray, test_items: list[dict], test_probs: np.ndarray) -> None:
    np.savez_compressed(
        out_dir / "predictions.npz",
        val_ids=np.array([ex["id"] for ex in val_items]),
        val_probs=np.asarray(val_probs, dtype=np.float32),
        test_ids=np.array([ex["id"] for ex in test_items]),
        test_probs=np.asarray(test_probs, dtype=np.float32),
    )


def load_probs(model_dir: Path, split: str, items: list[dict]) -> np.ndarray:
    with np.load(model_dir / "predictions.npz") as data:
        row = {seg_id: i for i, seg_id in enumerate(data[f"{split}_ids"].tolist())}
        return data[f"{split}_probs"][[row[ex["id"]] for ex in items]].astype(np.float64)
