"""Pick the DeBERTa model and its TF-IDF blend weight on validation, then report the test splits once."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from metrics import apply_thresholds, bootstrap_ci, bootstrap_gain_ci, cross_fitted_macro_f1, eval_with_thresholds, tune_thresholds
from predictions import load_jsonl, load_probs

WEIGHTS = [round(w * 0.1, 1) for w in range(11)]


def mix(deberta: np.ndarray, tfidf: np.ndarray, weight: float) -> np.ndarray:
    return weight * deberta + (1.0 - weight) * tfidf


def choose_blend(candidates: dict[str, np.ndarray], tfidf: np.ndarray, labels: np.ndarray, groups: np.ndarray) -> dict:
    scores = {
        name: {w: cross_fitted_macro_f1(mix(probs, tfidf, w), labels, groups) for w in WEIGHTS}
        for name, probs in candidates.items()
    }
    # Best standalone model first: at weight 0 every candidate ties, and max() keeps the first one.
    ranked = sorted(scores, key=lambda name: -scores[name][1.0])
    best, weight = max(((name, w) for name in ranked for w in WEIGHTS), key=lambda pair: scores[pair[0]][pair[1]])
    return {
        "candidate": best,
        "deberta_weight": weight,
        "val_cross_fitted_macro_f1": {name: {str(w): round(s, 4) for w, s in by_w.items()} for name, by_w in scores.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="ml/data/processed")
    parser.add_argument("--candidates", nargs="+", required=True, help="DeBERTa model dirs that contain predictions.npz")
    parser.add_argument("--tfidf-dir", default="ml/artifacts/tfidf")
    parser.add_argument("--out-file", default="ml/eval_reports/blend_report.json")
    args = parser.parse_args()

    splits = {name: load_jsonl(Path(args.data_dir) / f"{name}.jsonl") for name in ("val", "test", "val_full", "test_full")}
    labels = {name: np.array([ex["labels"] for ex in items], dtype=int) for name, items in splits.items()}
    groups = {name: np.array([ex["doc_title"] for ex in items]) for name, items in splits.items()}

    def probs(model_dir: str, split: str) -> np.ndarray:
        return load_probs(Path(model_dir), split.removesuffix("_full"), splits[split])

    choice = choose_blend({d: probs(d, "val") for d in args.candidates}, probs(args.tfidf_dir, "val"), labels["val"], groups["val"])
    model_dir, weight = choice.pop("candidate"), choice["deberta_weight"]
    report = {"model_dir": model_dir, **choice}

    # "_full" splits keep every negative segment, as in a real contract, so they need their own thresholds.
    for suffix in ("", "_full"):
        val, test = f"val{suffix}", f"test{suffix}"
        report[test], preds = {}, {}
        for name, w in (("blend", weight), ("deberta", 1.0), ("tfidf", 0.0)):
            val_probs, test_probs = (mix(probs(model_dir, s), probs(args.tfidf_dir, s), w) for s in (val, test))
            thresholds = tune_thresholds(val_probs, labels[val])
            preds[name] = apply_thresholds(test_probs, thresholds)
            report[test][name] = {
                **eval_with_thresholds(test_probs, labels[test], thresholds),
                "ci95": bootstrap_ci(test_probs, labels[test], thresholds, groups[test]),
                "thresholds": thresholds,
            }
        report[test]["blend_gain_over_tfidf_ci95"] = bootstrap_gain_ci(preds["blend"], preds["tfidf"], labels[test], groups[test])

    out_file = Path(args.out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
