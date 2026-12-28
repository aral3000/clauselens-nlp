"""Export the TF-IDF model to small files that the demo page in site/ runs in the browser."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

from config import TARGET_CLASSES
from metrics import bootstrap_ci, eval_with_thresholds, tune_thresholds
from predictions import load_jsonl
from tfidf_model import build_model

# Chosen on validation: 50,000 terms score as well as 200,000 on whole contracts, with a much smaller download.
WEB_MAX_FEATURES = 50_000


def export_model(model: Pipeline, cutoffs: dict[str, float], out_dir: Path) -> None:
    """Write vocab.txt, weights.dat (float32 IDF, then int16 weights per class) and model.json."""
    vectorizer, classifier = model[0], model[1]
    terms = vectorizer.get_feature_names_out()
    coef = np.vstack([est.coef_[0] for est in classifier.estimators_])
    scale = np.abs(coef).max(axis=1) / 32767
    quantized = np.round(coef / scale[:, None]).astype("<i2")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.txt").write_text("\n".join(terms), encoding="utf-8", newline="\n")
    (out_dir / "weights.dat").write_bytes(vectorizer.idf_.astype("<f4").tobytes() + quantized.tobytes())
    meta = {
        "classes": TARGET_CLASSES,
        "terms": len(terms),
        "cutoffs": [cutoffs[name] for name in TARGET_CLASSES],
        "intercept": [float(est.intercept_[0]) for est in classifier.estimators_],
        "scale": scale.tolist(),
    }
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="ml/data/processed_all/train.jsonl")
    parser.add_argument("--data-dir", default="ml/data/processed")
    parser.add_argument("--artifact", default="ml/artifacts/tfidf_web/model.joblib", help="Trained here if the file is missing")
    parser.add_argument("--site-dir", default="site")
    parser.add_argument("--expected-file", default="tests/expected-probabilities.json")
    parser.add_argument("--report-file", default="ml/eval_reports/web_model_report.json")
    args = parser.parse_args()

    artifact = Path(args.artifact)
    if artifact.exists():
        model = joblib.load(artifact)
    else:
        train = load_jsonl(Path(args.train_file))
        model = build_model()
        model[0].set_params(max_features=WEB_MAX_FEATURES)
        model.fit([ex["text"] for ex in train], [ex["labels"] for ex in train])
        artifact.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, artifact, compress=3)

    # The page reads whole contracts, so its cutoffs come from the validation split that keeps every segment.
    report = {"max_features": WEB_MAX_FEATURES}
    for suffix in ("", "_full"):
        val, test = (load_jsonl(Path(args.data_dir) / f"{split}{suffix}.jsonl") for split in ("val", "test"))
        val_labels, test_labels = (np.array([ex["labels"] for ex in items], dtype=int) for items in (val, test))
        val_probs, test_probs = (model.predict_proba([ex["text"] for ex in items]) for items in (val, test))
        cutoffs = tune_thresholds(val_probs, val_labels)
        report[f"test{suffix}"] = {
            **eval_with_thresholds(test_probs, test_labels, cutoffs),
            "ci95": bootstrap_ci(test_probs, test_labels, cutoffs, np.array([ex["doc_title"] for ex in test])),
            "thresholds": cutoffs,
        }

    site = Path(args.site_dir)
    export_model(model, cutoffs, site / "model")
    sample = json.loads((site / "sample-contract.json").read_text(encoding="utf-8"))
    probs = model.predict_proba([segment["text"] for segment in sample["segments"]])
    Path(args.expected_file).write_text(json.dumps(np.round(probs, 5).tolist()) + "\n", encoding="utf-8", newline="\n")
    Path(args.report_file).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
