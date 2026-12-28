"""Export the TF-IDF model to small files that the demo page in site/ runs in the browser."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import numpy as np
import scipy
import sklearn
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.pipeline import Pipeline

from config import TARGET_CLASSES
from metrics import apply_thresholds, bootstrap_ci, eval_with_thresholds, tune_thresholds
from predictions import load_jsonl
from tfidf_model import build_model

# Chosen on validation: 50,000 terms score as well as 200,000 on whole contracts, with a much smaller download.
WEB_MAX_FEATURES = 50_000

# Left out of the demo: it missed plain sentences such as "liability is unlimited" and flagged liability caps instead.
DEMO_CLASSES = [name for name in TARGET_CLASSES if name != "Uncapped Liability"]
KEPT = [TARGET_CLASSES.index(name) for name in DEMO_CLASSES]


def most_frequent_terms(texts: list[str], limit: int) -> list[str]:
    """Like max_features, but equal counts are settled alphabetically, so every retraining keeps the same terms."""
    vectorizer = CountVectorizer(ngram_range=(1, 2), min_df=2)
    counts = np.asarray(vectorizer.fit_transform(texts).sum(axis=0)).ravel()
    terms = vectorizer.get_feature_names_out()  # already in alphabetical order
    return sorted(terms[np.argsort(-counts, kind="stable")[:limit]].tolist())


def train_web_model(train: list[dict]) -> Pipeline:
    texts = [ex["text"] for ex in train]
    model = build_model()
    model[0].set_params(max_features=None, vocabulary=most_frequent_terms(texts, WEB_MAX_FEATURES))
    return model.fit(texts, [ex["labels"] for ex in train])


def demo_macro_f1(per_class: dict[str, float]) -> float:
    return round(float(np.mean([per_class[name] for name in DEMO_CLASSES])), 4)


def contract_f1(labels: np.ndarray, preds: np.ndarray) -> float:
    """F1 over all demo clause types together, for one contract."""
    return float(2 * (labels & preds).sum() / (labels.sum() + preds.sum()))


def export_model(model: Pipeline, cutoffs: dict[str, float], out_dir: Path) -> None:
    """Write vocab.txt, weights.dat (float32 IDF, then int16 weights per class) and model.json."""
    vectorizer, classifier = model[0], model[1]
    terms = vectorizer.get_feature_names_out()
    estimators = [classifier.estimators_[c] for c in KEPT]
    coef = np.vstack([est.coef_[0] for est in estimators])
    scale = np.abs(coef).max(axis=1) / 32767
    quantized = np.round(coef / scale[:, None]).astype("<i2")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "vocab.txt").write_text("\n".join(terms), encoding="utf-8", newline="\n")
    (out_dir / "weights.dat").write_bytes(vectorizer.idf_.astype("<f4").tobytes() + quantized.tobytes())
    meta = {
        "source": "Trained on CUAD v1 by The Atticus Project, CC BY 4.0, https://creativecommons.org/licenses/by/4.0/",
        "classes": DEMO_CLASSES,
        "terms": len(terms),
        "cutoffs": [cutoffs[name] for name in DEMO_CLASSES],
        "intercept": [float(est.intercept_[0]) for est in estimators],
        "scale": scale.tolist(),
    }
    (out_dir / "model.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="ml/data/processed_all/train.jsonl")
    parser.add_argument("--data-dir", default="ml/data/processed")
    parser.add_argument("--site-dir", default="site")
    parser.add_argument("--expected-file", default="tests/expected-probabilities.json")
    parser.add_argument("--report-file", default="ml/eval_reports/web_model_report.json")
    parser.add_argument("--parity-file", default="ml/artifacts/web_parity.json", help="Input of tests/full-parity.mjs")
    args = parser.parse_args()

    model = train_web_model(load_jsonl(Path(args.train_file)))

    # The page reads whole contracts, so its cutoffs come from the validation split that keeps every segment.
    report = {
        "max_features": WEB_MAX_FEATURES,
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "numpy": np.__version__, "scipy": scipy.__version__},
        "demo_classes": DEMO_CLASSES,
    }
    for suffix in ("", "_full"):
        val, test = (load_jsonl(Path(args.data_dir) / f"{split}{suffix}.jsonl") for split in ("val", "test"))
        val_labels, test_labels = (np.array([ex["labels"] for ex in items], dtype=int) for items in (val, test))
        val_probs, test_probs = (model.predict_proba([ex["text"] for ex in items]) for items in (val, test))
        cutoffs = tune_thresholds(val_probs, val_labels)
        groups = np.array([ex["doc_title"] for ex in test])
        scores = eval_with_thresholds(test_probs, test_labels, cutoffs)
        report[f"test{suffix}"] = {
            "demo_macro_f1": demo_macro_f1(scores["per_class_f1"]),
            **scores,
            "ci95": bootstrap_ci(test_probs, test_labels, cutoffs, groups),
            "thresholds": cutoffs,
        }

    site = Path(args.site_dir)
    export_model(model, cutoffs, site / "model")
    sample = json.loads((site / "sample-contract.json").read_text(encoding="utf-8"))
    sample_probs = model.predict_proba([segment["text"] for segment in sample["segments"]])
    Path(args.expected_file).write_text(json.dumps(np.round(sample_probs[:, KEPT], 5).tolist()) + "\n", encoding="utf-8", newline="\n")

    # How the sample contract on the page compares with the other test contracts.
    sample_labels = np.array([[c in segment["labels"] for c in KEPT] for segment in sample["segments"]])
    labels, preds = test_labels[:, KEPT].astype(bool), apply_thresholds(test_probs, cutoffs)[:, KEPT]
    per_contract = [contract_f1(labels[groups == doc], preds[groups == doc]) for doc in np.unique(groups) if labels[groups == doc].any()]
    report["contracts"] = {
        "with_labels": len(per_contract),
        "median_f1": round(float(np.median(per_contract)), 4),
        "sample_f1": round(contract_f1(sample_labels, apply_thresholds(sample_probs, cutoffs)[:, KEPT]), 4),
    }

    parity = Path(args.parity_file)
    parity.parent.mkdir(parents=True, exist_ok=True)
    parity.write_text(json.dumps([{"text": ex["text"], "doc": ex["doc_title"], "p": p} for ex, p in zip(test, test_probs[:, KEPT].tolist())]), encoding="utf-8")
    Path(args.report_file).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
