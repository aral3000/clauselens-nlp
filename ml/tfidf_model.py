"""TF-IDF + logistic regression: a CPU baseline that is also blended with DeBERTa."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from predictions import load_jsonl, save_predictions


def build_model() -> Pipeline:
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=200_000),
        OneVsRestClassifier(LogisticRegression(C=20, class_weight="balanced", max_iter=400, solver="liblinear")),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-file", default="ml/data/processed_all/train.jsonl")
    parser.add_argument("--data-dir", default="ml/data/processed")
    parser.add_argument("--output-dir", default="ml/artifacts/tfidf")
    args = parser.parse_args()

    train = load_jsonl(Path(args.train_file))
    model = build_model().fit([ex["text"] for ex in train], [ex["labels"] for ex in train])

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out_dir / "model.joblib", compress=3)
    val, test = (load_jsonl(Path(args.data_dir) / f"{split}_full.jsonl") for split in ("val", "test"))
    save_predictions(
        out_dir,
        val,
        model.predict_proba([ex["text"] for ex in val]),
        test,
        model.predict_proba([ex["text"] for ex in test]),
    )
    print(f"TF-IDF trained on {len(train)} segments -> {out_dir}")


if __name__ == "__main__":
    main()
