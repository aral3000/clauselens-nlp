"""Fine-tune microsoft/deberta-v3-small for 8-class CUAD clause comprehension."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from datasets import Dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)

from config import ID2LABEL, LABEL2ID, TARGET_CLASSES


def load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def compute_pos_weights(items: list[dict]) -> torch.Tensor:
    labels = np.array([ex["labels"] for ex in items], dtype=np.float32)
    pos = labels.sum(axis=0)
    neg = len(labels) - pos
    # Smooth sqrt weighting keeps rare classes boosted without saturating every class to the same cap.
    weights = np.clip(np.sqrt(neg / np.maximum(pos, 1.0)), 1.0, 8.0)
    return torch.tensor(weights, dtype=torch.float32)


def tune_thresholds(probs: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    thresholds: dict[str, float] = {}
    grid = np.linspace(0.20, 0.80, 25)
    for cid, name in enumerate(TARGET_CLASSES):
        best_t, best_f1 = 0.5, -1.0
        for t in grid:
            preds = (probs[:, cid] >= t).astype(int)
            score = f1_score(labels[:, cid], preds, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_t = float(t)
        thresholds[name] = round(best_t, 4)
    return thresholds


def eval_with_thresholds(probs: np.ndarray, labels: np.ndarray, thresholds: dict[str, float]) -> dict:
    preds = np.zeros_like(labels, dtype=int)
    per_class = {}
    for cid, name in enumerate(TARGET_CLASSES):
        preds[:, cid] = (probs[:, cid] >= thresholds[name]).astype(int)
        per_class[name] = round(float(f1_score(labels[:, cid], preds[:, cid], zero_division=0)), 4)
    macro_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    return {"macro_f1": round(macro_f1, 4), "per_class_f1": per_class}


class WeightedMultiLabelTrainer(Trainer):
    def __init__(self, pos_weight: torch.Tensor, loss_type: str = "bce", focal_gamma: float = 2.0, **kwargs):
        super().__init__(**kwargs)
        self.pos_weight = pos_weight
        self.loss_type = loss_type
        self.focal_gamma = focal_gamma

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels").float()
        outputs = model(**inputs)
        logits = outputs.logits
        pw = self.pos_weight.to(logits.device)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw, reduction="none")
        if self.loss_type == "focal":
            probs = torch.sigmoid(logits)
            pt = torch.where(labels == 1, probs, 1.0 - probs)
            loss = ((1.0 - pt) ** self.focal_gamma * bce).mean()
        else:
            loss = bce.mean()
        return (loss, outputs) if return_outputs else loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default="microsoft/deberta-v3-small")
    parser.add_argument("--data-dir", default="ml/data/processed")
    parser.add_argument("--output-dir", default="ml/artifacts/deberta-cuad-fp32")
    parser.add_argument("--max-length", type=int, default=384)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--loss", choices=["bce", "focal"], default="bce")
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_items = load_jsonl(data_dir / "train.jsonl")
    val_items = load_jsonl(data_dir / "val.jsonl")
    test_items = load_jsonl(data_dir / "test.jsonl")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize_split(items: list[dict]) -> Dataset:
        ds = Dataset.from_dict(
            {
                "text": [ex["text"] for ex in items],
                "labels": [[float(v) for v in ex["labels"]] for ex in items],
            }
        )
        return ds.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_length),
            batched=True,
            remove_columns=["text"],
        )

    train_ds = tokenize_split(train_items)
    val_ds = tokenize_split(val_items)
    test_ds = tokenize_split(test_items)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=len(TARGET_CLASSES),
        problem_type="multi_label_classification",
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    ).float()

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        probs = 1.0 / (1.0 + np.exp(-logits))
        preds = (probs >= 0.5).astype(int)
        macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
        return {"macro_f1": float(macro_f1)}

    pos_weight = compute_pos_weights(train_items)
    print("Positive class weights:", {TARGET_CLASSES[i]: round(float(w), 2) for i, w in enumerate(pos_weight)})

    eff_bs = args.batch_size * max(1, args.grad_accum)
    steps_per_epoch = max(1, (len(train_ds) + eff_bs - 1) // eff_bs)
    warmup_steps = max(1, int(steps_per_epoch * args.epochs * 0.1))
    use_fp16 = torch.cuda.is_available()
    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        per_device_eval_batch_size=args.batch_size * 2,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        fp16=use_fp16,
        logging_steps=50,
        save_total_limit=2,
        seed=args.seed,
        report_to="none",
    )

    trainer = WeightedMultiLabelTrainer(
        pos_weight=pos_weight,
        loss_type=args.loss,
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )

    trainer.train()

    # Tune per-class thresholds strictly on val, then evaluate once on hold-out test.
    val_out = trainer.predict(val_ds)
    val_probs = 1.0 / (1.0 + np.exp(-val_out.predictions))
    val_labels = np.array(val_out.label_ids, dtype=int)
    thresholds = tune_thresholds(val_probs, val_labels)
    val_metrics = eval_with_thresholds(val_probs, val_labels, thresholds)

    test_out = trainer.predict(test_ds)
    test_probs = 1.0 / (1.0 + np.exp(-test_out.predictions))
    test_labels = np.array(test_out.label_ids, dtype=int)
    test_metrics = eval_with_thresholds(test_probs, test_labels, thresholds)

    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    ckpt_dir = out_dir / "checkpoints"
    if ckpt_dir.exists():
        import shutil
        shutil.rmtree(ckpt_dir, ignore_errors=True)
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (out_dir / "label_map.json").write_text(json.dumps({"id2label": ID2LABEL, "label2id": LABEL2ID}, indent=2), encoding="utf-8")
    report = {"model_name": args.model_name, "loss": args.loss, "thresholds": thresholds, "val": val_metrics, "test": test_metrics}
    (out_dir / "train_eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
