"""Prepare CUAD QA dataset into document-level split multi-label clause chunks."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from config import CUAD_CATEGORY_TO_CLASS, LABEL2ID, TARGET_CLASSES

QUOTED_CAT_RE = re.compile(r'"([^"]+)"')
PARA_SPLIT_RE = re.compile(r"\n\s*\n+")


def extract_target_class(question: str) -> str | None:
    match = QUOTED_CAT_RE.search(question)
    candidate = match.group(1).strip().lower() if match else question.lower()
    if candidate in CUAD_CATEGORY_TO_CLASS:
        return CUAD_CATEGORY_TO_CLASS[candidate]
    # Substring fallback for wording variants across CUAD revisions.
    for key, target in CUAD_CATEGORY_TO_CLASS.items():
        if key in candidate:
            return target
    return None


def chunk_document(text: str, max_chars: int = 1200, min_chars: int = 40) -> list[tuple[int, int, str]]:
    """Split a contract into paragraph-aligned chunks while preserving exact character offsets."""
    chunks: list[tuple[int, int, str]] = []
    cursor = 0
    for sep in PARA_SPLIT_RE.finditer(text):
        _append_subchunks(chunks, text, cursor, sep.start(), max_chars, min_chars)
        cursor = sep.end()
    _append_subchunks(chunks, text, cursor, len(text), max_chars, min_chars)
    return chunks


def _append_subchunks(
    out: list[tuple[int, int, str]],
    text: str,
    start: int,
    end: int,
    max_chars: int,
    min_chars: int,
) -> None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if end - start < min_chars:
        return
    if end - start <= max_chars:
        out.append((start, end, text[start:end]))
        return
    # Split long paragraphs on sentence/whitespace boundaries without losing exact offsets.
    pos = start
    while pos < end:
        limit = min(pos + max_chars, end)
        if limit < end:
            cut = text.rfind(". ", pos + min_chars, limit)
            if cut != -1:
                limit = cut + 1
            else:
                ws = text.rfind(" ", pos + min_chars, limit)
                if ws != -1:
                    limit = ws
        seg_start, seg_end = pos, limit
        while seg_start < seg_end and text[seg_start].isspace():
            seg_start += 1
        while seg_end > seg_start and text[seg_end - 1].isspace():
            seg_end -= 1
        if seg_end - seg_start >= min_chars:
            out.append((seg_start, seg_end, text[seg_start:seg_end]))
        pos = limit


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def build_examples_for_docs(
    docs: dict[str, dict],
    max_chars: int,
    min_chars: int,
) -> dict[str, list[dict]]:
    per_doc_examples: dict[str, list[dict]] = {}
    num_labels = len(TARGET_CLASSES)

    for title, doc in docs.items():
        text: str = doc["context"]
        spans: list[tuple[int, int, int]] = doc["spans"]
        chunks = chunk_document(text, max_chars=max_chars, min_chars=min_chars)
        items: list[dict] = []
        for idx, (c_start, c_end, c_text) in enumerate(chunks):
            labels = [0] * num_labels
            for s_start, s_end, class_id in spans:
                if _overlaps(c_start, c_end, s_start, s_end):
                    labels[class_id] = 1
            items.append(
                {
                    "id": f"{title}::c{idx}",
                    "doc_title": title,
                    "start_char": c_start,
                    "end_char": c_end,
                    "text": c_text,
                    "labels": labels,
                }
            )
        if items:
            per_doc_examples[title] = items
    return per_doc_examples


def stratified_doc_split(
    per_doc_examples: dict[str, list[dict]],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[str], list[str], list[str]]:
    """Assign entire documents to train/val/test while balancing rare positive classes."""
    rng = random.Random(seed)
    titles = list(per_doc_examples.keys())
    rng.shuffle(titles)

    doc_class_counts: dict[str, list[int]] = {}
    total_counts = [0] * len(TARGET_CLASSES)
    for t in titles:
        counts = [0] * len(TARGET_CLASSES)
        for ex in per_doc_examples[t]:
            for cid, val in enumerate(ex["labels"]):
                counts[cid] += val
                total_counts[cid] += val
        doc_class_counts[t] = counts

    ratios = {"train": train_ratio, "val": val_ratio, "test": 1.0 - train_ratio - val_ratio}
    target_docs = {k: max(1, round(len(titles) * r)) for k, r in ratios.items()}
    split_docs: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    split_counts: dict[str, list[int]] = {k: [0] * len(TARGET_CLASSES) for k in ratios}

    # Place documents containing the rarest classes first so every split gets coverage.
    def rarity_score(title: str) -> tuple[int, int]:
        pos_classes = [cid for cid, c in enumerate(doc_class_counts[title]) if c > 0]
        if not pos_classes:
            return (10**9, -len(per_doc_examples[title]))
        min_freq = min(total_counts[cid] for cid in pos_classes)
        return (min_freq, -sum(doc_class_counts[title]))

    titles.sort(key=rarity_score)
    for title in titles:
        best_split = None
        best_need = -10**9
        for name, ratio in ratios.items():
            if len(split_docs[name]) >= target_docs[name] and any(
                len(split_docs[other]) < target_docs[other] for other in ratios
            ):
                continue
            need = 0.0
            for cid, c in enumerate(doc_class_counts[title]):
                if c > 0 and total_counts[cid] > 0:
                    desired = total_counts[cid] * ratio
                    need += (desired - split_counts[name][cid]) / max(desired, 1.0)
            # Normalize doc deficit so large train target doesn't starve val/test of rare classes.
            size_bonus = (target_docs[name] - len(split_docs[name])) / max(target_docs[name], 1.0) * 0.05
            score = need + size_bonus
            if score > best_need:
                best_need = score
                best_split = name
        assert best_split is not None
        split_docs[best_split].append(title)
        for cid, c in enumerate(doc_class_counts[title]):
            split_counts[best_split][cid] += c

    # Hard leakage assertion: zero document overlap between any two splits.
    assert set(split_docs["train"]).isdisjoint(split_docs["val"])
    assert set(split_docs["train"]).isdisjoint(split_docs["test"])
    assert set(split_docs["val"]).isdisjoint(split_docs["test"])
    # Hard stratification assertion: every class with >=10 total positives must appear in all 3 splits.
    for cid, name in enumerate(TARGET_CLASSES):
        if total_counts[cid] >= 10:
            for sp in ("train", "val", "test"):
                assert split_counts[sp][cid] > 0, f"Class '{name}' missing from {sp} split!"
    return split_docs["train"], split_docs["val"], split_docs["test"]


def subsample_negatives(items: list[dict], max_neg_ratio: float, seed: int) -> list[dict]:
    if max_neg_ratio <= 0:
        return items
    positives = [ex for ex in items if sum(ex["labels"]) > 0]
    negatives = [ex for ex in items if sum(ex["labels"]) == 0]
    max_negs = int(len(positives) * max_neg_ratio)
    if len(negatives) > max_negs:
        rng = random.Random(seed)
        negatives = rng.sample(negatives, max_negs)
    combined = positives + negatives
    random.Random(seed).shuffle(combined)
    return combined


def summarize_split(items: list[dict]) -> dict:
    class_counts = Counter()
    pos_chunks = 0
    for ex in items:
        if any(ex["labels"]):
            pos_chunks += 1
        for cid, val in enumerate(ex["labels"]):
            if val:
                class_counts[TARGET_CLASSES[cid]] += 1
    return {
        "chunks": len(items),
        "positive_chunks": pos_chunks,
        "negative_chunks": len(items) - pos_chunks,
        "documents": len({ex["doc_title"] for ex in items}),
        "class_counts": {cls: class_counts[cls] for cls in TARGET_CLASSES},
    }


def write_jsonl(path: Path, items: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_cuad_docs(dataset_repo: str) -> dict[str, dict]:
    """Download official CUAD_v1.json directly (avoids deprecated HF dataset loading scripts)."""
    from huggingface_hub import hf_hub_download

    json_path = hf_hub_download(repo_id=dataset_repo, filename="CUAD_v1/CUAD_v1.json", repo_type="dataset")
    raw = json.loads(Path(json_path).read_text(encoding="utf-8"))
    docs: dict[str, dict] = defaultdict(lambda: {"context": "", "spans": []})

    for entry in raw.get("data", []):
        title = entry.get("title", "untitled")
        for para in entry.get("paragraphs", []):
            context = para.get("context", "")
            if not docs[title]["context"] and context:
                docs[title]["context"] = context
            for qa in para.get("qas", []):
                target_cls = extract_target_class(qa.get("question", ""))
                if target_cls is None:
                    continue
                class_id = LABEL2ID[target_cls]
                for ans in qa.get("answers", []):
                    a_text = ans.get("text") or ""
                    a_start = ans.get("answer_start", -1)
                    if a_text and a_start >= 0:
                        docs[title]["spans"].append((int(a_start), int(a_start) + len(a_text), class_id))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build document-level CUAD 8-class dataset.")
    parser.add_argument("--dataset", default="theatticusproject/cuad")
    parser.add_argument("--out-dir", default="ml/data/processed")
    parser.add_argument("--max-chars", type=int, default=1200)
    parser.add_argument("--max-neg-ratio", type=float, default=2.5, help="Negatives per positive chunk in train split; 0 keeps all.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(f"Downloading CUAD_v1/CUAD_v1.json from: {args.dataset}")
    docs = load_cuad_docs(args.dataset)

    print(f"Unique contracts loaded: {len(docs)}")
    per_doc_examples = build_examples_for_docs(docs, max_chars=args.max_chars, min_chars=40)
    train_docs, val_docs, test_docs = stratified_doc_split(per_doc_examples, seed=args.seed)

    train_items = [ex for t in train_docs for ex in per_doc_examples[t]]
    val_items = [ex for t in val_docs for ex in per_doc_examples[t]]
    test_items = [ex for t in test_docs for ex in per_doc_examples[t]]

    # Cap val/test negatives at 4x for the headline metric; the *_full splits keep every negative, as in a real contract.
    val_full, test_full = val_items, test_items
    train_items = subsample_negatives(train_items, args.max_neg_ratio, args.seed)
    val_items = subsample_negatives(val_items, 4.0, args.seed + 1)
    test_items = subsample_negatives(test_items, 4.0, args.seed + 2)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "train.jsonl", train_items)
    write_jsonl(out_dir / "val.jsonl", val_items)
    write_jsonl(out_dir / "test.jsonl", test_items)
    write_jsonl(out_dir / "val_full.jsonl", val_full)
    write_jsonl(out_dir / "test_full.jsonl", test_full)

    stats = {
        "source_dataset": args.dataset,
        "seed": args.seed,
        "target_classes": TARGET_CLASSES,
        # Contracts per split before negatives are sampled; a contract without a kept segment drops out of "documents" below.
        "contracts": {"train": len(train_docs), "val": len(val_docs), "test": len(test_docs)},
        "train": summarize_split(train_items),
        "val": summarize_split(val_items),
        "test": summarize_split(test_items),
        "val_full": summarize_split(val_full),
        "test_full": summarize_split(test_full),
    }
    (out_dir / "dataset_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
