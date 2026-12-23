"""Export cross-encoder/nli-deberta-v3-xsmall to ONNX INT8 for local factuality verification."""

from __future__ import annotations

import argparse
from pathlib import Path

from export_onnx_int8 import export_model_to_onnx

# Every premise is paired with every hypothesis, so the set covers entailment, neutral and contradiction.
PREMISES = [
    "Either party may terminate this Agreement upon thirty days written notice.",
    "This Agreement shall automatically renew for successive twelve-month periods.",
    "The Supplier's total liability shall not exceed 100,000 US dollars.",
    "This Agreement is governed by the laws of the State of New York.",
    "The Customer may audit the Supplier's records once per calendar year.",
    "The Contractor assigns all intellectual property in the work to the Company.",
]
HYPOTHESES = [
    "Either party can end the contract by giving thirty days notice.",
    "The contract cannot be terminated early.",
    "The contract renews automatically every year.",
    "The Supplier's liability is unlimited.",
    "The laws of New York apply to the contract.",
    "The Customer has no right to inspect records.",
    "The Company owns the intellectual property in the work.",
]
PARITY_PAIRS = [(p, h) for p in PREMISES for h in HYPOTHESES]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="cross-encoder/nli-deberta-v3-xsmall")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/nli-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/nli-onnx-int8")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--hf-repo", default="", help="Optional HF Hub repo_id, e.g. Araluuuwu/clauselens-nli-int8")
    args = parser.parse_args()

    export_model_to_onnx(args.model_id, Path(args.onnx_fp32_dir), Path(args.onnx_int8_dir), PARITY_PAIRS, opset=args.opset, hf_repo=args.hf_repo)


if __name__ == "__main__":
    main()
