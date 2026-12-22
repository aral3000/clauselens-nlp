"""Export cross-encoder/nli-deberta-v3-xsmall to ONNX INT8 for local factuality verification."""

from __future__ import annotations

import argparse
from pathlib import Path

from export_onnx_int8 import export_model_to_onnx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="cross-encoder/nli-deberta-v3-xsmall")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/nli-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/nli-onnx-int8")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--hf-repo", default="", help="Optional HF Hub repo_id, e.g. Araluuuwu/clauselens-nli-int8")
    args = parser.parse_args()

    export_model_to_onnx(args.model_id, Path(args.onnx_fp32_dir), Path(args.onnx_int8_dir), args.opset, args.hf_repo)


if __name__ == "__main__":
    main()
