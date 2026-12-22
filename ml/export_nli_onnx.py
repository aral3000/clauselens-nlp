"""Export cross-encoder/nli-deberta-v3-xsmall to ONNX INT8 for local factuality verification."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from optimum.onnxruntime import ORTModelForSequenceClassification, ORTOptimizer, ORTQuantizer
from optimum.onnxruntime.configuration import AutoOptimizationConfig, AutoQuantizationConfig
from transformers import AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="cross-encoder/nli-deberta-v3-xsmall")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/nli-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/nli-onnx-int8")
    parser.add_argument("--hf-repo", default="", help="Optional HF Hub repo_id, e.g. Araluuuwu/clauselens-nli-int8")
    args = parser.parse_args()

    fp32_dir = Path(args.onnx_fp32_dir)
    int8_dir = Path(args.onnx_int8_dir)
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Exporting {args.model_id} -> ONNX FP32...")
    model = ORTModelForSequenceClassification.from_pretrained(args.model_id, export=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(fp32_dir)

    opt_dir = fp32_dir / "optimized"
    chosen_src = fp32_dir
    for level in ("O3", "O2", "O1"):
        try:
            optimizer = ORTOptimizer.from_pretrained(fp32_dir)
            opt_cfg = getattr(AutoOptimizationConfig, level)(for_gpu=False)
            if opt_dir.exists():
                shutil.rmtree(opt_dir)
            optimizer.optimize(save_dir=opt_dir, optimization_config=opt_cfg)
            chosen_src = opt_dir
            print(f"Optimization {level} succeeded.")
            break
        except Exception as exc:
            print(f"Optimization {level} failed ({type(exc).__name__}: {exc}); falling back...")

    print("2. Quantizing NLI Cross-Encoder to dynamic INT8...")
    onnx_files = sorted(chosen_src.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx file found in {chosen_src}")
    quantizer = ORTQuantizer.from_pretrained(chosen_src, file_name=onnx_files[0].name)
    dq_cfg = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=int8_dir, quantization_config=dq_cfg)
    tokenizer.save_pretrained(int8_dir)

    if (fp32_dir / "config.json").exists():
        shutil.copy2(fp32_dir / "config.json", int8_dir / "config.json")

    print("NLI FP32 size MB:", round(sum(p.stat().st_size for p in fp32_dir.glob("*.onnx")) / 1e6, 2))
    print("NLI INT8 size MB:", round(sum(p.stat().st_size for p in int8_dir.glob("*.onnx")) / 1e6, 2))

    if args.hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=args.hf_repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(int8_dir), repo_id=args.hf_repo, repo_type="model")
        print(f"Uploaded {int8_dir} -> https://huggingface.co/{args.hf_repo}")


if __name__ == "__main__":
    main()
