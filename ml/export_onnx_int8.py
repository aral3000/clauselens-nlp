"""Export fine-tuned DeBERTa-v3-small to ONNX FP32, optimize (O3/O2), and dynamically quantize to INT8."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from optimum.onnxruntime import ORTModelForSequenceClassification, ORTOptimizer, ORTQuantizer
from optimum.onnxruntime.configuration import AutoOptimizationConfig, AutoQuantizationConfig
from transformers import AutoTokenizer


def upload_to_hub(local_dir: Path, repo_id: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
    api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type="model")
    print(f"Uploaded {local_dir} -> https://huggingface.co/{repo_id}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="ml/artifacts/deberta-cuad-fp32")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/deberta-cuad-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/deberta-cuad-onnx-int8")
    parser.add_argument("--opt-level", choices=["O1", "O2", "O3"], default="O3")
    parser.add_argument("--hf-repo", default="", help="Optional HF Hub repo_id, e.g. Araluuuwu/clauselens-deberta-int8")
    args = parser.parse_args()

    src = Path(args.model_dir)
    fp32_dir = Path(args.onnx_fp32_dir)
    int8_dir = Path(args.onnx_int8_dir)
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    print("1. Exporting PyTorch -> ONNX FP32...")
    ort_model = ORTModelForSequenceClassification.from_pretrained(str(src), export=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src))
    ort_model.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(fp32_dir)

    opt_dir = fp32_dir / "optimized"
    chosen_src = fp32_dir
    for level in ([args.opt_level, "O2", "O1"] if args.opt_level == "O3" else [args.opt_level]):
        try:
            print(f"2. Optimizing ONNX graph ({level})...")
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

    print("3. Applying dynamic INT8 quantization (avx2)...")
    # Find exported model filename inside chosen_src.
    onnx_files = sorted(chosen_src.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(f"No .onnx file found in {chosen_src}")
    quantizer = ORTQuantizer.from_pretrained(chosen_src, file_name=onnx_files[0].name)
    dq_cfg = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    quantizer.quantize(save_dir=int8_dir, quantization_config=dq_cfg)
    tokenizer.save_pretrained(int8_dir)

    for meta in ("thresholds.json", "label_map.json", "config.json"):
        if (src / meta).exists():
            shutil.copy2(src / meta, int8_dir / meta)
            shutil.copy2(src / meta, fp32_dir / meta)

    print("FP32 size MB:", round(sum(p.stat().st_size for p in fp32_dir.glob("*.onnx")) / 1e6, 2))
    print("INT8 size MB:", round(sum(p.stat().st_size for p in int8_dir.glob("*.onnx")) / 1e6, 2))

    if args.hf_repo:
        upload_to_hub(int8_dir, args.hf_repo)


if __name__ == "__main__":
    main()
