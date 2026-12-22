"""Export fine-tuned DeBERTa-v3-small to ONNX FP32, optimize, and dynamically quantize to INT8.

Uses native torch.onnx.export + onnxruntime quantization (avoids optimum/huggingface_hub version conflicts).
"""

from __future__ import annotations

import argparse
import inspect
import shutil
from pathlib import Path

import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def export_model_to_onnx(model_dir_or_id: str, fp32_dir: Path, int8_dir: Path, opset: int = 17, hf_repo: str = "") -> None:
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading PyTorch model: {model_dir_or_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir_or_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir_or_id).to("cpu").eval()

    sample = tokenizer(
        "This Agreement shall automatically renew for successive 12-month periods unless terminated.",
        return_tensors="pt",
        truncation=True,
        max_length=128,
    )
    fwd_params = set(inspect.signature(model.forward).parameters.keys())
    input_names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in sample and k in fwd_params]
    dummy_inputs = tuple(sample[k] for k in input_names)
    dynamic_axes = {k: {0: "batch_size", 1: "seq_len"} for k in input_names}
    dynamic_axes["logits"] = {0: "batch_size"}

    fp32_path = fp32_dir / "model.onnx"
    print(f"2. Exporting ONNX FP32 ({input_names}, opset={opset}) -> {fp32_path}")
    export_kwargs = dict(
        input_names=input_names,
        output_names=["logits"],
        dynamic_axes=dynamic_axes,
        opset_version=opset,
        do_constant_folding=True,
    )
    # PyTorch 2.6+ defaults to dynamo exporter; force legacy TorchScript exporter for broad dynamic_axes stability.
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False
    with torch.no_grad():
        torch.onnx.export(model, dummy_inputs, str(fp32_path), **export_kwargs)

    opt_path = fp32_dir / "model_opt.onnx"
    quant_src = fp32_path
    try:
        print("3. Running ONNX Runtime graph optimization (ORT_ENABLE_EXTENDED)...")
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED
        opts.optimized_model_filepath = str(opt_path)
        ort.InferenceSession(str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"])
        if opt_path.exists() and opt_path.stat().st_size > 0:
            quant_src = opt_path
            print("Graph optimization succeeded.")
    except Exception as exc:
        print(f"Graph optimization skipped ({type(exc).__name__}: {exc}); quantizing raw FP32 ONNX.")

    int8_path = int8_dir / "model_quantized.onnx"
    print(f"4. Applying dynamic INT8 quantization -> {int8_path}")
    quantize_dynamic(
        model_input=str(quant_src),
        model_output=str(int8_path),
        weight_type=QuantType.QInt8,
        per_channel=False,
    )
    # Remove intermediate opt file to keep artifact folders compact.
    if opt_path.exists():
        opt_path.unlink(missing_ok=True)

    tokenizer.save_pretrained(fp32_dir)
    tokenizer.save_pretrained(int8_dir)
    src_path = Path(model_dir_or_id)
    if src_path.is_dir():
        for meta in ("thresholds.json", "label_map.json", "config.json"):
            if (src_path / meta).exists():
                shutil.copy2(src_path / meta, fp32_dir / meta)
                shutil.copy2(src_path / meta, int8_dir / meta)
    else:
        model.config.save_pretrained(fp32_dir)
        model.config.save_pretrained(int8_dir)

    print("FP32 size MB:", round(fp32_path.stat().st_size / 1e6, 2))
    print("INT8 size MB:", round(int8_path.stat().st_size / 1e6, 2))

    # Sanity smoke check with ONNX Runtime CPU session.
    sess = ort.InferenceSession(str(int8_path), providers=["CPUExecutionProvider"])
    sess_inputs = {inp.name for inp in sess.get_inputs()}
    feed = {k: v.numpy() for k, v in sample.items() if k in sess_inputs}
    out = sess.run(None, feed)[0]
    print("INT8 sanity inference output shape:", out.shape)

    if hf_repo:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo_id=hf_repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=str(int8_dir), repo_id=hf_repo, repo_type="model")
        print(f"Uploaded {int8_dir} -> https://huggingface.co/{hf_repo}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="ml/artifacts/deberta-cuad-fp32")
    parser.add_argument("--onnx-fp32-dir", default="ml/artifacts/deberta-cuad-onnx-fp32")
    parser.add_argument("--onnx-int8-dir", default="ml/artifacts/deberta-cuad-onnx-int8")
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--hf-repo", default="", help="Optional HF Hub repo_id, e.g. Araluuuwu/clauselens-deberta-int8")
    args = parser.parse_args()

    export_model_to_onnx(args.model_dir, Path(args.onnx_fp32_dir), Path(args.onnx_int8_dir), args.opset, args.hf_repo)


if __name__ == "__main__":
    main()
