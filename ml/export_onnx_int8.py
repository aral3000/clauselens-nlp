"""Export fine-tuned DeBERTa-v3 to ONNX FP32 and dynamically quantize to INT8.

Uses native torch.onnx.export + onnxruntime quantization (avoids optimum/huggingface_hub version conflicts).
"""

from __future__ import annotations

import argparse
import inspect
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from int8_recipe import ffn_output_nodes
from parity import check_parity, select_parity_texts


def quantize_to_int8(fp32_path: Path, int8_path: Path) -> None:
    # One scale per MatMul tensor collapses DeBERTa-v3-base, so weights need per_channel scales.
    # per_channel alone overflows on x86 CPUs without VNNI; reduce_range (7-bit weights) prevents that.
    # The feed-forward outputs stay FP32: rounding their activations caused most of the remaining error.
    names = [node.name for node in onnx.load(str(fp32_path), load_external_data=False).graph.node]
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(int8_path),
        op_types_to_quantize=["MatMul", "Gather"],
        nodes_to_exclude=ffn_output_nodes(names),
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=True,
        extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
    )


def onnx_logits(onnx_path: Path, tokenizer, texts: list, max_length: int = 384, batch_size: int = 16) -> np.ndarray:
    """Run CPU inference. Each text is a string, or a (premise, hypothesis) tuple for cross-encoders."""
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    sess_inputs = {inp.name for inp in sess.get_inputs()}
    out = []
    for i in range(0, len(texts), batch_size):
        enc = tokenizer(texts[i : i + batch_size], return_tensors="np", truncation=True, padding=True, max_length=max_length)
        out.append(sess.run(None, {k: v for k, v in enc.items() if k in sess_inputs})[0])
    return np.vstack(out)


def export_model_to_onnx(
    model_dir_or_id: str,
    fp32_dir: Path,
    int8_dir: Path,
    parity_texts: list,
    opset: int = 17,
    hf_repo: str = "",
    max_parity_error: float = 0.5,
) -> None:
    fp32_dir.mkdir(parents=True, exist_ok=True)
    int8_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Loading PyTorch model: {model_dir_or_id}")
    tokenizer = AutoTokenizer.from_pretrained(model_dir_or_id)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir_or_id).to("cpu").float().eval()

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

    # Quantize raw FP32 ONNX directly; ORT_ENABLE_EXTENDED adds com.microsoft contrib ops that break shape_inference.
    int8_path = int8_dir / "model_quantized.onnx"
    print(f"3. Applying dynamic INT8 quantization -> {int8_path}")
    quantize_to_int8(fp32_path, int8_path)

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

    # Fail before any upload if INT8 no longer follows FP32. Final quality is still judged by benchmark.py.
    print(f"4. Checking INT8 against FP32 on {len(parity_texts)} texts")
    error = check_parity(
        onnx_logits(fp32_path, tokenizer, parity_texts),
        onnx_logits(int8_path, tokenizer, parity_texts),
        max_parity_error,
    )
    print(f"INT8 relative logit error vs FP32: {error:.4f} (limit {max_parity_error})")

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
    parser.add_argument("--parity-file", default="ml/data/processed/val.jsonl", help="JSONL with text and labels, used to compare INT8 with FP32.")
    parser.add_argument("--max-parity-error", type=float, default=0.5)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--hf-repo", default="", help="Optional HF Hub repo_id, e.g. Araluuuwu/clauselens-deberta-int8")
    args = parser.parse_args()

    with Path(args.parity_file).open("r", encoding="utf-8") as f:
        parity_texts = select_parity_texts([json.loads(line) for line in f if line.strip()])
    export_model_to_onnx(
        args.model_dir,
        Path(args.onnx_fp32_dir),
        Path(args.onnx_int8_dir),
        parity_texts,
        opset=args.opset,
        hf_repo=args.hf_repo,
        max_parity_error=args.max_parity_error,
    )


if __name__ == "__main__":
    main()
