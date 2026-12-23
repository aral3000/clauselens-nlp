"""Choose which DeBERTa-v3 layers stay in FP32 during INT8 quantization."""

from __future__ import annotations

import re

_FFN_OUTPUT = re.compile(r"/layer\.\d+/output/dense/MatMul$")


def ffn_output_nodes(node_names: list[str]) -> list[str]:
    """Return the feed-forward output MatMuls, whose activations lose too much when rounded to 8 bits."""
    nodes = [name for name in node_names if _FFN_OUTPUT.search(name)]
    if not nodes:
        raise ValueError("No layer.N/output/dense/MatMul nodes found; the ONNX export naming has changed.")
    return nodes
