from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from int8_recipe import ffn_output_nodes

LAYER = "/deberta/encoder/layer.3"


class FfnOutputNodesTest(unittest.TestCase):
    def test_only_feed_forward_output_is_selected(self):
        names = [
            f"{LAYER}/attention/self/query_proj/MatMul",
            f"{LAYER}/attention/output/dense/MatMul",
            f"{LAYER}/intermediate/dense/MatMul",
            f"{LAYER}/output/dense/MatMul",
        ]
        self.assertEqual(ffn_output_nodes(names), [f"{LAYER}/output/dense/MatMul"])

    def test_unrecognised_graph_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "output/dense"):
            ffn_output_nodes(["MatMul_1", "MatMul_2"])


if __name__ == "__main__":
    unittest.main()
