"""Mechanics tests for graph, quantum-head, metric and attribution utilities.

These tests validate implementation contracts only; they are not model-performance
experiments and do not use the locked test images.
"""

import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import torch
    from qgraph_xai.explanation_checks import rank_stability, region_means, replace_regions
    from qgraph_xai.metrics import classification_metrics
    from qgraph_xai.models import GraphBlock, QuantumHead, grid_adjacency
    TORCH_AVAILABLE = True
except ModuleNotFoundError:
    TORCH_AVAILABLE = False


@unittest.skipUnless(TORCH_AVAILABLE, "Torch and model dependencies are not installed")
class CoreComponentTests(unittest.TestCase):
    def test_four_neighbour_adjacency_has_expected_shape_and_symmetry(self):
        adjacency = grid_adjacency(7)
        self.assertEqual(tuple(adjacency.shape), (49, 49))
        self.assertTrue(torch.allclose(adjacency, adjacency.T))
        self.assertTrue(torch.all(adjacency.diag() > 0))

    def test_graph_block_preserves_node_interface(self):
        block = GraphBlock(width=8, dropout=0.0).eval()
        nodes = torch.randn(2, 49, 8)
        output = block(nodes, grid_adjacency(7))
        self.assertEqual(tuple(output.shape), (2, 49, 8))
        self.assertTrue(torch.isfinite(output).all())

    def test_metrics_reconstruct_known_confusion_matrix(self):
        result = classification_metrics([0, 0, 1, 1], [0, 1, 1, 1], n_classes=2)
        self.assertEqual(result["confusion_matrix"], [[1, 1], [0, 2]])
        self.assertAlmostEqual(result["accuracy"], 0.75)
        self.assertAlmostEqual(result["macro_f1"], (2 / 3 + 0.8) / 2)

    def test_explanation_region_contracts(self):
        cam = torch.arange(224 * 224, dtype=torch.float32).reshape(224, 224)
        means = region_means(cam)
        self.assertEqual(means.shape, (49,))
        stability = rank_stability(means, means)
        self.assertEqual(stability["top_k_absolute_overlap"], 10)
        query = torch.zeros(3, 224, 224)
        reference = torch.ones(3, 224, 224)
        edited = replace_regions(query, reference, [0, 48])
        self.assertTrue(torch.all(edited[:, :32, :32] == 1))
        self.assertTrue(torch.all(edited[:, 192:, 192:] == 1))
        self.assertTrue(torch.all(edited[:, 64:96, 64:96] == 0))

    @unittest.skipUnless("pennylane" in sys.modules or __import__("importlib").util.find_spec("pennylane"), "PennyLane is not installed")
    def test_four_qubit_head_is_repeatable(self):
        torch.manual_seed(7)
        head = QuantumHead(depth=2, entangle=True).eval()
        angles = torch.randn(3, 4)
        first = head(angles)
        second = head(angles)
        self.assertEqual(tuple(first.shape), (3, 4))
        self.assertTrue(torch.allclose(first, second, atol=1e-6, rtol=1e-6))
        self.assertTrue(torch.isfinite(first).all())


if __name__ == "__main__":
    unittest.main()


