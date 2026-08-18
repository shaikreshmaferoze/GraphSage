from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from graph_fraud_detection.graph import (
    build_feature_matrix,
    build_graph_arrays,
    build_identifier_edges,
    stratified_masks,
)


class GraphConstructionTests(unittest.TestCase):
    def test_shared_identifiers_create_undirected_edges(self) -> None:
        df = pd.DataFrame(
            {
                "transaction_id": ["t1", "t2", "t3", "t4"],
                "timestamp": pd.date_range("2025-01-01", periods=4, freq="h"),
                "card_id": ["c1", "c1", "c2", "c3"],
                "device_id": ["d1", "d2", "d2", "d4"],
                "amount": [10, 20, 30, 40],
                "is_fraud": [0, 1, 0, 0],
            }
        )

        edge_index = build_identifier_edges(df, max_neighbors_per_identifier=2)
        edges = set(map(tuple, edge_index.T.tolist()))

        self.assertIn((0, 1), edges)
        self.assertIn((1, 0), edges)
        self.assertIn((1, 2), edges)
        self.assertIn((2, 1), edges)
        self.assertNotIn((0, 0), edges)

    def test_masks_are_disjoint_and_complete(self) -> None:
        labels = np.array([0] * 20 + [1] * 6)
        train_mask, val_mask, test_mask = stratified_masks(labels, seed=7)

        self.assertFalse(np.any(train_mask & val_mask))
        self.assertFalse(np.any(train_mask & test_mask))
        self.assertFalse(np.any(val_mask & test_mask))
        self.assertTrue(np.all(train_mask | val_mask | test_mask))

    def test_feature_matrix_scales_numeric_and_one_hot_encodes_categories(self) -> None:
        df = pd.DataFrame(
            {
                "amount": [10.0, 20.0, 30.0],
                "hour": [1, 2, 3],
                "channel": ["web", "pos", "web"],
            }
        )
        x, names = build_feature_matrix(
            df,
            numeric_cols=["amount", "hour"],
            categorical_cols=["channel"],
            fit_mask=np.array([True, True, False]),
        )

        self.assertEqual(x.shape[0], 3)
        self.assertIn("channel_web", names)
        self.assertIn("channel_pos", names)

    def test_build_graph_arrays_returns_model_ready_shapes(self) -> None:
        df = pd.DataFrame(
            {
                "transaction_id": [f"t{i}" for i in range(10)],
                "timestamp": pd.date_range("2025-01-01", periods=10, freq="h"),
                "card_id": ["c1"] * 5 + ["c2"] * 5,
                "device_id": ["d1", "d2"] * 5,
                "amount": np.linspace(10, 100, 10),
                "hour": list(range(10)),
                "channel": ["web", "pos"] * 5,
                "is_fraud": [0, 0, 0, 0, 1, 0, 0, 0, 1, 1],
            }
        )
        graph = build_graph_arrays(df, max_neighbors_per_identifier=2)

        self.assertEqual(graph.x.shape[0], len(df))
        self.assertEqual(graph.y.shape[0], len(df))
        self.assertEqual(graph.edge_index.shape[0], 2)
        self.assertEqual(graph.summary["num_nodes"], len(df))


if __name__ == "__main__":
    unittest.main()
