from __future__ import annotations

import math
import unittest

import numpy as np

from graph_fraud_detection.metrics import classification_metrics, roc_auc_score_binary


class MetricsTests(unittest.TestCase):
    def test_roc_auc_perfect_ranking(self) -> None:
        y_true = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])

        self.assertEqual(roc_auc_score_binary(y_true, scores), 1.0)

    def test_roc_auc_handles_single_class(self) -> None:
        y_true = np.array([0, 0, 0])
        scores = np.array([0.1, 0.2, 0.3])

        self.assertTrue(math.isnan(roc_auc_score_binary(y_true, scores)))

    def test_classification_metrics_contains_resume_metrics(self) -> None:
        metrics = classification_metrics(
            np.array([0, 1, 1, 0]),
            np.array([0.05, 0.8, 0.7, 0.2]),
        )

        self.assertEqual(metrics["accuracy"], 1.0)
        self.assertEqual(metrics["roc_auc"], 1.0)
        self.assertIn("average_precision", metrics)


if __name__ == "__main__":
    unittest.main()
