from __future__ import annotations

import unittest

from graph_fraud_detection.synthetic import SYNTHETIC_COLUMNS, generate_synthetic_transactions


class SyntheticDataTests(unittest.TestCase):
    def test_synthetic_data_has_expected_columns_and_fraud_cases(self) -> None:
        df = generate_synthetic_transactions(n_transactions=500, fraud_rate=0.05, seed=123)

        self.assertEqual(list(df.columns), SYNTHETIC_COLUMNS)
        self.assertGreater(df["is_fraud"].sum(), 0)
        self.assertLess(df["is_fraud"].mean(), 0.20)

    def test_fraud_rows_share_risk_identifiers(self) -> None:
        df = generate_synthetic_transactions(n_transactions=1_000, fraud_rate=0.06, seed=123)
        fraud = df[df["is_fraud"] == 1]

        self.assertLess(fraud["card_id"].nunique(), len(fraud))
        self.assertLess(fraud["device_id"].nunique(), len(fraud))


if __name__ == "__main__":
    unittest.main()
