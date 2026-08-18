from __future__ import annotations

import argparse
from pathlib import Path

from graph_fraud_detection.synthetic import save_synthetic_transactions


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate demo transaction data.")
    parser.add_argument("--output", type=Path, default=Path("data/raw/synthetic_transactions.csv"))
    parser.add_argument("--rows", type=int, default=5_000)
    parser.add_argument("--fraud-rate", type=float, default=0.045)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    path = save_synthetic_transactions(args.output, args.rows, args.fraud_rate, args.seed)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
