from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .graph import build_graph_arrays
from .synthetic import save_synthetic_transactions


def _parse_columns(value: str) -> tuple[str, ...]:
    return tuple(col.strip() for col in value.split(",") if col.strip())


def _read_transactions(path: Path, timestamp_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if timestamp_col in df.columns:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")
    return df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train a PyTorch Geometric GraphSAGE fraud detector on transaction data."
    )
    parser.add_argument("--data", type=Path, default=None, help="Path to transaction CSV.")
    parser.add_argument(
        "--generate-synthetic",
        action="store_true",
        help="Generate a synthetic transaction CSV before training.",
    )
    parser.add_argument(
        "--only-generate",
        action="store_true",
        help="Only generate synthetic data and skip model training.",
    )
    parser.add_argument("--rows", type=int, default=5_000, help="Synthetic row count.")
    parser.add_argument("--fraud-rate", type=float, default=0.045, help="Synthetic fraud rate.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/demo"))
    parser.add_argument("--label-col", default="is_fraud")
    parser.add_argument("--transaction-id-col", default="transaction_id")
    parser.add_argument("--timestamp-col", default="timestamp")
    parser.add_argument("--identifier-cols", default="card_id,device_id")
    parser.add_argument("--max-neighbors-per-identifier", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--hidden-channels", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--learning-rate", type=float, default=0.005)
    parser.add_argument("--weight-decay", type=float, default=0.0005)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or a torch device string.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data_path = args.data
    if args.generate_synthetic or data_path is None:
        data_path = args.output_dir / "synthetic_transactions.csv"
        save_synthetic_transactions(
            data_path,
            n_transactions=args.rows,
            fraud_rate=args.fraud_rate,
            seed=args.seed,
        )
        print(f"Generated synthetic data: {data_path}")

    if args.only_generate:
        return

    transactions = _read_transactions(data_path, args.timestamp_col)
    graph = build_graph_arrays(
        transactions,
        label_col=args.label_col,
        transaction_id_col=args.transaction_id_col,
        identifier_cols=_parse_columns(args.identifier_cols),
        timestamp_col=args.timestamp_col,
        max_neighbors_per_identifier=args.max_neighbors_per_identifier,
        seed=args.seed,
    )

    graph_summary_path = args.output_dir / "graph_summary.json"
    graph_summary_path.write_text(json.dumps(graph.summary, indent=2), encoding="utf-8")
    print(f"Built graph: {json.dumps(graph.summary, indent=2)}")

    from .train import TrainingConfig, train_graphsage

    config = TrainingConfig(
        epochs=args.epochs,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        dropout=args.dropout,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
    )
    metrics = train_graphsage(graph, config, args.output_dir)
    print(f"Saved artifacts to: {args.output_dir}")
    print(json.dumps(metrics["test"], indent=2))


if __name__ == "__main__":
    main()
