from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm import trange

from .dataset import to_pyg_data
from .graph import GraphArrays
from .metrics import classification_metrics
from .model import GraphSAGEFraudDetector


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 80
    hidden_channels: int = 64
    num_layers: int = 2
    dropout: float = 0.35
    learning_rate: float = 0.005
    weight_decay: float = 0.0005
    seed: int = 42
    device: str = "auto"


def _select_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _class_weights(labels: torch.Tensor, train_mask: torch.Tensor) -> torch.Tensor:
    train_labels = labels[train_mask]
    counts = torch.bincount(train_labels, minlength=2).float()
    weights = counts.sum() / (counts.clamp_min(1.0) * len(counts))
    return weights


@torch.no_grad()
def evaluate_model(
    model: GraphSAGEFraudDetector,
    data,
    mask: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    logits = model(data.x, data.edge_index)
    probabilities = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
    labels = data.y.detach().cpu().numpy()
    mask_np = mask.detach().cpu().numpy().astype(bool)
    return classification_metrics(labels[mask_np], probabilities[mask_np])


def train_graphsage(
    graph: GraphArrays,
    config: TrainingConfig,
    output_dir: str | Path,
) -> dict[str, object]:
    """Train GraphSAGE and save model, metrics, and node-level predictions."""
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    device = _select_device(config.device)
    data = to_pyg_data(graph).to(device)

    model = GraphSAGEFraudDetector(
        in_channels=data.num_features,
        hidden_channels=config.hidden_channels,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(device)

    weights = _class_weights(data.y, data.train_mask).to(device)
    criterion: nn.Module = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    best_val_auc = -1.0
    best_state = None
    history: list[dict[str, float]] = []

    for epoch in trange(1, config.epochs + 1, desc="Training", leave=False):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        logits = model(data.x, data.edge_index)
        loss = criterion(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        if epoch == 1 or epoch % 5 == 0 or epoch == config.epochs:
            val_metrics = evaluate_model(model, data, data.val_mask)
            record = {"epoch": float(epoch), "loss": float(loss.item()), **val_metrics}
            history.append(record)
            val_auc = val_metrics.get("roc_auc", float("nan"))
            if not np.isnan(val_auc) and val_auc > best_val_auc:
                best_val_auc = val_auc
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    train_metrics = evaluate_model(model, data, data.train_mask)
    val_metrics = evaluate_model(model, data, data.val_mask)
    test_metrics = evaluate_model(model, data, data.test_mask)

    artifact = {
        "model_state_dict": model.state_dict(),
        "config": asdict(config),
        "feature_names": graph.feature_names,
        "graph_summary": graph.summary,
    }
    torch.save(artifact, output_path / "graphsage_fraud_detector.pt")

    metrics = {
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
        "best_validation_roc_auc": best_val_auc,
        "graph": graph.summary,
        "config": asdict(config),
    }
    (output_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output_path / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        fraud_prob = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()

    predictions = pd.DataFrame(
        {
            "transaction_id": graph.node_ids,
            "fraud_probability": fraud_prob,
            "predicted_is_fraud": (fraud_prob >= 0.5).astype(int),
            "actual_is_fraud": graph.y,
            "split": np.where(
                graph.train_mask,
                "train",
                np.where(graph.val_mask, "validation", "test"),
            ),
        }
    )
    predictions.to_csv(output_path / "predictions.csv", index=False)

    return metrics
