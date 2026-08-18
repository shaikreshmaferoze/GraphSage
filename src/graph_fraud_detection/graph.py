from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


DEFAULT_IDENTIFIER_COLS = ("card_id", "device_id")
DEFAULT_EXCLUDE_COLS = ("transaction_id", "timestamp", "customer_id")


@dataclass(frozen=True)
class GraphArrays:
    """Numpy representation of the transaction graph before PyG conversion."""

    x: np.ndarray
    y: np.ndarray
    edge_index: np.ndarray
    train_mask: np.ndarray
    val_mask: np.ndarray
    test_mask: np.ndarray
    feature_names: list[str]
    node_ids: list[str]
    summary: dict[str, object]


def build_identifier_edges(
    transactions: pd.DataFrame,
    identifier_cols: Iterable[str] = DEFAULT_IDENTIFIER_COLS,
    timestamp_col: str = "timestamp",
    max_neighbors_per_identifier: int = 8,
) -> np.ndarray:
    """Create undirected edges between transactions sharing card/device identifiers.

    For each identifier value, nodes are sorted by timestamp and connected to a bounded
    number of nearby transactions. This keeps the graph useful without exploding edge
    counts for high-frequency cards or devices.
    """
    if max_neighbors_per_identifier < 1:
        raise ValueError("max_neighbors_per_identifier must be at least 1.")

    df = transactions.reset_index(drop=True).copy()
    identifier_cols = tuple(identifier_cols)
    missing = [col for col in identifier_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing identifier columns: {missing}")

    if timestamp_col in df.columns:
        df[timestamp_col] = pd.to_datetime(df[timestamp_col], errors="coerce")

    edges: set[tuple[int, int]] = set()
    for col in identifier_cols:
        grouped = df[df[col].notna()].groupby(col, sort=False)
        for _, group in grouped:
            if len(group) < 2:
                continue

            if timestamp_col in group.columns:
                group = group.sort_values(timestamp_col, kind="mergesort")

            nodes = group.index.to_numpy(dtype=np.int64)
            for i, src in enumerate(nodes):
                upper = min(i + 1 + max_neighbors_per_identifier, len(nodes))
                for dst in nodes[i + 1 : upper]:
                    if src == dst:
                        continue
                    edges.add((int(src), int(dst)))
                    edges.add((int(dst), int(src)))

    if not edges:
        return np.empty((2, 0), dtype=np.int64)

    edge_array = np.array(sorted(edges), dtype=np.int64)
    return edge_array.T


def stratified_masks(
    labels: np.ndarray,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create train, validation, and test masks while preserving class balance."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1.")
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError("val_ratio must be between 0 and 1.")
    if train_ratio + val_ratio >= 1.0:
        raise ValueError("train_ratio + val_ratio must be less than 1.")

    y = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train_mask = np.zeros(len(y), dtype=bool)
    val_mask = np.zeros(len(y), dtype=bool)
    test_mask = np.zeros(len(y), dtype=bool)

    for cls in np.unique(y):
        cls_idx = np.where(y == cls)[0]
        rng.shuffle(cls_idx)
        n_cls = len(cls_idx)

        if n_cls == 1:
            train_mask[cls_idx] = True
            continue

        n_train = max(1, int(round(n_cls * train_ratio)))
        n_val = int(round(n_cls * val_ratio))
        if n_cls >= 3:
            n_val = max(1, n_val)

        if n_train + n_val >= n_cls:
            n_val = max(0, n_cls - n_train - 1)

        train_mask[cls_idx[:n_train]] = True
        val_mask[cls_idx[n_train : n_train + n_val]] = True
        test_mask[cls_idx[n_train + n_val :]] = True

    return train_mask, val_mask, test_mask


def infer_feature_columns(
    transactions: pd.DataFrame,
    label_col: str = "is_fraud",
    identifier_cols: Iterable[str] = DEFAULT_IDENTIFIER_COLS,
    exclude_cols: Iterable[str] = DEFAULT_EXCLUDE_COLS,
) -> tuple[list[str], list[str]]:
    """Infer numeric and categorical feature columns from the transaction table."""
    excluded = set(identifier_cols) | set(exclude_cols) | {label_col}
    numeric_cols: list[str] = []
    categorical_cols: list[str] = []

    for col in transactions.columns:
        if col in excluded:
            continue
        dtype = transactions[col].dtype
        if pd.api.types.is_numeric_dtype(dtype):
            numeric_cols.append(col)
        elif (
            pd.api.types.is_object_dtype(dtype)
            or pd.api.types.is_string_dtype(dtype)
            or isinstance(dtype, pd.CategoricalDtype)
        ):
            categorical_cols.append(col)

    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable feature columns were found.")

    return numeric_cols, categorical_cols


def build_feature_matrix(
    transactions: pd.DataFrame,
    numeric_cols: Iterable[str],
    categorical_cols: Iterable[str],
    fit_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Build a standardized numeric plus one-hot categorical feature matrix."""
    df = transactions.reset_index(drop=True)
    fit_rows = np.ones(len(df), dtype=bool) if fit_mask is None else np.asarray(fit_mask, dtype=bool)
    if fit_rows.shape[0] != len(df):
        raise ValueError("fit_mask length must match the number of transactions.")

    blocks: list[np.ndarray] = []
    feature_names: list[str] = []

    numeric_cols = list(numeric_cols)
    if numeric_cols:
        numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
        medians = numeric.loc[fit_rows].median(numeric_only=True).fillna(0.0)
        numeric = numeric.fillna(medians)
        means = numeric.loc[fit_rows].mean()
        stds = numeric.loc[fit_rows].std(ddof=0).replace(0.0, 1.0).fillna(1.0)
        scaled = (numeric - means) / stds
        blocks.append(scaled.to_numpy(dtype=np.float32))
        feature_names.extend(numeric_cols)

    categorical_cols = list(categorical_cols)
    if categorical_cols:
        categorical = df[categorical_cols].astype("string").fillna("__missing__")
        encoded = pd.get_dummies(categorical, prefix=categorical_cols, dtype=np.float32)
        blocks.append(encoded.to_numpy(dtype=np.float32))
        feature_names.extend([str(col) for col in encoded.columns])

    if not blocks:
        raise ValueError("At least one numeric or categorical feature column is required.")

    return np.hstack(blocks).astype(np.float32), feature_names


def build_graph_arrays(
    transactions: pd.DataFrame,
    label_col: str = "is_fraud",
    transaction_id_col: str = "transaction_id",
    identifier_cols: Iterable[str] = DEFAULT_IDENTIFIER_COLS,
    timestamp_col: str = "timestamp",
    max_neighbors_per_identifier: int = 8,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> GraphArrays:
    """Convert a transaction dataframe into model-ready graph arrays."""
    df = transactions.reset_index(drop=True).copy()
    if label_col not in df.columns:
        raise ValueError(f"Missing label column: {label_col}")

    labels = df[label_col].astype(int).to_numpy()
    train_mask, val_mask, test_mask = stratified_masks(labels, train_ratio, val_ratio, seed)
    numeric_cols, categorical_cols = infer_feature_columns(df, label_col, identifier_cols)
    x, feature_names = build_feature_matrix(df, numeric_cols, categorical_cols, train_mask)
    edge_index = build_identifier_edges(
        df,
        identifier_cols=identifier_cols,
        timestamp_col=timestamp_col,
        max_neighbors_per_identifier=max_neighbors_per_identifier,
    )

    if transaction_id_col in df.columns:
        node_ids = df[transaction_id_col].astype(str).tolist()
    else:
        node_ids = [str(i) for i in range(len(df))]

    fraud_rate = float(labels.mean()) if len(labels) else 0.0
    summary = {
        "num_nodes": int(len(df)),
        "num_directed_edges": int(edge_index.shape[1]),
        "num_undirected_edges": int(edge_index.shape[1] // 2),
        "num_features": int(x.shape[1]),
        "fraud_rate": fraud_rate,
        "identifier_cols": list(identifier_cols),
        "train_nodes": int(train_mask.sum()),
        "val_nodes": int(val_mask.sum()),
        "test_nodes": int(test_mask.sum()),
    }

    return GraphArrays(
        x=x,
        y=labels.astype(np.int64),
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        feature_names=feature_names,
        node_ids=node_ids,
        summary=summary,
    )
