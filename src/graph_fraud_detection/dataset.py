from __future__ import annotations

from .graph import GraphArrays


def to_pyg_data(graph: GraphArrays):
    """Convert GraphArrays to torch_geometric.data.Data.

    Torch and PyTorch Geometric are imported lazily so data utilities can be tested
    in lighter environments.
    """
    import torch
    from torch_geometric.data import Data

    data = Data(
        x=torch.tensor(graph.x, dtype=torch.float32),
        edge_index=torch.tensor(graph.edge_index, dtype=torch.long),
        y=torch.tensor(graph.y, dtype=torch.long),
    )
    data.train_mask = torch.tensor(graph.train_mask, dtype=torch.bool)
    data.val_mask = torch.tensor(graph.val_mask, dtype=torch.bool)
    data.test_mask = torch.tensor(graph.test_mask, dtype=torch.bool)
    data.node_ids = graph.node_ids
    data.feature_names = graph.feature_names
    return data
