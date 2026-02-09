
import torch
from torch_geometric.data import Data


def build_temporal_graph(df, feature_cols, label_col):
    """
    Build a temporal graph for GAT:

    Nodes  : Trading days
    Edges  : Temporal connections (short + medium term)
    Features : Candlestick + technical features
    Labels : Direction (0 = DOWN, 1 = UP)
    """

    for col in feature_cols:
        if col not in df.columns:
            raise ValueError(f"Feature column missing: {col}")

    if label_col not in df.columns:
        raise ValueError(f"Label column missing: {label_col}")

    x = torch.tensor(
        df[feature_cols].values,
        dtype=torch.float
    )

    y = torch.tensor(
        df[label_col].values,
        dtype=torch.long
    )

    num_nodes = len(df)

    edges = []

    for i in range(num_nodes):
        edges.append([i, i])

        if i + 1 < num_nodes:
            edges.append([i, i + 1])

        if i + 2 < num_nodes:
            edges.append([i, i + 2])

        if i + 5 < num_nodes:
            edges.append([i, i + 5])

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

    data = Data(
        x=x,
        edge_index=edge_index,
        y=y
    )

    return data
