import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GATNet(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim=32, num_classes=2):
        super().__init__()

        self.gat1 = GATConv(
            in_channels=input_dim,
            out_channels=hidden_dim,
            heads=4,
            concat=True
        )

        self.gat2 = GATConv(
            in_channels=hidden_dim * 4,
            out_channels=num_classes,
            heads=1,
            concat=False
        )

    def forward(self, x, edge_index):
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = self.gat2(x, edge_index)
        return x
