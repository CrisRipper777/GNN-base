"""GCN (Graph Convolutional Network) model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    """Graph Convolutional Network.

    Uses torch_geometric.nn.GCNConv layers with ReLU activation
    and dropout between layers.

    Args:
        in_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension (also output dim).
        num_layers: Number of GCN layers.
        dropout: Dropout rate.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()

        # Input layer
        self.convs.append(GCNConv(in_dim, hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Node features [N, in_dim].
            edge_index: Edge index [2, E].

        Returns:
            Node embeddings [N, hidden_dim].
        """
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i != self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x
