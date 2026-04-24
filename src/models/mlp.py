"""MLP baseline (no graph structure)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Multi-Layer Perceptron baseline that ignores graph structure.

    This serves as a lower bound: any GNN should outperform this
    if the graph structure is informative.

    Args:
        in_dim: Input feature dimension.
        hidden_dim: Hidden layer dimension.
        num_layers: Number of layers.
        dropout: Dropout rate.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.linears = nn.ModuleList()
        self.linears.append(nn.Linear(in_dim, hidden_dim))

        # Hidden layers
        for _ in range(num_layers - 1):
            self.linears.append(nn.Linear(hidden_dim, hidden_dim))

    def reset_parameters(self):
        for linear in self.linears:
            linear.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor = None) -> torch.Tensor:
        """Forward pass. edge_index is accepted but ignored.

        Args:
            x: Node features [N, in_dim].
            edge_index: Edge index [2, E] (ignored).

        Returns:
            Node embeddings [N, hidden_dim].
        """
        for i in range(self.num_layers - 1):
            x = self.linears[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Last layer without norm/relu
        x = self.linears[-1](x)
        return x
