"""GAT (Graph Attention Network) model."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    """Graph Attention Network.

    Uses multi-head attention in intermediate layers (concat mode)
    and single-head in the last layer (output dim = hidden_dim).

    Args:
        in_dim: Input feature dimension.
        hidden_dim: Hidden dimension per head.
        num_layers: Number of GAT layers (must be >= 2).
        heads: Number of attention heads.
        dropout: Dropout rate.
        att_dropout: Attention coefficient dropout rate.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        heads: int,
        dropout: float,
        att_dropout: float,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()

        if num_layers == 1:
            # Single layer: no multi-head concat
            self.convs.append(
                GATConv(in_dim, hidden_dim, heads=1, dropout=att_dropout)
            )
        else:
            # First layer: in_dim -> hidden_dim * heads
            self.convs.append(
                GATConv(in_dim, hidden_dim, heads=heads, dropout=att_dropout)
            )

            # Middle layers: hidden_dim * heads -> hidden_dim * heads
            for _ in range(num_layers - 2):
                self.convs.append(
                    GATConv(
                        hidden_dim * heads, hidden_dim,
                        heads=heads, dropout=att_dropout,
                    )
                )

            # Last layer: hidden_dim * heads -> hidden_dim (single head)
            self.convs.append(
                GATConv(
                    hidden_dim * heads, hidden_dim,
                    heads=1, dropout=att_dropout,
                )
            )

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
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        return x
