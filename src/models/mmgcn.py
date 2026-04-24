"""MMGCN (Multi-Modal Graph Convolution Network).

References:
    - Wei et al., "MMGCN: Multi-modal Graph Convolution Network for
      Personalized Recommendation of Micro-video", ACM MM 2019.
    - Adapted from mm-graph-benchmark and OpenMAG implementations.

Key Idea:
    Separate GCN branches for each modality (visual, text), each with
    learnable ID embeddings. The final representation is the average
    of modality-specific representations.

Note:
    Unlike GCN/GAT/GraphSAGE, MMGCN requires split multimodal features
    (visual + text). Use feat_name='t5vit', 't5dino', or 'imagebind'
    which provide concatenated [visual; text] features. 'clip' features
    are joint embeddings and will be split at midpoint (512+512).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.inits import uniform


# ==============================================================================
# BaseModel: Simple graph convolution (weight * propagate)
# ==============================================================================

class BaseConv(MessagePassing):
    """Simple GCN-style message passing: X @ W, then propagate.

    This is the core building block of MMGCN — a linear transform
    followed by neighborhood aggregation (sum by default).
    """

    def __init__(self, in_channels: int, out_channels: int, aggr: str = 'add'):
        super().__init__(aggr=aggr)
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.weight = Parameter(torch.Tensor(in_channels, out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        uniform(self.in_channels, self.weight)

    def forward(self, x, edge_index):
        x = torch.matmul(x, self.weight)
        return self.propagate(edge_index, size=(x.size(0), x.size(0)), x=x)

    def message(self, x_j, edge_index, size):
        return x_j

    def update(self, aggr_out):
        return aggr_out


# ==============================================================================
# ModalityGCN: Per-modality GCN branch
# ==============================================================================

class ModalityGCN(nn.Module):
    """GCN branch for a single modality (visual or text).

    Each layer:
        h = LeakyReLU(BaseConv(x, edge_index))          # neighbor aggregation
        x_hat = LeakyReLU(Linear(x)) + id_embedding     # self-transform + ID
        x = LeakyReLU(g_layer(concat(h, x_hat)))         # combine

    Args:
        dim_feat: Input feature dimension for this modality.
        dim_id: Output embedding dimension (shared with ID embedding).
        num_layers: Number of GCN layers.
        aggr_mode: Aggregation mode for message passing ('add', 'mean').
        has_id: Whether to add learnable ID embeddings.
        dim_latent: If set, project input features to this dim first via MLP.
    """

    def __init__(
        self,
        dim_feat: int,
        dim_id: int,
        num_layers: int,
        aggr_mode: str = 'add',
        has_id: bool = True,
        dim_latent: int = None,
    ):
        super().__init__()
        self.dim_feat = dim_feat
        self.dim_id = dim_id
        self.dim_latent = dim_latent
        self.num_layers = num_layers
        self.has_id = has_id

        # First layer: project features if dim_latent is set
        first_dim = dim_latent if dim_latent else dim_feat
        if dim_latent:
            self.mlp_proj = nn.Linear(dim_feat, dim_latent)

        # Build layers dynamically using ModuleList
        self.convs = nn.ModuleList()
        self.linears = nn.ModuleList()
        self.g_layers = nn.ModuleList()

        # Layer 1
        self.convs.append(BaseConv(first_dim, first_dim, aggr=aggr_mode))
        self.linears.append(nn.Linear(first_dim, dim_id))
        self.g_layers.append(nn.Linear(first_dim + dim_id, dim_id))

        # Layers 2+
        for _ in range(num_layers - 1):
            self.convs.append(BaseConv(dim_id, dim_id, aggr=aggr_mode))
            self.linears.append(nn.Linear(dim_id, dim_id))
            self.g_layers.append(nn.Linear(dim_id + dim_id, dim_id))

        self._init_weights()

    def _init_weights(self):
        if self.dim_latent:
            nn.init.xavier_normal_(self.mlp_proj.weight)
        for conv in self.convs:
            nn.init.xavier_normal_(conv.weight)
        for lin in self.linears:
            nn.init.xavier_normal_(lin.weight)
        for g in self.g_layers:
            nn.init.xavier_normal_(g.weight)

    def reset_parameters(self):
        self._init_weights()

    def forward(self, features, id_embedding, edge_index):
        """Forward pass for one modality.

        Args:
            features: Modality features [N, dim_feat].
            id_embedding: Learnable ID embeddings [N, dim_id].
            edge_index: Graph edges [2, E].

        Returns:
            Modality-specific node representations [N, dim_id].
        """
        x = self.mlp_proj(features) if self.dim_latent else features
        x = F.normalize(x, dim=-1)

        for i in range(self.num_layers):
            h = F.leaky_relu(self.convs[i](x, edge_index))
            x_hat = F.leaky_relu(self.linears[i](x))
            if self.has_id:
                x_hat = x_hat + id_embedding
            x = F.leaky_relu(self.g_layers[i](torch.cat([h, x_hat], dim=1)))

        return x


# ==============================================================================
# MMGCN: Multi-Modal GCN (main model)
# ==============================================================================

class MMGCN(nn.Module):
    """Multi-Modal Graph Convolution Network.

    Maintains separate GCN branches for visual and text modalities,
    plus a shared learnable node ID embedding. The final representation
    is the mean of modality-specific representations.

    Compatible with GNN-base's `forward(x, edge_index)` interface.
    Features are split into [visual; text] based on `v_dim`.

    Args:
        in_dim: Total input feature dimension (v_dim + t_dim).
        hidden_dim: Output embedding dimension (dim_x / dim_id).
        num_layers: Number of GCN layers per modality branch.
        dropout: Dropout rate (applied to final output).
        v_dim: Visual feature dimension (first v_dim columns of x).
                If None, features are split at midpoint.
        v_latent: Latent projection dim for visual branch (default: 256).
        t_latent: Latent projection dim for text branch (default: None).
        num_nodes: Total number of nodes (for ID embedding). Set at runtime.
        aggr_mode: Aggregation mode ('add' or 'mean').
        has_id: Whether to use learnable ID embeddings.
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_layers: int,
        dropout: float = 0.5,
        v_dim: int = None,
        v_latent: int = 256,
        t_latent: int = None,
        num_nodes: int = None,
        aggr_mode: str = 'add',
        has_id: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.dropout = dropout
        self.has_id = has_id

        # Split feature dimensions
        if v_dim is not None:
            self.v_dim = v_dim
        else:
            self.v_dim = in_dim // 2  # Default: split at midpoint
        self.t_dim = in_dim - self.v_dim

        # Visual branch GCN
        self.v_gcn = ModalityGCN(
            dim_feat=self.v_dim,
            dim_id=hidden_dim,
            num_layers=num_layers,
            aggr_mode=aggr_mode,
            has_id=has_id,
            dim_latent=v_latent,
        )

        # Text branch GCN
        self.t_gcn = ModalityGCN(
            dim_feat=self.t_dim,
            dim_id=hidden_dim,
            num_layers=num_layers,
            aggr_mode=aggr_mode,
            has_id=has_id,
            dim_latent=t_latent,
        )

        # Learnable ID embedding (lazy init if num_nodes not provided)
        self._num_nodes = num_nodes
        if num_nodes is not None:
            self.id_embedding = nn.Parameter(
                nn.init.xavier_normal_(torch.empty(num_nodes, hidden_dim))
            )
        else:
            self.id_embedding = None

    def _ensure_id_embedding(self, num_nodes: int, device):
        """Lazily initialize ID embedding on first forward pass."""
        needs_reinit = (
            self.id_embedding is None
            or self.id_embedding.shape[0] != num_nodes
            or self.id_embedding.device != device
        )
        if needs_reinit:
            param = nn.Parameter(torch.empty(num_nodes, self.hidden_dim, device=device))
            nn.init.xavier_normal_(param)
            self.id_embedding = param
            self._num_nodes = num_nodes

    def reset_parameters(self):
        self.v_gcn.reset_parameters()
        self.t_gcn.reset_parameters()
        if self.id_embedding is not None:
            nn.init.xavier_normal_(self.id_embedding)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        n_id: torch.Tensor = None,
    ) -> torch.Tensor:
        """Forward pass.

        Splits input features into visual and text, runs separate GCN
        branches, and averages the results.

        Args:
            x: Concatenated multimodal features [N, v_dim + t_dim].
            edge_index: Edge index [2, E].

        Returns:
            Node embeddings [N, hidden_dim].
        """
        num_nodes = x.size(0)
        device = x.device

        # Lazy init ID embedding (handles mini-batch where N varies)
        self._ensure_id_embedding(self._num_nodes or num_nodes, device)

        # For NeighborLoader mini-batch, align ID embeddings by original node ids.
        if n_id is not None:
            n_id = n_id.to(device=device, dtype=torch.long)
            id_emb = self.id_embedding[n_id]
        else:
            id_emb = self.id_embedding[:num_nodes]

        # Split features
        v_feat = x[:, :self.v_dim]
        t_feat = x[:, self.v_dim:]

        # Per-modality GCN
        v_rep = self.v_gcn(v_feat, id_emb, edge_index)
        t_rep = self.t_gcn(t_feat, id_emb, edge_index)

        # Average fusion
        out = (v_rep + t_rep) / 2.0

        return out
