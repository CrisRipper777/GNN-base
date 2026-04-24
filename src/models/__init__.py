"""Model registry and factory function."""


def build_model(cfg, in_dim: int):
    """Create a model based on config.

    Args:
        cfg: Hydra config with cfg.model.{name, hidden_dim, num_layers, ...}.
        in_dim: Input feature dimension.

    Returns:
        nn.Module instance.
    """
    name = cfg.model.name

    if name == 'MLP':
        from .mlp import MLP
        return MLP(
            in_dim=in_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        )
    elif name == 'GCN':
        from .gcn import GCN
        return GCN(
            in_dim=in_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        )
    elif name == 'GAT':
        from .gat import GAT
        return GAT(
            in_dim=in_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            heads=cfg.model.heads,
            dropout=cfg.model.dropout,
            att_dropout=cfg.model.att_dropout,
        )
    elif name == 'GraphSAGE':
        from .graphsage import GraphSAGE
        return GraphSAGE(
            in_dim=in_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.dropout,
        )
    elif name == 'MMGCN':
        from .mmgcn import MMGCN
        return MMGCN(
            in_dim=in_dim,
            hidden_dim=cfg.model.hidden_dim,
            num_layers=cfg.model.num_layers,
            dropout=cfg.model.get('dropout', 0.5),
            v_dim=cfg.model.get('v_dim', None),
            v_latent=cfg.model.get('v_latent', 256),
            t_latent=cfg.model.get('t_latent', None),
            num_nodes=cfg.model.get('num_nodes', None),
            aggr_mode=cfg.model.get('aggr_mode', 'add'),
            has_id=cfg.model.get('has_id', True),
        )
    else:
        raise ValueError(f"Unknown model: {name}")
