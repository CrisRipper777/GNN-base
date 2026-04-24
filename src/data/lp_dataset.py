"""Link Prediction dataset loader.

Loads mm-graph benchmark .pt files and converts them to PyG Data objects.
The edge_split dict is returned separately for train/valid/test evaluation.
"""

import os
import torch
from torch_geometric.data import Data
from torch_geometric.utils import to_undirected, sort_edge_index

from data.feature_utils import load_multimodal_features


def load_lp_data(cfg):
    """Load a link prediction dataset from mm-graph format.

    Expected files in {data_root}/{dataset_name}/:
        - {feat_name}_feat.pt:   Node features [N, D]
        - lp-edge-split.pt:     Edge split dict with train/valid/test edges

    The edge_split structure:
        {
            'train': {'source_node': [E_train], 'target_node': [E_train]},
            'valid': {'source_node': ..., 'target_node': ..., 'target_node_neg': [N_val, num_neg]},
            'test':  {'source_node': ..., 'target_node': ..., 'target_node_neg': [N_test, num_neg]},
        }

    Args:
        cfg: Hydra config with cfg.dataset.{data_root, name, feat_name}.

    Returns:
        Tuple of (PyG Data, edge_split dict).
        The Data object contains training graph only.
        edge_split contains fixed negative samples for val/test evaluation.
    """
    dataset_format = cfg.dataset.get("format", "mm_graph")
    if dataset_format != "mm_graph":
        raise ValueError(
            f"LP currently supports only format=mm_graph datasets; "
            f"got format={dataset_format!r} for {cfg.dataset.name}"
        )

    root = os.path.join(cfg.dataset.data_root, cfg.dataset.name)
    print(f"Loading LP dataset from: {root}")

    # ------------------------------------------------------------------
    # 1. Load explicit visual/text node features and concatenate
    # ------------------------------------------------------------------
    feat, v_x, t_x, v_dim, t_dim = load_multimodal_features(cfg, root)
    feat_desc = cfg.dataset.get("feat_name", "separate")
    print(
        f"  Features: x={feat.shape}, v_x={v_x.shape}, t_x={t_x.shape} "
        f"(feat_name={feat_desc})"
    )

    # ------------------------------------------------------------------
    # 2. Load edge split
    # ------------------------------------------------------------------
    split_path = os.path.abspath(cfg.dataset.get('split_path', os.path.join(root, 'lp-edge-split.pt')))
    edge_split = torch.load(split_path, map_location='cpu', weights_only=False)

    # Ensure long type for all edge tensors
    for split_name in ['train', 'valid', 'test']:
        for key in edge_split[split_name]:
            edge_split[split_name][key] = edge_split[split_name][key].long()

    n_train = edge_split['train']['source_node'].shape[0]
    n_valid = edge_split['valid']['source_node'].shape[0]
    n_test = edge_split['test']['source_node'].shape[0]
    num_neg = edge_split['valid']['target_node_neg'].shape[1]
    print(f"  Edge split: train={n_train}, valid={n_valid}, test={n_test}")
    print(f"  Fixed negatives per edge: {num_neg}")

    # ------------------------------------------------------------------
    # 3. Build training graph (only train edges, bidirectional)
    # ------------------------------------------------------------------
    train_src = edge_split['train']['source_node']
    train_dst = edge_split['train']['target_node']
    edge_index = torch.stack([train_src, train_dst], dim=0)  # [2, E_train]
    if cfg.dataset.get('undirected', True):
        edge_index = to_undirected(edge_index)
    edge_index = sort_edge_index(edge_index)
    print(f"  Training graph edges: {edge_index.shape[1]} (bidirectional + sorted)")

    # ------------------------------------------------------------------
    # 4. Build PyG Data
    # ------------------------------------------------------------------
    data = Data(
        x=feat,
        v_x=v_x,
        t_x=t_x,
        v_dim=v_dim,
        t_dim=t_dim,
        edge_index=edge_index,
        num_nodes=feat.size(0),
    )

    return data, edge_split
