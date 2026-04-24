"""Node Classification dataset loaders.

Supports two MAG dataset formats:
    - mm_graph: MM-Graph Benchmark .pt files.
    - magb: OpenMAG/MAGB DGL graphs with explicit .npy visual/text features.
"""

import os

import torch
from torch_geometric.data import Data
from torch_geometric.utils import (
    add_self_loops,
    remove_self_loops,
    sort_edge_index,
    to_undirected,
)

from data.feature_utils import load_multimodal_features


def _edge_index_from_raw(edges_raw) -> torch.Tensor:
    if not isinstance(edges_raw, torch.Tensor):
        edges_raw = torch.tensor(edges_raw, dtype=torch.long)
    else:
        edges_raw = edges_raw.long()

    if edges_raw.dim() != 2:
        raise ValueError(f"Unexpected edge tensor rank: {edges_raw.shape}")
    if edges_raw.shape[0] == 2:
        return edges_raw.contiguous()
    if edges_raw.shape[1] == 2:
        return edges_raw.t().contiguous()
    raise ValueError(f"Unexpected edge shape: {edges_raw.shape}")


def _preprocess_edge_index(edge_index: torch.Tensor, num_nodes: int, cfg) -> torch.Tensor:
    edge_index, _ = remove_self_loops(edge_index)
    if cfg.dataset.get("undirected", True):
        edge_index = to_undirected(edge_index, num_nodes=num_nodes)

    add_loops = cfg.dataset.get("self_loop", True)
    if cfg.model.get("name", None) == "GraphSAGE":
        add_loops = False
    if add_loops:
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
    return sort_edge_index(edge_index)


def _masks_from_split(split: dict, num_nodes: int, labels=None):
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    if {"train_mask", "val_mask", "test_mask"}.issubset(split.keys()):
        train_mask = split["train_mask"].bool().cpu()
        val_mask = split["val_mask"].bool().cpu()
        test_mask = split["test_mask"].bool().cpu()
    elif {"train_idx", "val_idx", "test_idx"}.issubset(split.keys()):
        train_idx = torch.as_tensor(split["train_idx"], dtype=torch.long)
        val_idx = torch.as_tensor(split["val_idx"], dtype=torch.long)
        test_idx = torch.as_tensor(split["test_idx"], dtype=torch.long)
        train_mask[train_idx.cpu()] = True
        val_mask[val_idx.cpu()] = True
        test_mask[test_idx.cpu()] = True
    else:
        raise ValueError("Split must contain train/val/test masks or indices")

    for name, mask in [("train", train_mask), ("val", val_mask), ("test", test_mask)]:
        if mask.numel() != num_nodes:
            raise ValueError(f"{name}_mask has {mask.numel()} rows, expected {num_nodes}")

    if labels is not None:
        valid_label = labels.cpu() >= 0
        removed = {
            "train": int((train_mask & ~valid_label).sum().item()),
            "val": int((val_mask & ~valid_label).sum().item()),
            "test": int((test_mask & ~valid_label).sum().item()),
        }
        train_mask &= valid_label
        val_mask &= valid_label
        test_mask &= valid_label
        total_removed = sum(removed.values())
        if total_removed > 0:
            print(
                "  WARNING: removed missing-label nodes from split masks "
                f"(train={removed['train']}, val={removed['val']}, test={removed['test']})"
            )
    return train_mask, val_mask, test_mask


def _num_classes(labels: torch.Tensor) -> int:
    valid = labels >= 0
    if valid.sum().item() == 0:
        raise ValueError("No valid labels found")
    return int(labels[valid].max().item()) + 1


def _build_data(feat, v_x, t_x, v_dim, t_dim, edge_index, labels, masks):
    train_mask, val_mask, test_mask = masks
    num_nodes = feat.size(0)
    if labels.numel() != num_nodes:
        raise ValueError(f"Label/node mismatch: labels={labels.numel()}, nodes={num_nodes}")

    data = Data(
        x=feat,
        v_x=v_x,
        t_x=t_x,
        v_dim=v_dim,
        t_dim=t_dim,
        edge_index=edge_index,
        y=labels,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_classes=_num_classes(labels),
        num_nodes=num_nodes,
    )
    return data


def _load_mm_graph_nc_data(cfg) -> Data:
    root = os.path.join(cfg.dataset.data_root, cfg.dataset.name)
    print(f"Loading NC dataset from: {root} (format=mm_graph)")

    feat, v_x, t_x, v_dim, t_dim = load_multimodal_features(cfg, root)
    feat_desc = cfg.dataset.get("feat_name", "separate")
    print(
        f"  Features: x={feat.shape}, v_x={v_x.shape}, t_x={t_x.shape} "
        f"(feat_name={feat_desc})"
    )

    edges_path = os.path.abspath(cfg.dataset.get("graph_path", os.path.join(root, "nc_edges-nodeid.pt")))
    edge_index = _edge_index_from_raw(torch.load(edges_path, map_location="cpu", weights_only=False))
    edge_index = _preprocess_edge_index(edge_index, feat.size(0), cfg)
    print(f"  Edges: {edge_index.shape[1]} (after preprocessing)")

    labels_path = os.path.abspath(cfg.dataset.get("label_path", os.path.join(root, "labels-w-missing.pt")))
    labels = torch.load(labels_path, map_location="cpu", weights_only=False)
    labels = labels.long().cpu() if isinstance(labels, torch.Tensor) else torch.tensor(labels, dtype=torch.long)
    n_missing = int((labels == -1).sum().item())
    if n_missing > 0:
        print(f"  WARNING: {n_missing} nodes have missing labels (-1)")

    split_path = os.path.abspath(cfg.dataset.get("split_path", os.path.join(root, "split.pt")))
    split = torch.load(split_path, map_location="cpu", weights_only=False)
    masks = _masks_from_split(split, feat.size(0), labels=labels)

    print(f"  Labels: {labels.shape}, num_classes={_num_classes(labels)}")
    print(f"  Split: train={masks[0].sum()}, val={masks[1].sum()}, test={masks[2].sum()}")
    return _build_data(feat, v_x, t_x, v_dim, t_dim, edge_index, labels, masks)


def _load_magb_nc_data(cfg) -> Data:
    print(f"Loading NC dataset from: {cfg.dataset.graph_path} (format=magb)")
    try:
        import dgl
    except ImportError as exc:
        raise ImportError("magb datasets require dgl; activate the openmag environment") from exc

    graph = dgl.load_graphs(os.path.abspath(cfg.dataset.graph_path))[0][0]
    num_nodes = int(graph.num_nodes())
    if "label" not in graph.ndata:
        raise ValueError(f"DGL graph has no node label field: {cfg.dataset.graph_path}")
    labels = graph.ndata["label"].long().cpu()

    feat, v_x, t_x, v_dim, t_dim = load_multimodal_features(
        cfg,
        root=os.path.dirname(os.path.abspath(cfg.dataset.graph_path)),
        num_nodes=num_nodes,
    )
    print(
        f"  Features: x={feat.shape}, v_x={v_x.shape}, t_x={t_x.shape} "
        f"(v={os.path.basename(cfg.dataset.v_feature_path)}, "
        f"t={os.path.basename(cfg.dataset.t_feature_path)})"
    )

    src, dst = graph.edges()
    edge_index = torch.stack([src.cpu(), dst.cpu()], dim=0).long()
    edge_index = _preprocess_edge_index(edge_index, num_nodes, cfg)
    print(f"  Edges: {edge_index.shape[1]} (after preprocessing)")

    split = torch.load(os.path.abspath(cfg.dataset.split_path), map_location="cpu", weights_only=False)
    masks = _masks_from_split(split, num_nodes, labels=labels)

    print(f"  Labels: {labels.shape}, num_classes={_num_classes(labels)}")
    print(f"  Split: train={masks[0].sum()}, val={masks[1].sum()}, test={masks[2].sum()}")
    return _build_data(feat, v_x, t_x, v_dim, t_dim, edge_index, labels, masks)


def load_nc_data(cfg) -> Data:
    """Load a node classification dataset as a unified PyG Data object."""
    dataset_format = cfg.dataset.get("format", "mm_graph")
    if dataset_format == "mm_graph":
        return _load_mm_graph_nc_data(cfg)
    if dataset_format == "magb":
        return _load_magb_nc_data(cfg)
    raise ValueError(f"Unsupported dataset format for NC: {dataset_format}")
