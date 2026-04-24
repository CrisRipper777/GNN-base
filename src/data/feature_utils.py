"""Feature loading helpers for multimodal graph datasets."""

import os
from typing import Tuple

import numpy as np
import torch


def _as_float_tensor(obj) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        feat = obj.float()
    else:
        feat = torch.tensor(obj, dtype=torch.float32)
    return torch.nan_to_num(feat, nan=0.0, posinf=0.0, neginf=0.0)


def _load_tensor_file(path: str) -> torch.Tensor:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Feature file not found: {path}")
    if path.endswith(".pt"):
        feat = torch.load(path, map_location="cpu", weights_only=False)
    elif path.endswith(".npy"):
        feat = np.load(path)
    else:
        raise ValueError(f"Unsupported feature file extension: {path}")
    return _as_float_tensor(feat)


def _load_mm_graph_feature(root: str, feat_name: str, feature_path=None) -> torch.Tensor:
    path = os.path.abspath(feature_path) if feature_path else os.path.join(root, f"{feat_name}_feat.pt")
    return _load_tensor_file(path)


def _infer_v_dim(feat_name: str, total_dim: int, configured_v_dim=None) -> int:
    if configured_v_dim is not None:
        v_dim = int(configured_v_dim)
        if v_dim <= 0 or v_dim >= total_dim:
            raise ValueError(f"Invalid v_dim={v_dim} for total feature dim={total_dim}")
        return v_dim

    # MM-Graph features are stored as [visual; text]. Current supported
    # encoders are balanced pairs: CLIP 512+512, T5+ViT/DINO 768+768,
    # ImageBind 1024+1024.
    if total_dim % 2 != 0:
        raise ValueError(
            f"Cannot infer visual/text split for feat_name={feat_name!r}, "
            f"total_dim={total_dim}. Set dataset.v_dim explicitly."
        )
    return total_dim // 2


def _check_feature_rows(v_x: torch.Tensor, t_x: torch.Tensor, num_nodes=None) -> None:
    if v_x.size(0) != t_x.size(0):
        raise ValueError(
            f"Visual/text row mismatch: visual has {v_x.size(0)}, "
            f"text has {t_x.size(0)}"
        )
    if num_nodes is not None and v_x.size(0) != int(num_nodes):
        raise ValueError(
            f"Feature/node row mismatch: features have {v_x.size(0)} rows, "
            f"but graph has {int(num_nodes)} nodes"
        )


def load_multimodal_features(
    cfg,
    root: str,
    num_nodes=None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """Load node features and expose explicit visual/text tensors.

    Two dataset formats are supported:
    1. ``mm_graph``: ``{feat_name}_feat.pt`` stores concatenated ``[visual; text]``
       features, split by ``dataset.v_dim`` or midpoint. ``dataset.feature_path``
       can point to the combined feature file explicitly. Optional
       ``dataset.v_feat_name`` and ``dataset.t_feat_name`` can point to separate
       ``*_feat.pt`` files.
    2. ``magb``: ``dataset.v_feature_path`` and ``dataset.t_feature_path`` point
       to explicit ``.npy`` feature files.

    Returns:
        Tuple of (x, v_x, t_x, v_dim, t_dim), where x = [v_x; t_x].
    """
    dataset_format = cfg.dataset.get("format", "mm_graph")

    if dataset_format == "magb":
        v_path = cfg.dataset.get("v_feature_path", None)
        t_path = cfg.dataset.get("t_feature_path", None)
        if not v_path or not t_path:
            raise ValueError("magb datasets require dataset.v_feature_path and dataset.t_feature_path")
        v_x = _load_tensor_file(os.path.abspath(v_path))
        t_x = _load_tensor_file(os.path.abspath(t_path))
        _check_feature_rows(v_x, t_x, num_nodes=num_nodes)
        v_dim = v_x.size(1)
        t_dim = t_x.size(1)
        x = torch.cat([v_x, t_x], dim=1)
        return x, v_x, t_x, v_dim, t_dim

    if dataset_format != "mm_graph":
        raise ValueError(f"Unsupported dataset format: {dataset_format}")

    v_feat_name = cfg.dataset.get("v_feat_name", None)
    t_feat_name = cfg.dataset.get("t_feat_name", None)
    if v_feat_name and t_feat_name:
        v_x = _load_mm_graph_feature(root, v_feat_name)
        t_x = _load_mm_graph_feature(root, t_feat_name)
        _check_feature_rows(v_x, t_x, num_nodes=num_nodes)
    else:
        feat_name = cfg.dataset.feat_name
        feat = _load_mm_graph_feature(root, feat_name, cfg.dataset.get("feature_path", None))
        if num_nodes is not None and feat.size(0) != int(num_nodes):
            raise ValueError(
                f"Feature/node row mismatch: {feat_name} has {feat.size(0)} rows, "
                f"but expected {int(num_nodes)}"
            )
        v_dim = _infer_v_dim(feat_name, feat.size(1), cfg.dataset.get("v_dim", None))
        v_x = feat[:, :v_dim].contiguous()
        t_x = feat[:, v_dim:].contiguous()

    v_dim = v_x.size(1)
    t_dim = t_x.size(1)
    x = torch.cat([v_x, t_x], dim=1)
    return x, v_x, t_x, v_dim, t_dim
