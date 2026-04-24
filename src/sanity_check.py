"""Minimal sanity checks for GNN-base.

This script does not use real datasets. It creates a tiny synthetic graph and runs:
1) One NC mini-batch train step per model.
2) One LP mini-batch train step per model.

Usage:
    python src/sanity_check.py
    python src/sanity_check.py --models GCN,GAT,GraphSAGE,MLP,MMGCN --device cpu
"""

import argparse
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch_geometric.data import Data
from torch_geometric.loader import LinkNeighborLoader, NeighborLoader
from torch_geometric.utils import add_self_loops, remove_self_loops, to_undirected

from models import build_model
from tasks.lp_runner import LinkPredictor


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_synthetic_graph(num_nodes: int, in_dim: int, num_classes: int):
    x = torch.randn(num_nodes, in_dim)
    y = torch.randint(0, num_classes, (num_nodes,))

    e = num_nodes * 4
    src = torch.randint(0, num_nodes, (e,))
    dst = torch.randint(0, num_nodes, (e,))
    edge_index = torch.stack([src, dst], dim=0)
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index)
    edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)

    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)
    train_mask[: int(0.6 * num_nodes)] = True
    val_mask[int(0.6 * num_nodes): int(0.8 * num_nodes)] = True
    test_mask[int(0.8 * num_nodes):] = True

    data = Data(
        x=x,
        y=y,
        edge_index=edge_index,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
    )
    return data


def make_cfg(model_name: str, num_nodes: int):
    base = {
        "model": {
            "name": model_name,
            "num_layers": 2,
            "hidden_dim": 64,
            "dropout": 0.2,
            "num_nodes": num_nodes,
        },
        "task": {
            "num_neighbors": 10,
            "batch_size": 16,
            "predictor_hidden": 64,
            "predictor_layers": 2,
            "predictor_dropout": 0.1,
        },
    }
    if model_name == "GAT":
        base["model"]["heads"] = 2
        base["model"]["att_dropout"] = 0.1
    if model_name == "MMGCN":
        base["model"]["v_dim"] = None
        base["model"]["v_latent"] = 32
        base["model"]["t_latent"] = None
        base["model"]["aggr_mode"] = "add"
        base["model"]["has_id"] = True
    return OmegaConf.create(base)


def encode_with_optional_nid(encoder, batch):
    try:
        return encoder(batch.x, batch.edge_index, n_id=getattr(batch, "n_id", None))
    except TypeError:
        return encoder(batch.x, batch.edge_index)


def nc_step(model_name: str, data: Data, device: torch.device):
    cfg = make_cfg(model_name, data.num_nodes)
    encoder = build_model(cfg, in_dim=data.x.size(1)).to(device)
    head = nn.Linear(cfg.model.hidden_dim, int(data.y.max().item()) + 1).to(device)

    loader = NeighborLoader(
        data,
        num_neighbors=[cfg.task.num_neighbors] * cfg.model.num_layers,
        input_nodes=data.train_mask,
        batch_size=cfg.task.batch_size,
        shuffle=True,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(head.parameters()), lr=1e-3)
    encoder.train()
    head.train()

    batch = next(iter(loader)).to(device)
    optimizer.zero_grad()
    emb = encode_with_optional_nid(encoder, batch)
    logits = head(emb[: batch.batch_size])
    loss = F.cross_entropy(logits, batch.y[: batch.batch_size])
    loss.backward()
    optimizer.step()
    return loss.item()


def lp_step(model_name: str, data: Data, device: torch.device):
    cfg = make_cfg(model_name, data.num_nodes)
    encoder = build_model(cfg, in_dim=data.x.size(1)).to(device)
    predictor = LinkPredictor(
        in_dim=cfg.model.hidden_dim,
        hidden_dim=cfg.task.predictor_hidden,
        num_layers=cfg.task.predictor_layers,
        dropout=cfg.task.predictor_dropout,
    ).to(device)

    edge_label_index = data.edge_index[:, : min(64, data.edge_index.size(1))]
    edge_label = torch.ones(edge_label_index.size(1))
    loader = LinkNeighborLoader(
        data=data,
        edge_label_index=edge_label_index,
        edge_label=edge_label,
        num_neighbors=[cfg.task.num_neighbors] * cfg.model.num_layers,
        neg_sampling_ratio=1.0,
        batch_size=32,
        shuffle=True,
        num_workers=0,
    )

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()), lr=1e-3,
    )
    encoder.train()
    predictor.train()

    batch = next(iter(loader)).to(device)
    optimizer.zero_grad()
    emb = encode_with_optional_nid(encoder, batch)
    src, dst = batch.edge_label_index
    score = predictor(emb[src], emb[dst]).squeeze(-1)
    loss = F.binary_cross_entropy_with_logits(score, batch.edge_label.float())
    loss.backward()
    optimizer.step()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description="Run minimal sanity checks for GNN-base.")
    parser.add_argument(
        "--models",
        type=str,
        default="GCN,GAT,GraphSAGE,MLP,MMGCN",
        help="Comma-separated model names.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="cpu or cuda:0")
    parser.add_argument("--num_nodes", type=int, default=128, help="Synthetic node count")
    parser.add_argument("--in_dim", type=int, default=1536, help="Input feature dim")
    parser.add_argument("--num_classes", type=int, default=12, help="NC class count")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device(args.device)
    data = build_synthetic_graph(args.num_nodes, args.in_dim, args.num_classes)

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    print("=" * 70)
    print("GNN-base minimal sanity check")
    print(f"Models: {models}")
    print(f"Device: {device}")
    print("=" * 70)

    failed = []
    for name in models:
        try:
            nc_loss = nc_step(name, data, device)
            lp_loss = lp_step(name, data, device)
            print(f"[PASS] {name:10s} | NC loss: {nc_loss:.4f} | LP loss: {lp_loss:.4f}")
        except Exception as ex:
            failed.append((name, str(ex)))
            print(f"[FAIL] {name:10s} | {type(ex).__name__}: {ex}")

    print("-" * 70)
    if failed:
        print(f"Failed: {len(failed)} / {len(models)}")
        for name, msg in failed:
            print(f"  - {name}: {msg}")
        raise SystemExit(1)
    print(f"All checks passed: {len(models)} / {len(models)}")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
