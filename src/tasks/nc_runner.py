"""Node Classification runner.

Training and evaluation pipeline using NeighborLoader for mini-batch.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import NeighborLoader
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.metrics import compute_accuracy, compute_f1
from utils.logger import RunLogger
from utils import set_seed
from models import build_model


# ==============================================================================
# Model Wrapper: Encoder + Classification Head
# ==============================================================================

class NCModel(nn.Module):
    """Wraps a GNN encoder with a linear classification head.

    Args:
        encoder: GNN backbone that outputs [N, hidden_dim] embeddings.
        hidden_dim: Encoder output dimension.
        num_classes: Number of target classes.
    """

    def __init__(self, encoder: nn.Module, hidden_dim: int, num_classes: int):
        super().__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def reset_parameters(self):
        if hasattr(self.encoder, 'reset_parameters'):
            self.encoder.reset_parameters()
        self.classifier.reset_parameters()

    def forward(self, x, edge_index, n_id=None):
        try:
            emb = self.encoder(x, edge_index, n_id=n_id)
        except TypeError:
            emb = self.encoder(x, edge_index)
        return self.classifier(emb)


# ==============================================================================
# Training & Evaluation
# ==============================================================================

@torch.no_grad()
def evaluate(model, loader, num_classes):
    """Evaluate model using a pre-built NeighborLoader.

    Args:
        model: NCModel instance.
        loader: Pre-built NeighborLoader for val or test nodes.
        num_classes: Number of classes.

    Returns:
        Tuple of (accuracy, macro_f1_score).
    """
    model.eval()
    device = next(model.parameters()).device

    all_preds = []
    all_labels = []

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, n_id=getattr(batch, 'n_id', None))

        # Only take predictions for the target nodes (first batch_size nodes)
        pred = out[:batch.batch_size].argmax(dim=1)
        label = batch.y[:batch.batch_size]

        all_preds.append(pred.cpu())
        all_labels.append(label.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    acc = compute_accuracy(all_preds, all_labels)
    f1 = compute_f1(all_preds, all_labels, num_classes)

    return acc, f1


def _node_index_loader(mask, batch_size, shuffle):
    idx = torch.where(mask)[0]
    return DataLoader(idx, batch_size=batch_size, shuffle=shuffle)


def _copy_state_dict(module):
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def _neighbor_loader_kwargs(cfg):
    num_workers = int(cfg.task.get("num_workers", 0))
    kwargs = {"num_workers": num_workers}
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return kwargs


@torch.no_grad()
def evaluate_mlp(model, data, mask, num_classes, batch_size):
    """Evaluate the feature-only MLP without graph sampling."""
    model.eval()
    device = next(model.parameters()).device
    x_all = data.x.to(device)
    y_all = data.y.to(device)

    all_preds = []
    all_labels = []

    for node_idx in _node_index_loader(mask, batch_size, shuffle=False):
        node_idx = node_idx.to(device)
        x = x_all[node_idx]
        label = y_all[node_idx]

        out = model(x, edge_index=None)
        pred = out.argmax(dim=1)

        all_preds.append(pred.cpu())
        all_labels.append(label.cpu())

    all_preds = torch.cat(all_preds)
    all_labels = torch.cat(all_labels)

    acc = compute_accuracy(all_preds, all_labels)
    f1 = compute_f1(all_preds, all_labels, num_classes)

    return acc, f1


def train_mlp_one_run(cfg, model, data, num_classes, run_id=0):
    """Train the MLP as a pure feature-only baseline."""
    model.reset_parameters()
    device = torch.device(cfg.device)
    model = model.to(device)
    data = data.cpu()
    x_all = data.x.to(device)
    y_all = data.y.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.task.lr, weight_decay=cfg.task.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    train_loader = _node_index_loader(data.train_mask, cfg.task.batch_size, shuffle=True)

    best_val_score = float("-inf")
    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_state = None
    patience_counter = 0
    selection_metric = cfg.task.get("selection_metric", "acc")
    if selection_metric not in {"acc", "f1"}:
        raise ValueError("task.selection_metric must be 'acc' or 'f1'")

    for epoch in range(cfg.task.n_epochs):
        model.train()
        total_loss = 0.0
        total_nodes = 0

        for node_idx in train_loader:
            node_idx = node_idx.to(device)
            x = x_all[node_idx]
            y = y_all[node_idx]

            optimizer.zero_grad()
            out = model(x, edge_index=None)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()

            bs = y.size(0)
            total_loss += loss.item() * bs
            total_nodes += bs

        avg_loss = total_loss / total_nodes

        if epoch % cfg.task.log_every == 0 or epoch == cfg.task.n_epochs - 1:
            val_acc, val_f1 = evaluate_mlp(
                model, data, data.val_mask, num_classes, cfg.task.batch_size,
            )
            val_score = val_f1 if selection_metric == "f1" else val_acc

            if val_score > best_val_score:
                best_val_score = val_score
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_state = _copy_state_dict(model)
                patience_counter = 0

                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} ★ | Val Macro-F1: {val_f1:.4f}"
                )
            else:
                patience_counter += 1
                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Val Macro-F1: {val_f1:.4f} | patience: {patience_counter}/{cfg.task.patience}"
                )

            if patience_counter >= cfg.task.patience:
                tqdm.write(f">>> Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc, test_f1 = evaluate_mlp(
        model, data, data.test_mask, num_classes, cfg.task.batch_size,
    )
    tqdm.write(
        f"[Run {run_id + 1}] Best Val Acc: {best_val_acc:.4f} | "
        f"Best Val Macro-F1: {best_val_f1:.4f} | "
        f"Final Test Acc: {test_acc:.4f} | Final Test Macro-F1: {test_f1:.4f}"
    )

    return {'Acc': test_acc, 'Macro-F1': test_f1}


def train_one_run(cfg, model, data, num_classes, run_id=0):
    """Train and evaluate for a single run.

    Args:
        cfg: Full Hydra config.
        model: NCModel instance.
        data: PyG Data object.
        num_classes: Number of classes.
        run_id: Current run index.

    Returns:
        Dict with final Acc and Macro-F1.
    """
    if cfg.model.name == "MLP":
        return train_mlp_one_run(cfg, model, data, num_classes, run_id=run_id)

    model.reset_parameters()
    device = torch.device(cfg.device)
    model = model.to(device)

    # Keep data on CPU for NeighborLoader
    data = data.cpu()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=cfg.task.lr, weight_decay=cfg.task.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    num_neighbors = [cfg.task.num_neighbors] * cfg.model.num_layers

    # --- Build all loaders ONCE (avoid repeated reconstruction) ---
    loader_kwargs = _neighbor_loader_kwargs(cfg)

    train_loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        input_nodes=data.train_mask,
        batch_size=cfg.task.batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        input_nodes=data.val_mask,
        batch_size=cfg.task.batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    test_loader = NeighborLoader(
        data,
        num_neighbors=num_neighbors,
        input_nodes=data.test_mask,
        batch_size=cfg.task.batch_size,
        shuffle=False,
        **loader_kwargs,
    )

    best_val_acc = 0.0
    best_val_f1 = 0.0
    best_val_score = float("-inf")
    best_state = None
    patience_counter = 0
    selection_metric = cfg.task.get("selection_metric", "acc")
    if selection_metric not in {"acc", "f1"}:
        raise ValueError("task.selection_metric must be 'acc' or 'f1'")

    for epoch in range(cfg.task.n_epochs):
        # --- Training ---
        model.train()
        total_loss = 0.0
        total_nodes = 0

        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            out = model(batch.x, batch.edge_index, n_id=getattr(batch, 'n_id', None))

            # Loss only on target nodes
            bs = batch.batch_size
            loss = criterion(out[:bs], batch.y[:bs])

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * bs
            total_nodes += bs

        avg_loss = total_loss / total_nodes

        # --- Evaluation ---
        if epoch % cfg.task.log_every == 0 or epoch == cfg.task.n_epochs - 1:
            val_acc, val_f1 = evaluate(model, val_loader, num_classes)
            val_score = val_f1 if selection_metric == "f1" else val_acc

            if val_score > best_val_score:
                best_val_acc = val_acc
                best_val_f1 = val_f1
                best_val_score = val_score
                best_state = _copy_state_dict(model)
                patience_counter = 0

                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} ★ | Val Macro-F1: {val_f1:.4f}"
                )
            else:
                patience_counter += 1
                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Val Acc: {val_acc:.4f} | "
                    f"Val Macro-F1: {val_f1:.4f} | patience: {patience_counter}/{cfg.task.patience}"
                )

            if patience_counter >= cfg.task.patience:
                tqdm.write(f">>> Early stopping at epoch {epoch}")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    test_acc, test_f1 = evaluate(model, test_loader, num_classes)
    tqdm.write(
        f"[Run {run_id + 1}] Best Val Acc: {best_val_acc:.4f} | "
        f"Best Val Macro-F1: {best_val_f1:.4f} | "
        f"Final Test Acc: {test_acc:.4f} | Final Test Macro-F1: {test_f1:.4f}"
    )

    return {'Acc': test_acc, 'Macro-F1': test_f1}


# ==============================================================================
# Main Entry
# ==============================================================================

def run_nc(cfg):
    """Run node classification experiments.

    Args:
        cfg: Full Hydra config.
    """
    from data.nc_dataset import load_nc_data

    # Load data
    data = load_nc_data(cfg)
    num_classes = data.num_classes
    in_dim = data.x.shape[1]

    print(f"\n=== NC Task: {cfg.model.name} on {cfg.dataset.name} ===")
    print(f"  in_dim={in_dim}, num_classes={num_classes}")

    # Inject num_nodes for models that need it (e.g., MMGCN ID embedding)
    if cfg.model.get('num_nodes', None) is None:
        from omegaconf import open_dict
        with open_dict(cfg):
            cfg.model.num_nodes = data.x.shape[0]
    if cfg.model.get('v_dim', None) is None:
        from omegaconf import open_dict
        with open_dict(cfg):
            cfg.model.v_dim = data.v_dim

    # Build model
    encoder = build_model(cfg, in_dim)
    model = NCModel(encoder, cfg.model.hidden_dim, num_classes)

    # Multi-run
    logger = RunLogger()

    for run in range(cfg.task.n_runs):
        set_seed(cfg.seed + run)
        result = train_one_run(cfg, model, data, num_classes, run_id=run)
        logger.add_run(result)

    logger.summary('NC', cfg.model.name, cfg.dataset.name)
