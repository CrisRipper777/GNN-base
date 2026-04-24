"""Link Prediction runner.

Training uses LinkNeighborLoader with automatic negative sampling. For GNNs,
the positive supervision edges in each sampled batch are removed from the
message-passing edge_index before the forward pass.
Evaluation uses full-graph embeddings + fixed negatives from edge_split
to compute MRR and Hits@K (following mm-graph-benchmark and OpenMAG).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.loader import LinkNeighborLoader
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from utils.metrics import compute_lp_metrics
from utils.logger import RunLogger
from utils import set_seed
from models import build_model


def _encode_with_optional_nid(encoder, batch):
    """Call encoder with optional n_id support (for models like MMGCN)."""
    try:
        return encoder(batch.x, batch.edge_index, n_id=getattr(batch, 'n_id', None))
    except TypeError:
        return encoder(batch.x, batch.edge_index)


# ==============================================================================
# Link Predictor Head
# ==============================================================================

class LinkPredictor(nn.Module):
    """MLP-based link predictor.

    Takes element-wise product of source and destination embeddings,
    then passes through an MLP to produce a score.

    Args:
        in_dim: Input embedding dimension.
        hidden_dim: Hidden layer dimension.
        num_layers: Number of MLP layers.
        dropout: Dropout rate.
    """

    def __init__(self, in_dim: int, hidden_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.lins = nn.ModuleList()

        self.lins.append(nn.Linear(in_dim, hidden_dim))
        for _ in range(num_layers - 2):
            self.lins.append(nn.Linear(hidden_dim, hidden_dim))
        self.lins.append(nn.Linear(hidden_dim, 1))

        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, h_src: torch.Tensor, h_dst: torch.Tensor) -> torch.Tensor:
        """Predict link score (returns logits, no sigmoid).

        Args:
            h_src: Source node embeddings [B, D].
            h_dst: Destination node embeddings [B, D].

        Returns:
            Link logits [B, 1] (raw scores, apply sigmoid externally).
        """
        x = h_src * h_dst  # Element-wise product

        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = self.lins[-1](x)
        return x  # logits, no sigmoid


# ==============================================================================
# Full-graph Embedding Generation (for evaluation)
# ==============================================================================

@torch.no_grad()
def generate_embeddings(encoder, data, cfg):
    """Generate embeddings for ALL nodes with one full-graph forward.

    Link prediction evaluation follows the OpenMAG-style protocol: run the
    encoder once on the training adjacency stored in ``data.edge_index`` so
    every node receives messages from the complete training graph.

    Args:
        encoder: GNN backbone.
        data: PyG Data object (on CPU).
        cfg: Config with model/task parameters.

    Returns:
        Node embeddings [N, hidden_dim] on CPU.
    """
    encoder.eval()
    device = next(encoder.parameters()).device
    x = data.x.to(device)

    if cfg.model.name == "MLP":
        return encoder(x, edge_index=None).cpu()

    edge_index = data.edge_index.to(device)
    n_id = torch.arange(data.num_nodes, device=device)

    try:
        out = encoder(x, edge_index, n_id=n_id)
    except TypeError:
        out = encoder(x, edge_index)

    return out.cpu()


# ==============================================================================
# Evaluation (fixed negatives from edge_split)
# ==============================================================================

@torch.no_grad()
def evaluate_lp(encoder, predictor, data, edge_split, split, cfg):
    """Evaluate LP using fixed negatives from edge_split.

    1. Generate full-graph embeddings via batched inference.
    2. Use fixed target_node_neg from edge_split for ranking.
    3. Compute MRR and Hits@K.

    Args:
        encoder: GNN backbone.
        predictor: LinkPredictor head.
        data: PyG Data (on CPU).
        edge_split: Dict with train/valid/test edges and fixed negatives.
        split: 'valid' or 'test'.
        cfg: Config.

    Returns:
        Dict with MRR, Hits@1, Hits@3, Hits@10.
    """
    encoder.eval()
    predictor.eval()
    device = next(encoder.parameters()).device

    # Step 1: Get all node embeddings
    emb = generate_embeddings(encoder, data, cfg)  # [N, H] on CPU

    # Step 2: Get edges and fixed negatives
    src = edge_split[split]['source_node']        # [num_pos]
    dst = edge_split[split]['target_node']        # [num_pos]
    neg_dst = edge_split[split]['target_node_neg']  # [num_pos, num_neg]
    num_neg = neg_dst.shape[1]

    # Step 3: Compute scores in batches
    batch_size = cfg.task.eval_batch_size
    all_pos_scores = []
    all_neg_scores = []

    for start in range(0, src.shape[0], batch_size):
        end = min(start + batch_size, src.shape[0])

        h_src = emb[src[start:end]].to(device)          # [B, H]
        h_dst = emb[dst[start:end]].to(device)          # [B, H]
        h_neg = emb[neg_dst[start:end]].to(device)      # [B, num_neg, H]

        # Ranking metrics only need order; use raw logits to avoid sigmoid ties.
        pos_score = predictor(h_src, h_dst).squeeze(-1)  # [B]
        all_pos_scores.append(pos_score.cpu())

        # Negative scores: expand h_src to match neg shape
        h_src_exp = h_src.unsqueeze(1).expand(-1, num_neg, -1)  # [B, num_neg, H]
        h_src_flat = h_src_exp.reshape(-1, h_src.shape[-1])     # [B*num_neg, H]
        h_neg_flat = h_neg.reshape(-1, h_neg.shape[-1])         # [B*num_neg, H]

        neg_score = predictor(h_src_flat, h_neg_flat).squeeze(-1)  # [B*num_neg]
        neg_score = neg_score.reshape(end - start, num_neg)         # [B, num_neg]
        all_neg_scores.append(neg_score.cpu())

    pos_scores = torch.cat(all_pos_scores, dim=0)  # [num_pos]
    neg_scores = torch.cat(all_neg_scores, dim=0)  # [num_pos, num_neg]

    return compute_lp_metrics(pos_scores, neg_scores, k_list=cfg.task.k_list)


# ==============================================================================
# Training
# ==============================================================================

def _sample_negative_dst(dst, num_nodes):
    neg_dst = torch.randint(0, num_nodes, dst.shape, device=dst.device)
    return torch.where(neg_dst == dst, (neg_dst + 1) % num_nodes, neg_dst)


def _neighbor_loader_kwargs(cfg):
    num_workers = int(cfg.task.get("num_workers", 0))
    kwargs = {"num_workers": num_workers}
    if num_workers > 0:
        kwargs["persistent_workers"] = True
    return kwargs


def _exclude_supervision_edges(batch, cfg):
    """Remove positive supervision edges from a sampled LP message graph."""
    if not cfg.task.get("exclude_supervision_edges", True):
        return batch
    if not hasattr(batch, 'edge_label_index') or not hasattr(batch, 'edge_label'):
        return batch
    if batch.edge_index.numel() == 0:
        return batch

    pos_mask = batch.edge_label > 0.5
    if not bool(pos_mask.any()):
        return batch

    pos_src, pos_dst = batch.edge_label_index[:, pos_mask]
    num_nodes = batch.num_nodes
    edge_src, edge_dst = batch.edge_index

    edge_key = edge_src * num_nodes + edge_dst
    sup_key = pos_src * num_nodes + pos_dst
    remove_mask = torch.isin(edge_key, sup_key)

    if cfg.task.get("exclude_reverse_edges", True):
        rev_key = pos_dst * num_nodes + pos_src
        remove_mask = remove_mask | torch.isin(edge_key, rev_key)

    if not bool(remove_mask.any()):
        return batch

    keep_mask = ~remove_mask
    batch.edge_index = batch.edge_index[:, keep_mask]

    # Keep edge-aligned optional attributes consistent if they exist.
    for attr_name in ("edge_attr", "edge_weight", "e_id"):
        attr = getattr(batch, attr_name, None)
        if isinstance(attr, torch.Tensor) and attr.size(0) == keep_mask.size(0):
            setattr(batch, attr_name, attr[keep_mask])

    return batch


def _format_lp_metrics(prefix, results, highlight=False):
    star = " ★" if highlight else ""
    return (
        f"{prefix} MRR: {results['MRR']:.4f}{star} | "
        f"{prefix} H@1: {results.get('Hits@1', 0):.4f} | "
        f"{prefix} H@3: {results.get('Hits@3', 0):.4f} | "
        f"{prefix} H@10: {results.get('Hits@10', 0):.4f}"
    )


def train_mlp_one_run(cfg, encoder, predictor, data, edge_split, run_id=0):
    """Train the MLP encoder without graph/subgraph sampling."""
    encoder.reset_parameters()
    predictor.reset_parameters()

    device = torch.device(cfg.device)
    encoder = encoder.to(device)
    predictor = predictor.to(device)
    data = data.cpu()
    x_all = data.x.to(device)

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=cfg.task.lr,
        weight_decay=cfg.task.weight_decay,
    )

    train_dataset = TensorDataset(
        edge_split['train']['source_node'],
        edge_split['train']['target_node'],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.task.batch_size,
        shuffle=True,
    )

    best_val_mrr = 0.0
    best_test_results = {}
    patience_counter = 0

    for epoch in range(cfg.task.n_epochs):
        encoder.train()
        predictor.train()

        total_loss = 0.0
        total_examples = 0

        for src, dst in train_loader:
            src = src.to(device)
            dst = dst.to(device)
            neg_dst = _sample_negative_dst(dst, data.num_nodes)

            optimizer.zero_grad()

            h_src = encoder(x_all[src], edge_index=None)
            h_dst = encoder(x_all[dst], edge_index=None)
            h_neg = encoder(x_all[neg_dst], edge_index=None)

            pos_score = predictor(h_src, h_dst).squeeze(-1)
            neg_score = predictor(h_src, h_neg).squeeze(-1)
            score = torch.cat([pos_score, neg_score], dim=0)
            label = torch.cat([
                torch.ones_like(pos_score),
                torch.zeros_like(neg_score),
            ], dim=0)

            loss = F.binary_cross_entropy_with_logits(score, label)
            loss.backward()
            optimizer.step()

            num_examples = label.size(0)
            total_loss += loss.item() * num_examples
            total_examples += num_examples

        avg_loss = total_loss / total_examples

        if epoch % 10 == 0 or epoch == cfg.task.n_epochs - 1:
            val_results = evaluate_lp(
                encoder, predictor, data, edge_split, 'valid', cfg,
            )

            if val_results['MRR'] > best_val_mrr:
                best_val_mrr = val_results['MRR']
                patience_counter = 0

                test_results = evaluate_lp(
                    encoder, predictor, data, edge_split, 'test', cfg,
                )
                best_test_results = test_results

                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"{_format_lp_metrics('Val', val_results, highlight=True)}"
                )
                tqdm.write(
                    f"  [{_format_lp_metrics('Test', test_results)}]"
                )
            else:
                patience_counter += 1
                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"{_format_lp_metrics('Val', val_results)} | "
                    f"patience: {patience_counter}/{cfg.task.patience}"
                )

            if patience_counter >= cfg.task.patience:
                tqdm.write(f">>> Early stopping at epoch {epoch}")
                break

    return best_test_results


def train_one_run(cfg, encoder, predictor, data, edge_split, run_id=0):
    """Train and evaluate LP for a single run.

    Args:
        cfg: Full config.
        encoder: GNN backbone.
        predictor: LinkPredictor.
        data: PyG Data.
        edge_split: Edge split dict.
        run_id: Current run index.

    Returns:
        Dict with test MRR and Hits@K.
    """
    if cfg.model.name == "MLP":
        return train_mlp_one_run(cfg, encoder, predictor, data, edge_split, run_id=run_id)

    encoder.reset_parameters()
    predictor.reset_parameters()

    device = torch.device(cfg.device)
    encoder = encoder.to(device)
    predictor = predictor.to(device)

    # Keep data on CPU for loaders
    data = data.cpu()

    optimizer = torch.optim.Adam(
        list(encoder.parameters()) + list(predictor.parameters()),
        lr=cfg.task.lr,
        weight_decay=cfg.task.weight_decay,
    )

    # --- Pre-build train_edge_index and loader ONCE ---
    train_edge_index = torch.stack([
        edge_split['train']['source_node'],
        edge_split['train']['target_node'],
    ], dim=0)

    train_loader = LinkNeighborLoader(
        data=data,
        edge_label_index=train_edge_index,
        edge_label=torch.ones(train_edge_index.size(1)),
        num_neighbors=[cfg.task.num_neighbors] * cfg.model.num_layers,
        batch_size=cfg.task.batch_size,
        shuffle=True,
        neg_sampling_ratio=1.0,
        **_neighbor_loader_kwargs(cfg),
    )

    best_val_mrr = 0.0
    best_test_results = {}
    patience_counter = 0

    for epoch in range(cfg.task.n_epochs):
        # --- Training ---
        encoder.train()
        predictor.train()

        total_loss = 0.0
        total_examples = 0

        for batch in train_loader:
            batch = batch.to(device)
            batch = _exclude_supervision_edges(batch, cfg)
            optimizer.zero_grad()

            # Get node embeddings
            emb = _encode_with_optional_nid(encoder, batch)

            # Get source/destination indices and labels
            src, dst = batch.edge_label_index
            label = batch.edge_label  # 1 for pos, 0 for neg

            # Predict scores
            score = predictor(emb[src], emb[dst]).squeeze(-1)

            # BCE with logits (numerically stable — no sigmoid in predictor)
            loss = F.binary_cross_entropy_with_logits(score, label)

            loss.backward()
            optimizer.step()

            num_examples = label.size(0)
            total_loss += loss.item() * num_examples
            total_examples += num_examples

        avg_loss = total_loss / total_examples

        # --- Evaluation (every 10 epochs or last epoch) ---
        if epoch % 10 == 0 or epoch == cfg.task.n_epochs - 1:
            val_results = evaluate_lp(
                encoder, predictor, data, edge_split, 'valid', cfg,
            )

            if val_results['MRR'] > best_val_mrr:
                best_val_mrr = val_results['MRR']
                patience_counter = 0

                # Only evaluate test when val improves
                test_results = evaluate_lp(
                    encoder, predictor, data, edge_split, 'test', cfg,
                )
                best_test_results = test_results

                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"{_format_lp_metrics('Val', val_results, highlight=True)}"
                )
                tqdm.write(
                    f"  [{_format_lp_metrics('Test', test_results)}]"
                )
            else:
                patience_counter += 1
                tqdm.write(
                    f"[Run {run_id + 1}] Epoch {epoch:03d} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"{_format_lp_metrics('Val', val_results)} | "
                    f"patience: {patience_counter}/{cfg.task.patience}"
                )

            if patience_counter >= cfg.task.patience:
                tqdm.write(f">>> Early stopping at epoch {epoch}")
                break

    return best_test_results


# ==============================================================================
# Main Entry
# ==============================================================================

def run_lp(cfg):
    """Run link prediction experiments.

    Args:
        cfg: Full Hydra config.
    """
    from data.lp_dataset import load_lp_data

    # Load data
    data, edge_split = load_lp_data(cfg)
    in_dim = data.x.shape[1]

    print(f"\n=== LP Task: {cfg.model.name} on {cfg.dataset.name} ===")
    print(f"  in_dim={in_dim}")

    # Inject num_nodes for models that need it (e.g., MMGCN ID embedding)
    if cfg.model.get('num_nodes', None) is None:
        from omegaconf import open_dict
        with open_dict(cfg):
            cfg.model.num_nodes = data.x.shape[0]
    if cfg.model.get('v_dim', None) is None:
        from omegaconf import open_dict
        with open_dict(cfg):
            cfg.model.v_dim = data.v_dim

    # Build encoder
    encoder = build_model(cfg, in_dim)

    # Build predictor
    predictor = LinkPredictor(
        in_dim=cfg.model.hidden_dim,
        hidden_dim=cfg.task.predictor_hidden,
        num_layers=cfg.task.predictor_layers,
        dropout=cfg.task.predictor_dropout,
    )

    # Multi-run
    logger = RunLogger()

    for run in range(cfg.task.n_runs):
        set_seed(cfg.seed + run)
        result = train_one_run(
            cfg, encoder, predictor, data, edge_split, run_id=run,
        )
        logger.add_run(result)

    logger.summary('LP', cfg.model.name, cfg.dataset.name)
