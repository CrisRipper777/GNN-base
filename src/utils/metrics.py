"""Evaluation metrics for NC and LP tasks."""

import torch
import numpy as np


# ==============================================================================
# Node Classification Metrics
# ==============================================================================

def compute_accuracy(preds: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute classification accuracy.

    Args:
        preds: Predicted labels [N].
        labels: Ground truth labels [N].

    Returns:
        Accuracy as a float in [0, 1].
    """
    return (preds == labels).float().mean().item()


def compute_f1(preds: torch.Tensor, labels: torch.Tensor, num_classes: int) -> float:
    """Compute Macro-F1 score.

    Args:
        preds: Predicted labels [N].
        labels: Ground truth labels [N].
        num_classes: Number of classes.

    Returns:
        Macro-F1 score as a float in [0, 1].
    """
    f1_per_class = torch.zeros(num_classes)

    for cls in range(num_classes):
        tp = ((preds == cls) & (labels == cls)).sum().float()
        fp = ((preds == cls) & (labels != cls)).sum().float()
        fn = ((preds != cls) & (labels == cls)).sum().float()

        precision = tp / (tp + fp + 1e-10)
        recall = tp / (tp + fn + 1e-10)
        f1_per_class[cls] = 2 * precision * recall / (precision + recall + 1e-10)

    return f1_per_class.mean().item()


# ==============================================================================
# Link Prediction Metrics
# ==============================================================================

def compute_lp_metrics(
    pos_scores: torch.Tensor,
    neg_scores: torch.Tensor,
    k_list: list = [1, 3, 10],
) -> dict:
    """Compute MRR and Hits@K for link prediction.

    For each positive edge, its score is compared against its corresponding
    row of negative scores. The rank of the positive edge is computed, and
    MRR and Hits@K are averaged over all positive edges.

    Args:
        pos_scores: Positive edge scores [num_pos].
        neg_scores: Negative edge scores [num_pos, num_neg].
        k_list: List of K values for Hits@K.

    Returns:
        Dict with 'MRR' and 'Hits@K' for each K.
    """
    pos_flat = pos_scores.reshape(-1)
    neg_flat = neg_scores.reshape(pos_flat.size(0), -1)

    # Follow the fixed-negative ranking protocol used by mm-graph-style
    # benchmarks: average optimistic and pessimistic tie ranks.
    pos_col = pos_flat.unsqueeze(1)
    optimistic_ranks = (neg_flat > pos_col).sum(dim=1).float() + 1.0
    pessimistic_ranks = (neg_flat >= pos_col).sum(dim=1).float() + 1.0
    ranks = (optimistic_ranks + pessimistic_ranks) * 0.5

    results = {}
    results['MRR'] = (1.0 / ranks).mean().item()

    for k in sorted(k_list):
        results[f'Hits@{k}'] = (ranks <= k).float().mean().item()

    return results
