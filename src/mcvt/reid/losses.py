"""Re-ID losses: batch-hard triplet loss (Hermans et al. 2017) and cross entropy."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def pairwise_distances(x: torch.Tensor) -> torch.Tensor:
    """Euclidean distance matrix between rows of x."""
    sq = (x * x).sum(1)
    d2 = sq[:, None] + sq[None, :] - 2 * x @ x.t()
    return d2.clamp_min(1e-12).sqrt()


def batch_hard_triplet(emb: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """For each anchor: hardest (farthest) positive and hardest (closest) negative in the batch."""
    d = pairwise_distances(emb)
    same = labels[:, None] == labels[None, :]
    eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
    hardest_pos = d.masked_fill(~same | eye, 0.0).max(1).values
    hardest_neg = d.masked_fill(same, float("inf")).min(1).values
    return F.relu(hardest_pos - hardest_neg + margin).mean()


def reid_loss(emb: torch.Tensor, logits: torch.Tensor, labels: torch.Tensor, margin: float,
              label_smoothing: float, w_ce: float = 1.0, w_tri: float = 1.0) -> dict[str, torch.Tensor]:
    ce = F.cross_entropy(logits, labels, label_smoothing=label_smoothing)
    tri = batch_hard_triplet(emb, labels, margin)
    return {"loss": w_ce * ce + w_tri * tri, "ce": ce, "triplet": tri}
