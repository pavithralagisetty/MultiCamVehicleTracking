"""Re-ID evaluation on VeRi-776 query/test: mAP and CMC (rank-1, rank-5)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

from mcvt.data.veri import VeriDataset, load_split
from mcvt.reid.model import ReIDNet, build_transforms

log = logging.getLogger(__name__)


def map_cmc(q_feat: np.ndarray, q_ids: np.ndarray, q_cams: np.ndarray,
            g_feat: np.ndarray, g_ids: np.ndarray, g_cams: np.ndarray,
            ranks: tuple[int, ...] = (1, 5, 10)) -> dict[str, float]:
    """mAP and CMC with the standard protocol: for each query, gallery images of the same
    vehicle from the same camera are ignored. Features must be L2-normalized (cosine distance).
    Queries with no valid match are skipped.
    """
    dist = 1.0 - q_feat @ g_feat.T
    aps, cmc_hits, n_valid = [], np.zeros(max(ranks)), 0
    for i in range(len(q_feat)):
        order = np.argsort(dist[i], kind="stable")
        keep = ~((g_ids[order] == q_ids[i]) & (g_cams[order] == q_cams[i]))
        match = (g_ids[order] == q_ids[i])[keep]
        if not match.any():
            continue
        n_valid += 1
        first = int(np.argmax(match))
        if first < len(cmc_hits):
            cmc_hits[first:] += 1
        hits = np.cumsum(match)
        precision_at_hits = hits[match] / (np.flatnonzero(match) + 1)
        aps.append(precision_at_hits.mean())
    out = {"mAP": float(np.mean(aps)), "num_queries": n_valid}
    for r in ranks:
        out[f"rank{r}"] = float(cmc_hits[r - 1] / n_valid)
    return out


@torch.no_grad()
def extract(model: torch.nn.Module, ds: VeriDataset, device: torch.device, batch_size: int = 128,
            num_workers: int = 4, flip: bool = True) -> np.ndarray:
    """L2-normalized features; with flip=True, the average of image and mirrored image."""
    loader = torch.utils.data.DataLoader(ds, batch_size=batch_size, num_workers=num_workers)
    model.eval()
    feats = []
    for imgs, _, _ in loader:
        imgs = imgs.to(device)
        f = model(imgs)
        if flip:
            f = torch.nn.functional.normalize(f + model(torch.flip(imgs, dims=[3])), dim=1)
        feats.append(f.cpu().numpy())
    return np.concatenate(feats)


def load_model(path: Path, device: torch.device) -> ReIDNet:
    ckpt = torch.load(path, map_location="cpu")
    model = ReIDNet(ckpt["num_classes"], ckpt["dim"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval()


def evaluate_veri(model: torch.nn.Module, veri_root: Path, rcfg: dict[str, Any],
                  device: torch.device) -> dict[str, float]:
    tf = build_transforms(tuple(rcfg["image_size"]), train=False)
    q_items, g_items = load_split(veri_root, "query"), load_split(veri_root, "test")
    q = extract(model, VeriDataset(q_items, tf), device, num_workers=rcfg["num_workers"])
    g = extract(model, VeriDataset(g_items, tf), device, num_workers=rcfg["num_workers"])
    arr = lambda items, a: np.array([getattr(it, a) for it in items])
    return map_cmc(q, arr(q_items, "vid"), arr(q_items, "cam"), g, arr(g_items, "vid"), arr(g_items, "cam"))
