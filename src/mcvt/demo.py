"""Small helpers for scripts/demo.py: device choice, picking crops of tracked vehicles, and scoring
re-ID similarity between them."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from mcvt.reid.embed import usable_box


def auto_device(requested: str | None = None) -> str:
    """The requested device, or the best available one (cuda, then mps, then cpu)."""
    if requested:
        return requested
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_crop_rows(rows: list[dict], n_tracks: int, img_w: int, img_h: int, min_side: float = 48,
                   edge_margin: float = 5, min_gap: int = 10) -> list[tuple[int, dict, dict]]:
    """Up to n_tracks tracks, longest first, each with two usable boxes far apart in time
    (the first and last usable box, at least min_gap frames apart). Returns (track_id, early, late)."""
    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        if usable_box(r, img_w, img_h, min_side, edge_margin):
            by_id[r["track_id"]].append(r)
    out = []
    for tid, rs in sorted(by_id.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        rs = sorted(rs, key=lambda r: r["frame"])
        if rs[-1]["frame"] - rs[0]["frame"] >= min_gap:
            out.append((tid, rs[0], rs[-1]))
        if len(out) == n_tracks:
            break
    return out


def nearest_match_accuracy(sim: np.ndarray, labels: list[int]) -> tuple[float, list[int]]:
    """For each crop, the most similar *other* crop; returns the share whose nearest crop has the
    same label (same vehicle), and the index of each nearest crop."""
    s = sim.astype(float).copy()
    np.fill_diagonal(s, -np.inf)
    nearest = s.argmax(axis=1).tolist()
    hits = [labels[i] == labels[j] for i, j in enumerate(nearest)]
    return float(np.mean(hits)) if hits else 0.0, nearest


def camera_name(video, taken: set[str] | None = None) -> str:
    """Camera name from a video path: CityFlow's <camera>/vdo.avi gives the folder name (c033),
    anything else the file stem. A suffix keeps names unique."""
    from pathlib import Path

    p = Path(video)
    name = p.parent.name if p.stem == "vdo" and p.parent.name else p.stem
    taken = taken or set()
    out, k = name, 2
    while out in taken:
        out, k = f"{name}_{k}", k + 1
    return out
