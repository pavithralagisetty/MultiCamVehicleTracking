"""Stage 2: one appearance fingerprint per track (mean of up to N crop embeddings, L2-normalized)."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

log = logging.getLogger(__name__)


def usable_box(r: dict, img_w: int, img_h: int, min_side: float, edge_margin: float) -> bool:
    """A box is usable if it is not tiny and does not touch the frame edge (likely cut off)."""
    if min(r["w"], r["h"]) < min_side:
        return False
    return (r["x"] >= edge_margin and r["y"] >= edge_margin
            and r["x"] + r["w"] <= img_w - edge_margin and r["y"] + r["h"] <= img_h - edge_margin)


def evenly_spaced(items: list, n: int) -> list:
    """Up to n items spread evenly from first to last, keeping order."""
    if len(items) <= n:
        return list(items)
    idx = np.linspace(0, len(items) - 1, n).round().astype(int)
    return [items[i] for i in idx]


def select_crops(rows: list[dict], n: int, img_w: int, img_h: int, min_side: float,
                 edge_margin: float) -> tuple[dict[int, list[dict]], set[int]]:
    """Pick up to n boxes per track, evenly spaced in time among the usable ones.

    A track with no usable box falls back to its largest boxes, so every track gets a
    fingerprint; those track ids are returned in the second value.
    """
    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["track_id"]].append(r)
    chosen, fallback = {}, set()
    for tid, rs in by_id.items():
        rs = sorted(rs, key=lambda r: r["frame"])
        good = [r for r in rs if usable_box(r, img_w, img_h, min_side, edge_margin)]
        if not good:
            fallback.add(tid)
            good = sorted(sorted(rs, key=lambda r: r["w"] * r["h"], reverse=True)[:n], key=lambda r: r["frame"])
        chosen[tid] = evenly_spaced(good, n)
    return chosen, fallback


def crop(img: np.ndarray, r: dict) -> np.ndarray:
    """RGB crop of a box, clipped to the image."""
    h, w = img.shape[:2]
    x1, y1 = max(int(r["x"]), 0), max(int(r["y"]), 0)
    x2, y2 = min(int(r["x"] + r["w"]), w), min(int(r["y"] + r["h"]), h)
    return cv2.cvtColor(img[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)


def mean_embeddings(sums: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Sorted track ids and their L2-normalized summed embeddings."""
    tids = np.array(sorted(sums), dtype=int)
    emb = np.stack([sums[t] for t in tids]) if len(tids) else np.zeros((0, 0), np.float32)
    if len(tids):
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    return tids, emb.astype(np.float32)


@torch.no_grad()
def embed_batch(model: torch.nn.Module, crops: list[np.ndarray], tf, device: torch.device) -> np.ndarray:
    """L2-normalized embeddings of RGB crops, averaged with their mirror image (as in VeRi eval)."""
    from PIL import Image

    x = torch.stack([tf(Image.fromarray(c)) for c in crops]).to(device)
    f = torch.nn.functional.normalize(model(x) + model(torch.flip(x, dims=[3])), dim=1)
    return f.cpu().numpy()


def embed_tracks(video: Path, rows: list[dict], model: torch.nn.Module, tf, device: torch.device,
                 ecfg: dict[str, Any]) -> dict[str, Any]:
    """Read the video once, embed the chosen crops of every track and average per track.

    Returns track_ids, emb (T, dim), n_crops per track, fallback flag per track, and the
    chosen boxes (for debug drawing).
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video}")
    img_w, img_h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    chosen, fallback = select_crops(rows, ecfg["n_crops"], img_w, img_h,
                                    ecfg["min_box_side"], ecfg["edge_margin_px"])
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for rs in chosen.values():
        for r in rs:
            by_frame[r["frame"]].append(r)
    last = max(by_frame, default=0)

    sums: dict[int, np.ndarray] = {}
    counts: dict[int, int] = defaultdict(int)
    buf_crops, buf_ids = [], []

    def flush() -> None:
        if not buf_crops:
            return
        for tid, f in zip(buf_ids, embed_batch(model, buf_crops, tf, device)):
            sums[tid] = sums.get(tid, 0) + f
            counts[tid] += 1
        buf_crops.clear()
        buf_ids.clear()

    frame = 0
    while frame < last:
        ok, img = cap.read()
        if not ok:
            break
        frame += 1
        for r in by_frame.get(frame, []):
            buf_crops.append(crop(img, r))
            buf_ids.append(r["track_id"])
        if len(buf_crops) >= ecfg["batch_size"]:
            flush()
    flush()
    cap.release()

    tids, emb = mean_embeddings(sums)
    missing = set(chosen) - set(sums)
    if missing:
        log.warning("%s: %d tracks got no crops (video shorter than tracks?)", video, len(missing))
    return {"track_ids": tids, "emb": emb, "n_crops": np.array([counts[t] for t in tids]),
            "fallback": np.array([t in fallback for t in tids]), "chosen": chosen}


def save_embeddings(path: Path, out: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, track_ids=out["track_ids"], emb=out["emb"], n_crops=out["n_crops"], fallback=out["fallback"])


def load_embeddings(path: Path) -> dict[int, np.ndarray]:
    """{track_id: embedding} from embeddings.npz."""
    d = np.load(path)
    return {int(t): e for t, e in zip(d["track_ids"], d["emb"])}
