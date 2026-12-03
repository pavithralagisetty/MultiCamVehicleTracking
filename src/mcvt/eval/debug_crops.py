"""Thumbnails of track crops for debug figures (nearest neighbours, example matches)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mcvt.data.cityflow import frame_size
from mcvt.reid.embed import crop, select_crops

THUMB = (128, 128)


def middle_crops(video: Path, rows: list[dict], ecfg: dict[str, Any], tids: set[int]) -> dict[int, np.ndarray]:
    """BGR thumbnail of the middle crop chosen for embedding, per requested track."""
    w, h = frame_size(video)
    chosen, _ = select_crops([r for r in rows if r["track_id"] in tids], ecfg["n_crops"], w, h,
                             ecfg["min_box_side"], ecfg["edge_margin_px"])
    want = defaultdict(list)
    for rs in chosen.values():
        want[rs[len(rs) // 2]["frame"]].append(rs[len(rs) // 2])
    cap, frame, out = cv2.VideoCapture(str(video)), 0, {}
    while frame < max(want, default=0):
        ok, img = cap.read()
        if not ok:
            break
        frame += 1
        for r in want.get(frame, []):
            out[r["track_id"]] = cv2.resize(cv2.cvtColor(crop(img, r), cv2.COLOR_RGB2BGR), THUMB)
    cap.release()
    return out


def label(img: np.ndarray, text: str, color: tuple[int, int, int]) -> np.ndarray:
    """Colored border and a caption bar at the bottom."""
    img = img.copy()
    cv2.rectangle(img, (0, 0), (THUMB[0] - 1, THUMB[1] - 1), color, 4)
    cv2.rectangle(img, (0, THUMB[1] - 22), (THUMB[0], THUMB[1]), (0, 0, 0), -1)
    cv2.putText(img, text, (4, THUMB[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    return img


def spacer(width: int = 12) -> np.ndarray:
    return np.full((THUMB[1], width, 3), 40, np.uint8)
