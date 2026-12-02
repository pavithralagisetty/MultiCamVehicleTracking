"""Single-camera tracking evaluation (IDF1 etc.) against CityFlow gt with motmetrics."""

from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

METRICS = ["idf1", "idp", "idr", "mota", "precision", "recall", "num_switches",
           "num_unique_objects", "mostly_tracked", "num_false_positives", "num_misses"]


def iou_distance(gt_xywh: np.ndarray, pred_xywh: np.ndarray, max_iou: float = 0.5) -> np.ndarray:
    """1 - IoU between every gt and predicted box; NaN where IoU < max_iou (not matchable).

    Written here because motmetrics 1.4's iou_matrix uses np.asfarray, removed in NumPy 2.
    """
    a = np.asarray(gt_xywh, dtype=float).reshape(-1, 4)
    b = np.asarray(pred_xywh, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.empty((len(a), len(b)))
    ax2, ay2 = a[:, 0] + a[:, 2], a[:, 1] + a[:, 3]
    bx2, by2 = b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]
    iw = np.clip(np.minimum(ax2[:, None], bx2[None]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None] - inter
    iou = np.where(union > 0, inter / np.where(union > 0, union, 1), 0.0)
    d = 1.0 - iou
    d[iou < max_iou] = np.nan
    return d


def scale_boxes(xywh: np.ndarray, scale: float) -> np.ndarray:
    """Grow or shrink boxes around their center (scale 1.0 = unchanged)."""
    xywh = np.asarray(xywh, dtype=float).reshape(-1, 4).copy()
    if scale == 1.0:
        return xywh
    cx, cy = xywh[:, 0] + xywh[:, 2] / 2, xywh[:, 1] + xywh[:, 3] / 2
    xywh[:, 2] *= scale
    xywh[:, 3] *= scale
    xywh[:, 0] = cx - xywh[:, 2] / 2
    xywh[:, 1] = cy - xywh[:, 3] / 2
    return xywh


def group_by_frame(ids: np.ndarray, frames: np.ndarray, boxes: np.ndarray) -> dict[int, tuple]:
    out: dict[int, tuple[list, list]] = defaultdict(lambda: ([], []))
    for i, f, b in zip(ids, frames, boxes):
        out[int(f)][0].append(int(i))
        out[int(f)][1].append(b)
    return out


def evaluate_camera(gt: np.ndarray, pred: np.ndarray, max_iou: float = 0.5,
                    box_scale: float = 1.0, frame_shift: int = 0) -> dict[str, float]:
    """IDF1 and friends for one camera.

    gt, pred: arrays (N, 6) with columns frame, id, x, y, w, h.
    box_scale is applied to predicted boxes; frame_shift is added to predicted frame numbers.
    """
    import motmetrics as mm

    pred_boxes = scale_boxes(pred[:, 2:6], box_scale) if len(pred) else np.zeros((0, 4))
    g = group_by_frame(gt[:, 1], gt[:, 0], gt[:, 2:6])
    p = group_by_frame(pred[:, 1], pred[:, 0] + frame_shift, pred_boxes)

    acc = mm.MOTAccumulator(auto_id=False)
    for f in sorted(set(g) | set(p)):
        gid, gb = g.get(f, ([], []))
        pid, pb = p.get(f, ([], []))
        acc.update(gid, pid, iou_distance(np.array(gb), np.array(pb), max_iou), frameid=f)

    summary = mm.metrics.create().compute(acc, metrics=METRICS, name="cam")
    return {k: float(summary[k].iloc[0]) for k in METRICS}


def tracks_to_array(rows: list[dict]) -> np.ndarray:
    """tracks.csv rows -> array (N, 6): frame, track_id, x, y, w, h."""
    if not rows:
        return np.zeros((0, 6))
    return np.array([[r["frame"], r["track_id"], r["x"], r["y"], r["w"], r["h"]] for r in rows], dtype=float)


def draw_gt_overlay(video: Path, gt: np.ndarray, pred: np.ndarray, frames: list[int],
                    out_dir: Path) -> list[Path]:
    """Save frames with gt boxes (white, thick) and predicted boxes (red) to compare box fit."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    saved, frame, wanted = [], 0, set(frames)
    while wanted:
        ok, img = cap.read()
        if not ok:
            break
        frame += 1
        if frame not in wanted:
            continue
        wanted.discard(frame)
        for arr, col, th in ((gt, (255, 255, 255), 4), (pred, (0, 0, 255), 2)):
            for _, i, x, y, w, h in arr[arr[:, 0] == frame]:
                cv2.rectangle(img, (int(x), int(y)), (int(x + w), int(y + h)), col, th)
                cv2.putText(img, str(int(i)), (int(x), int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
        cv2.putText(img, f"frame {frame}  white=gt  red=ours", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        p = out_dir / f"gt_overlay_{frame:05d}.jpg"
        cv2.imwrite(str(p), img)
        saved.append(p)
    cap.release()
    return saved


def track_gt_ids(gt: np.ndarray, rows: list[dict], min_iou: float = 0.5) -> dict[int, int]:
    """Debug labels: the gt id each track overlaps most often (IoU >= min_iou), or -1 if none.

    Used only to mark example matches as right or wrong, never as input to the pipeline.
    """
    gt_by_frame = group_by_frame(gt[:, 1], gt[:, 0], gt[:, 2:6])
    votes: dict[int, dict[int, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        g = gt_by_frame.get(r["frame"])
        votes[r["track_id"]]  # every track gets an entry
        if not g:
            continue
        d = iou_distance(np.array(g[1]), [[r["x"], r["y"], r["w"], r["h"]]], min_iou)[:, 0]
        if np.all(np.isnan(d)):
            continue
        votes[r["track_id"]][g[0][int(np.nanargmin(d))]] += 1
    return {t: (max(v, key=v.get) if v else -1) for t, v in votes.items()}
