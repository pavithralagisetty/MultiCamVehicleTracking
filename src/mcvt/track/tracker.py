"""Stage 1: YOLO detection + ByteTrack inside one camera, with ROI and track filters."""

from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mcvt.data.cityflow import frame_to_time

log = logging.getLogger(__name__)

TRACK_COLUMNS = ("camera", "track_id", "frame", "time_s", "x", "y", "w", "h", "conf")


def in_roi(xyxy: np.ndarray, roi: np.ndarray | None) -> np.ndarray:
    """Bool per box: is the bottom-center point (where the car meets the road) inside the ROI mask?"""
    if roi is None or len(xyxy) == 0:
        return np.ones(len(xyxy), dtype=bool)
    h, w = roi.shape
    cx = np.clip(((xyxy[:, 0] + xyxy[:, 2]) / 2).astype(int), 0, w - 1)
    by = np.clip(xyxy[:, 3].astype(int), 0, h - 1)
    return roi[by, cx]


def filter_tracks(rows: list[dict], min_len: int, drop_static: bool = False,
                  min_displacement_px: float = 0.0) -> list[dict]:
    """Drop tracks with fewer than `min_len` boxes and, optionally, tracks whose center barely moves."""
    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["track_id"]].append(r)

    keep = set()
    for tid, rs in by_id.items():
        if len(rs) < min_len:
            continue
        if drop_static:
            c = np.array([[r["x"] + r["w"] / 2, r["y"] + r["h"] / 2] for r in rs])
            if np.linalg.norm(c.max(axis=0) - c.min(axis=0)) < min_displacement_px:
                continue
        keep.add(tid)
    return [r for r in rows if r["track_id"] in keep]


def track_stats(rows: list[dict], static_px: float = 50.0) -> dict[str, float]:
    """Counts for a camera's tracks: number, boxes, mean/median length, tracks moving < static_px."""
    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["track_id"]].append(r)
    if not by_id:
        return {"tracks": 0, "boxes": 0, "mean_len": 0.0, "median_len": 0.0, "static": 0}
    lens = np.array([len(rs) for rs in by_id.values()])
    static = 0
    for rs in by_id.values():
        c = np.array([[r["x"] + r["w"] / 2, r["y"] + r["h"] / 2] for r in rs])
        static += np.linalg.norm(c.max(axis=0) - c.min(axis=0)) < static_px
    return {"tracks": len(by_id), "boxes": len(rows), "mean_len": float(lens.mean()),
            "median_len": float(np.median(lens)), "static": int(static)}


def make_tracker(tcfg: dict[str, Any]):
    """ByteTrack from ultralytics, with its default yaml overridden by our config."""
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    args = YAML.load(check_yaml("bytetrack.yaml"))
    args.update(tcfg.get("bytetrack", {}) or {})
    return BYTETracker(IterableSimpleNamespace(**args))


def track_video(video: Path, camera: str, fps: float, offset_s: float, roi: np.ndarray | None,
                model, tcfg: dict[str, Any], device: str, max_frames: int | None = None) -> list[dict]:
    """Run detection + ROI filter + ByteTrack on a video. Frames are numbered from 1, like gt.txt."""
    tracker = make_tracker(tcfg)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {video}")

    rows: list[dict] = []
    frame = 0
    while max_frames is None or frame < max_frames:
        ok, img = cap.read()
        if not ok:
            break
        frame += 1
        res = model.predict(img, classes=tcfg["classes"], conf=tcfg["det_conf"],
                            imgsz=tcfg["imgsz"], agnostic_nms=tcfg["agnostic_nms"],
                            device=device, verbose=False)[0]
        det = res.boxes.cpu().numpy()
        det = det[in_roi(det.xyxy, roi)]
        out = tracker.update(det, img)
        for x1, y1, x2, y2, tid, score, _cls, idx in out:
            if tcfg["box_source"] == "detection":
                # Kalman boxes lag when a vehicle grows or enters the frame; use the matched detection.
                x1, y1, x2, y2 = det.xyxy[int(idx)]
            rows.append({
                "camera": camera, "track_id": int(tid), "frame": frame,
                "time_s": round(float(frame_to_time(frame, fps, offset_s)), 3),
                "x": round(float(x1), 1), "y": round(float(y1), 1),
                "w": round(float(x2 - x1), 1), "h": round(float(y2 - y1), 1),
                "conf": round(float(score), 3),
            })
        if frame % 200 == 0:
            log.info("%s: frame %d, %d boxes so far", camera, frame, len(rows))
    cap.release()
    return rows


def write_tracks(rows: list[dict], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=TRACK_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def read_tracks(path: Path) -> list[dict]:
    """Read tracks.csv back with numeric columns typed."""
    with Path(path).open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["track_id"] = int(r["track_id"])
        r["frame"] = int(r["frame"])
        for k in ("time_s", "x", "y", "w", "h", "conf"):
            r[k] = float(r[k])
    return rows


def load_tracks(path: Path, tcfg: dict[str, Any]) -> list[dict]:
    """Read tracks.csv and apply the length/static filters from the tracking config.

    Filters run here, not during tracking, so thresholds can change without re-tracking.
    """
    return filter_tracks(read_tracks(path), tcfg["min_track_len"], tcfg.get("drop_static", False),
                         tcfg.get("min_displacement_px", 0.0))


def id_color(tid: int) -> tuple[int, int, int]:
    rng = np.random.default_rng(tid)
    return tuple(int(c) for c in rng.integers(60, 255, 3))


def draw_debug_frames(video: Path, rows: list[dict], frames: list[int], out_dir: Path,
                      roi: np.ndarray | None = None) -> list[Path]:
    """Save chosen frames with track boxes and IDs drawn; area outside the ROI is darkened."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_frame: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_frame[r["frame"]].append(r)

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
        if roi is not None:
            img[~roi] = (img[~roi] * 0.4).astype(np.uint8)
        for r in by_frame.get(frame, []):
            x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
            col = id_color(r["track_id"])
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 2)
            cv2.putText(img, str(r["track_id"]), (x, max(y - 6, 12)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, col, 2)
        cv2.putText(img, f"frame {frame}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
        p = out_dir / f"frame_{frame:05d}.jpg"
        cv2.imwrite(str(p), img)
        saved.append(p)
    cap.release()
    return saved
