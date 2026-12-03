"""Stage 6: route file, AI City submission file, and cross-camera IDF1."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import numpy as np

from mcvt.eval.single_cam import evaluate_camera
from mcvt.match.matcher import TrackInfo

ROUTE_COLUMNS = ("global_id", "camera", "track_id", "entry_time_s", "exit_time_s", "entry_frame", "exit_frame")

Key = tuple[str, int]


def camera_number(name: str) -> int:
    """'c006' -> 6 (AI City files use integer camera ids)."""
    return int(name.lstrip("c"))


def multi_camera_ids(gid: dict[Key, int]) -> set[int]:
    """Global ids that contain tracks from 2 or more cameras."""
    cams: dict[int, set[str]] = {}
    for (cam, _), g in gid.items():
        cams.setdefault(g, set()).add(cam)
    return {g for g, cs in cams.items() if len(cs) >= 2}


def route_rows(tracks: dict[str, list[TrackInfo]], gid: dict[Key, int], only: set[int] | None = None) -> list[dict]:
    """One row per track, sorted by global id then entry time."""
    rows = [{"global_id": gid[(t.camera, t.track_id)], "camera": t.camera, "track_id": t.track_id,
             "entry_time_s": round(t.first_t, 3), "exit_time_s": round(t.last_t, 3),
             "entry_frame": t.first_frame, "exit_frame": t.last_frame}
            for ts in tracks.values() for t in ts if only is None or gid[(t.camera, t.track_id)] in only]
    return sorted(rows, key=lambda r: (r["global_id"], r["entry_time_s"], r["camera"]))


def write_routes(path: Path, rows: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=ROUTE_COLUMNS)
        w.writeheader()
        w.writerows(rows)


def aic_array(rows_by_cam: dict[str, list[dict]], gid: dict[Key, int], only: set[int] | None = None) -> np.ndarray:
    """Boxes as (camera_id, obj_id, frame, x, y, w, h), obj_id = global id."""
    out = [[camera_number(c), gid[(c, r["track_id"])], r["frame"], r["x"], r["y"], r["w"], r["h"]]
           for c, rows in rows_by_cam.items() for r in rows
           if (c, r["track_id"]) in gid and (only is None or gid[(c, r["track_id"])] in only)]
    return np.array(sorted(out), dtype=float).reshape(-1, 7)


def write_aic(path: Path, boxes: np.ndarray) -> None:
    """AI City format: camera_id obj_id frame_id xmin ymin width height xworld yworld (-1 for world)."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        for c, o, fr, x, y, w, h in boxes:
            f.write(f"{int(c)} {int(o)} {int(fr)} {int(round(x))} {int(round(y))} {int(round(w))} {int(round(h))} -1 -1\n")


def gt_multi_camera(gt_by_cam: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Keep only gt vehicles seen in 2 or more cameras (AI City practice)."""
    n_cams = Counter(v for g in gt_by_cam.values() for v in np.unique(g[:, 1]))
    return {c: g[np.isin(g[:, 1], [v for v, n in n_cams.items() if n >= 2])] for c, g in gt_by_cam.items()}


def frame_offsets(n_frames: dict[str, int]) -> dict[str, int]:
    """Per-camera offset so frame numbers from different cameras never collide."""
    offsets, total = {}, 0
    for c in sorted(n_frames):
        offsets[c] = total
        total += n_frames[c] + 1
    return offsets


def evaluate_mtmc(gt_by_cam: dict[str, np.ndarray], boxes: np.ndarray, n_frames: dict[str, int],
                  max_iou: float = 0.5, box_scale: float = 1.0) -> dict[str, float]:
    """IDF1 over all cameras at once. gt_by_cam: (N, 6) frame, id, x, y, w, h per camera;
    boxes: aic_array output. Ids must mean the same vehicle in every camera."""
    offs = frame_offsets(n_frames)
    gt = gt_multi_camera(gt_by_cam)
    g = np.concatenate([np.c_[gt[c][:, 0] + offs[c], gt[c][:, 1:6]] for c in sorted(gt)])
    num = {camera_number(c): c for c in n_frames}
    p = np.array([[fr + offs[num[int(c)]], o, x, y, w, h] for c, o, fr, x, y, w, h in boxes
                  if int(c) in num]).reshape(-1, 6)
    return evaluate_camera(g, p, max_iou, box_scale)
