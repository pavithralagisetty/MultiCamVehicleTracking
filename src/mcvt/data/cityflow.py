"""CityFlow (AI City Challenge MTMC) loader: scenarios, cameras, fps, offsets, gt, roi."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

# Folders that may hold scenarios, depending on the release (AIC22 puts S02 in validation/).
SPLIT_DIRS = ("train", "validation", "test")

# Columns of the gt array returned by read_gt.
GT_COLUMNS = ("frame", "id", "left", "top", "width", "height")


@dataclass(frozen=True)
class Camera:
    scenario: str
    name: str
    split: str
    dir: Path
    offset_s: float

    @property
    def video(self) -> Path:
        return self.dir / "vdo.avi"

    @property
    def gt_path(self) -> Path:
        return self.dir / "gt" / "gt.txt"

    @property
    def roi_path(self) -> Path:
        return self.dir / "roi.jpg"


def list_scenarios(root: Path) -> dict[str, str]:
    """Map scenario name (e.g. 'S01') to the split folder it lives in."""
    found: dict[str, str] = {}
    for split in SPLIT_DIRS:
        split_dir = Path(root) / split
        if not split_dir.is_dir():
            continue
        for d in sorted(split_dir.iterdir()):
            if d.is_dir() and d.name.startswith("S"):
                found[d.name] = split
    return found


def read_cam_offsets(path: Path) -> dict[str, float]:
    """Read a cam_timestamp file: one 'cXXX offset_seconds' line per camera."""
    offsets: dict[str, float] = {}
    for line in Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2:
            offsets[parts[0]] = float(parts[1])
    return offsets


def list_cameras(root: Path, scenario: str) -> list[Camera]:
    """All cameras of a scenario, with their time offset (0 if missing from cam_timestamp)."""
    root = Path(root)
    scenarios = list_scenarios(root)
    if scenario not in scenarios:
        raise FileNotFoundError(f"Scenario {scenario} not found under {root}")
    split = scenarios[scenario]

    ts_path = root / "cam_timestamp" / f"{scenario}.txt"
    offsets = read_cam_offsets(ts_path) if ts_path.exists() else {}
    if not offsets:
        log.warning("No camera offsets for %s, using 0 for all cameras", scenario)

    cams = []
    for d in sorted((root / split / scenario).iterdir()):
        if not (d.is_dir() and d.name.startswith("c")):
            continue
        if d.name not in offsets:
            log.warning("No offset for %s/%s, using 0", scenario, d.name)
        cams.append(Camera(scenario, d.name, split, d, offsets.get(d.name, 0.0)))
    return cams


def video_info(path: Path) -> tuple[float, int]:
    """Real fps and frame count as reported by the video container."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if fps <= 0:
        raise ValueError(f"Video {path} reports fps={fps}")
    return fps, n


def read_gt(path: Path) -> np.ndarray:
    """gt.txt as an int array of shape (N, 6): frame, id, left, top, width, height."""
    arr = np.loadtxt(path, delimiter=",", ndmin=2)
    if arr.size == 0:
        return np.zeros((0, len(GT_COLUMNS)), dtype=int)
    return arr[:, : len(GT_COLUMNS)].astype(int)


def frame_size(path: Path) -> tuple[int, int]:
    """(width, height) of a video's frames."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"Cannot open video {path}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def read_roi(path: Path) -> np.ndarray | None:
    """roi.jpg as a bool mask (True = road area), or None if there is no roi file."""
    path = Path(path)
    if not path.exists():
        return None
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise IOError(f"Cannot read roi {path}")
    return img > 127


def frame_to_time(frame: int | np.ndarray, fps: float, offset_s: float) -> float | np.ndarray:
    """Time on the shared scenario clock: frame / fps + camera offset."""
    return frame / fps + offset_s
