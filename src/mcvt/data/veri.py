"""VeRi-776 loader: image lists, vehicle/camera ids, and a torch Dataset."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

log = logging.getLogger(__name__)

# split name -> (list file, image folder)
SPLITS = {
    "train": ("name_train.txt", "image_train"),
    "query": ("name_query.txt", "image_query"),
    "test": ("name_test.txt", "image_test"),
}


@dataclass(frozen=True)
class VeriItem:
    path: Path
    vid: int   # vehicle id from the file name
    cam: int   # camera id from the file name


def parse_name(name: str) -> tuple[int, int]:
    """'0001_c001_00016450_0.jpg' -> (vehicle id 1, camera 1)."""
    vid, cam = name.split("_")[:2]
    return int(vid), int(cam.lstrip("c"))


def load_split(root: Path, split: str) -> list[VeriItem]:
    """Images of a split, in the order of the official name_*.txt list (lists use CRLF endings)."""
    list_file, folder = SPLITS[split]
    root = Path(root)
    names = [n.strip() for n in (root / list_file).read_text().splitlines() if n.strip()]
    items = [VeriItem(root / folder / n, *parse_name(n)) for n in names]
    missing = [it.path for it in items if not it.path.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} listed {split} images missing, e.g. {missing[0]}")
    return items


def relabel(items: list[VeriItem]) -> dict[int, int]:
    """Map vehicle ids to 0..n-1 class indices (for the training classifier)."""
    return {vid: i for i, vid in enumerate(sorted({it.vid for it in items}))}


class VeriDataset:
    """torch-style Dataset returning (image tensor, label, camera)."""

    def __init__(self, items: list[VeriItem], transform: Callable, label_map: dict[int, int] | None = None):
        self.items = items
        self.transform = transform
        self.label_map = label_map
        self.labels = [label_map[it.vid] if label_map else it.vid for it in items]

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        from PIL import Image

        it = self.items[i]
        img = Image.open(it.path).convert("RGB")
        return self.transform(img), self.labels[i], it.cam
