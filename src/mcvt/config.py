"""Config loading, path resolution and seed setting."""

from __future__ import annotations

import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

log = logging.getLogger(__name__)

VALID_DEVICES = ("cuda", "mps", "cpu")


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config and turn every entry under `paths` into an absolute Path.

    `paths.root` is relative to the config file's folder; all other paths are
    relative to `paths.root`. Absolute paths are kept as they are.
    """
    path = Path(path).resolve()
    with path.open() as f:
        cfg = yaml.safe_load(f) or {}

    paths = cfg.get("paths", {})
    root = (path.parent / paths.get("root", ".")).resolve()
    resolved = {"root": root}
    for key, value in paths.items():
        if key == "root":
            continue
        p = Path(value).expanduser()
        resolved[key] = p if p.is_absolute() else (root / p).resolve()
    cfg["paths"] = resolved

    device = cfg.get("device", "cpu")
    if device not in VALID_DEVICES:
        raise ValueError(f"device must be one of {VALID_DEVICES}, got {device!r}")

    cfg["config_path"] = path
    return cfg


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and (if installed) PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    log.debug("Seeded torch with %d", seed)


def save_config(cfg: dict[str, Any], out_dir: str | Path) -> Path:
    """Write the config used for a run next to its outputs (paths as strings)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plain = {k: v for k, v in cfg.items() if k != "config_path"}
    plain["paths"] = {k: str(v) for k, v in cfg["paths"].items()}
    out = out_dir / "config_used.yaml"
    with out.open("w") as f:
        yaml.safe_dump(plain, f, sort_keys=False)
    return out
