import random
from pathlib import Path

import numpy as np
import pytest
import yaml

from mcvt.config import load_config, save_config, set_seed

REPO = Path(__file__).resolve().parents[1]


def write_cfg(tmp_path: Path, data: dict) -> Path:
    cfg_dir = tmp_path / "configs"
    cfg_dir.mkdir()
    p = cfg_dir / "c.yaml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_relative_paths_resolve_against_root(tmp_path):
    p = write_cfg(tmp_path, {"paths": {"root": "..", "cityflow": "data/cityflow"}})
    cfg = load_config(p)
    assert cfg["paths"]["root"] == tmp_path.resolve()
    assert cfg["paths"]["cityflow"] == tmp_path.resolve() / "data" / "cityflow"


def test_absolute_paths_kept(tmp_path):
    p = write_cfg(tmp_path, {"paths": {"root": "..", "veri": "/abs/VeRi"}})
    assert load_config(p)["paths"]["veri"] == Path("/abs/VeRi")


def test_bad_device_rejected(tmp_path):
    p = write_cfg(tmp_path, {"paths": {}, "device": "gpu"})
    with pytest.raises(ValueError):
        load_config(p)


def test_set_seed_is_repeatable():
    set_seed(3)
    a = (random.random(), np.random.rand())
    set_seed(3)
    b = (random.random(), np.random.rand())
    assert a == b


def test_save_config_roundtrip(tmp_path):
    p = write_cfg(tmp_path, {"paths": {"root": "..", "outputs": "outputs"}, "seed": 1})
    cfg = load_config(p)
    out = save_config(cfg, tmp_path / "run")
    saved = yaml.safe_load(out.read_text())
    assert saved["seed"] == 1
    assert saved["paths"]["outputs"] == str(tmp_path.resolve() / "outputs")


def test_default_config_loads():
    cfg = load_config(REPO / "configs" / "default.yaml")
    assert cfg["paths"]["root"] == REPO
    assert cfg["paths"]["cityflow"] == REPO / "data" / "cityflow"
