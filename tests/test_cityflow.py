from pathlib import Path

import cv2
import numpy as np
import pytest

from mcvt.data.cityflow import (
    frame_to_time,
    list_cameras,
    list_scenarios,
    read_cam_offsets,
    read_gt,
    read_roi,
    video_info,
)


@pytest.fixture
def fake_root(tmp_path: Path) -> Path:
    """Tiny CityFlow-like tree: train/S01 with c001, c002 and validation/S02 with c006."""
    for split, scen, cams in [("train", "S01", ["c001", "c002"]), ("validation", "S02", ["c006"])]:
        for c in cams:
            (tmp_path / split / scen / c / "gt").mkdir(parents=True)
    ts = tmp_path / "cam_timestamp"
    ts.mkdir()
    (ts / "S01.txt").write_text("c001 0\nc002 1.640\n")
    return tmp_path


def test_list_scenarios_finds_all_splits(fake_root):
    assert list_scenarios(fake_root) == {"S01": "train", "S02": "validation"}


def test_read_cam_offsets(fake_root):
    assert read_cam_offsets(fake_root / "cam_timestamp" / "S01.txt") == {"c001": 0.0, "c002": 1.64}


def test_list_cameras_with_offsets(fake_root):
    cams = list_cameras(fake_root, "S01")
    assert [c.name for c in cams] == ["c001", "c002"]
    assert cams[1].offset_s == pytest.approx(1.64)
    assert cams[0].video == fake_root / "train" / "S01" / "c001" / "vdo.avi"


def test_missing_offsets_default_to_zero(fake_root):
    cams = list_cameras(fake_root, "S02")
    assert cams[0].offset_s == 0.0


def test_unknown_scenario(fake_root):
    with pytest.raises(FileNotFoundError):
        list_cameras(fake_root, "S09")


def test_read_gt(tmp_path):
    p = tmp_path / "gt.txt"
    p.write_text("55,34,1581,346,339,158,1,-1,-1,-1\n56,34,1509,347,411,160,1,-1,-1,-1\n")
    gt = read_gt(p)
    assert gt.shape == (2, 6)
    assert gt[0].tolist() == [55, 34, 1581, 346, 339, 158]


def test_read_roi(tmp_path):
    img = np.zeros((4, 6), dtype=np.uint8)
    img[:, 3:] = 255
    cv2.imwrite(str(tmp_path / "roi.jpg"), img)
    mask = read_roi(tmp_path / "roi.jpg")
    assert mask.dtype == bool and mask.shape == (4, 6)
    assert not mask[0, 0] and mask[0, 5]
    assert read_roi(tmp_path / "missing.jpg") is None


def test_video_info_reads_real_fps(tmp_path):
    path = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 8.0, (32, 24))
    for _ in range(5):
        w.write(np.zeros((24, 32, 3), dtype=np.uint8))
    w.release()
    fps, n = video_info(path)
    assert fps == pytest.approx(8.0)
    assert n == 5


def test_frame_to_time():
    assert frame_to_time(20, 10.0, 1.5) == pytest.approx(3.5)
    assert np.allclose(frame_to_time(np.array([0, 8]), 8.0, 0.0), [0.0, 1.0])
