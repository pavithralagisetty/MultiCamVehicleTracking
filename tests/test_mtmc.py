import numpy as np
import pytest

from mcvt.eval.mtmc import (aic_array, camera_number, evaluate_mtmc, frame_offsets, gt_multi_camera,
                            multi_camera_ids, route_rows, write_aic)
from mcvt.match.matcher import TrackInfo
from mcvt.match.scenario import mode_config


def boxes(vid, frames, x=10):
    return np.array([[f, vid, x, 10, 40, 40] for f in frames], float)


def test_camera_number_and_offsets():
    assert camera_number("c006") == 6
    assert frame_offsets({"c002": 5, "c001": 10}) == {"c001": 0, "c002": 11}


def test_multi_camera_ids_and_gt_filter():
    gid = {("c1", 1): 1, ("c2", 4): 1, ("c1", 2): 2, ("c1", 3): 2}
    assert multi_camera_ids(gid) == {1}
    gt = gt_multi_camera({"c1": np.vstack([boxes(7, [1]), boxes(8, [1])]), "c2": boxes(7, [3])})
    assert set(gt["c1"][:, 1]) == {7} and set(gt["c2"][:, 1]) == {7}


def test_routes_sorted_and_filtered():
    t = lambda c, i, a, b: TrackInfo(c, i, a, b, int(a * 10), int(b * 10), "left", "right", np.ones(2))
    tracks = {"c1": [t("c1", 1, 0, 5), t("c1", 2, 1, 2)], "c2": [t("c2", 9, 7, 9)]}
    gid = {("c1", 1): 1, ("c2", 9): 1, ("c1", 2): 2}
    rows = route_rows(tracks, gid, only={1})
    assert [(r["camera"], r["track_id"], r["entry_frame"], r["exit_frame"]) for r in rows] == [("c1", 1, 0, 50), ("c2", 9, 70, 90)]


def test_aic_file_format(tmp_path):
    rows = {"c006": [{"track_id": 3, "frame": 12, "x": 1.4, "y": 2.6, "w": 30.0, "h": 20.2}]}
    arr = aic_array(rows, {("c006", 3): 5})
    write_aic(tmp_path / "s.txt", arr)
    assert (tmp_path / "s.txt").read_text() == "6 5 12 1 3 30 20 -1 -1\n"


def test_gt_as_prediction_scores_one():
    gt = {"c001": np.vstack([boxes(7, range(1, 6)), boxes(8, range(1, 4), x=200)]),
          "c002": np.vstack([boxes(7, range(2, 5)), boxes(8, range(3, 9), x=200)])}
    pred = np.array([[camera_number(c), g[1] + 100, g[0], *g[2:6]] for c, a in gt.items() for g in a])
    m = evaluate_mtmc(gt, pred, {"c001": 10, "c002": 10})
    assert m["idf1"] == pytest.approx(1.0)


def test_cross_camera_id_switch_is_penalized():
    gt = {"c001": boxes(7, range(1, 11)), "c002": boxes(7, range(1, 11))}
    # same per-camera tracks, but the two cameras got different global ids
    pred = np.array([[1, 1, f, 10, 10, 40, 40] for f in range(1, 11)] + [[2, 2, f, 10, 10, 40, 40] for f in range(1, 11)], float)
    m = evaluate_mtmc(gt, pred, {"c001": 10, "c002": 10})
    assert m["idf1"] == pytest.approx(0.5)


def test_mode_config_overrides():
    mc = {"mode": "both", "min_sim": 0.6, "use_sides": True, "per_mode": {"appearance": {"min_sim": 0.8}, "both": {}}}
    assert mode_config(mc, "appearance") == {"mode": "appearance", "min_sim": 0.8, "use_sides": True}
    assert mode_config(mc, "both")["min_sim"] == 0.6
