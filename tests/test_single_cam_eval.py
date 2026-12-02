import numpy as np
import pytest

from mcvt.eval.single_cam import evaluate_camera, iou_distance, scale_boxes


def test_iou_distance_values():
    gt = [[0, 0, 10, 10]]
    pred = [[0, 0, 10, 10], [5, 0, 10, 10], [50, 50, 5, 5]]
    d = iou_distance(gt, pred, max_iou=0.3)
    assert d[0, 0] == pytest.approx(0.0)
    assert d[0, 1] == pytest.approx(1 - 50 / 150)  # IoU 1/3 >= 0.3 -> matchable
    assert np.isnan(d[0, 2])


def test_iou_distance_empty():
    assert iou_distance(np.zeros((0, 4)), [[0, 0, 1, 1]]).shape == (0, 1)


def test_scale_boxes_keeps_center():
    out = scale_boxes(np.array([[10, 10, 20, 10]]), 1.5)
    assert out.tolist() == [[5.0, 7.5, 30.0, 15.0]]


def make_track(tid, frames, x=0.0):
    return np.array([[f, tid, x + f, 0, 20, 20] for f in frames], dtype=float)


def test_perfect_tracking_gives_idf1_one():
    gt = np.vstack([make_track(1, range(1, 11)), make_track(2, range(1, 11), x=100)])
    m = evaluate_camera(gt, gt.copy())
    assert m["idf1"] == pytest.approx(1.0)
    assert m["num_switches"] == 0


def test_id_switch_lowers_idf1():
    gt = make_track(1, range(1, 11))
    pred = np.vstack([make_track(5, range(1, 6)), make_track(6, range(6, 11))])
    m = evaluate_camera(gt, pred)
    assert m["idf1"] == pytest.approx(0.5)
    assert m["num_switches"] == 1


def test_frame_shift_realigns():
    gt = make_track(1, range(2, 12))
    pred = gt.copy()
    pred[:, 0] -= 1  # predictions numbered one frame early, boxes unchanged
    assert evaluate_camera(gt, pred, frame_shift=1)["idf1"] == pytest.approx(1.0)
