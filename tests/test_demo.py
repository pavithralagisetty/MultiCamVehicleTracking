import numpy as np

from mcvt.demo import auto_device, nearest_match_accuracy, pick_crop_rows


def box(tid, frame, x=100.0, w=80.0, h=60.0):
    return {"track_id": tid, "frame": frame, "x": x, "y": 100.0, "w": w, "h": h}


def test_auto_device_respects_request():
    assert auto_device("cpu") == "cpu"
    assert auto_device(None) in {"cuda", "mps", "cpu"}


def test_pick_crop_rows_longest_tracks_with_far_apart_usable_boxes():
    rows = [box(1, f) for f in range(1, 31)]               # long track
    rows += [box(2, f) for f in range(1, 21)]              # shorter track
    rows += [box(3, f) for f in range(1, 6)]               # too short in time
    rows += [box(4, f, w=20, h=20) for f in range(1, 40)]  # boxes too small
    picks = pick_crop_rows(rows, n_tracks=5, img_w=640, img_h=480, min_gap=10)
    assert [t for t, _, _ in picks] == [1, 2]
    tid, early, late = picks[0]
    assert (early["frame"], late["frame"]) == (1, 30)
    assert len(pick_crop_rows(rows, n_tracks=1, img_w=640, img_h=480)) == 1


def test_nearest_match_accuracy_ignores_self():
    sim = np.array([[1.0, 0.9, 0.1, 0.2],
                    [0.9, 1.0, 0.3, 0.1],
                    [0.1, 0.3, 1.0, 0.4],
                    [0.2, 0.1, 0.4, 1.0]])
    acc, nearest = nearest_match_accuracy(sim, [7, 7, 8, 8])
    assert nearest == [1, 0, 3, 2] and acc == 1.0
    acc, _ = nearest_match_accuracy(sim, [7, 8, 7, 8])
    assert acc == 0.0


def test_camera_name_from_cityflow_layout_or_stem():
    from mcvt.demo import camera_name

    assert camera_name("data/cityflow/validation/S05/c033/vdo.avi") == "c033"
    assert camera_name("clips/north.mp4") == "north"
    assert camera_name("a/north.mp4", taken={"north"}) == "north_2"
