import numpy as np

from mcvt.track.tracker import TRACK_COLUMNS, filter_tracks, in_roi, read_tracks, write_tracks


def row(tid, frame, x=0.0, y=0.0):
    return {"camera": "c001", "track_id": tid, "frame": frame, "time_s": frame / 10,
            "x": x, "y": y, "w": 10.0, "h": 10.0, "conf": 0.9}


def test_in_roi_uses_bottom_center():
    roi = np.zeros((100, 100), dtype=bool)
    roi[50:, :] = True  # only the bottom half is road
    boxes = np.array([[10, 10, 30, 40],    # bottom at y=40 -> outside
                      [10, 30, 30, 70],    # bottom at y=70 -> inside
                      [90, 80, 130, 120]])  # off the frame edge -> clipped, inside
    assert in_roi(boxes, roi).tolist() == [False, True, True]


def test_in_roi_without_mask_keeps_all():
    assert in_roi(np.zeros((3, 4)), None).all()


def test_filter_short_tracks():
    rows = [row(1, f) for f in range(12)] + [row(2, f) for f in range(5)]
    kept = filter_tracks(rows, min_len=10)
    assert {r["track_id"] for r in kept} == {1}


def test_filter_static_tracks_only_when_enabled():
    moving = [row(1, f, x=f * 20.0) for f in range(10)]
    parked = [row(2, f, x=500.0) for f in range(10)]
    rows = moving + parked
    assert {r["track_id"] for r in filter_tracks(rows, 10)} == {1, 2}
    kept = filter_tracks(rows, 10, drop_static=True, min_displacement_px=50)
    assert {r["track_id"] for r in kept} == {1}


def test_tracks_csv_schema_roundtrip(tmp_path):
    rows = [row(3, 7, x=1.5, y=2.5)]
    p = tmp_path / "c001" / "tracks.csv"
    write_tracks(rows, p)
    assert p.read_text().splitlines()[0] == ",".join(TRACK_COLUMNS)
    back = read_tracks(p)
    assert back == rows


def test_track_stats():
    from mcvt.track.tracker import track_stats
    rows = [row(1, f, x=f * 20.0) for f in range(10)] + [row(2, f, x=500.0) for f in range(4)]
    s = track_stats(rows)
    assert s == {"tracks": 2, "boxes": 14, "mean_len": 7.0, "median_len": 7.0, "static": 1}
    assert track_stats([])["tracks"] == 0


def test_load_tracks_applies_filters(tmp_path):
    from mcvt.track.tracker import load_tracks
    rows = [row(1, f, x=f * 20.0) for f in range(12)] + [row(2, f) for f in range(4)] \
        + [row(3, f, x=500.0) for f in range(12)]
    p = tmp_path / "tracks.csv"
    write_tracks(rows, p)
    assert len(read_tracks(p)) == len(rows)  # file keeps everything
    ids = lambda rs: {r["track_id"] for r in rs}
    assert ids(load_tracks(p, {"min_track_len": 10})) == {1, 3}
    assert ids(load_tracks(p, {"min_track_len": 3})) == {1, 2, 3}
    assert ids(load_tracks(p, {"min_track_len": 3, "drop_static": True, "min_displacement_px": 50})) == {1}
