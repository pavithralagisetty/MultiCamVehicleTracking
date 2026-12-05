import numpy as np
import pytest

from mcvt.match.global_ids import UnionFind, assign_global_ids, overlaps
from mcvt.match.matcher import TrackInfo, center_per_camera, match_all, match_pair, timing_ok, track_infos

LINKS = {"cA->cB": {"connected": True, "lo": 5.0, "hi": 15.0, "median": 10.0,
                    "exit_sides": ["right"], "entry_sides": ["left"]}}
MCFG = {"min_sim": 0.5, "use_sides": True}


def emb(*v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


def tr(cam, tid, t0, t1, e=(1, 0), entry="left", exit="right", f0=None, f1=None):
    return TrackInfo(cam, tid, t0, t1, f0 if f0 is not None else int(t0 * 10), f1 if f1 is not None else int(t1 * 10),
                     entry, exit, emb(*e))


def test_track_infos_sides_and_times():
    rows = [{"camera": "cA", "track_id": 3, "frame": f, "time_s": f / 10, "x": x, "y": 100, "w": 20, "h": 20}
            for f, x in ((5, 0), (6, 50), (7, 180))]
    (t,) = track_infos(rows, {3: emb(1, 0)}, 200, 300)
    assert (t.first_frame, t.last_frame, t.first_t, t.last_t) == (5, 7, 0.5, 0.7)
    assert (t.entry_side, t.exit_side) == ("left", "right")
    assert track_infos(rows, {}, 200, 300) == []  # no embedding -> skipped


def test_timing_ok_uses_direction_window_and_sides():
    a = tr("cA", 1, 0, 10)
    assert timing_ok(a, tr("cB", 1, 20, 30), LINKS, True) == (True, 10.0)
    assert timing_ok(tr("cB", 1, 20, 30), a, LINKS, True)[0]  # argument order does not matter
    assert not timing_ok(a, tr("cB", 1, 40, 50), LINKS, True)[0]  # gap 30 outside window
    assert not timing_ok(a, tr("cB", 1, 20, 30, entry="top"), LINKS, True)[0]  # wrong entry side
    assert timing_ok(a, tr("cB", 1, 20, 30, entry="top"), LINKS, False)[0]
    assert not timing_ok(tr("cB", 1, 0, 10), tr("cA", 1, 20, 30), LINKS, False)[0]  # cB->cA not learned


def test_modes_differ_on_lookalike():
    # Two A tracks; B track looks exactly like a2 but only a1 fits the travel time.
    a1, a2 = tr("cA", 1, 0, 10, e=(1, 0.2)), tr("cA", 2, 100, 110, e=(0, 1))
    b = tr("cB", 7, 20, 30, e=(0, 1))
    pick = lambda mode: [(m["track_a"], m["track_b"]) for m in match_pair([a1, a2], [b], LINKS, MCFG, mode)]
    assert pick("appearance") == [(2, 7)]
    assert pick("timing") == [(1, 7)]
    assert pick("both") == []  # a1 fits the time but looks different (sim < min_sim)


def test_hungarian_is_one_to_one():
    ta = [tr("cA", 1, 0, 10, e=(1, 0)), tr("cA", 2, 0, 10, e=(0.9, 0.1))]
    tb = [tr("cB", 5, 20, 30, e=(1, 0)), tr("cB", 6, 20, 30, e=(0.8, 0.6))]
    m = match_pair(ta, tb, LINKS, MCFG, "appearance")
    assert sorted((x["track_a"], x["track_b"]) for x in m) == [(1, 5), (2, 6)]


def test_match_all_skips_unconnected_pairs_unless_appearance():
    tracks = {"cA": [tr("cA", 1, 0, 10)], "cC": [tr("cC", 1, 20, 30)]}
    assert match_all(tracks, LINKS, MCFG, "both") == []
    assert len(match_all(tracks, LINKS, MCFG, "appearance")) == 1
    with pytest.raises(ValueError):
        match_pair(tracks["cA"], tracks["cC"], LINKS, MCFG, "bogus")


def test_union_find():
    uf = UnionFind(range(5))
    uf.union(0, 1)
    uf.union(3, 4)
    uf.union(1, 4)
    assert len({uf.find(i) for i in range(5)}) == 2 and uf.find(2) == 2


def test_global_ids_refuse_same_camera_overlap():
    a1, a2 = tr("cA", 1, 0, 10), tr("cA", 2, 5, 15)  # overlap in time, same camera
    b, c = tr("cB", 1, 20, 30), tr("cC", 1, 40, 50)
    assert overlaps(a1, a2) and not overlaps(a1, b)
    tracks = {"cA": [a1, a2], "cB": [b], "cC": [c]}
    m = lambda ca, ta, cb, tb, s: {"cam_a": ca, "track_a": ta, "cam_b": cb, "track_b": tb, "score": s}
    matches = [m("cA", 1, "cB", 1, 0.9), m("cB", 1, "cC", 1, 0.8), m("cA", 2, "cC", 1, 0.7)]
    gid, conflicts = assign_global_ids(tracks, matches)
    assert gid[("cA", 1)] == gid[("cB", 1)] == gid[("cC", 1)]
    assert gid[("cA", 2)] != gid[("cA", 1)]
    assert len(conflicts) == 1 and conflicts[0]["track_a"] == 2
    assert sorted(set(gid.values())) == [1, 2]


def test_group_check_stops_chaining_lookalikes():
    # a ~ b and b ~ c, but a and c look different: a chain A-B-C would join them
    a, b, c = tr("cA", 1, 0, 10, e=(1, 0)), tr("cB", 1, 20, 30, e=(1, 1)), tr("cC", 1, 40, 50, e=(0, 1))
    tracks = {"cA": [a], "cB": [b], "cC": [c]}
    m = lambda ca, cb, s: {"cam_a": ca, "track_a": 1, "cam_b": cb, "track_b": 1, "score": s}
    matches = [m("cA", "cB", 0.71), m("cB", "cC", 0.70)]
    gid, _ = assign_global_ids(tracks, matches)
    assert gid[("cA", 1)] == gid[("cC", 1)]  # off: chained
    gid, conflicts = assign_global_ids(tracks, matches, min_group_sim=0.6)
    assert gid[("cA", 1)] == gid[("cB", 1)] != gid[("cC", 1)]  # mean of 0.71 and 0.0 is below 0.6
    assert conflicts[0]["reason"] == "group_sim"


def test_center_per_camera_removes_shared_bias():
    # both cA tracks share a strong (0, 1) component; centring leaves only what differs
    ts = {"cA": [tr("cA", 1, 0, 1, e=(1, 3)), tr("cA", 2, 0, 1, e=(-1, 3))], "cB": []}
    out = center_per_camera(ts)
    assert out["cB"] == []
    e1, e2 = out["cA"][0].emb, out["cA"][1].emb
    assert np.allclose(np.linalg.norm(e1), 1) and np.allclose(e1, [1, 0]) and np.allclose(e2, [-1, 0])
    assert ts["cA"][0].emb[1] > 0.9  # input not modified
