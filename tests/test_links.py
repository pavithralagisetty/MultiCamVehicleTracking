import numpy as np
import pytest

from mcvt.timing.links import (allowed_sides, box_side, build_links, in_window, load_links,
                               pair_examples, visits_from_boxes, Visit, window, write_links)

LCFG = {"percentiles": [5, 95], "margin_s": 1.0, "min_examples": 3, "min_side_frac": 0.2}


def test_box_side():
    assert box_side(0, 400, 50, 50, 1000, 1000) == "left"
    assert box_side(950, 400, 50, 50, 1000, 1000) == "right"
    assert box_side(400, 0, 50, 50, 1000, 1000) == "top"
    assert box_side(400, 960, 50, 40, 1000, 1000) == "bottom"


def test_visits_from_boxes_uses_shared_clock():
    gt = np.array([[11, 7, 0, 100, 20, 20], [30, 7, 180, 100, 20, 20]], float)
    (v,) = visits_from_boxes(gt, "c001", fps=10, offset_s=2.0, img_w=200, img_h=200)
    assert v.first_t == pytest.approx(3.1) and v.last_t == pytest.approx(5.0)
    assert (v.entry_side, v.exit_side) == ("left", "right")


def test_pair_examples_ordered_by_entry_and_allows_overlap():
    vs = [Visit("cA", 1, 0.0, 10.0, "left", "right"), Visit("cB", 1, 8.0, 20.0, "left", "right"),
          Visit("cC", 1, 30.0, 35.0, "top", "bottom")]
    ex = pair_examples(vs)
    assert set(ex) == {("cA", "cB"), ("cA", "cC"), ("cB", "cC")}  # every visited pair, entry order only
    assert ex[("cA", "cB")][0]["gap"] == pytest.approx(-2.0)  # overlapping views: negative gap
    assert ex[("cA", "cC")][0]["gap"] == pytest.approx(20.0)


def test_window_and_min_examples():
    assert window([1.0, 2.0], LCFG) == {"connected": False, "n": 2}
    w = window(list(np.arange(0, 101, 1.0)), LCFG)
    assert w["connected"] and w["lo"] == pytest.approx(4.0) and w["hi"] == pytest.approx(96.0)
    assert w["median"] == pytest.approx(50.0)
    assert in_window(50, w) and not in_window(97, w) and not in_window(0, {"connected": False})


def test_allowed_sides():
    assert allowed_sides({"left": 8, "top": 1, "right": 2}, 0.15) == ["left", "right"]


def test_links_roundtrip_and_retune(tmp_path):
    vs = [Visit(c, vid, t, t + 5, "right", "left") for vid in range(5) for c, t in (("cA", vid), ("cB", vid + 10))]
    examples = build_links(vs, LCFG, "S99")
    write_links(tmp_path / "l.json", examples, LCFG, ["S99"])
    links = load_links(tmp_path / "l.json")
    p = links["cA->cB"]
    assert p["connected"] and p["n"] == 5 and p["median"] == pytest.approx(5.0)
    assert p["exit_sides"] == ["left"] and p["entry_sides"] == ["right"]
    assert not load_links(tmp_path / "l.json", {**LCFG, "min_examples": 6})["cA->cB"]["connected"]
