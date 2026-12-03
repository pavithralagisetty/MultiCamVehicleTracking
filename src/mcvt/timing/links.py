"""Stage 3: travel time windows and exit/entry sides between cameras, learned from training gt."""

from __future__ import annotations

import json
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)



def box_side(x: float, y: float, w: float, h: float, img_w: int, img_h: int) -> str:
    """Frame edge nearest to the box center (distances as a fraction of frame width/height)."""
    cx, cy = (x + w / 2) / img_w, (y + h / 2) / img_h
    d = {"left": cx, "right": 1 - cx, "top": cy, "bottom": 1 - cy}
    return min(d, key=d.get)


@dataclass(frozen=True)
class Visit:
    """One vehicle's time inside one camera, on the shared scenario clock."""

    camera: str
    vid: int
    first_t: float
    last_t: float
    entry_side: str
    exit_side: str


def visits_from_boxes(boxes: np.ndarray, camera: str, fps: float, offset_s: float,
                      img_w: int, img_h: int) -> list[Visit]:
    """Visits from rows of (frame, id, x, y, w, h), e.g. gt.txt. Frames are 1-based."""
    out = []
    for vid in np.unique(boxes[:, 1]):
        rs = boxes[boxes[:, 1] == vid]
        first, last = rs[np.argmin(rs[:, 0])], rs[np.argmax(rs[:, 0])]
        out.append(Visit(camera, int(vid), float(first[0] / fps + offset_s), float(last[0] / fps + offset_s),
                         box_side(*first[2:6], img_w, img_h), box_side(*last[2:6], img_w, img_h)))
    return out


def pair_examples(visits: list[Visit]) -> dict[tuple[str, str], list[dict]]:
    """For every vehicle and every ordered camera pair (A, B) it visits with A entered no later
    than B: gap = first time in B - last time in A (zero or negative when views overlap)."""
    by_vid: dict[int, list[Visit]] = defaultdict(list)
    for v in visits:
        by_vid[v.vid].append(v)
    out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for vid, vs in by_vid.items():
        for a in vs:
            for b in vs:
                if a.camera == b.camera or a.first_t > b.first_t:
                    continue
                if a.first_t == b.first_t and a.camera > b.camera:
                    continue  # same entry time: keep one direction only
                out[(a.camera, b.camera)].append({"vid": vid, "gap": round(b.first_t - a.last_t, 3),
                                                  "exit": a.exit_side, "entry": b.entry_side})
    return out


def window(gaps: list[float], lcfg: dict[str, Any]) -> dict[str, Any]:
    """Percentile window plus margin; not connected if there are too few examples."""
    g = np.asarray(gaps, dtype=float)
    if len(g) < lcfg["min_examples"]:
        return {"connected": False, "n": len(g)}
    lo, hi = np.percentile(g, lcfg["percentiles"])
    return {"connected": True, "n": len(g), "median": float(np.median(g)),
            "lo": float(lo - lcfg["margin_s"]), "hi": float(hi + lcfg["margin_s"])}


def allowed_sides(counts: dict[str, int], min_frac: float) -> list[str]:
    """Sides seen in at least min_frac of the examples."""
    total = sum(counts.values())
    return sorted(s for s, c in counts.items() if total and c / total >= min_frac)


def summarize_pair(examples: list[dict], lcfg: dict[str, Any]) -> dict[str, Any]:
    exits, entries = Counter(e["exit"] for e in examples), Counter(e["entry"] for e in examples)
    return {**window([e["gap"] for e in examples], lcfg),
            "exit_sides": allowed_sides(exits, lcfg["min_side_frac"]),
            "entry_sides": allowed_sides(entries, lcfg["min_side_frac"]),
            "exit_counts": dict(exits), "entry_counts": dict(entries)}


def pair_key(a: str, b: str) -> str:
    return f"{a}->{b}"


def build_links(visits: list[Visit], lcfg: dict[str, Any], scenario: str) -> dict[str, list[dict]]:
    """Raw examples per ordered pair, tagged with the scenario they came from."""
    return {pair_key(a, b): [{**e, "scenario": scenario} for e in ex]
            for (a, b), ex in pair_examples(visits).items()}


def write_links(path: Path, examples: dict[str, list[dict]], lcfg: dict[str, Any],
                scenarios: list[str]) -> dict[str, Any]:
    """camera_links.json: raw examples per pair plus the window/sides from the current config."""
    pairs = {k: {**summarize_pair(ex, lcfg), "examples": ex} for k, ex in sorted(examples.items())}
    doc = {"scenarios": scenarios, "links_config": lcfg, "pairs": pairs}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(doc, indent=1))
    return doc


def load_links(path: Path, lcfg: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Pairs from camera_links.json. With lcfg, windows and sides are recomputed from the raw
    examples, so they can be retuned without re-learning."""
    doc = json.loads(Path(path).read_text())
    pairs = doc["pairs"]
    if lcfg is not None:
        pairs = {k: {**summarize_pair(p["examples"], lcfg), "examples": p["examples"]} for k, p in pairs.items()}
    return pairs


def in_window(gap: float, link: dict[str, Any]) -> bool:
    return bool(link.get("connected")) and link["lo"] <= gap <= link["hi"]
