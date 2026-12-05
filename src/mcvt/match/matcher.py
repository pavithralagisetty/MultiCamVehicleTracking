"""Stage 4: match tracks between camera pairs (appearance, timing, or both)."""

from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from mcvt.timing.links import box_side, in_window, pair_key

log = logging.getLogger(__name__)

MODES = ("appearance", "timing", "both")


@dataclass(frozen=True)
class TrackInfo:
    camera: str
    track_id: int
    first_t: float
    last_t: float
    first_frame: int
    last_frame: int
    entry_side: str
    exit_side: str
    emb: np.ndarray


def track_infos(rows: list[dict], embs: dict[int, np.ndarray], img_w: int, img_h: int) -> list[TrackInfo]:
    """One summary per track (rows from load_tracks, so filters already applied)."""
    by_id: dict[int, list[dict]] = defaultdict(list)
    for r in rows:
        by_id[r["track_id"]].append(r)
    out = []
    for tid, rs in sorted(by_id.items()):
        if tid not in embs:
            log.warning("track %s/%d has no embedding, skipped", rs[0]["camera"], tid)
            continue
        first, last = min(rs, key=lambda r: r["frame"]), max(rs, key=lambda r: r["frame"])
        side = lambda r: box_side(r["x"], r["y"], r["w"], r["h"], img_w, img_h)
        out.append(TrackInfo(first["camera"], tid, first["time_s"], last["time_s"], first["frame"],
                             last["frame"], side(first), side(last), embs[tid]))
    return out


def center_per_camera(tracks: dict[str, list[TrackInfo]]) -> dict[str, list[TrackInfo]]:
    """Subtract each camera's mean embedding and re-normalize, removing a shared per-camera bias
    (lighting, colour cast, viewpoint) so cross-camera similarities compare the vehicles."""
    out = {}
    for cam, ts in tracks.items():
        if not ts:
            out[cam] = ts
            continue
        mean = np.stack([t.emb for t in ts]).mean(axis=0)
        out[cam] = [replace(t, emb=(t.emb - mean) / max(np.linalg.norm(t.emb - mean), 1e-12)) for t in ts]
    return out


def ordered(a: TrackInfo, b: TrackInfo) -> tuple[TrackInfo, TrackInfo]:
    """The two tracks in the order the vehicle would have visited them (earlier entry first)."""
    return (a, b) if (a.first_t, a.camera) <= (b.first_t, b.camera) else (b, a)


def timing_ok(a: TrackInfo, b: TrackInfo, links: dict[str, dict], use_sides: bool) -> tuple[bool, float]:
    """Does the pair fit the learned window (and sides) for its direction? Also returns the gap."""
    first, second = ordered(a, b)
    link = links.get(pair_key(first.camera, second.camera), {})
    gap = second.first_t - first.last_t
    if not in_window(gap, link):
        return False, gap
    if use_sides and (first.exit_side not in link["exit_sides"] or second.entry_side not in link["entry_sides"]):
        return False, gap
    return True, gap


def timing_score(a: TrackInfo, b: TrackInfo, gap: float, links: dict[str, dict]) -> float:
    """1 at the median travel time, falling to 0 at the window edges."""
    first, second = ordered(a, b)
    link = links[pair_key(first.camera, second.camera)]
    half = max(link["median"] - link["lo"], link["hi"] - link["median"], 1e-6)
    return float(1.0 - abs(gap - link["median"]) / half)


def match_pair(ta: list[TrackInfo], tb: list[TrackInfo], links: dict[str, dict],
               mcfg: dict[str, Any], mode: str) -> list[dict]:
    """One-to-one matches between the tracks of two cameras."""
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if not ta or not tb:
        return []
    sim = np.stack([t.emb for t in ta]) @ np.stack([t.emb for t in tb]).T
    score = np.full(sim.shape, -np.inf)
    gaps = np.full(sim.shape, np.nan)
    for i, a in enumerate(ta):
        for j, b in enumerate(tb):
            ok, gaps[i, j] = timing_ok(a, b, links, mcfg["use_sides"])
            if mode == "appearance":
                ok = sim[i, j] >= mcfg["min_sim"]
                if ok:
                    score[i, j] = sim[i, j]
            elif ok and mode == "timing":
                score[i, j] = timing_score(a, b, gaps[i, j], links)
            elif ok and sim[i, j] >= mcfg["min_sim"]:
                score[i, j] = sim[i, j]
    valid = np.isfinite(score)
    if not valid.any():
        return []
    cost = np.where(valid, -score, 1e6)
    rows, cols = linear_sum_assignment(cost)
    return [{"cam_a": ta[i].camera, "track_a": ta[i].track_id, "cam_b": tb[j].camera, "track_b": tb[j].track_id,
             "gap_s": round(float(gaps[i, j]), 3), "sim": round(float(sim[i, j]), 4),
             "score": round(float(score[i, j]), 4)}
            for i, j in zip(rows, cols) if valid[i, j]]


def match_all(tracks: dict[str, list[TrackInfo]], links: dict[str, dict], mcfg: dict[str, Any],
              mode: str) -> list[dict]:
    """Match every pair of cameras. In timing/both modes, pairs not connected in either direction
    are skipped; appearance mode tries every pair."""
    cams = sorted(tracks)
    out = []
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            connected = any(links.get(pair_key(x, y), {}).get("connected") for x, y in ((a, b), (b, a)))
            if mode != "appearance" and not connected:
                continue
            m = match_pair(tracks[a], tracks[b], links, mcfg, mode)
            log.info("%s %s-%s: %d matches", mode, a, b, len(m))
            out += m
    return out
