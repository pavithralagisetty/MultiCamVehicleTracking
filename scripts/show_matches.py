"""Debug for stages 4-5: score cross-camera matches against gt and draw right and wrong examples.

Training scenarios only: gt labels each track (the gt vehicle it overlaps most) for scoring and
display, never as pipeline input.
"""

from __future__ import annotations

import argparse
import csv
import logging

import cv2
import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.eval.debug_crops import label, middle_crops, spacer
from mcvt.eval.single_cam import track_gt_ids
from mcvt.match.matcher import MODES
from mcvt.track.tracker import load_tracks

TEST_SCENARIOS = {"S02", "S05"}
GREEN, RED = (0, 200, 0), (0, 0, 230)


def score_matches(matches: list[dict], gid: dict[str, dict[int, int]]) -> dict[str, float]:
    """Pair precision, and recall over gt vehicles that have a track in both cameras of a pair."""
    ok = [gid[m["cam_a"]][m["track_a"]] >= 0 and gid[m["cam_a"]][m["track_a"]] == gid[m["cam_b"]][m["track_b"]]
          for m in matches]
    cams = sorted(gid)
    possible = set()
    for i, a in enumerate(cams):
        for b in cams[i + 1:]:
            shared = (set(gid[a].values()) & set(gid[b].values())) - {-1}
            possible |= {(a, b, g) for g in shared}
    found = {(*sorted((m["cam_a"], m["cam_b"])), gid[m["cam_a"]][m["track_a"]]) for m, o in zip(matches, ok) if o}
    return {"matches": len(matches), "correct": sum(ok), "precision": sum(ok) / max(len(matches), 1),
            "possible": len(possible), "found": len(found), "recall": len(found) / max(len(possible), 1)}, ok


def read_matches(path) -> list[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["track_a"], r["track_b"] = int(r["track_a"]), int(r["track_b"])
        for k in ("gap_s", "sim", "score"):
            r[k] = float(r[k])
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", default="S01")
    ap.add_argument("--examples", type=int, default=6, help="right and wrong examples per mode")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if args.scenario in TEST_SCENARIOS:
        raise SystemExit("Uses gt labels; training scenarios only.")

    cfg = load_config(args.config)
    out = cfg["paths"]["outputs"]
    cams = {c.name: c for c in list_cameras(cfg["paths"]["cityflow"], args.scenario)}
    rows, gid, results = {}, {}, {}
    for mode in MODES:
        p = out / args.scenario / "matching" / mode / "matches.csv"
        if p.exists():
            results[mode] = read_matches(p)
    used = sorted({m[k] for ms in results.values() for m in ms for k in ("cam_a", "cam_b")})
    for c in used:
        rows[c] = load_tracks(out / args.scenario / c / "tracks.csv", cfg["tracking"])
        gid[c] = track_gt_ids(read_gt(cams[c].gt_path).astype(float), rows[c])

    print(f"| mode | matches | correct | precision | gt links (vehicle in both cams of a pair) | found | recall |\n|---|---|---|---|---|---|---|")
    picks = {}
    for mode, ms in results.items():
        s, ok = score_matches(ms, gid)
        print(f"| {mode} | {s['matches']} | {s['correct']} | {s['precision']:.3f} | {s['possible']} | "
              f"{s['found']} | {s['recall']:.3f} |")
        right = [m for m, o in zip(ms, ok) if o]
        wrong = sorted([m for m, o in zip(ms, ok) if not o], key=lambda m: -m["score"])  # most confident errors
        sel = lambda xs: [xs[i] for i in np.linspace(0, len(xs) - 1, min(args.examples, len(xs))).round().astype(int)] if xs else []
        picks[mode] = [(m, True) for m in sel(right)] + [(m, False) for m in wrong[:args.examples]]

    need = {c: set() for c in used}
    for ps in picks.values():
        for m, _ in ps:
            need[m["cam_a"]].add(m["track_a"])
            need[m["cam_b"]].add(m["track_b"])
    thumbs = {c: middle_crops(cams[c].video, rows[c], cfg["embed"], need[c]) for c in used}
    dbg = out / "debug" / "matching" / args.scenario
    dbg.mkdir(parents=True, exist_ok=True)
    for mode, ps in picks.items():
        lines = []
        for m, ok in ps:
            ca, ta, cb, tb = m["cam_a"], m["track_a"], m["cam_b"], m["track_b"]
            col = GREEN if ok else RED
            lines.append(np.hstack([
                label(thumbs[ca][ta], f"{ca} t{ta} gt{gid[ca][ta]}", col), spacer(4),
                label(thumbs[cb][tb], f"{cb} t{tb} gt{gid[cb][tb]}", col), spacer(4),
                label(np.zeros_like(thumbs[ca][ta]), f"sim {m['sim']:.2f} gap {m['gap_s']:.1f}s", col)]))
        if lines:
            p = dbg / f"matches_{mode}.jpg"
            cv2.imwrite(str(p), np.vstack(lines))
    print(f"example images in {dbg} (green = same gt vehicle, red = wrong; wrong ones are the most confident)")


if __name__ == "__main__":
    main()
