"""Stages 4 and 5: match tracks between cameras and chain them into global IDs."""

from __future__ import annotations

import argparse
import csv
import logging
from collections import Counter
from pathlib import Path

from mcvt.config import load_config, save_config
from mcvt.data.cityflow import frame_size, list_cameras
from mcvt.match.global_ids import assign_global_ids
from mcvt.match.matcher import MODES, match_all, track_infos
from mcvt.reid.embed import load_embeddings
from mcvt.timing.links import load_links
from mcvt.track.tracker import load_tracks

log = logging.getLogger("match")


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*", help="only these cameras (default: all)")
    ap.add_argument("--mode", choices=[*MODES, "all"], help="default: match.mode from config")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    out = cfg["paths"]["outputs"]
    links = load_links(out / "camera_links.json", cfg["links"])
    cams = list_cameras(cfg["paths"]["cityflow"], args.scenario)
    if args.cameras:
        cams = [c for c in cams if c.name in args.cameras]
    tracks = {}
    for cam in cams:
        d = out / args.scenario / cam.name
        rows = load_tracks(d / "tracks.csv", cfg["tracking"])
        tracks[cam.name] = track_infos(rows, load_embeddings(d / "embeddings.npz"), *frame_size(cam.video))
    log.info("tracks per camera: %s", {c: len(t) for c, t in tracks.items()})

    for mode in (MODES if args.mode == "all" else [args.mode or cfg["match"]["mode"]]):
        matches = match_all(tracks, links, cfg["match"], mode)
        gid, conflicts = assign_global_ids(tracks, matches)
        run = out / args.scenario / "matching" / mode
        write_csv(run / "matches.csv", matches, ["cam_a", "track_a", "cam_b", "track_b", "gap_s", "sim", "score"])
        write_csv(run / "global_ids.csv",
                  [{"camera": c, "track_id": t, "global_id": g} for (c, t), g in sorted(gid.items())],
                  ["camera", "track_id", "global_id"])
        save_config({**cfg, "match": {**cfg["match"], "mode": mode}, "cameras": [c.name for c in cams]}, run)
        n_multi = sum(n > 1 for n in Counter(gid.values()).values())
        log.info("%s: %d matches, %d conflicts refused, %d global ids (%d span 2+ cameras)",
                 mode, len(matches), len(conflicts), len(set(gid.values())), n_multi)


if __name__ == "__main__":
    main()
