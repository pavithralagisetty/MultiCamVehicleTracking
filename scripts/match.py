"""Stages 4 and 5: match tracks between cameras and chain them into global IDs."""

from __future__ import annotations

import argparse
import csv
import logging
from collections import Counter

from mcvt.config import load_config, save_config
from mcvt.match.matcher import MODES
from mcvt.match.scenario import load_scenario, mode_config, run_matching, write_global_ids
from mcvt.timing.links import load_links

log = logging.getLogger("match")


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
    cams, _, tracks = load_scenario(cfg, args.scenario, args.cameras)
    log.info("tracks per camera: %s", {c: len(t) for c, t in tracks.items()})

    for mode in (MODES if args.mode == "all" else [args.mode or cfg["match"]["mode"]]):
        matches, gid, conflicts = run_matching(tracks, links, cfg["match"], mode)
        run = out / args.scenario / "matching" / mode
        run.mkdir(parents=True, exist_ok=True)
        with (run / "matches.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["cam_a", "track_a", "cam_b", "track_b", "gap_s", "sim", "score"])
            w.writeheader()
            w.writerows(matches)
        write_global_ids(run / "global_ids.csv", gid)
        save_config({**cfg, "match": mode_config(cfg["match"], mode), "cameras": [c.name for c in cams]}, run)
        n_multi = sum(n > 1 for n in Counter(gid.values()).values())
        log.info("%s: %d matches, %d conflicts refused, %d global ids (%d span 2+ tracks)",
                 mode, len(matches), len(conflicts), len(set(gid.values())), n_multi)


if __name__ == "__main__":
    main()
