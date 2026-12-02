"""Summary of tracks.csv per camera (track counts, lengths, gt ids) for one or more scenarios."""

from __future__ import annotations

import argparse
import csv

import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.track.tracker import load_tracks, track_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S04", "S02"])
    args = ap.parse_args()
    cfg = load_config(args.config)

    rows = []
    for scen in args.scenarios:
        for cam in list_cameras(cfg["paths"]["cityflow"], scen):
            p = cfg["paths"]["outputs"] / scen / cam.name / "tracks.csv"
            if not p.exists():
                rows.append({"scenario": scen, "camera": cam.name, "tracks": "missing"})
                continue
            s = track_stats(load_tracks(p, cfg["tracking"]))
            gt_ids = len(np.unique(read_gt(cam.gt_path)[:, 1])) if cam.gt_path.exists() else ""
            rows.append({"scenario": scen, "camera": cam.name, "gt_ids": gt_ids, **s})

    out = cfg["paths"]["outputs"] / "track_summary.csv"
    keys = ["scenario", "camera", "gt_ids", "tracks", "static", "boxes", "mean_len", "median_len"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(rows)

    print("| scenario | camera | gt ids | our tracks | static (<50px) | boxes | mean len | median len |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if r["tracks"] == "missing":
            print(f"| {r['scenario']} | {r['camera']} | | missing | | | | |")
            continue
        print(f"| {r['scenario']} | {r['camera']} | {r['gt_ids']} | {r['tracks']} | {r['static']} | "
              f"{r['boxes']} | {r['mean_len']:.0f} | {r['median_len']:.0f} |")
    for scen in args.scenarios:
        done = [r for r in rows if r["scenario"] == scen and r["tracks"] != "missing"]
        print(f"{scen}: {len(done)} cameras, {sum(r['tracks'] for r in done)} tracks, "
              f"{sum(r['gt_ids'] for r in done if r['gt_ids'] != '')} gt ids (per-camera sum)")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
