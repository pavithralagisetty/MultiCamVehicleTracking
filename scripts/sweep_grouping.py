"""Tune per-camera centring (match.center_per_camera), min_sim and the group check (match.min_group_sim)
by cross-camera IDF1 on training scenarios only, for the modes that use appearance.

Note: travel time windows are learned from the same training gt, so this picks thresholds,
it is not a result.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import logging

import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import read_gt, video_info
from mcvt.eval.mtmc import aic_array, evaluate_mtmc, multi_camera_ids
from mcvt.match.scenario import load_scenario, run_matching
from mcvt.timing.links import load_links

TEST_SCENARIOS = {"S02", "S05"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S04"])
    ap.add_argument("--modes", nargs="+", default=["appearance", "both"])
    ap.add_argument("--sims", nargs="+", type=float, default=[0.3, 0.4, 0.5, 0.6, 0.7])
    ap.add_argument("--group-sims", nargs="+", type=float, default=[0, 0.3, 0.4, 0.5, 0.6],
                    help="min_group_sim values; 0 means the group check is off")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if TEST_SCENARIOS & set(args.scenarios):
        raise SystemExit("Thresholds are tuned on training scenarios only.")

    cfg = load_config(args.config)
    ecfg = cfg["eval"]
    links = load_links(cfg["paths"]["outputs"] / "camera_links.json", cfg["links"])
    grid = list(itertools.product((False, True), args.sims, args.group_sims))
    out_rows = []
    for scen in args.scenarios:
        cams, rows, tracks = load_scenario(cfg, scen)
        gt = {c.name: read_gt(c.gt_path).astype(float) for c in cams}
        n_frames = {c.name: video_info(c.video)[1] for c in cams}
        for mode in args.modes:
            for center, sim, gsim in grid:
                mcfg = {**cfg["match"], "per_mode": {}, "center_per_camera": center, "min_sim": sim,
                        "min_group_sim": gsim or None}
                _, gid, _ = run_matching(tracks, links, mcfg, mode)
                only = multi_camera_ids(gid) if ecfg["pred_multi_cam_only"] else None
                m = evaluate_mtmc(gt, aic_array(rows, gid, only), n_frames, ecfg["iou_thresh"], ecfg["box_scale"])
                out_rows.append({"scenario": scen, "mode": mode, "center": center, "min_sim": sim,
                                 "min_group_sim": gsim, "idf1": m["idf1"], "idp": m["idp"], "idr": m["idr"]})
                print(f"{scen} {mode:10s} center {center!s:5s} sim {sim:.2f} group {gsim:.2f} "
                      f"IDF1 {m['idf1']:.4f} IDP {m['idp']:.4f} IDR {m['idr']:.4f}", flush=True)

    path = cfg["paths"]["outputs"] / "sweep_grouping.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nmean over {' '.join(args.scenarios)}; top 5 per mode:")
    print("| mode | center | min_sim | min_group_sim | mean IDF1 | mean IDP | mean IDR | per scenario |")
    print("|---|---|---|---|---|---|---|---|")
    for mode in args.modes:
        res = []
        for center, sim, gsim in grid:
            rs = [r for r in out_rows if (r["mode"], r["center"], r["min_sim"], r["min_group_sim"])
                  == (mode, center, sim, gsim)]
            res.append((np.mean([r["idf1"] for r in rs]), center, sim, gsim, rs))
        for mean, center, sim, gsim, rs in sorted(res, key=lambda x: -x[0])[:5]:
            per = ", ".join(f"{r['scenario']} {r['idf1']:.3f}" for r in rs)
            print(f"| {mode} | {center} | {sim} | {gsim or 'off'} | {mean:.4f} | "
                  f"{np.mean([r['idp'] for r in rs]):.4f} | {np.mean([r['idr'] for r in rs]):.4f} | {per} |")


if __name__ == "__main__":
    main()
