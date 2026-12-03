"""Tune the parked-car filter (tracking.drop_static / min_displacement_px) by cross-camera IDF1
on training scenarios only. Each mode keeps its tuned matching settings from the config.

Note: travel time windows are learned from the same training gt, so this picks a threshold,
it is not a result.
"""

from __future__ import annotations

import argparse
import csv
import logging

import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import read_gt, video_info
from mcvt.eval.mtmc import aic_array, evaluate_mtmc, multi_camera_ids
from mcvt.match.matcher import MODES
from mcvt.match.scenario import load_scenario, mode_config, run_matching
from mcvt.timing.links import load_links

TEST_SCENARIOS = {"S02", "S05"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S04"])
    ap.add_argument("--pxs", nargs="+", type=float, default=[0, 25, 50, 100, 150, 200],
                    help="min_displacement_px values; 0 means the filter is off")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if TEST_SCENARIOS & set(args.scenarios):
        raise SystemExit("Thresholds are tuned on training scenarios only.")

    cfg = load_config(args.config)
    ecfg = cfg["eval"]
    links = load_links(cfg["paths"]["outputs"] / "camera_links.json", cfg["links"])
    out_rows = []
    for scen in args.scenarios:
        cams = None
        for px in args.pxs:
            tcfg = {**cfg["tracking"], "drop_static": px > 0, "min_displacement_px": px}
            cams, rows, tracks = load_scenario(cfg, scen, tcfg=tcfg)
            if px == args.pxs[0]:
                gt = {c.name: read_gt(c.gt_path).astype(float) for c in cams}
                n_frames = {c.name: video_info(c.video)[1] for c in cams}
            n_tracks = sum(len(ts) for ts in tracks.values())
            for mode in MODES:
                mcfg = mode_config(cfg["match"], mode)
                _, gid, _ = run_matching(tracks, links, mcfg, mode)
                only = multi_camera_ids(gid) if ecfg["pred_multi_cam_only"] else None
                m = evaluate_mtmc(gt, aic_array(rows, gid, only), n_frames, ecfg["iou_thresh"], ecfg["box_scale"])
                out_rows.append({"scenario": scen, "mode": mode, "min_displacement_px": px, "tracks": n_tracks,
                                 "idf1": m["idf1"], "idp": m["idp"], "idr": m["idr"]})
                print(f"{scen} {mode:10s} px {px:5.0f} tracks {n_tracks:5d} "
                      f"IDF1 {m['idf1']:.4f} IDP {m['idp']:.4f} IDR {m['idr']:.4f}", flush=True)

    path = cfg["paths"]["outputs"] / "sweep_static.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nmean IDF1 over {' '.join(args.scenarios)}:")
    print("| mode | min_displacement_px | mean IDF1 | mean IDP | mean IDR | per scenario |")
    print("|---|---|---|---|---|---|")
    for mode in MODES:
        for px in args.pxs:
            rs = [r for r in out_rows if r["mode"] == mode and r["min_displacement_px"] == px]
            per = ", ".join(f"{r['scenario']} {r['idf1']:.3f}" for r in rs)
            print(f"| {mode} | {'off' if px == 0 else int(px)} | {np.mean([r['idf1'] for r in rs]):.4f} | "
                  f"{np.mean([r['idp'] for r in rs]):.4f} | {np.mean([r['idr'] for r in rs]):.4f} | {per} |")


if __name__ == "__main__":
    main()
