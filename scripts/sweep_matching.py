"""Tune matching thresholds per mode by cross-camera IDF1 on training scenarios only.

Note: travel time windows are learned from the same training gt, so timing looks better here
than it will on a test scenario; this only picks thresholds, it is not a result.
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
from mcvt.match.matcher import MODES
from mcvt.match.scenario import load_scenario, run_matching
from mcvt.timing.links import load_links

TEST_SCENARIOS = {"S02", "S05"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S04"])
    ap.add_argument("--lens", nargs="+", type=int, default=[3, 5, 7, 10])
    ap.add_argument("--sims", nargs="+", type=float, default=[0.5, 0.6, 0.7, 0.8])
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if TEST_SCENARIOS & set(args.scenarios):
        raise SystemExit("Thresholds are tuned on training scenarios only.")

    cfg = load_config(args.config)
    ecfg = cfg["eval"]
    links = load_links(cfg["paths"]["outputs"] / "camera_links.json", cfg["links"])
    grid = {"appearance": [{"min_sim": s} for s in args.sims],
            "timing": [{"use_sides": u} for u in (True, False)],
            "both": [{"min_sim": s, "use_sides": u} for s, u in itertools.product(args.sims, (True, False))]}
    out_rows = []
    for scen in args.scenarios:
        data = {L: load_scenario(cfg, scen, tcfg={**cfg["tracking"], "min_track_len": L}) for L in args.lens}
        cams = data[args.lens[0]][0]
        gt = {c.name: read_gt(c.gt_path).astype(float) for c in cams}
        n_frames = {c.name: video_info(c.video)[1] for c in cams}
        for L, (_, rows, tracks) in data.items():
            for mode in MODES:
                for over in grid[mode]:
                    mcfg = {**cfg["match"], **over, "per_mode": {}}
                    _, gid, _ = run_matching(tracks, links, mcfg, mode)
                    only = multi_camera_ids(gid) if ecfg["pred_multi_cam_only"] else None
                    m = evaluate_mtmc(gt, aic_array(rows, gid, only), n_frames, ecfg["iou_thresh"], ecfg["box_scale"])
                    out_rows.append({"scenario": scen, "mode": mode, "min_track_len": L,
                                     "min_sim": over.get("min_sim", "-"), "use_sides": over.get("use_sides", "-"),
                                     "idf1": m["idf1"], "idp": m["idp"], "idr": m["idr"]})
                    print(scen, mode, L, over, f"IDF1 {m['idf1']:.4f}", flush=True)

    path = cfg["paths"]["outputs"] / "sweep_matching.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nmean IDF1 over {' '.join(args.scenarios)}; best per mode:")
    keyf = lambda r: (r["mode"], r["min_track_len"], r["min_sim"], r["use_sides"])
    groups: dict[tuple, list[dict]] = {}
    for r in out_rows:
        groups.setdefault(keyf(r), []).append(r)
    for mode in MODES:
        best = sorted(((np.mean([r["idf1"] for r in rs]), k, rs) for k, rs in groups.items() if k[0] == mode),
                      key=lambda x: -x[0])[:3]
        for mean, k, rs in best:
            per = ", ".join(f"{r['scenario']} {r['idf1']:.3f}" for r in rs)
            print(f"| {mode} | len {k[1]} | min_sim {k[2]} | sides {k[3]} | mean IDF1 {mean:.4f} | {per} |")


if __name__ == "__main__":
    main()
