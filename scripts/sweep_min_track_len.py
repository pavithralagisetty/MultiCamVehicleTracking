"""Per-camera IDR / IDF1 for several min_track_len values (training scenarios only)."""

from __future__ import annotations

import argparse
import logging

import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.eval.single_cam import evaluate_camera, tracks_to_array
from mcvt.track.tracker import load_tracks

TEST_SCENARIOS = {"S02", "S05"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S04"])
    ap.add_argument("--lens", nargs="+", type=int, default=[1, 2, 3, 5, 7, 10])
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if TEST_SCENARIOS & set(args.scenarios):
        raise SystemExit("Thresholds are tuned on training scenarios only.")

    cfg = load_config(args.config)
    ecfg = cfg["eval"]
    res = {L: {"idr": [], "idf1": [], "idp": []} for L in args.lens}
    for scen in args.scenarios:
        for cam in list_cameras(cfg["paths"]["cityflow"], scen):
            gt = read_gt(cam.gt_path).astype(float)
            path = cfg["paths"]["outputs"] / scen / cam.name / "tracks.csv"
            for L in args.lens:
                tcfg = {**cfg["tracking"], "min_track_len": L}
                m = evaluate_camera(gt, tracks_to_array(load_tracks(path, tcfg)),
                                    ecfg["iou_thresh"], ecfg["box_scale"])
                for k in res[L]:
                    res[L][k].append(m[k])

    n = len(res[args.lens[0]]["idr"])
    print(f"{n} cameras from {' '.join(args.scenarios)} (mean over cameras)")
    print("| min_track_len | IDR | IDF1 | IDP |\n|---|---|---|---|")
    for L in args.lens:
        print(f"| {L} | {np.mean(res[L]['idr']):.4f} | {np.mean(res[L]['idf1']):.4f} | {np.mean(res[L]['idp']):.4f} |")


if __name__ == "__main__":
    main()
