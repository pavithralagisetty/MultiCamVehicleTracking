"""Print a table of cameras for a CityFlow scenario: fps, offset, frame counts, gt and roi."""

from __future__ import annotations

import argparse
import logging

import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt, read_roi, video_info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", default="S01")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    cams = list_cameras(cfg["paths"]["cityflow"], args.scenario)

    header = f"{'camera':7} {'split':10} {'fps':>6} {'offset_s':>9} {'frames':>7} {'dur_s':>7} " \
             f"{'gt_ids':>7} {'gt_boxes':>9} {'gt_frames':>11} {'roi':>11}"
    print(header)
    print("-" * len(header))
    for cam in cams:
        fps, n = video_info(cam.video)
        gt = read_gt(cam.gt_path) if cam.gt_path.exists() else np.zeros((0, 6), int)
        roi = read_roi(cam.roi_path)
        roi_s = f"{roi.shape[1]}x{roi.shape[0]}" if roi is not None else "none"
        gt_frames = f"{gt[:, 0].min()}-{gt[:, 0].max()}" if len(gt) else "-"
        print(f"{cam.name:7} {cam.split:10} {fps:6.2f} {cam.offset_s:9.3f} {n:7d} {n / fps:7.1f} "
              f"{len(np.unique(gt[:, 1])):7d} {len(gt):9d} {gt_frames:>11} {roi_s:>11}")


if __name__ == "__main__":
    main()
