"""Per-camera tracking evaluation (IDF1, IDP, IDR, ...) of tracks.csv against gt.txt.

Writes outputs/<scenario>/single_cam_eval.csv and appends a table to RESULTS.md.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import logging
from pathlib import Path

import numpy as np

from mcvt.config import load_config, save_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.eval.single_cam import evaluate_camera, iou_distance, tracks_to_array
from mcvt.track.tracker import load_tracks

log = logging.getLogger("eval_single_cam")


def gt_overlapping_ids(gt: np.ndarray, pred: np.ndarray, iou: float) -> set[int]:
    """Track ids with at least one box overlapping a gt box (diagnostic only)."""
    ids = set()
    gt_by_frame = {f: gt[gt[:, 0] == f, 2:6] for f in np.unique(gt[:, 0])}
    for r in pred:
        g = gt_by_frame.get(r[0])
        if g is not None and np.any(~np.isnan(iou_distance(g, r[2:6][None], iou))):
            ids.add(int(r[1]))
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--no-results", action="store_true", help="do not append to RESULTS.md")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    ecfg = cfg["eval"]
    out_root = cfg["paths"]["outputs"] / args.scenario
    cams = list_cameras(cfg["paths"]["cityflow"], args.scenario)
    if args.cameras:
        cams = [c for c in cams if c.name in args.cameras]

    rows = []
    for cam in cams:
        tracks_path = out_root / cam.name / "tracks.csv"
        if not tracks_path.exists():
            log.warning("%s: no tracks.csv, skipping", cam.name)
            continue
        gt = read_gt(cam.gt_path).astype(float)
        pred = tracks_to_array(load_tracks(tracks_path, cfg["tracking"]))
        m = evaluate_camera(gt, pred, ecfg["iou_thresh"], ecfg["box_scale"])
        lab = gt_overlapping_ids(gt, pred, ecfg["iou_thresh"])
        m_lab = evaluate_camera(gt, pred[np.isin(pred[:, 1], list(lab))], ecfg["iou_thresh"], ecfg["box_scale"])
        rows.append({
            "camera": cam.name, "gt_ids": len(np.unique(gt[:, 1])), "pred_tracks": len(np.unique(pred[:, 1])),
            "idf1": m["idf1"], "idp": m["idp"], "idr": m["idr"], "mota": m["mota"],
            "switches": int(m["num_switches"]), "idf1_gt_overlap_only": m_lab["idf1"],
        })
        log.info("%s: IDF1 %.3f IDP %.3f IDR %.3f", cam.name, m["idf1"], m["idp"], m["idr"])

    out_csv = out_root / "single_cam_eval.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_config(cfg, out_root)

    t = cfg["tracking"]
    lines = [
        f"\n## Single-camera tracking, {args.scenario} ({dt.date.today()})\n",
        f"Tracking: YOLO `{Path(cfg['paths']['yolo_weights']).name}`, imgsz {t['imgsz']}, det_conf {t['det_conf']}, "
        f"agnostic_nms {t['agnostic_nms']}, box_source {t['box_source']}, ROI {t['use_roi']}, "
        f"min_track_len {t['min_track_len']}, drop_static {t['drop_static']}. "
        f"Eval: IoU {ecfg['iou_thresh']}, box_scale {ecfg['box_scale']}.\n",
        "| camera | gt ids | our tracks | IDF1 | IDP | IDR | MOTA | ID switches | IDF1 gt-overlap only* |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['camera']} | {r['gt_ids']} | {r['pred_tracks']} | {r['idf1']:.3f} | {r['idp']:.3f} | "
                     f"{r['idr']:.3f} | {r['mota']:.3f} | {r['switches']} | {r['idf1_gt_overlap_only']:.3f} |")
    lines.append("\n\\* Diagnostic only, not a real score: drops our tracks that never overlap a gt box. "
                 "CityFlow MTMC gt labels only vehicles seen in 2+ cameras, so single-camera vehicles "
                 "count as false positives and pull IDP down.\n")
    text = "\n".join(lines)
    print(text)
    if not args.no_results:
        with (cfg["paths"]["root"] / "RESULTS.md").open("a") as f:
            f.write(text)


if __name__ == "__main__":
    main()
