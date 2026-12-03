"""Stage 6: routes.csv, AI City file and cross-camera IDF1 for each matching mode; appends to RESULTS.md."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from collections import Counter

from mcvt.config import load_config, save_config
from mcvt.data.cityflow import read_gt, video_info
from mcvt.eval.mtmc import aic_array, evaluate_mtmc, multi_camera_ids, route_rows, write_aic, write_routes
from mcvt.match.matcher import MODES
from mcvt.match.scenario import load_scenario, mode_config, read_global_ids

log = logging.getLogger("evaluate")


def results_line(cfg, scenario, mode, cams, m) -> str:
    mc, t = mode_config(cfg["match"], mode), cfg["tracking"]
    conf = (f"min_track_len {t['min_track_len']}, min_sim {mc['min_sim'] if mode != 'timing' else '-'}, "
            f"use_sides {mc['use_sides'] if mode != 'appearance' else '-'}, "
            f"multi-cam preds only {cfg['eval']['pred_multi_cam_only']}")
    return (f"| {dt.date.today()} | {scenario} ({len(cams)} cams) | {mode} | {conf} | "
            f"{m['idf1']:.4f} | {m['idp']:.4f} | {m['idr']:.4f} |\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--mode", choices=[*MODES, "all"], default="all")
    ap.add_argument("--no-results", action="store_true", help="do not append to RESULTS.md")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    ecfg, out = cfg["eval"], cfg["paths"]["outputs"]
    cams, rows, tracks = load_scenario(cfg, args.scenario, args.cameras)
    gt = {c.name: read_gt(c.gt_path).astype(float) for c in cams}
    n_frames = {c.name: video_info(c.video)[1] for c in cams}

    lines = []
    for mode in (MODES if args.mode == "all" else [args.mode]):
        run = out / args.scenario / "matching" / mode
        gid = read_global_ids(run / "global_ids.csv")
        only = multi_camera_ids(gid) if ecfg["pred_multi_cam_only"] else None
        routes = route_rows(tracks, gid, only)
        write_routes(run / "routes.csv", routes)
        if mode == cfg["match"]["mode"]:
            write_routes(out / args.scenario / "routes.csv", routes)  # the configured mode's final route file
        boxes = aic_array(rows, gid, only)
        write_aic(run / "aic_submission.txt", boxes)
        m = evaluate_mtmc(gt, boxes, n_frames, ecfg["iou_thresh"], ecfg["box_scale"])
        sizes = Counter(gid[k] for k in gid if only is None or gid[k] in only)
        m.update({"pred_ids": len(sizes), "largest_id_tracks": max(sizes.values(), default=0)})
        (run / "mtmc_metrics.json").write_text(json.dumps(m, indent=2))
        save_config(cfg, run / "eval")
        log.info("%s: IDF1 %.4f IDP %.4f IDR %.4f, %d predicted ids (largest has %d tracks)",
                 mode, m["idf1"], m["idp"], m["idr"], m["pred_ids"], m["largest_id_tracks"])
        lines.append(results_line(cfg, args.scenario, mode, cams, m))

    if not args.no_results:
        path = cfg["paths"]["root"] / "RESULTS.md"
        text = path.read_text()
        header = "## Cross-camera IDF1 (all cameras together, gt vehicles in 2+ cameras)"
        if header not in text:
            lines.insert(0, f"\n{header}\n\n| date | scenario | mode | config | IDF1 | IDP | IDR |\n"
                            "|---|---|---|---|---|---|---|\n")
        with path.open("a") as f:
            f.writelines(lines)


if __name__ == "__main__":
    main()
