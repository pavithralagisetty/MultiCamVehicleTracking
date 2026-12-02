"""Stage 1: track vehicles inside each camera of a scenario and write tracks.csv per camera."""

from __future__ import annotations

import argparse
import logging
import time

from mcvt.config import load_config, save_config, set_seed
from mcvt.data.cityflow import list_cameras, read_roi, video_info
from mcvt.track.tracker import draw_debug_frames, filter_tracks, track_video, write_tracks

log = logging.getLogger("run_tracking")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*", help="only these cameras (default: all)")
    ap.add_argument("--max-frames", type=int, help="stop after this many frames (quick runs)")
    ap.add_argument("--skip-existing", action="store_true", help="skip cameras that already have tracks.csv")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    tcfg = cfg["tracking"]
    max_frames = args.max_frames or tcfg.get("max_frames")

    from ultralytics import YOLO
    model = YOLO(str(cfg["paths"]["yolo_weights"]))

    out_root = cfg["paths"]["outputs"] / args.scenario
    cams = list_cameras(cfg["paths"]["cityflow"], args.scenario)
    if args.cameras:
        cams = [c for c in cams if c.name in args.cameras]

    for cam in cams:
        if args.skip_existing and (out_root / cam.name / "tracks.csv").exists():
            log.info("%s: tracks.csv exists, skipping", cam.name)
            continue
        fps, n = video_info(cam.video)
        roi = read_roi(cam.roi_path) if tcfg["use_roi"] else None
        t0 = time.time()
        rows = track_video(cam.video, cam.name, fps, cam.offset_s, roi, model, tcfg,
                           cfg["device"], max_frames)
        frames_done = min(n, max_frames) if max_frames else n
        dt = time.time() - t0

        # tracks.csv holds every track; length/static filters run in load_tracks.
        out_dir = out_root / cam.name
        write_tracks(rows, out_dir / "tracks.csv")
        save_config(cfg, out_dir)
        kept = filter_tracks(rows, tcfg["min_track_len"], tcfg["drop_static"], tcfg["min_displacement_px"])
        log.info("%s: %d frames in %.0fs (%.1f fps), %d tracks written, %d pass current filters, %d boxes",
                 cam.name, frames_done, dt, frames_done / dt, len({r["track_id"] for r in rows}),
                 len({r["track_id"] for r in kept}), len(rows))

        every = tcfg["debug_every"]
        if every:
            dbg = cfg["paths"]["outputs"] / "debug" / "tracking" / args.scenario / cam.name
            draw_debug_frames(cam.video, kept, list(range(every, frames_done + 1, every)), dbg, roi)
            log.info("%s: debug frames in %s", cam.name, dbg)


if __name__ == "__main__":
    main()
