"""Review video: the cameras of a scenario side by side, boxes labelled with their global ID.

A vehicle matched across cameras keeps the same color and G-number in every tile. Tracks that
stayed in one camera are drawn thin and grey.
"""

from __future__ import annotations

import argparse
import logging
from collections import defaultdict

import cv2
import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_roi, video_info
from mcvt.eval.mtmc import multi_camera_ids
from mcvt.match.scenario import read_global_ids
from mcvt.track.tracker import id_color, load_tracks

log = logging.getLogger("make_review_video")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--mode", default="both")
    ap.add_argument("--start-s", type=float, default=0.0, help="start time on the shared clock")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--tile-width", type=int, default=960)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    out = cfg["paths"]["outputs"]
    cams = list_cameras(cfg["paths"]["cityflow"], args.scenario)
    if args.cameras:
        cams = [c for c in cams if c.name in args.cameras]
    gid = read_global_ids(out / args.scenario / "matching" / args.mode / "global_ids.csv")
    multi = multi_camera_ids(gid)

    caps, boxes, fps_all = {}, {}, set()
    for cam in cams:
        fps, _ = video_info(cam.video)
        fps_all.add(fps)
        by_frame = defaultdict(list)
        for r in load_tracks(out / args.scenario / cam.name / "tracks.csv", cfg["tracking"]):
            by_frame[r["frame"]].append(r)
        boxes[cam.name] = by_frame
        cap = cv2.VideoCapture(str(cam.video))
        # first frame at or after start-s on the shared clock (frame = (t - offset) * fps)
        first = max(1, int(np.ceil((args.start_s - cam.offset_s) * fps)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, first - 1)
        caps[cam.name] = (cap, first, cam.offset_s)
    fps = min(fps_all)
    tw, th = args.tile_width, args.tile_width * 9 // 16
    cols = 2 if len(cams) > 1 else 1
    rows = int(np.ceil(len(cams) / cols))
    path = out / "debug" / "videos" / f"{args.scenario}_{args.mode}_{'_'.join(c.name for c in cams)}.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"avc1"), fps, (tw * cols, th * rows))

    for i in range(int(args.seconds * fps)):
        canvas = np.zeros((th * rows, tw * cols, 3), np.uint8)
        for k, cam in enumerate(cams):
            cap, first, offset = caps[cam.name]
            ok, img = cap.read()
            if not ok:
                continue
            frame = first + i
            for r in boxes[cam.name].get(frame, []):
                g = gid.get((cam.name, r["track_id"]))
                x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
                if g in multi:
                    col = id_color(g)
                    cv2.rectangle(img, (x, y), (x + w, y + h), col, 4)
                    cv2.putText(img, f"G{g}", (x, max(y - 8, 24)), cv2.FONT_HERSHEY_SIMPLEX, 1.3, col, 3)
                else:
                    cv2.rectangle(img, (x, y), (x + w, y + h), (150, 150, 150), 1)
            img = cv2.resize(img, (tw, th))
            cv2.rectangle(img, (0, 0), (tw, 34), (0, 0, 0), -1)
            cv2.putText(img, f"{cam.name}  t={frame / fps + offset:6.1f}s  frame {frame}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            r0, c0 = divmod(k, cols)
            canvas[r0 * th:(r0 + 1) * th, c0 * tw:(c0 + 1) * tw] = img
        vw.write(canvas)
    vw.release()
    for cap, _, _ in caps.values():
        cap.release()
    log.info("saved %s (%.0f s, mode %s)", path, args.seconds, args.mode)


if __name__ == "__main__":
    main()
