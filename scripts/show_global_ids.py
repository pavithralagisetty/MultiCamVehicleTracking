"""Screenshots of single global IDs: one tile per camera the vehicle was matched in.

Each tile is the frame from the middle of that track, with the vehicle's box highlighted and a
zoomed crop; every other vehicle in the frame shows its own global ID (colored if matched across
cameras, grey if seen in one camera only). If gt exists, each tile also shows the gt vehicle the track overlaps (display only)
so right and wrong matches are both visible.
"""

from __future__ import annotations

import argparse
from collections import defaultdict

import cv2
import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.eval.mtmc import multi_camera_ids
from mcvt.eval.single_cam import track_gt_ids
from mcvt.match.scenario import read_global_ids
from mcvt.track.tracker import id_color, load_tracks

TW, TH = 640, 360


def read_frame(video, frame: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame - 1)
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise IOError(f"cannot read frame {frame} of {video}")
    return img


def put_label(img: np.ndarray, text: str, x: int, y: int, color, scale: float, thick: int) -> None:
    """Text on a dark background just above (x, y)."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
    y = max(y, th + 6)
    cv2.rectangle(img, (x, y - th - 6), (x + tw + 6, y), (0, 0, 0), -1)
    cv2.putText(img, text, (x + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick)


def tile(img: np.ndarray, r: dict, color, title: str, caption: str, others: list[tuple[dict, str, tuple]],
         gid_text: str) -> np.ndarray:
    """others: (row, label, color) for the other vehicles in the same frame."""
    x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
    crop = img[max(y, 0):y + h, max(x, 0):x + w].copy()
    out = (img * 0.55).astype(np.uint8)
    for o, text, col in others:
        ox, oy, ow, oh = int(o["x"]), int(o["y"]), int(o["w"]), int(o["h"])
        cv2.rectangle(out, (ox, oy), (ox + ow, oy + oh), col, 2)
        put_label(out, text, ox, oy - 2, col, 0.9, 2)
    out[max(y, 0):y + h, max(x, 0):x + w] = crop
    cv2.rectangle(out, (x, y), (x + w, y + h), color, 6)
    put_label(out, gid_text, x, y - 4, color, 1.6, 4)
    out = cv2.resize(out, (TW, TH))
    s = 150 / max(crop.shape[:2])
    z = cv2.resize(crop, (max(int(crop.shape[1] * s), 1), max(int(crop.shape[0] * s), 1)))
    zh, zw = z.shape[:2]
    out[TH - zh - 30:TH - 30, TW - zw - 6:TW - 6] = z
    cv2.rectangle(out, (TW - zw - 8, TH - zh - 32), (TW - 5, TH - 29), color, 3)
    cv2.rectangle(out, (0, 0), (TW, 30), (0, 0, 0), -1)
    cv2.putText(out, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.rectangle(out, (0, TH - 28), (TW, TH), (0, 0, 0), -1)
    cv2.putText(out, caption, (8, TH - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*")
    ap.add_argument("--mode", default="both")
    ap.add_argument("--n", type=int, default=6, help="global ids to show")
    ap.add_argument("--min-cams", type=int, default=3)
    ap.add_argument("--filter", choices=["all", "right", "wrong"], default="all",
                    help="needs gt: right = every track overlaps the same gt vehicle")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out = cfg["paths"]["outputs"]
    cams = {c.name: c for c in list_cameras(cfg["paths"]["cityflow"], args.scenario)}
    if args.cameras:
        cams = {k: c for k, c in cams.items() if k in args.cameras}
    gid = read_global_ids(out / args.scenario / "matching" / args.mode / "global_ids.csv")
    rows = {c: load_tracks(out / args.scenario / c / "tracks.csv", cfg["tracking"]) for c in cams}
    by_track = {c: defaultdict(list) for c in cams}
    frames = {c: defaultdict(list) for c in cams}
    for c, rs in rows.items():
        for r in rs:
            by_track[c][r["track_id"]].append(r)
            frames[c][r["frame"]].append(r)
    multi = multi_camera_ids(gid)
    gt_lab = {c: track_gt_ids(read_gt(cams[c].gt_path).astype(float), rows[c]) for c in cams if cams[c].gt_path.exists()}

    groups = defaultdict(list)
    for (c, t), g in gid.items():
        if c in cams and t in by_track[c]:
            groups[g].append((c, t))
    # one track per camera (the longest), groups seen in the most cameras, spread over the video
    cand = []
    for g, members in groups.items():
        per_cam = {}
        for c, t in members:
            if c not in per_cam or len(by_track[c][t]) > len(by_track[c][per_cam[c]]):
                per_cam[c] = t
        if len(per_cam) >= args.min_cams:
            cand.append((g, sorted(per_cam.items())))
    def is_right(per_cam) -> bool:
        labs = [gt_lab[c][t] for c, t in per_cam]
        return labs[0] >= 0 and len(set(labs)) == 1

    if args.filter != "all":
        if len(gt_lab) < len(cams):
            raise SystemExit("--filter needs gt for every camera")
        n_right = sum(is_right(pc) for _, pc in cand)
        print(f"{n_right} of {len(cand)} groups are fully right")
        cand = [x for x in cand if is_right(x[1]) == (args.filter == "right")]
    cand.sort(key=lambda x: (-len(x[1]), x[0]))
    pick = [cand[i] for i in np.linspace(0, len(cand) - 1, min(args.n, len(cand))).round().astype(int)] if cand else []

    dest = out / "figures" / "global_ids" / f"{args.scenario}_{args.mode}" / args.filter
    dest.mkdir(parents=True, exist_ok=True)
    print(f"{len(cand)} global ids span >= {args.min_cams} cameras; saving {len(pick)}")
    for g, per_cam in pick:
        tiles, labels = [], []
        for c, t in per_cam:
            rs = sorted(by_track[c][t], key=lambda r: r["frame"])
            r = rs[len(rs) // 2]
            lab = gt_lab.get(c, {}).get(t)
            labels.append(lab)
            cap = f"track {t}, {rs[0]['time_s']:.0f}-{rs[-1]['time_s']:.0f}s" + (f", gt {lab}" if lab is not None else "")
            others = []
            for o in frames[c].get(r["frame"], []):
                if o["track_id"] == t:
                    continue
                og = gid.get((c, o["track_id"]))
                others.append((o, f"G{og}", id_color(og) if og in multi else (170, 170, 170)))
            tiles.append(tile(read_frame(cams[c].video, r["frame"]), r, id_color(g), f"G{g}  {c}  t={r['time_s']:.1f}s",
                              cap, others, f"G{g}"))
        while len(tiles) % 2:
            tiles.append(np.zeros_like(tiles[0]))
        grid = np.vstack([np.hstack(tiles[i:i + 2]) for i in range(0, len(tiles), 2)])
        known = [l for l in labels if l is not None and l >= 0]
        verdict = ""
        if labels and labels[0] is not None:
            top = max(set(known), key=known.count) if known else -1
            verdict = f"gt agrees on {known.count(top) if known else 0} of {len(labels)} tracks"
        p = dest / f"G{g}.jpg"
        cv2.imwrite(str(p), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(f"G{g}: {', '.join(f'{c} t{t}' for c, t in per_cam)}  {verdict}  -> {p.name}")


if __name__ == "__main__":
    main()
