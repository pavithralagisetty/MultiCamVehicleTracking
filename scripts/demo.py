"""Demo: run the trained models on a short traffic video (or a folder of vehicle images).

Video mode (detection + tracking + re-ID):
    python scripts/demo.py --video path/to/traffic.mp4 --weights model.pt --frames 60
  1. YOLO11m + ByteTrack track vehicles in the first --frames frames; a few frames are saved with
     boxes and track IDs (frames/).
  2. For the longest tracks, two crops far apart in time are cut out (crops/), embedded with the
     trained re-ID model, and compared: a similarity matrix is saved (reid_similarity.png) and the
     share of crops whose most similar other crop is the same vehicle is printed.

Multi-camera mode (the full pipeline on 2+ cameras that run at the same time):
    python scripts/demo.py --videos cam1.mp4 cam2.mp4 --weights model.pt --frames 300
  Tracks vehicles in each video, embeds every track, matches tracks across cameras and gives matched
  tracks one global ID. If outputs/camera_links.json (learned from training labels) covers these cameras,
  the travel-time rule is used together with appearance (mode "both"); otherwise appearance only. One
  image per global ID is saved (multicam/G<id>.jpg), showing the vehicle in every camera side by side.
  CityFlow videos named <camera>/vdo.avi are recognised by camera name (e.g. c033).

Image mode (re-ID only):
    python scripts/demo.py --images path/to/crops/ --weights model.pt
  Embeds every image in the folder and saves the similarity matrix. Name files <vehicle>_<anything>.jpg
  (for example the crops/ folder written by video mode) to also get the same-vehicle score.

Any traffic video works; no dataset folder layout is needed. YOLO weights are downloaded by
ultralytics on first use if not found locally.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mcvt.config import load_config, set_seed
from mcvt.demo import auto_device, camera_name, nearest_match_accuracy, pick_crop_rows
from mcvt.eval.mtmc import multi_camera_ids
from mcvt.match.matcher import MODES, track_infos
from mcvt.match.scenario import run_matching
from mcvt.reid.embed import crop, embed_batch, embed_tracks
from mcvt.reid.evaluate import load_model
from mcvt.reid.model import build_transforms
from mcvt.timing.links import load_links, pair_key
from mcvt.track.tracker import draw_debug_frames, filter_tracks, track_video

log = logging.getLogger("demo")
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def read_frames(video: Path, frames: set[int]) -> dict[int, np.ndarray]:
    """BGR images of the requested (1-based) frame numbers."""
    cap, out, f = cv2.VideoCapture(str(video)), {}, 0
    while len(out) < len(frames):
        ok, img = cap.read()
        if not ok:
            break
        f += 1
        if f in frames:
            out[f] = img
    cap.release()
    return out


def similarity_figure(crops_rgb: list[np.ndarray], names: list[str], sim: np.ndarray, path: Path) -> None:
    """Thumbnails on top, similarity matrix below (same index order)."""
    n = len(crops_rgb)
    fig = plt.figure(figsize=(max(6, 0.75 * n + 2), max(6.5, 0.75 * n + 3)))
    for i, c in enumerate(crops_rgb):
        ax = fig.add_axes([0.12 + 0.8 * i / n, 0.80, 0.8 / n * 0.95, 0.15])
        ax.imshow(cv2.resize(c, (96, 96)))
        ax.set_title(str(i), fontsize=8)
        ax.axis("off")
    ax = fig.add_axes([0.12, 0.06, 0.8, 0.68])
    im = ax.imshow(sim, vmin=-0.2, vmax=1.0, cmap="viridis")
    ax.set_xticks(range(n), [str(i) for i in range(n)], fontsize=8)
    ax.set_yticks(range(n), [f"{i} {names[i]}" for i in range(n)], fontsize=7)
    if n <= 16:
        for i in range(n):
            for j in range(n):
                ax.text(j, i, f"{sim[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="black" if sim[i, j] > 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.04, label="cosine similarity")
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_reid(crops_rgb: list[np.ndarray], names: list[str], labels: list[int] | None, cfg: dict,
             weights: Path, device: str, out: Path) -> None:
    import torch

    model = load_model(weights, torch.device(device))
    tf = build_transforms(tuple(cfg["reid"]["image_size"]), train=False)
    with torch.no_grad():
        emb = embed_batch(model, crops_rgb, tf, torch.device(device))
    sim = emb @ emb.T
    similarity_figure(crops_rgb, names, sim, out / "reid_similarity.png")
    print(f"\nre-ID: {len(crops_rgb)} crops, {emb.shape[1]}-d embeddings -> {out / 'reid_similarity.png'}")
    if labels is None:
        return
    acc, nearest = nearest_match_accuracy(sim, labels)
    same = [sim[i, j] for i in range(len(labels)) for j in range(len(labels)) if i != j and labels[i] == labels[j]]
    diff = [sim[i, j] for i in range(len(labels)) for j in range(len(labels)) if labels[i] != labels[j]]
    for i, j in enumerate(nearest):
        mark = "same vehicle" if labels[i] == labels[j] else "DIFFERENT vehicle"
        print(f"  crop {i:2d} ({names[i]}): nearest is crop {j:2d} ({names[j]}), sim {sim[i, j]:.2f}  {mark}")
    print(f"mean similarity, same vehicle: {np.mean(same):.2f}; different vehicles: {np.mean(diff):.2f}")
    print(f"nearest other crop is the same vehicle for {acc:.0%} of crops")


def video_mode(args, cfg: dict, device: str, out: Path) -> None:
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {args.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    tcfg = cfg["tracking"]
    yolo = args.yolo or (str(cfg["paths"]["yolo_weights"]) if cfg["paths"]["yolo_weights"].exists() else "yolo11m.pt")
    print(f"tracking {args.frames} frames of {args.video} ({w}x{h}, {fps:.1f} fps) on {device} ...")
    rows = track_video(args.video, "demo", fps, 0.0, None, YOLO(yolo), tcfg, device, args.frames)
    rows = filter_tracks(rows, tcfg["min_track_len"], tcfg["drop_static"], tcfg["min_displacement_px"])
    n_tracks = len({r["track_id"] for r in rows})
    print(f"{n_tracks} vehicle tracks, {len(rows)} boxes")
    if not rows:
        raise SystemExit("No vehicles tracked; try a longer clip (--frames) or another video.")

    last = max(r["frame"] for r in rows)
    shown = sorted({max(1, last // 3), max(1, 2 * last // 3), last})
    saved = draw_debug_frames(args.video, rows, shown, out / "frames")
    print(f"saved {len(saved)} frames with boxes and track IDs -> {out / 'frames'}")

    picks = pick_crop_rows(rows, args.n_tracks, w, h)
    if len(picks) < 2:
        print("fewer than 2 tracks with two large crops; skipping re-ID (try more --frames)")
        return
    imgs = read_frames(args.video, {r["frame"] for _, a, b in picks for r in (a, b)})
    crops_rgb, names, labels = [], [], []
    (out / "crops").mkdir(exist_ok=True)
    for tid, a, b in picks:
        for tag, r in (("early", a), ("late", b)):
            c = crop(imgs[r["frame"]], r)
            crops_rgb.append(c)
            names.append(f"track {tid} f{r['frame']}")
            labels.append(tid)
            cv2.imwrite(str(out / "crops" / f"{tid}_{tag}_f{r['frame']}.jpg"), cv2.cvtColor(c, cv2.COLOR_RGB2BGR))
    run_reid(crops_rgb, names, labels, cfg, args.weights, device, out)


def video_info(video: Path) -> tuple[float, int, int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, w, h


def global_id_tile(img: np.ndarray, rows_now: list[dict], key_tid: int, g: int, gid: dict, cam: str,
                   t: float, width: int = 640) -> np.ndarray:
    """One camera frame: the vehicle of global id g highlighted with a large label, every other vehicle
    labelled with its own global id (thin, grey if it is seen in one camera only)."""
    img = img.copy()
    for r in rows_now:
        x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
        other = gid.get((cam, r["track_id"]))
        if r["track_id"] == key_tid:
            continue
        cv2.rectangle(img, (x, y), (x + w, y + h), (160, 160, 160), 2)
        cv2.putText(img, f"G{other}", (x, max(y - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 2)
    r = next(r for r in rows_now if r["track_id"] == key_tid)
    x, y, w, h = int(r["x"]), int(r["y"]), int(r["w"]), int(r["h"])
    col = (0, 230, 255)  # highlighted vehicle: bright yellow (BGR)
    H, W = img.shape[:2]
    pad = int(0.15 * max(w, h))
    zoom = img[max(y - pad, 0):min(y + h + pad, H), max(x - pad, 0):min(x + w + pad, W)].copy()
    cv2.rectangle(img, (x, y), (x + w, y + h), col, 6)
    cv2.putText(img, f"G{g}", (x, max(y - 12, 40)), cv2.FONT_HERSHEY_SIMPLEX, 1.6, col, 4)
    img = cv2.resize(img, (width, int(img.shape[0] * width / img.shape[1])))
    zh = img.shape[0] * 2 // 5  # zoomed crop of the vehicle in the bottom-right corner
    zw = max(1, int(zoom.shape[1] * zh / max(zoom.shape[0], 1)))
    zw = min(zw, width // 2)
    zoom = cv2.copyMakeBorder(cv2.resize(zoom, (zw - 6, zh - 6)), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=col)
    img[-zh:, -zw:] = zoom
    bar = np.zeros((36, width, 3), np.uint8)
    cv2.putText(bar, f"G{g}  {cam}  t={t:.1f}s  track {key_tid}", (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                (255, 255, 255), 2)
    return np.vstack([bar, img])


def multicam_mode(args, cfg: dict, device: str, out: Path) -> None:
    import torch
    from ultralytics import YOLO

    tcfg, ecfg = cfg["tracking"], cfg["embed"]
    offsets = args.offsets or [0.0] * len(args.videos)
    if len(offsets) != len(args.videos):
        raise SystemExit("--offsets needs one value per video")
    yolo = YOLO(args.yolo or (str(cfg["paths"]["yolo_weights"]) if cfg["paths"]["yolo_weights"].exists()
                              else "yolo11m.pt"))
    model = load_model(args.weights, torch.device(device))
    tf = build_transforms(tuple(cfg["reid"]["image_size"]), train=False)

    cams, rows_by_cam, tracks, videos = [], {}, {}, {}
    for video, off in zip(args.videos, offsets):
        cam = camera_name(video, set(cams))
        cams.append(cam)
        videos[cam] = video
        fps, w, h = video_info(video)
        print(f"{cam}: tracking {args.frames} frames ({w}x{h}, {fps:.1f} fps) on {device} ...", flush=True)
        t0 = time.time()
        rows = track_video(video, cam, fps, off, None, yolo, tcfg, device, args.frames)
        t1 = time.time()
        rows = filter_tracks(rows, tcfg["min_track_len"], tcfg["drop_static"], tcfg["min_displacement_px"])
        with torch.no_grad():
            emb = embed_tracks(video, rows, model, tf, torch.device(device), ecfg)
        tracks[cam] = track_infos(rows, dict(zip(emb["track_ids"].tolist(), emb["emb"])), w, h)
        rows_by_cam[cam] = rows
        print(f"{cam}: {len(tracks[cam])} vehicle tracks embedded "
              f"(tracking {t1 - t0:.0f}s, re-ID {time.time() - t1:.0f}s)")

    links_path = cfg["paths"]["outputs"] / "camera_links.json"
    links = load_links(links_path, cfg["links"]) if links_path.exists() else {}
    connected = [f"{a}-{b}" for i, a in enumerate(cams) for b in cams[i + 1:]
                 if any(links.get(pair_key(x, y), {}).get("connected") for x, y in ((a, b), (b, a)))]
    mode = args.mode or ("both" if connected else "appearance")
    if mode != "appearance" and not connected:
        raise SystemExit(f"mode {mode} needs learned travel-time links for these cameras; none in {links_path}")
    print(f"\nmatching mode: {mode}" + (f" (travel-time links for {', '.join(connected)})" if connected
                                          else " (no travel-time links for these cameras)"))
    matches, gid, _ = run_matching(tracks, links, cfg["match"], mode)
    multi = sorted(multi_camera_ids(gid))
    print(f"{len(matches)} cross-camera matches -> {len(multi)} vehicles seen in 2+ cameras")
    for m in sorted(matches, key=lambda m: -m["score"]):
        g = gid[(m["cam_a"], m["track_a"])]
        print(f"  G{g:<4d} {m['cam_a']} track {m['track_a']:<5d} <-> {m['cam_b']} track {m['track_b']:<5d} "
              f"appearance sim {m['sim']:.2f}, gap {m['gap_s']:+.1f}s")

    show = multi[:args.n_show]
    if not show:
        return
    info = {(t.camera, t.track_id): t for ts in tracks.values() for t in ts}
    wanted: dict[str, dict[int, list[tuple[int, int]]]] = {c: {} for c in cams}  # cam -> frame -> [(g, tid)]
    for (cam, tid), g in gid.items():
        if g in show:
            rs = sorted((r for r in rows_by_cam[cam] if r["track_id"] == tid), key=lambda r: r["frame"])
            big = max(rs[len(rs) // 4: 3 * len(rs) // 4 + 1] or rs, key=lambda r: r["w"] * r["h"])
            wanted[cam].setdefault(big["frame"], []).append((g, tid))
    tiles: dict[int, list[tuple[float, np.ndarray]]] = {g: [] for g in show}
    for cam in cams:
        by_frame = {}
        for r in rows_by_cam[cam]:
            by_frame.setdefault(r["frame"], []).append(r)
        for f, img in read_frames(videos[cam], set(wanted[cam])).items():
            for g, tid in wanted[cam][f]:
                t = by_frame[f][0]["time_s"]
                tiles[g].append((info[(cam, tid)].first_t, global_id_tile(img, by_frame[f], tid, g, gid, cam, t)))
    (out / "multicam").mkdir(exist_ok=True)
    for g, ts in tiles.items():
        ts = [im for _, im in sorted(ts, key=lambda x: x[0])]
        hmax = max(im.shape[0] for im in ts)
        ts = [np.vstack([im, np.zeros((hmax - im.shape[0], im.shape[1], 3), np.uint8)]) for im in ts]
        cv2.imwrite(str(out / "multicam" / f"G{g}.jpg"), np.hstack(ts))
    print(f"saved {len(tiles)} images (one per vehicle, every camera side by side) -> {out / 'multicam'}")


def image_mode(args, cfg: dict, device: str, out: Path) -> None:
    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in IMAGE_EXT)
    if len(paths) < 2:
        raise SystemExit(f"Need at least 2 images in {args.images}")
    crops_rgb = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
    names = [p.stem for p in paths]
    prefixes = [p.stem.split("_")[0] for p in paths]
    labels = None
    if all("_" in p.stem for p in paths) and len(set(prefixes)) < len(prefixes):
        ids = {k: i for i, k in enumerate(dict.fromkeys(prefixes))}
        labels = [ids[k] for k in prefixes]
    run_reid(crops_rgb, names, labels, cfg, args.weights, device, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--video", type=Path, help="a traffic video (any format OpenCV reads)")
    src.add_argument("--images", type=Path, help="a folder of vehicle crops")
    src.add_argument("--videos", type=Path, nargs="+", help="2+ videos from cameras running at the same time")
    ap.add_argument("--weights", type=Path, default=None,
                    help="trained re-ID model.pt (default: outputs/reid/<embed.run>/model.pt)")
    ap.add_argument("--yolo", default=None, help="YOLO weights (default: config path, else yolo11m.pt download)")
    ap.add_argument("--frames", type=int, default=60, help="video frames to process")
    ap.add_argument("--n-tracks", type=int, default=6, help="tracks to compare in the re-ID step")
    ap.add_argument("--mode", choices=MODES, default=None,
                    help="multi-camera matching mode (default: both if travel-time links exist, else appearance)")
    ap.add_argument("--offsets", type=float, nargs="+", default=None,
                    help="multi-camera: start time of each video on a shared clock, in seconds (default 0)")
    ap.add_argument("--n-show", type=int, default=8, help="multi-camera: global IDs to save images for")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--out", type=Path, default=Path("outputs/demo"))
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    args.weights = args.weights or cfg["paths"]["outputs"] / "reid" / cfg["embed"]["run"] / "model.pt"
    if not args.weights.exists():
        raise SystemExit(f"Re-ID weights not found at {args.weights}; download model.pt (see README) "
                         "and pass --weights")
    device = auto_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.video:
        video_mode(args, cfg, device, args.out)
    elif args.videos:
        if len(args.videos) < 2:
            raise SystemExit("--videos needs at least 2 videos")
        multicam_mode(args, cfg, device, args.out)
    else:
        image_mode(args, cfg, device, args.out)
    print(f"\nall outputs in {args.out}")


if __name__ == "__main__":
    main()
