"""Stage 2: embed every track of a scenario with the trained re-ID model; write embeddings.npz per camera."""

from __future__ import annotations

import argparse
import logging
import time

import torch

from mcvt.config import load_config, save_config, set_seed
from mcvt.data.cityflow import list_cameras
from mcvt.reid.embed import embed_tracks, save_embeddings
from mcvt.reid.evaluate import load_model
from mcvt.reid.model import build_transforms
from mcvt.track.tracker import read_tracks

log = logging.getLogger("embed_tracks")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--cameras", nargs="*", help="only these cameras (default: all)")
    ap.add_argument("--skip-existing", action="store_true", help="skip cameras that already have embeddings.npz")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    ecfg = cfg["embed"]
    device = torch.device(cfg["device"])
    model = load_model(cfg["paths"]["outputs"] / "reid" / ecfg["run"] / "model.pt", device)
    tf = build_transforms(tuple(cfg["reid"]["image_size"]), train=False)

    out_root = cfg["paths"]["outputs"] / args.scenario
    cams = list_cameras(cfg["paths"]["cityflow"], args.scenario)
    if args.cameras:
        cams = [c for c in cams if c.name in args.cameras]
    for cam in cams:
        out_dir = out_root / cam.name
        if args.skip_existing and (out_dir / "embeddings.npz").exists():
            log.info("%s: embeddings.npz exists, skipping", cam.name)
            continue
        # Every track is embedded (no length filter), so min_track_len can change later without re-embedding.
        rows = read_tracks(out_dir / "tracks.csv")
        t0 = time.time()
        out = embed_tracks(cam.video, rows, model, tf, device, ecfg)
        save_embeddings(out_dir / "embeddings.npz", out)
        save_config(cfg, out_dir)
        log.info("%s: %d tracks embedded in %.0fs, %d crops, %d tracks had no usable box (largest boxes used)",
                 cam.name, len(out["track_ids"]), time.time() - t0, int(out["n_crops"].sum()),
                 int(out["fallback"].sum()))


if __name__ == "__main__":
    main()
