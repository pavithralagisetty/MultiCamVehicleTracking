"""Debug for stage 2: for tracks in camera A, show the most similar tracks in camera B.

Crops are labelled with the gt id each track overlaps (training scenarios only), so right and
wrong neighbours are visible. gt is used for display and the retrieval check, never as input.
"""

from __future__ import annotations

import argparse
import logging

import cv2
import numpy as np

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.eval.debug_crops import label, middle_crops, spacer
from mcvt.eval.single_cam import track_gt_ids
from mcvt.track.tracker import load_tracks

log = logging.getLogger("show_neighbours")
TEST_SCENARIOS = {"S02", "S05"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenario", default="S01")
    ap.add_argument("--cams", nargs=2, default=["c001", "c002"])
    ap.add_argument("--rows", type=int, default=10, help="query tracks shown")
    ap.add_argument("--topk", type=int, default=3)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.scenario in TEST_SCENARIOS:
        raise SystemExit("Uses gt labels; training scenarios only.")

    cfg = load_config(args.config)
    ecfg, out = cfg["embed"], cfg["paths"]["outputs"]
    cams = {c.name: c for c in list_cameras(cfg["paths"]["cityflow"], args.scenario)}
    data = {}
    for name in args.cams:
        rows = load_tracks(out / args.scenario / name / "tracks.csv", cfg["tracking"])
        npz = np.load(out / args.scenario / name / "embeddings.npz")
        keep = np.isin(npz["track_ids"], list({r["track_id"] for r in rows}))
        gid = track_gt_ids(read_gt(cams[name].gt_path).astype(float), rows)
        data[name] = dict(rows=rows, tids=npz["track_ids"][keep], emb=npz["emb"][keep], gid=gid)
    a, b = data[args.cams[0]], data[args.cams[1]]
    sim = a["emb"] @ b["emb"].T

    # Retrieval check: A tracks whose gt vehicle also has a track in B.
    gb = np.array([b["gid"][t] for t in b["tids"]])
    hits, n = 0, 0
    sims_same, sims_diff = [], []
    for i, t in enumerate(a["tids"]):
        g = a["gid"][t]
        if g < 0 or g not in gb:
            continue
        n += 1
        hits += gb[np.argmax(sim[i])] == g
        sims_same += list(sim[i][gb == g])
        sims_diff += list(sim[i][gb != g])
    print(f"{args.cams[0]} -> {args.cams[1]}: {len(a['tids'])} vs {len(b['tids'])} tracks (min_track_len "
          f"{cfg['tracking']['min_track_len']}); {n} A tracks have their gt vehicle in B; "
          f"rank-1 {hits}/{n} = {hits / max(n, 1):.3f}")
    print(f"cosine sim, same vehicle: median {np.median(sims_same):.3f} (n={len(sims_same)}); "
          f"different: median {np.median(sims_diff):.3f}, 99th pct {np.percentile(sims_diff, 99):.3f}")

    # Grid: queries are A tracks with a gt vehicle in B, spread over the video.
    q_idx = [i for i, t in enumerate(a["tids"]) if a["gid"][t] >= 0 and a["gid"][t] in gb]
    q_idx = [q_idx[j] for j in np.linspace(0, len(q_idx) - 1, min(args.rows, len(q_idx))).round().astype(int)]
    top = {i: np.argsort(-sim[i])[:args.topk] for i in q_idx}
    th_a = middle_crops(cams[args.cams[0]].video, a["rows"], ecfg, {int(a["tids"][i]) for i in q_idx})
    th_b = middle_crops(cams[args.cams[1]].video, b["rows"], ecfg, {int(b["tids"][j]) for i in q_idx for j in top[i]})
    lines = []
    for i in q_idx:
        ta, g = int(a["tids"][i]), a["gid"][int(a["tids"][i])]
        tiles = [label(th_a[ta], f"{args.cams[0]} t{ta} gt{g}", (255, 255, 255))]
        tiles.append(spacer())
        for j in top[i]:
            tb = int(b["tids"][j])
            ok = g >= 0 and b["gid"][tb] == g
            tiles.append(label(th_b[tb], f"t{tb} gt{b['gid'][tb]} {sim[i, j]:.2f}", (0, 200, 0) if ok else (0, 0, 230)))
        lines.append(np.hstack(tiles))
    dbg = out / "debug" / "embed" / args.scenario
    dbg.mkdir(parents=True, exist_ok=True)
    p = dbg / f"neighbours_{args.cams[0]}_{args.cams[1]}.jpg"
    cv2.imwrite(str(p), np.vstack(lines))
    print(f"saved {p} (green = same gt vehicle, red = different)")


if __name__ == "__main__":
    main()
