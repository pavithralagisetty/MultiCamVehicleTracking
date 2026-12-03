"""Stage 3: learn travel time windows and exit/entry sides between cameras from training gt."""

from __future__ import annotations

import argparse
import logging

import cv2

from mcvt.config import load_config, save_config
from mcvt.data.cityflow import list_cameras, read_gt, video_info
from mcvt.timing.links import build_links, visits_from_boxes, write_links

log = logging.getLogger("learn_links")
TEST_SCENARIOS = {"S02", "S05"}


def frame_size(video) -> tuple[int, int]:
    cap = cv2.VideoCapture(str(video))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return w, h


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    lcfg = cfg["links"]
    scenarios = lcfg["train_scenarios"]
    if TEST_SCENARIOS & set(scenarios):
        raise SystemExit("Links are learned from training scenarios only.")

    examples: dict[str, list[dict]] = {}
    for scen in scenarios:
        visits = []
        for cam in list_cameras(cfg["paths"]["cityflow"], scen):
            fps, _ = video_info(cam.video)
            visits += visits_from_boxes(read_gt(cam.gt_path).astype(float), cam.name, fps, cam.offset_s,
                                        *frame_size(cam.video))
        for k, ex in build_links(visits, lcfg, scen).items():
            examples.setdefault(k, []).extend(ex)
        log.info("%s: %d vehicle visits", scen, len(visits))

    out = cfg["paths"]["outputs"]
    doc = write_links(out / "camera_links.json", examples, lcfg, scenarios)
    save_config(cfg, out / "links")
    pairs = doc["pairs"]
    conn = {k: p for k, p in pairs.items() if p["connected"]}
    log.info("%d ordered pairs seen, %d connected (>= %d vehicles)", len(pairs), len(conn), lcfg["min_examples"])
    print("| pair | n | median gap s | window s | exit sides | entry sides |\n|---|---|---|---|---|---|")
    for k, p in sorted(conn.items(), key=lambda kv: -kv[1]["n"]):
        print(f"| {k} | {p['n']} | {p['median']:.1f} | [{p['lo']:.1f}, {p['hi']:.1f}] | "
              f"{','.join(p['exit_sides'])} | {','.join(p['entry_sides'])} |")


if __name__ == "__main__":
    main()
