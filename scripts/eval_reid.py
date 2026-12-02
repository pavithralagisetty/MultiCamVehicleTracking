"""Evaluate a re-ID model on VeRi-776 query/test (mAP, rank-1/5/10) and append to RESULTS.md."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import torch

from mcvt.config import load_config, set_seed
from mcvt.reid.evaluate import evaluate_veri, load_model
from mcvt.reid.model import ReIDNet

log = logging.getLogger("eval_reid")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="main", help="folder under outputs/reid/ holding model.pt")
    ap.add_argument("--imagenet-only", action="store_true", help="baseline: untrained head on ImageNet ResNet50")
    ap.add_argument("--no-results", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    device = torch.device(cfg["device"])
    run_dir = cfg["paths"]["outputs"] / "reid" / args.run
    if args.imagenet_only:
        name = "ImageNet ResNet50, no re-ID training"
        model = ReIDNet(1, cfg["reid"]["dim"], pretrained=True).to(device).eval()
    else:
        name = f"run `{args.run}`"
        model = load_model(run_dir / "model.pt", device)

    m = evaluate_veri(model, cfg["paths"]["veri"], cfg["reid"], device)
    log.info("%s: mAP %.4f rank1 %.4f rank5 %.4f", name, m["mAP"], m["rank1"], m["rank5"])
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / ("metrics_imagenet.json" if args.imagenet_only else "metrics.json")).write_text(json.dumps(m, indent=2))

    if not args.no_results:
        r = cfg["reid"]
        epochs, batch = ("-", "-") if args.imagenet_only else (r["epochs"], f"P{r['p']}xK{r['k']}")
        line = (f"| {dt.date.today()} | {name} | {r['dim']} | {epochs} | {batch} | "
                f"{m['mAP']:.4f} | {m['rank1']:.4f} | {m['rank5']:.4f} | {m['num_queries']} |\n")
        path = cfg["paths"]["root"] / "RESULTS.md"
        text = path.read_text()
        header = "## Re-ID on VeRi-776 (query vs test, same id + same camera excluded, flip TTA)"
        if header not in text:
            line = (f"\n{header}\n\n| date | model | dim | epochs | batch | mAP | rank-1 | rank-5 | queries |\n"
                    "|---|---|---|---|---|---|---|---|---|\n" + line)
        with path.open("a") as f:
            f.write(line)


if __name__ == "__main__":
    main()
