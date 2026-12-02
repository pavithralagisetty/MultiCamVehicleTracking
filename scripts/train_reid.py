"""Train the re-ID model on VeRi-776. Weights go to outputs/reid/<run>/model.pt."""

from __future__ import annotations

import argparse
import logging

from mcvt.config import load_config, save_config, set_seed
from mcvt.reid.train import train


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--run", default="main", help="output folder name under outputs/reid/")
    ap.add_argument("--max-steps", type=int, help="stop after this many steps (smoke runs)")
    ap.add_argument("--max-ids", type=int, help="train on only the first N identities (smoke runs)")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    out_dir = cfg["paths"]["outputs"] / "reid" / args.run
    save_config(cfg, out_dir)
    train(cfg, out_dir, args.max_steps, args.max_ids)


if __name__ == "__main__":
    main()
