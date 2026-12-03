"""Debug for stage 3: histograms of travel time gaps for a few camera pairs, with their windows."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mcvt.config import load_config
from mcvt.timing.links import load_links


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--pairs", nargs="+", default=["c001->c002", "c003->c005", "c010->c011", "c019->c024"])
    ap.add_argument("--out", help="output image (default outputs/debug/links/gap_histograms.png)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    links = load_links(cfg["paths"]["outputs"] / "camera_links.json", cfg["links"])
    fig, axes = plt.subplots(1, len(args.pairs), figsize=(4 * len(args.pairs), 3.2))
    for ax, k in zip(list(axes) if len(args.pairs) > 1 else [axes], args.pairs):
        p = links[k]
        gaps = [e["gap"] for e in p["examples"]]
        ax.hist(gaps, bins=20, color="steelblue")
        if p["connected"]:
            ax.axvspan(p["lo"], p["hi"], color="orange", alpha=0.2, label="window")
            ax.axvline(p["median"], color="red", lw=1, label=f"median {p['median']:.1f}s")
        ax.axvline(0, color="black", lw=0.5, ls="--")
        ax.set_title(f"{k} (n={len(gaps)})")
        ax.set_xlabel("first in B - last in A (s)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = Path(args.out) if args.out else cfg["paths"]["outputs"] / "debug" / "links" / "gap_histograms.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
