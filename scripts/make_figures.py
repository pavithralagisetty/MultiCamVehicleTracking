"""Report figures: IDF1 by mode and scenario, and look-alike cases that the timing rule fixes.

The look-alike figure uses gt labels, so it is drawn from a training scenario.
"""

from __future__ import annotations

import argparse
import json

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from mcvt.config import load_config
from mcvt.data.cityflow import list_cameras, read_gt
from mcvt.eval.debug_crops import label, middle_crops, spacer
from mcvt.eval.single_cam import track_gt_ids
from mcvt.match.matcher import MODES
from mcvt.track.tracker import load_tracks

TEST_SCENARIOS = {"S02", "S05"}
GREEN, RED = (0, 200, 0), (0, 0, 230)


def idf1_chart(out, scenarios: list[str], path) -> None:
    """Grouped bars: IDF1 per scenario for each mode, from evaluate.py's mtmc_metrics.json."""
    fig, ax = plt.subplots(figsize=(1.8 + 1.6 * len(scenarios), 3.4))
    width = 0.8 / len(MODES)
    for i, mode in enumerate(MODES):
        vals = []
        for s in scenarios:
            p = out / s / "matching" / mode / "mtmc_metrics.json"
            vals.append(json.loads(p.read_text())["idf1"] if p.exists() else np.nan)
        x = np.arange(len(scenarios)) + (i - 1) * width
        bars = ax.bar(x, vals, width, label=mode)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    names = []
    for s in scenarios:
        used = out / s / "matching" / MODES[0] / "config_used.yaml"
        n = len(yaml.safe_load(used.read_text()).get("cameras", [])) if used.exists() else 0
        names.append(f"{s}, {n} cams\n" + ("test" if s in TEST_SCENARIOS else "train"))
    ax.set_xticks(np.arange(len(scenarios)), names)
    ax.set_ylabel("cross-camera IDF1")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def read_matches(path) -> list[dict]:
    import csv
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["track_a"], r["track_b"] = int(r["track_a"]), int(r["track_b"])
        r["sim"], r["gap_s"] = float(r["sim"]), float(r["gap_s"])
    return rows


def lookalike_figure(cfg, scenario: str, path, n: int) -> int:
    """Rows: query track | appearance-only pick (wrong) | both-mode pick (right), same camera pair."""
    if scenario in TEST_SCENARIOS:
        raise SystemExit("Uses gt labels; training scenarios only.")
    out = cfg["paths"]["outputs"]
    cams = {c.name: c for c in list_cameras(cfg["paths"]["cityflow"], scenario)}
    rows = {c: load_tracks(out / scenario / c / "tracks.csv", cfg["tracking"]) for c in cams}
    gid = {c: track_gt_ids(read_gt(cams[c].gt_path).astype(float), rows[c]) for c in cams}
    app = read_matches(out / scenario / "matching" / "appearance" / "matches.csv")
    both = {(m["cam_a"], m["track_a"], m["cam_b"]): m for m in read_matches(out / scenario / "matching" / "both" / "matches.csv")}
    g = lambda c, t: gid[c][t]
    cases = []
    for m in sorted(app, key=lambda m: -m["sim"]):
        ga = g(m["cam_a"], m["track_a"])
        b = both.get((m["cam_a"], m["track_a"], m["cam_b"]))
        if ga >= 0 and g(m["cam_b"], m["track_b"]) != ga and b and g(b["cam_b"], b["track_b"]) == ga:
            cases.append((m, b))
    cases = cases[:n]
    need = {c: set() for c in cams}
    for m, b in cases:
        need[m["cam_a"]].add(m["track_a"])
        need[m["cam_b"]] |= {m["track_b"], b["track_b"]}
    th = {c: middle_crops(cams[c].video, rows[c], cfg["embed"], need[c]) for c in cams if need[c]}
    lines = []
    for m, b in cases:
        ca, cb = m["cam_a"], m["cam_b"]
        lines.append(np.hstack([
            label(th[ca][m["track_a"]], f"{ca} t{m['track_a']}", (255, 255, 255)), spacer(),
            label(th[cb][m["track_b"]], f"app {m['sim']:.2f} {m['gap_s']:.0f}s", RED), spacer(4),
            label(th[cb][b["track_b"]], f"both {b['sim']:.2f} {b['gap_s']:.0f}s", GREEN)]))
    if lines:
        cv2.imwrite(str(path), np.vstack(lines))
    return len(cases)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--scenarios", nargs="+", default=["S01", "S03", "S04", "S05"])
    ap.add_argument("--lookalike-scenario", default="S01")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()
    cfg = load_config(args.config)
    out = cfg["paths"]["outputs"]
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    idf1_chart(out, args.scenarios, figs / "idf1_by_mode.png")
    n = lookalike_figure(cfg, args.lookalike_scenario, figs / f"lookalikes_{args.lookalike_scenario}.jpg", args.examples)
    print(f"saved figures to {figs} ({n} look-alike cases from {args.lookalike_scenario})")


if __name__ == "__main__":
    main()
