"""Load a scenario's stage 1-3 outputs and run stages 4-5 on them (shared by scripts and sweeps)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from mcvt.data.cityflow import Camera, frame_size, list_cameras
from mcvt.match.global_ids import assign_global_ids
from mcvt.match.matcher import TrackInfo, center_per_camera, match_all, track_infos
from mcvt.reid.embed import load_embeddings
from mcvt.track.tracker import load_tracks


def load_scenario(cfg: dict[str, Any], scenario: str, cameras: list[str] | None = None,
                  tcfg: dict[str, Any] | None = None) -> tuple[list[Camera], dict[str, list[dict]], dict[str, list[TrackInfo]]]:
    """Cameras, filtered track rows and track summaries per camera. tcfg overrides cfg['tracking']."""
    out = cfg["paths"]["outputs"] / scenario
    cams = list_cameras(cfg["paths"]["cityflow"], scenario)
    if cameras:
        cams = [c for c in cams if c.name in cameras]
    rows, tracks = {}, {}
    for cam in cams:
        rows[cam.name] = load_tracks(out / cam.name / "tracks.csv", tcfg or cfg["tracking"])
        tracks[cam.name] = track_infos(rows[cam.name], load_embeddings(out / cam.name / "embeddings.npz"),
                                       *frame_size(cam.video))
    return cams, rows, tracks


def mode_config(mcfg: dict[str, Any], mode: str) -> dict[str, Any]:
    """Matching settings for one mode: the shared values with match.per_mode[mode] on top."""
    return {**{k: v for k, v in mcfg.items() if k != "per_mode"}, **(mcfg.get("per_mode", {}).get(mode) or {}),
            "mode": mode}


def run_matching(tracks: dict[str, list[TrackInfo]], links: dict[str, dict], mcfg: dict[str, Any], mode: str):
    """Stages 4 and 5: matches, global ids and refused conflicts."""
    mc = mode_config(mcfg, mode)
    if mc.get("center_per_camera"):
        tracks = center_per_camera(tracks)
    matches = match_all(tracks, links, mc, mode)
    gid, conflicts = assign_global_ids(tracks, matches, mc.get("min_group_sim"))
    return matches, gid, conflicts


def write_global_ids(path: Path, gid: dict[tuple[str, int], int]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["camera", "track_id", "global_id"])
        w.writerows([c, t, g] for (c, t), g in sorted(gid.items()))


def read_global_ids(path: Path) -> dict[tuple[str, int], int]:
    with Path(path).open() as f:
        return {(r["camera"], int(r["track_id"])): int(r["global_id"]) for r in csv.DictReader(f)}
