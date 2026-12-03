"""Stage 5: chain matches into global IDs with union-find, refusing same-camera time overlaps."""

from __future__ import annotations

import logging

from mcvt.match.matcher import TrackInfo

log = logging.getLogger(__name__)

Key = tuple[str, int]  # (camera, track_id)


class UnionFind:
    def __init__(self, items):
        self.parent = {x: x for x in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def overlaps(a: TrackInfo, b: TrackInfo) -> bool:
    """Two tracks of the same camera that share any frame cannot be the same vehicle."""
    return a.camera == b.camera and a.first_frame <= b.last_frame and b.first_frame <= a.last_frame


def assign_global_ids(tracks: dict[str, list[TrackInfo]], matches: list[dict]) -> tuple[dict[Key, int], list[dict]]:
    """Global id per track. Matches are added strongest first; a match that would put two
    time-overlapping tracks of one camera into the same id is refused (the group stays split)
    and returned as a conflict. Unmatched tracks get their own id. Ids are 1, 2, ... in order
    of each group's earliest track."""
    info = {(t.camera, t.track_id): t for ts in tracks.values() for t in ts}
    uf = UnionFind(info)
    members = {k: [k] for k in info}
    conflicts = []
    for m in sorted(matches, key=lambda m: -m["score"]):
        ka, kb = (m["cam_a"], m["track_a"]), (m["cam_b"], m["track_b"])
        ra, rb = uf.find(ka), uf.find(kb)
        if ra == rb:
            continue
        clash = [(x, y) for x in members[ra] for y in members[rb] if overlaps(info[x], info[y])]
        if clash:
            conflicts.append({**m, "clash": clash})
            log.info("conflict: %s-%s refused, %s overlaps %s in time", ka, kb, *clash[0])
            continue
        uf.union(ka, kb)
        root = uf.find(ka)
        merged = members.pop(ra) + members.pop(rb)
        members[root] = merged

    groups = sorted(members.values(), key=lambda g: min((info[k].first_t, k) for k in g))
    gid = {k: i + 1 for i, g in enumerate(groups) for k in g}
    return gid, conflicts
