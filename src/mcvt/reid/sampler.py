"""PK sampler: each batch holds P identities with K images each (Hermans et al. 2017)."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterator

import numpy as np


class PKSampler:
    """Batch sampler for torch DataLoader(batch_sampler=...).

    One epoch visits every identity once (in random order), P per batch. Identities with fewer
    than K images are sampled with replacement.
    """

    def __init__(self, labels: list[int], p: int, k: int, seed: int = 0):
        self.p, self.k = p, k
        self.by_label: dict[int, list[int]] = defaultdict(list)
        for i, lab in enumerate(labels):
            self.by_label[lab].append(i)
        if len(self.by_label) < p:
            raise ValueError(f"need at least P={p} identities, got {len(self.by_label)}")
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.by_label) // self.p

    def __iter__(self) -> Iterator[list[int]]:
        ids = self.rng.permutation(list(self.by_label))
        for b in range(len(self)):
            batch = []
            for lab in ids[b * self.p:(b + 1) * self.p]:
                idx = self.by_label[int(lab)]
                batch += self.rng.choice(idx, self.k, replace=len(idx) < self.k).tolist()
            yield batch
