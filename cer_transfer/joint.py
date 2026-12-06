"""Joint training on several machines (e.g. DIII-D + NSTX) with one agnostic model.

``JointDataset`` holds one ``ShotDataset`` per machine (each with its own preprocessing,
chord map and target units) and returns the usual 4-tuple plus the machine index.
``JointBatchSampler`` yields per-discharge batches, so every batch comes from one machine.

Epoch: every batch of the *anchor* machine (index 0, the target machine whose validation
set selects the model) once, plus as many batches of the other machines as make the
anchor's share of batches ``anchor_frac``; the other machines are drawn from an endless
shuffled stream, so over the run they are covered evenly. With ``steps_per_epoch`` the
epoch has that many batches instead, anchor batches again with share ``anchor_frac``
(drawn from an endless stream as well).
"""

from __future__ import annotations

from typing import Iterator, Optional, Sequence

import torch
from torch.utils.data import Dataset, Sampler

from cer_transfer.data import PerShotBatchSampler, ShotDataset


class JointDataset(Dataset):
    """Concatenation of per-machine ShotDatasets; items carry the machine index."""

    def __init__(self, datasets: Sequence[ShotDataset]):
        self.datasets = list(datasets)
        self.offsets = []
        n = 0
        for ds in self.datasets:
            self.offsets.append(n)
            n += len(ds)
        self._len = n

    def __len__(self) -> int:
        return self._len

    def worker_init(self) -> None:
        for ds in self.datasets:
            ds.worker_init()

    def locate(self, idx: int) -> tuple[int, int]:
        for m in range(len(self.datasets) - 1, -1, -1):
            if idx >= self.offsets[m]:
                return m, idx - self.offsets[m]
        raise IndexError(idx)

    def __getitem__(self, idx: int):
        m, i = self.locate(idx)
        return (*self.datasets[m][i], torch.tensor(m))


class _Stream:
    """Endless stream of the batches of one PerShotBatchSampler (reshuffled per pass)."""

    def __init__(self, sampler: PerShotBatchSampler, offset: int):
        self.sampler, self.offset = sampler, offset
        self._it: Optional[Iterator] = None

    def next(self) -> list[int]:
        while True:
            if self._it is None:
                self._it = iter(self.sampler)
            try:
                return [i + self.offset for i in next(self._it)]
            except StopIteration:
                self._it = None


class JointBatchSampler(Sampler):
    """Per-discharge batches from several machines, anchor machine share ``anchor_frac``."""

    def __init__(self, dataset: JointDataset, batch_sizes: Sequence[int],
                 anchor_frac: float = 0.5, steps_per_epoch: int = 0,
                 weights: Optional[Sequence[float]] = None,
                 generator: Optional[torch.Generator] = None):
        if not 0.0 < anchor_frac <= 1.0:
            raise ValueError("anchor_frac must be in (0, 1]")
        self.ds = dataset
        self.gen = generator or torch.Generator().manual_seed(0)
        self.samplers = [PerShotBatchSampler(d, bs, self.gen)
                         for d, bs in zip(dataset.datasets, batch_sizes)]
        self.streams = [_Stream(s, o) for s, o in zip(self.samplers, dataset.offsets)]
        self.anchor_frac = anchor_frac
        self.steps_per_epoch = steps_per_epoch
        # share of the non-anchor batches per other machine (default: by batch count)
        others = list(range(1, len(self.samplers)))
        w = (torch.tensor([float(weights[m]) for m in others]) if weights
             else torch.tensor([float(len(self.samplers[m])) for m in others]))
        self.other_p = w / w.sum() if others else None

    def _counts(self) -> tuple[int, int]:
        if self.steps_per_epoch > 0:
            n_anchor = round(self.anchor_frac * self.steps_per_epoch)
            return n_anchor, self.steps_per_epoch - n_anchor
        n_anchor = len(self.samplers[0])
        return n_anchor, round(n_anchor * (1.0 - self.anchor_frac) / self.anchor_frac)

    def __len__(self) -> int:
        return sum(self._counts())

    def __iter__(self):
        n_anchor, n_other = self._counts()
        labels = torch.cat([torch.zeros(n_anchor, dtype=torch.long),
                            torch.ones(n_other, dtype=torch.long)])
        labels = labels[torch.randperm(labels.numel(), generator=self.gen)]
        if self.steps_per_epoch > 0:
            anchor = (self.streams[0].next() for _ in range(n_anchor))
        else:  # exactly one pass over the anchor machine
            anchor = ([i + self.ds.offsets[0] for i in b] for b in iter(self.samplers[0]))
        for lab in labels.tolist():
            if lab == 0:
                yield next(anchor)
            else:
                m = 1 + int(torch.multinomial(self.other_p, 1, generator=self.gen))
                yield self.streams[m].next()
