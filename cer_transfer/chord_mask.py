"""Chord dropout for training (TrainConfig.chord_drop_*).

A dropped chord has its preprocessed spectrogram set to 0, which is what the causal
preprocessing (running-minimum offset, log10) makes of a raw spectrum that is all zeros.
"""

from __future__ import annotations

import math

import torch

from cer_transfer.configs import MachineConfig


def radius_order(machine: MachineConfig) -> torch.Tensor:
    """Chord indices sorted by radius; chords without a radius come last (index order)."""
    c = machine.n_chords
    if machine.chord_radius is None:
        return torch.arange(c)
    r = torch.tensor(machine.chord_radius, dtype=torch.float64)
    r = torch.where(torch.isfinite(r), r, torch.full_like(r, math.inf))
    return torch.argsort(r, stable=True)


def sample_chord_mask(b: int, order: torch.Tensor, max_frac: float, block_p: float,
                      generator: torch.Generator | None = None) -> torch.Tensor:
    """(b, C) bool mask, True = chord kept. Per sample a fraction ~ U(0, max_frac) is
    dropped: with probability block_p a contiguous block in ``order``, else random chords.
    At least one chord is always kept."""
    c = order.numel()
    keep = torch.ones(b, c, dtype=torch.bool)
    u = torch.rand(b, generator=generator)
    blk = torch.rand(b, generator=generator) < block_p
    for i in range(b):
        k = min(int(u[i].item() * max_frac * c), c - 1)
        if k <= 0:
            continue
        if blk[i]:
            a = int(torch.randint(0, c - k + 1, (1,), generator=generator).item())
            keep[i, order[a : a + k]] = False
        else:
            keep[i, torch.randperm(c, generator=generator)[:k]] = False
    return keep
