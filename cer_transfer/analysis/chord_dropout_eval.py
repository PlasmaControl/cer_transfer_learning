"""Robustness to missing chords: zero the spectra of some chords and score the model.

A missing chord is simulated by setting its raw spectrum to zero for the whole discharge.
After the causal preprocessing (running-minimum offset, log10) a zero raw spectrum is the
constant 0, so the preprocessed spectrogram of the chord is set to 0 directly.

Drop patterns, defined on the chords sorted by radius (MachineConfig.chord_radius; chords
without a radius at the end, index order if the machine has no geometry):
    random  k chords drawn at random
    block   k neighbouring chords at a random position
    core    the k chords with the smallest radius
    edge    the k chords with the largest radius
    stride  regular gaps: every s-th chord dropped (< 50 %) or kept (>= 50 %)

For each model, pattern and drop fraction, the median absolute error ("MAE") is computed on
    kept               the kept chords (does the loss of chords hurt the others?)
    dropped            the dropped chords, model output (imputation by the model)
    dropped_interp     the dropped chords, model outputs of the kept chords linearly
                       interpolated in radius (nearest kept chord outside their range)
    dropped_fitinterp  the dropped chords, conventional fits of the kept chords interpolated
                       the same way (no model: what neighbouring chords alone give)
T_i in eV, v_tor in km/s. The median is taken from fine histograms (0.25 eV, 0.025 km/s
bins), so no error array is stored. The masks depend only on (pattern, fraction, draw,
file), so all models see the same masks. A model with chord_masking gets the mask.

    pixi run --frozen python -m cer_transfer.analysis.chord_dropout_eval \
        --checkpoints cer_ckpts/nstx_rt_init_rfull.pt cer_ckpts/nstx_scratch64_rfull.pt \
        --list splits/nstx_val.txt --out gallery/icml/chord_dropout_val.csv
"""

from __future__ import annotations

import argparse
import csv
import zlib
from pathlib import Path

import numpy as np
import torch

from cer_transfer.chord_mask import radius_order
from cer_transfer.configs import data_path
from cer_transfer.data import ShotDataset
from cer_transfer.inference import load_model
from cer_transfer.training import denormalize_mu_sigma

PATTERNS = ("random", "block", "core", "edge", "stride")
# histogram edges for the medians: T_i up to 20 keV, v_tor up to 1000 km/s
BINS = {"ti": np.arange(0.0, 20000.0 + 0.25, 0.25), "vtor": np.arange(0.0, 1000.0 + 0.025, 0.025)}


def drop_mask(pattern: str, n_chords: int, frac: float, rng: np.random.Generator,
              order: np.ndarray | None = None) -> np.ndarray:
    """Boolean (n_chords,) mask, True = chord dropped; the pattern is laid out on the
    chords in ``order`` (default: index order)."""
    m = _drop_positions(pattern, n_chords, frac, rng)
    if order is None:
        return m
    out = np.zeros(n_chords, bool)
    out[np.asarray(order)[m]] = True
    return out


def _drop_positions(pattern, n_chords, frac, rng):
    k = int(round(frac * n_chords))
    m = np.zeros(n_chords, bool)
    if k <= 0:
        return m
    k = min(k, n_chords - 1)  # always keep one chord
    if pattern == "random":
        m[rng.choice(n_chords, k, replace=False)] = True
    elif pattern == "block":
        a = int(rng.integers(0, n_chords - k + 1))
        m[a : a + k] = True
    elif pattern == "core":
        m[:k] = True
    elif pattern == "edge":
        m[n_chords - k :] = True
    elif pattern == "stride":
        # regular gaps with a random phase: below 50 % drop every s-th chord,
        # from 50 % on keep every s-th chord
        if frac < 0.5:
            s = max(int(round(1.0 / frac)), 2)
            m[np.arange(int(rng.integers(0, s)), n_chords, s)] = True
        else:
            s = max(int(round(1.0 / (1.0 - frac))), 2)
            m[:] = True
            m[np.arange(int(rng.integers(0, s)), n_chords, s)] = False
    else:
        raise ValueError(pattern)
    return m


def file_seed(path: Path, pattern: str, frac: float, draw: int) -> int:
    """Seed that depends only on the discharge and the drop setting (paired across models)."""
    key = f"{Path(path).name}|{pattern}|{frac:.4f}|{draw}".encode()
    return zlib.crc32(key)


def interp_radius(vals: np.ndarray, avail: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Fill every chord from the available ones by linear interpolation in radius, per
    frame. vals, avail: (C, T); R: (C,), NaN = unknown (such chords are neither used nor
    filled). Outside the range of the available chords the nearest one is copied; frames
    without any available chord give NaN."""
    C, T = vals.shape
    out = np.full((C, T), np.nan)
    have_r = np.where(np.isfinite(R))[0]
    if have_r.size == 0:
        return out
    srt = have_r[np.argsort(R[have_r], kind="stable")]
    Rs, V, A = R[srt], vals[srt], avail[srt] & np.isfinite(vals[srt])
    n = srt.size
    ix = np.arange(n)[:, None]
    left = np.maximum.accumulate(np.where(A, ix, -1), axis=0)
    right = np.minimum.accumulate(np.where(A, ix, n)[::-1], axis=0)[::-1]
    has_l, has_r = left >= 0, right < n
    li, ri = np.clip(left, 0, n - 1), np.clip(right, 0, n - 1)
    cols = np.arange(T)[None, :]
    vl, vr = V[li, cols], V[ri, cols]
    rl, rr = Rs[li], Rs[ri]
    w = np.where(rr > rl, (Rs[:, None] - rl) / np.where(rr > rl, rr - rl, 1.0), 0.0)
    res = np.where(has_l & has_r, vl + w * (vr - vl),
                   np.where(has_l, vl, np.where(has_r, vr, np.nan)))
    out[srt] = res
    return out


class MedianHist:
    """Streaming median of |error| per target via fixed fine histograms."""

    def __init__(self, targets):
        self.targets = list(targets)
        self.h = {t: np.zeros(len(BINS[t]) - 1, np.int64) for t in self.targets}
        self.over = {t: 0 for t in self.targets}

    def add(self, k: int, err: np.ndarray):
        t = self.targets[k]
        e = np.abs(err[np.isfinite(err)])
        self.over[t] += int(np.sum(e >= BINS[t][-1]))
        self.h[t] += np.histogram(e, BINS[t])[0]

    def median(self, k: int):
        t = self.targets[k]
        n = self.h[t].sum() + self.over[t]
        if n == 0:
            return float("nan"), 0
        c = np.cumsum(self.h[t])
        i = int(np.searchsorted(c, 0.5 * n))
        if i >= len(c):
            return float("inf"), int(n)
        return float(0.5 * (BINS[t][i] + BINS[t][i + 1])), int(n)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    ap.add_argument("--list", type=Path, required=True, help="discharge list (validation)")
    ap.add_argument("--machine", default=None, help="override the checkpoint's machine")
    ap.add_argument("--patterns", nargs="+", default=list(PATTERNS), choices=PATTERNS)
    ap.add_argument("--fractions", type=float, nargs="+",
                    default=[0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--draws", type=int, default=10,
                    help="random masks per discharge and setting (core/edge: 1)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N discharges")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=Path("gallery/icml/chord_dropout_val.csv"))
    a = ap.parse_args()

    lines = [ln.strip() for ln in a.list.read_text().splitlines()]
    files = [data_path(ln) for ln in lines if ln and not ln.startswith("#")]
    if a.limit:
        files = files[: a.limit]

    rows = []
    for ck in a.checkpoints:
        m = load_model(ck, device=a.device, machine=a.machine)
        if not m.config.causal:
            raise SystemExit(f"{ck}: non-causal checkpoint (model_config['causal'] missing/False)")
        C, targets = m.machine.n_chords, list(m.machine.targets)
        order = radius_order(m.machine).numpy()
        R = (np.full(C, np.nan) if m.machine.chord_radius is None
             else np.asarray(m.machine.chord_radius, float))
        masking = bool(getattr(m.config, "chord_masking", False))
        parts = ("kept", "dropped", "dropped_interp", "dropped_fitinterp")
        ds = ShotDataset(files, m.machine, subseq_len=-1, mmap=False,
                         resample_w=m.config.resample_w, causal=m.config.causal)
        settings = [(p, f) for p in a.patterns for f in a.fractions]
        acc = {(p, f, part): MedianHist(targets)
               for p, f in settings for part in parts}
        dropped_frac = {(p, f): [] for p, f in settings}  # actual fraction per mask
        for i in range(len(ds)):
            spec, tgt, _err, moments = ds[i]
            y = tgt.numpy().reshape(C, -1, len(targets))
            for p, f in settings:
                nd = 1 if p in ("core", "edge") or f == 0.0 else a.draws
                masks = np.stack([
                    drop_mask(p, C, f, np.random.default_rng(file_seed(files[i], p, f, d)),
                              order)
                    for d in range(nd)
                ])
                dropped_frac[(p, f)].extend(masks.mean(axis=1).tolist())
                x = spec.unsqueeze(0).repeat(nd, 1, 1, 1)
                x[torch.from_numpy(masks)] = 0.0  # zero raw spectrum -> 0 after log10
                cm = torch.from_numpy(~masks).to(a.device) if masking else None
                with torch.no_grad():
                    mu_n, sig_n = m.model(x.to(a.device),
                                          moments.unsqueeze(0).repeat(nd, 1, 1, 1).to(a.device),
                                          chord_mask=cm)
                    mu, _ = denormalize_mu_sigma(mu_n, sig_n, m.stats, m.machine.targets)
                pred = mu.cpu().numpy().reshape(nd, C, -1, len(targets))
                for d in range(nd):
                    err = pred[d] - y
                    dm = masks[d]
                    kept_all = np.repeat(~dm[:, None], y.shape[1], axis=1)
                    for k in range(len(targets)):
                        acc[(p, f, "kept")].add(k, err[~dm, :, k])
                        if not dm.any():
                            continue
                        acc[(p, f, "dropped")].add(k, err[dm, :, k])
                        ip = interp_radius(pred[d][:, :, k], kept_all, R)
                        acc[(p, f, "dropped_interp")].add(k, (ip - y[:, :, k])[dm])
                        fi = interp_radius(y[:, :, k], kept_all, R)
                        acc[(p, f, "dropped_fitinterp")].add(k, (fi - y[:, :, k])[dm])
            if (i + 1) % 50 == 0:
                print(f"{ck.stem}: {i + 1}/{len(ds)} discharges", flush=True)
        for (p, f, part), h in acc.items():
            for k, t in enumerate(targets):
                mae, n = h.median(k)
                if n == 0:
                    continue
                rows.append({"model": ck.stem, "pattern": p, "drop_frac": f,
                             "actual_frac": float(np.mean(dropped_frac[(p, f)])), "chords": part,
                             "target": t, "mae": mae, "points": n})
        for p in a.patterns:
            for f in a.fractions:
                s = " ".join(
                    f"{t} {acc[(p, f, part)].median(k)[0]:7.2f}"
                    for part in parts for k, t in enumerate(targets)
                    if acc[(p, f, part)].median(k)[1] > 0
                )
                print(f"{ck.stem:28s} {p:6s} {f:4.2f}  {s}", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
