"""Median absolute error on the NSTX validation set for the runs of the scaling figure.

Reads the validation dumps of gallery/agnostic_scaling (written by the ladder jobs from the
selected checkpoints, the same checkpoints whose R2 the scaling figure shows) and writes one
row per run and target: model, n (discharges), run tag, target, MAE (median |error|, T_i in eV,
v_tor in km/s, as in the dumps), R2, n points.

    pixi run --frozen python -m cer_transfer.analysis.scaling_mae \
        [--ft nstx_rt_init] [--scratch nstx_scratch64] [--zero-shot DUMP] [--out CSV]
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import numpy as np

DIR = Path("gallery/agnostic_scaling")
TARGETS = ("ti", "vtor")
N_FULL = 7307


def score(path):
    """{target: (mae, r2, n)} of one dump."""
    d = np.load(path)
    out = {}
    for t, k in enumerate(TARGETS):
        y, p = d["y"][:, t], d["pred"][:, t]
        ok = np.isfinite(y) & np.isfinite(p)
        y, p = y[ok], p[ok]
        r2 = 1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2)
        out[k] = (float(np.median(np.abs(p - y))), float(r2), int(y.size))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ft", default="nstx_rt_init")
    ap.add_argument("--scratch", default="nstx_scratch64")
    ap.add_argument("--zero-shot", default=None, help="validation dump of the zero-shot model")
    ap.add_argument("--out", type=Path, default=Path("gallery/paper/scaling_mae_val.csv"))
    a = ap.parse_args()
    rows = []
    for model, prefix in (("finetuned", a.ft), ("scratch", a.scratch)):
        pat = re.compile(rf"^{re.escape(prefix)}_r(\d+|full)(_s\d+)?\.npz$")
        for f in sorted(DIR.glob(f"{prefix}_r*.npz")):
            m = pat.match(f.name)
            if not m:
                continue
            n = N_FULL if m.group(1) == "full" else int(m.group(1))
            for k, (mae, r2, npts) in score(f).items():
                rows.append({"model": model, "n": n, "run": f.stem, "target": k,
                             "mae": mae, "r2": r2, "points": npts})
                print(f"{f.stem:28s} {k:5s} MAE {mae:8.3f} R2 {r2:.4f}", flush=True)
    if a.zero_shot:
        for k, (mae, r2, npts) in score(a.zero_shot).items():
            rows.append({"model": "zero_shot", "n": 0, "run": Path(a.zero_shot).stem, "target": k,
                         "mae": mae, "r2": r2, "points": npts})
            print(f"zero-shot {k:5s} MAE {mae:8.3f} R2 {r2:.4f}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
