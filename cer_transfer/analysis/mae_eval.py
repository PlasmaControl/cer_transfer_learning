"""Median absolute error ("MAE") and R2 of checkpoints on one machine, without dumps.

For every checkpoint, runs the model on a discharge list of a machine and writes one row
per target: model, machine, list, target, mae (median |prediction - target|, T_i in eV,
v_tor in km/s), r2 (pooled over all chords and frames with a target), points.
The median is exact (all absolute errors are kept in memory, float32), R2 comes from running
sums, so the DIII-D validation set (1737 discharges) needs no prediction dump. On the NSTX
validation set the numbers equal those of cer_transfer.analysis.scaling_mae, which reads dumps. Causal checkpoints only.
Rows are appended to --out, so several jobs can write into one file.

    pixi run --frozen python -m cer_transfer.analysis.mae_eval \
        --checkpoints cer_ckpts/nstx_rt_init_r325_s1.pt --machine d3d_tangential_fixed \
        --list splits/d3d_val.txt --out gallery/icml/mae_d3d_val.csv
"""

from __future__ import annotations

import argparse
import csv
import fcntl
from pathlib import Path

import numpy as np
import torch

from cer_transfer.configs import data_path
from cer_transfer.data import ShotDataset
from cer_transfer.inference import load_model
from cer_transfer.training import denormalize_mu_sigma

FIELDS = ["model", "machine", "list", "target", "mae", "r2", "points"]


def evaluate(ck: Path, files, machine: str | None, device: str):
    m = load_model(ck, device=device, machine=machine)
    if not m.config.causal:
        raise SystemExit(f"{ck}: non-causal checkpoint")
    C, targets = m.machine.n_chords, list(m.machine.targets)
    ds = ShotDataset(files, m.machine, subseq_len=-1, mmap=False,
                     resample_w=m.config.resample_w, causal=m.config.causal)
    err = [[] for _ in targets]  # |p - y| per discharge
    s = np.zeros((len(targets), 4))  # sum y, sum y^2, sum (p-y)^2, n
    for i in range(len(ds)):
        spec, tgt, _e, moments = ds[i]
        with torch.no_grad():
            mu_n, sig_n = m.model(spec.unsqueeze(0).to(device), moments.unsqueeze(0).to(device))
            mu, _ = denormalize_mu_sigma(mu_n, sig_n, m.stats, m.machine.targets)
        p = mu[0].cpu().numpy().reshape(C, -1, len(targets)).astype(np.float64)
        y = tgt.numpy().reshape(C, -1, len(targets)).astype(np.float64)
        for k in range(len(targets)):
            ok = np.isfinite(y[..., k]) & np.isfinite(p[..., k])
            yk, pk = y[..., k][ok], p[..., k][ok]
            err[k].append(np.abs(pk - yk).astype(np.float32))
            s[k] += (yk.sum(), (yk**2).sum(), ((pk - yk) ** 2).sum(), yk.size)
        if (i + 1) % 200 == 0:
            print(f"{ck.stem}: {i + 1}/{len(ds)}", flush=True)
    rows = []
    for k, t in enumerate(targets):
        sy, syy, sse, n = s[k]
        sst = syy - sy * sy / n
        rows.append({"model": ck.stem, "machine": m.machine.name, "target": t,
                     "mae": float(np.median(np.concatenate(err[k]))), "r2": 1.0 - sse / sst, "points": int(n)})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    ap.add_argument("--list", type=Path, required=True)
    ap.add_argument("--machine", default=None, help="apply the models to this machine")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    lines = [ln.strip() for ln in a.list.read_text().splitlines()]
    files = [data_path(ln) for ln in lines if ln and not ln.startswith("#")]
    # splits/d3d_val.txt names 3 discharges absent from data_root_fixed/test_set_30; DIII-D
    # pre-training validated on that directory (1737 files), so the same set is used here
    missing = [f for f in files if not f.exists()]
    if missing:
        print(f"{a.list}: skipping {len(missing)} missing files: "
              f"{', '.join(f.name for f in missing)}", flush=True)
        files = [f for f in files if f.exists()]
    if a.limit:
        files = files[: a.limit]
    a.out.parent.mkdir(parents=True, exist_ok=True)
    for ck in a.checkpoints:
        rows = evaluate(ck, files, a.machine, a.device)
        with a.out.open("a", newline="") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)  # several array tasks append to one file
            new = fh.tell() == 0
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new:
                w.writeheader()
            for r in rows:
                r["list"] = a.list.name
                w.writerow(r)
                print(f"{r['model']:30s} {r['machine']:22s} {r['target']:5s} "
                      f"MAE {r['mae']:8.2f} R2 {r['r2']:.4f} ({r['points']} points)", flush=True)


if __name__ == "__main__":
    main()
