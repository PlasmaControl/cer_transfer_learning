"""Select the input calibrations of the zero-shot DIII-D model on NSTX without any NSTX target.

The original six input calibrations (label_free_calibration.PASSES) were found by a search
against the conventional NSTX fits. This module repeats the selection with the physics
estimates of label_free_calibration only, so that no CERAUTO/BEST output is read:

1. unlabelled NSTX training discharges (default 60, as before); frames selected by line
   brightness; physics estimates of T_i and v_tor per frame (label_free_calibration.fit_block:
   lamp instrument width, cold passive component, sightline geometry factor);
2. the frozen DIII-D model is run under every calibration of a grid (wavelength shift in bins
   of the common grid x dispersion factor x Gaussian broadening);
3. greedy forward selection of --n-passes calibrations: at each step the calibration whose
   addition maximises the cross-validated agreement (R2, mean over T_i and v_tor) of the
   linear readout with the physics estimates; folds split by discharge;
4. the readout with the selected calibrations is fitted to all physics estimates and saved
   with its calibrations (load_readout / eval_checkpoint.py --readout apply it unchanged).

The sigma reported per target is that of the selected calibration whose raw output agrees best
with the physics estimates (again no target). The script never reads the target arrays of the discharges.

    pixi run --frozen python -u -m cer_transfer.analysis.label_free_select \
        --checkpoint cer_ckpts/d3d_fixed_dg_rt.pt \
        --save-readout cer_ckpts/d3d_fixed_dg_rt_labelfree_phys_nstx.npz
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from joblib import load

from cer_transfer.analysis.label_free_calibration import (
    PASSES,
    bright_frames,
    fit_block,
    fit_readout,
    apply_readout,
    make_preprocessors,
    read_list,
    run_passes,
    save_readout,
)
from cer_transfer.configs import data_path
from cer_transfer.inference import load_model

TARGETS = ("ti", "vtor")


def grid(shifts, scales, broad):
    """Calibration grid (shift, dispersion factor, broadening), plus the original PASSES."""
    g = [(int(s), float(sc), float(b)) for s in shifts for sc in scales for b in broad]
    for p in PASSES:
        if p not in g:
            g.append(p)
    return g


def r2(p, y):
    return float(1 - np.mean((p - y) ** 2) / np.var(y))


def cv_score(P, C, Y, good, groups, sel, n_chords, folds):
    """Mean over targets of the discharge-grouped cross-validated R2 of the readout of the
    calibrations ``sel`` (P: (N, n_targets, n_grid)) against the physics estimates Y."""
    out = []
    for j, k in enumerate(TARGETS):
        g = good[k]
        pred = np.full(len(Y), np.nan)
        for f in range(folds):
            tr, te = g & (groups % folds != f), g & (groups % folds == f)
            r = fit_readout(P[tr][..., sel], C[tr], Y[tr, j], n_chords)
            pred[te] = apply_readout(r, P[te][..., sel], C[te], n_chords)
        out.append(r2(pred[g], Y[g, j]))
    return float(np.mean(out)), out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", default="cer_ckpts/d3d_fixed_dg_rt.pt")
    ap.add_argument("--train-list", default="splits/nstx_train.txt")
    ap.add_argument("--ntrain", type=int, default=60)
    ap.add_argument("--max-frames", type=int, default=120000)
    ap.add_argument("--instrument-csv", default="instrument_function_nstx_chers.csv")
    ap.add_argument("--geometry-csv", default="chord_geometric_factor_nstx.csv")
    ap.add_argument("--shifts", type=int, nargs="+", default=list(range(0, 31, 3)))
    ap.add_argument("--scales", type=float, nargs="+", default=[0.94, 1.0, 1.05, 1.15, 1.3, 1.5, 1.7])
    ap.add_argument("--broadening", type=float, nargs="+", default=[0.0, 0.04])
    ap.add_argument("--n-passes", type=int, default=6)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--save-readout", type=Path, required=True)
    a = ap.parse_args()

    rng = np.random.default_rng(0)
    torch.set_num_threads(a.threads)
    m = load_model(a.checkpoint, device=a.device, machine="nstx")
    mc = m.machine
    if not m.config.causal:
        raise SystemExit(f"{a.checkpoint} is not a causal model")
    cands = grid(a.shifts, a.scales, a.broadening)
    pres = make_preprocessors(m, cands)
    print(f"{len(cands)} candidate calibrations", flush=True)

    cal = list(csv.DictReader(open(a.instrument_csv)))
    epochs = sorted({(int(r["valid_from"].split()[1]), int(r["valid_to"].split()[1]), r["epoch"]) for r in cal})
    sig_inst = {(r["epoch"], int(r["chord_id"][1:])): float(r["sigma_inst_nm"]) for r in cal}
    geom = {(r["epoch"], int(r["chord"])): float(r["g"])
            for r in csv.DictReader(open(a.geometry_csv)) if r["is_analysis_radius"] == "1"}
    epoch_of = lambda shot: next(e for lo, hi, e in epochs if lo <= shot <= hi)

    # unlabelled training discharges: spectra and wavelength axis only (targets never read)
    P, Cc, G, jobs = [], [], [], []
    for gi, e in enumerate(read_list(a.train_list, a.ntrain)):
        d = load(data_path(e))
        T = int(d["end_index"])
        T = d["input"].shape[1] if T <= 0 else T
        x = np.asarray(d["input"][:, :T], np.float32)
        lam = np.asarray(d["wavelength_nm"], np.float64)
        disp = float(np.abs(np.median(np.diff(lam))))
        ep = epoch_of(int(re.search(r"(\d{6})", e).group(1)))
        c, f = np.nonzero(bright_frames(x))
        if len(c) == 0:
            continue
        P.append(run_passes(m, pres, x, disp)[0][c, f].astype(np.float32))  # (n, targets, grid)
        Cc.append(c)
        G.append(np.full(len(c), gi))
        jobs.append((x[c, f].astype(np.float64), lam,
                     np.array([sig_inst[(ep, ci)] for ci in c]), np.array([geom[(ep, ci)] for ci in c])))
        print(f"  {gi + 1}/{a.ntrain} {Path(e).name}: {len(c)} bright frames", flush=True)
    P, Cc, G = np.concatenate(P), np.concatenate(Cc), np.concatenate(G)
    keep = np.zeros(len(Cc), bool)
    keep[rng.choice(len(Cc), min(a.max_frames, len(Cc)), replace=False)] = True
    off, sub = 0, []
    for X, lam, si, g in jobs:
        k = keep[off: off + len(X)]
        off += len(X)
        sub.append((X[k], lam, si[k], g[k]))
    P, Cc, G = P[keep], Cc[keep], G[keep]
    with Pool(a.threads) as pool:
        Y = np.concatenate(pool.map(fit_block, sub, chunksize=1))
    good = {"ti": np.isfinite(Y[:, 0]) & (Y[:, 0] > 0) & (Y[:, 0] < 5000) & (Cc >= 15),
            "vtor": np.isfinite(Y[:, 1]) & (np.abs(Y[:, 1]) < 400)}
    print(f"{keep.sum()} frames fitted; physics estimates: T_i {good['ti'].sum()}, "
          f"v_tor {good['vtor'].sum()}", flush=True)

    # greedy forward selection on the physics estimates
    sel, log = [], []
    for step in range(a.n_passes):
        best = None
        for i in range(len(cands)):
            if i in sel:
                continue
            s, per = cv_score(P, Cc, Y, good, G, sel + [i], mc.n_chords, a.folds)
            if best is None or s > best[0]:
                best = (s, i, per)
        sel.append(best[1])
        log.append({"step": step + 1, "pass": cands[best[1]], "cv_r2_mean": best[0],
                    "cv_r2_ti": best[2][0], "cv_r2_vtor": best[2][1]})
        print(f"step {step + 1}: + {cands[best[1]]}  CV R2 vs physics estimates "
              f"{best[0]:.4f} (T_i {best[2][0]:.4f}, v_tor {best[2][1]:.4f})", flush=True)

    passes = [cands[i] for i in sel]
    readouts = {k: fit_readout(P[good[k]][..., sel], Cc[good[k]], Y[good[k], j], mc.n_chords)
                for j, k in enumerate(TARGETS)}
    sigma_pass = {k: int(np.argmax([r2(P[good[k], j, i], Y[good[k], j]) for i in sel]))
                  for j, k in enumerate(TARGETS)}
    a.save_readout.parent.mkdir(parents=True, exist_ok=True)
    save_readout(a.save_readout, readouts, a.checkpoint, passes=passes, sigma_pass=sigma_pass)
    with open(a.save_readout.with_suffix(".json"), "w") as fh:
        json.dump({"passes": passes, "sigma_pass": sigma_pass, "selection": log,
                   "grid": cands, "ntrain": a.ntrain, "frames": int(keep.sum())}, fh, indent=1)
    print(f"selected: {passes}\nsigma pass: {sigma_pass}\nwrote {a.save_readout}")


if __name__ == "__main__":
    main()
