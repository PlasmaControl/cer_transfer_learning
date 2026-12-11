"""How well do the Section 9.7 line fits recover NSTX T_i and v_tor on their own?

The physics estimates that calibrate the DIII-D readout (``label_free_calibration``:
Gaussian C VI fit with the lamp instrument width per chord for T_i; active + cold
passive fit, divided by g = R_tan / R_int, for v_tor) are applied directly to
held-out NSTX discharges and scored against the BEST fits, next to three models
whose predictions on the same discharges are stored as dumps (eval_checkpoint.py
--predict-only on splits/nstx_test.txt):

* DIII-D frozen        -- DIII-D model on the common grid, DIII-D output scaling
* line fit             -- this module (no network, no NSTX labels)
* DIII-D + 9.7 readout -- frozen DIII-D model + label-free readout fitted to line fits
* FT 325 / NSTX 325    -- fine-tuned from DIII-D / from scratch on the same 325 discharges
* FT full / NSTX full  -- the same on the full NSTX archive (reference)

Every frame with a BEST fit is line-fitted (not only bright ones). Scores: signed
bias (mean error), median absolute error, R2 and the valid fraction (share of the
BEST frames where a method returns a value), (1) on the intersection where every
method returns a value, (2) over each method's own usable range, (3) on the bright
frames of 9.7 inside the intersection.

    pixi run --frozen python -u -m cer_transfer.analysis.line_fit_baseline \
        --out gallery/line_fit_baseline
"""

from __future__ import annotations

import argparse
import csv
import re
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from joblib import load

from cer_transfer.analysis.label_free_calibration import bright_frames, fit_block
from cer_transfer.configs import data_path
from cer_transfer.figures.common import load_predictions

DUMPS = {
    "DIII-D frozen": "gallery/zs_d3d_fixed_dg_rt_test.npz",
    "DIII-D + 9.7 readout": "gallery/zs_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_nstx_test.npz",
    "FT 325": "gallery/test_nstx_rt_init_r325_s1.npz",
    "NSTX 325": "gallery/test_nstx_scratch64_r325_s1.npz",
    "FT full": "gallery/ft_test_nstx_rt_init_rfull.npz",
    "NSTX full": "gallery/scratch_test_nstx_scratch64_rfull.npz",
}
TARGETS = ("ti", "vtor")
UNIT = {"ti": "eV", "vtor": "km/s"}  # units of the dumps


def calibration(instrument_csv, geometry_csv):
    """Instrument sigma and geometry factor per (epoch, chord), and the epoch of a shot."""
    cal = list(csv.DictReader(open(instrument_csv)))
    epochs = sorted(
        {(int(r["valid_from"].split()[1]), int(r["valid_to"].split()[1]), r["epoch"]) for r in cal}
    )
    sig = {(r["epoch"], int(r["chord_id"][1:])): float(r["sigma_inst_nm"]) for r in cal}
    geom = {
        (r["epoch"], int(r["chord"])): float(r["g"])
        for r in csv.DictReader(open(geometry_csv))
        if r["is_analysis_radius"] == "1"
    }

    def epoch_of(shot):
        return next(e for lo, hi, e in epochs if lo <= shot <= hi)

    return sig, geom, epoch_of


def job_for(entry, T, ylab, sig, geom, epoch_of):
    """Line-fit job of one discharge: every chord-frame with a BEST fit of either target."""
    d = load(data_path(entry))
    x = np.asarray(d["input"][:, :T], np.float32)
    lam = np.asarray(d["wavelength_nm"], np.float64)
    ep = epoch_of(int(re.search(r"(\d{6})", entry).group(1)))
    c, f = np.nonzero(np.isfinite(ylab).any(-1))
    bright = bright_frames(x)[c, f]
    return (
        (x[c, f].astype(np.float64), lam,
         np.array([sig[(ep, ci)] for ci in c]), np.array([geom[(ep, ci)] for ci in c])),
        c, f, bright,
    )


def score(p, y):
    """Signed bias (mean error), median absolute error, R2."""
    e = p - y
    return np.mean(e), np.median(np.abs(e)), 1 - np.mean(e**2) / np.var(y)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--list-lengths", default="gallery/test_file_lengths.npz")
    ap.add_argument("--nshots", type=int, default=0, help="first N test discharges (0: all)")
    ap.add_argument("--instrument-csv", default="instrument_function_nstx_chers.csv")
    ap.add_argument("--geometry-csv", default="chord_geometric_factor_nstx.csv")
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--fit-only", action="store_true", help="line fits only, no scores")
    ap.add_argument("--out", type=Path, default=Path("gallery/line_fit_baseline"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    fl = np.load(a.list_lengths)
    files, Ts = list(fl["files"]), fl["T"]
    t0 = np.r_[0, np.cumsum(Ts)]
    n = len(files) if a.nshots <= 0 else a.nshots
    ref = load_predictions(DUMPS["FT full"])
    if ref.T != Ts.sum():
        raise SystemExit(f"{a.list_lengths} covers {Ts.sum()} frames, the dumps have {ref.T}")
    C = ref.C
    sig, geom, epoch_of = calibration(a.instrument_csv, a.geometry_csv)

    cache = a.out / f"line_fit_test_n{n}.npz"
    if cache.exists():
        z = np.load(cache)
        lf, bright = z["pred"], z["bright"]
    else:
        lf = np.full((C, t0[n], 2), np.nan)
        bright = np.zeros((C, t0[n]), bool)
        jobs, idx = [], []
        for i in range(n):
            ylab = ref.y[:, t0[i]: t0[i + 1]]
            j, c, f, b = job_for(files[i], Ts[i], ylab, sig, geom, epoch_of)
            jobs.append(j)
            idx.append((c, f + t0[i]))
            bright[c, f + t0[i]] = b
        print(f"{n} discharges, {sum(len(j[0]) for j in jobs)} chord-frames to fit", flush=True)
        with Pool(a.threads) as pool:
            for (c, f), out in zip(idx, pool.imap(fit_block, jobs, chunksize=1)):
                lf[c, f] = out
        np.savez_compressed(cache, pred=lf, bright=bright, files=np.array(files[:n]))
        print(f"wrote {cache}")
    # pseudo-label validity of 9.7 (no chord restriction for T_i here)
    lf[..., 0][~(np.isfinite(lf[..., 0]) & (lf[..., 0] > 0) & (lf[..., 0] < 5000))] = np.nan
    lf[..., 1][~(np.isfinite(lf[..., 1]) & (np.abs(lf[..., 1]) < 400))] = np.nan

    if a.fit_only:
        return
    preds = {}
    for k, v in DUMPS.items():
        preds[k] = ref if k == "FT full" else load_predictions(v)
        if preds[k].T != ref.T or not np.array_equal(preds[k].y, ref.y, equal_nan=True):
            raise SystemExit(f"{v}: frames or BEST fits differ from {DUMPS['FT full']}")
    methods = {"DIII-D frozen": preds["DIII-D frozen"].pred, "line fit": lf}
    methods |= {k: v.pred for k, v in preds.items() if k != "DIII-D frozen"}
    methods = {k: v[:, : t0[n]].astype(np.float64) for k, v in methods.items()}
    y_all = ref.y[:, : t0[n]].astype(np.float64)
    rows = []
    for j, t in enumerate(TARGETS):
        y = y_all[..., j]
        has = np.isfinite(y)
        inter = has & np.logical_and.reduce([np.isfinite(p[..., j]) for p in methods.values()])
        print(f"\n{t} ({UNIT[t]}): {has.sum()} chord-frames with a BEST fit; intersection "
              f"{inter.sum()} ({inter.sum() / has.sum():.1%}), bright in it {(inter & bright).sum()}")
        print(f"  {'subset':13s} {'method':21s} {'valid':>6s} {'n':>9s} {'bias':>8s} {'MedAE':>7s} {'R2':>7s}")
        for subset in ("intersection", "own range", "bright"):
            for name, p in methods.items():
                ok = has & np.isfinite(p[..., j])
                valid = ok.sum() / has.sum()
                if subset == "intersection":
                    ok = inter
                elif subset == "bright":
                    ok = inter & bright
                b, med, r2 = score(p[..., j][ok], y[ok])
                rows.append([t, subset, name, valid, ok.sum(), b, med, r2])
                print(f"  {subset:13s} {name:21s} {valid:6.1%} {ok.sum():9d} {b:+8.1f} {med:7.1f} {r2:7.3f}")
    with open(a.out / f"scores_n{n}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "subset", "method", "valid_fraction", "n_scored", "bias", "median_abs_err", "r2"])
        w.writerows(rows)
    print(f"\nwrote {a.out / f'scores_n{n}.csv'}")


if __name__ == "__main__":
    main()
