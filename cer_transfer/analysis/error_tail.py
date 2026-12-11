"""What the error bars mean (NSTX test set).

1. ``percentiles``: 50th/95th/99th percentile of |model - BEST| per model and radius region,
   and the error against the reported BEST uncertainty sigma_fit (|e| / sigma_fit).
2. ``coverage``: share of BEST targets inside the nominal 68 % and 95 % intervals of the
   predicted standard deviation (pred +- 1 sigma, +- 1.96 sigma), by radius and by line
   signal (peak S/N of the raw spectrum), zero-shot and fine-tuned.
3. ``tail``: spot check of the largest 1 % of the errors of the fine-tuned model on every
   ``--every``-th test discharge. For each tail cell the raw spectrum is compared with two
   line shapes, one from the BEST values and one from the model values (Gaussian of width
   sqrt(sigma_inst^2 + T/K) at the Doppler shift of v_tor*g, plus a cold passive Gaussian at
   rest and a linear baseline; amplitudes by linear least squares). The shape with the
   smaller residual indicates which of the two values the spectrum supports. Cells are also
   flagged as low signal (peak S/N < 30) and as isolated in time (BEST value differs from
   the mean of the fits before and after by more than the model does).

    pixi run --frozen python -u -m cer_transfer.analysis.error_tail all
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path

import joblib
import numpy as np

from cer_transfer.analysis.label_free_calibration import C_KMS, K_EV_PER_NM2, LAMBDA0_NM
from cer_transfer.configs import data_path
from cer_transfer.figures.common import load_predictions

DUMPS = {
    "zero-shot": "gallery/zs_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_nstx_test.npz",
    "fine-tuned full": "gallery/ft_test_nstx_rt_init_rfull.npz",
    "scratch full": "gallery/scratch_test_nstx_scratch64_rfull.npz",
}
TARGETS = ("ti", "vtor")
UNIT = {"ti": "eV", "vtor": "km/s"}
REGIONS = (("core < 1.3 m", 0, 1.3), ("1.3-1.45 m", 1.3, 1.45), ("edge > 1.45 m", 1.45, 9))
SNR_BINS = (0, 10, 30, 100, 300, 1e9)


def read_list(p):
    return [ln.strip() for ln in open(p) if ln.strip() and not ln.startswith("#")]


def peak_snr(x):
    bg = np.percentile(x, 10, -1)
    noise = np.median(np.abs(np.diff(x, axis=-1)), -1) + 1e-9
    return (x.max(-1) - bg) / noise


def percentiles(a, r):
    rows = []
    ref = load_predictions(DUMPS["fine-tuned full"])
    for name, path in DUMPS.items():
        d = ref if name == "fine-tuned full" else load_predictions(path)
        for j, t in enumerate(TARGETS):
            y, p, s = d.y[..., j], d.pred[..., j], d.sigma[..., j]
            for reg, lo, hi in (("all", 0, 9),) + REGIONS:
                sel = ((r >= lo) & (r < hi))[:, None] & np.isfinite(y) & np.isfinite(p)
                e = np.abs(p[sel] - y[sel])
                q = np.percentile(e, [50, 95, 99])
                es = e / s[sel]
                rows.append([name, t, reg, sel.sum(), *q, np.median(es), np.mean(es < 1), np.mean(es < 2)])
    print(f"{'model':16s} {'tgt':4s} {'region':14s} {'n':>8s} {'p50':>7s} {'p95':>7s} {'p99':>7s} "
          f"{'med|e|/sig':>10s} {'|e|<sig':>7s} {'|e|<2sig':>8s}")
    for r_ in rows:
        print(f"{r_[0]:16s} {r_[1]:4s} {r_[2]:14s} {r_[3]:8d} {r_[4]:7.1f} {r_[5]:7.1f} {r_[6]:7.1f} "
              f"{r_[7]:10.2f} {r_[8]:7.1%} {r_[9]:8.1%}")
    with open(a.out / "error_percentiles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "target", "region", "n", "p50", "p95", "p99", "median_abs_err_over_sigma_fit",
                    "frac_within_sigma_fit", "frac_within_2sigma_fit"])
        w.writerows(rows)


def snr_of_test(a, files, T):
    """Peak S/N per chord-frame on every --every-th test discharge (others NaN)."""
    cache = a.out / f"snr_every{a.every}.npy"
    if cache.exists():
        return np.load(cache)
    off = np.r_[0, np.cumsum(T)]
    snr = np.full((51, off[-1]), np.nan, np.float32)
    for i in range(0, len(files), a.every):
        x = np.asarray(joblib.load(data_path(files[i]))["input"], np.float32)
        snr[:, off[i] : off[i + 1]] = peak_snr(x)
    np.save(cache, snr)
    return snr


def coverage(a, r):
    fl = np.load("gallery/test_file_lengths.npz")
    files, T = list(fl["files"]), fl["T"]
    snr = snr_of_test(a, files, T)
    rows = []
    for name in ("zero-shot", "fine-tuned full"):
        d = load_predictions(DUMPS[name])
        for j, t in enumerate(TARGETS):
            y, p, s = d.y[..., j], d.pred[..., j], d.pred_sigma[..., j]
            ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(s)
            z = np.abs(p - y) / s
            groups = [("all", ok)]
            groups += [(f"R {lo}-{hi}", ok & ((r >= lo) & (r < hi))[:, None]) for _, lo, hi in REGIONS]
            groups += [(f"S/N {SNR_BINS[k]}-{SNR_BINS[k + 1]:.0f}", ok & (snr >= SNR_BINS[k]) & (snr < SNR_BINS[k + 1]))
                       for k in range(len(SNR_BINS) - 1)]
            for g, sel in groups:
                if sel.sum() < 100:
                    continue
                zz = z[sel]
                rows.append([name, t, g, sel.sum(), np.mean(zz < 1), np.mean(zz < 1.96), np.median(s[sel])])
    print(f"\n{'model':16s} {'tgt':4s} {'group':16s} {'n':>8s} {'in 68%':>7s} {'in 95%':>7s} {'med sigma':>9s}")
    for r_ in rows:
        print(f"{r_[0]:16s} {r_[1]:4s} {r_[2]:16s} {r_[3]:8d} {r_[4]:7.1%} {r_[5]:7.1%} {r_[6]:9.1f}")
    with open(a.out / "interval_coverage.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "target", "group", "n", "frac_in_68", "frac_in_95", "median_pred_sigma"])
        w.writerows(rows)


def shape_residual(spec, lam, si, T, v, g, curve=False):
    """Residual sum of squares of baseline + active Gaussian (T, v) + cold passive Gaussian,
    amplitudes and baseline by linear least squares, weights as in label_free_calibration."""
    l0 = lam.mean()
    if not (np.isfinite(T) and np.isfinite(v)) or T < 0:
        return (np.nan, None) if curve else np.nan
    mu = LAMBDA0_NM * (1 + v * g / C_KMS)
    act = np.exp(-0.5 * (lam - mu) ** 2 / (si**2 + T / K_EV_PER_NM2))
    pas = np.exp(-0.5 * (lam - LAMBDA0_NM) ** 2 / (si**2 + 30.0 / K_EV_PER_NM2))
    A = np.c_[np.ones_like(lam), lam - l0, act, pas]
    w = 1 / np.sqrt(np.maximum(spec - spec.min() + 10, 10))
    coef, *_ = np.linalg.lstsq(A * w[:, None], spec * w, rcond=None)
    coef[2:] = np.maximum(coef[2:], 0)
    res = float(np.sum(((A @ coef - spec) * w) ** 2))
    return (res, A @ coef) if curve else res


def tail(a, r):
    fl = np.load("gallery/test_file_lengths.npz")
    files, T = list(fl["files"]), fl["T"]
    off = np.r_[0, np.cumsum(T)]
    d = load_predictions(DUMPS["fine-tuned full"])
    cal = list(csv.DictReader(open("instrument_function_nstx_chers.csv")))
    epochs = sorted({(int(q["valid_from"].split()[1]), int(q["valid_to"].split()[1]), q["epoch"]) for q in cal})
    sig = {(q["epoch"], int(q["chord_id"][1:])): float(q["sigma_inst_nm"]) for q in cal}
    geom = {(q["epoch"], int(q["chord"])): float(q["g"]) for q in csv.DictReader(open("chord_geometric_factor_nstx.csv"))
            if q["is_analysis_radius"] == "1"}
    rows = []
    for j, t in enumerate(TARGETS):
        y, p = d.y[..., j], d.pred[..., j]
        e = np.abs(p - y)
        thr = np.nanpercentile(e, 99)
        cols = np.concatenate([np.arange(off[i], off[i + 1]) for i in range(0, len(files), a.every)])
        cc, ff = np.nonzero(np.isfinite(e[:, cols]) & (e[:, cols] >= thr))
        ff = cols[ff]
        fid = np.searchsorted(off, ff, side="right") - 1
        print(f"\n{t}: 99th percentile |e| = {thr:.1f} {UNIT[t]}; {len(cc)} tail cells on every {a.every}th discharge")
        for i in np.unique(fid):
            x = np.asarray(joblib.load(data_path(files[i]))["input"], np.float64)
            lam = np.asarray(joblib.load(data_path(files[i]), mmap_mode="r")["wavelength_nm"], np.float64)
            shot = int(re.search(r"(\d{6})", files[i]).group(1))
            ep = next(q for lo, hi, q in epochs if lo <= shot <= hi)
            for c, f in zip(cc[fid == i], ff[fid == i]):
                k = f - off[i]
                spec = x[c, k]
                snr = float(peak_snr(spec[None])[0])
                si, g = sig[(ep, c)], geom[(ep, c)]
                yb, pm = d.y[c, f], d.pred[c, f]
                res_best = shape_residual(spec, lam, si, *yb, g)
                res_model = shape_residual(spec, lam, si, *pm, g)
                # isolated in time: neighbouring fits (+-1, +-2 frames) of the same chord
                nb = [d.y[c, f + s, j] for s in (-2, -1, 1, 2) if off[i] <= f + s < off[i + 1]]
                nb = np.array([v for v in nb if np.isfinite(v)])
                iso = bool(nb.size and abs(y[c, f] - nb.mean()) > abs(p[c, f] - nb.mean()))
                rows.append([t, shot, c, r[c], k, y[c, f], p[c, f], d.sigma[c, f, j], snr, res_best, res_model,
                             int(snr < 30), int(iso), int(nb.size), tuple(map(float, yb)), tuple(map(float, pm))])
    with open(a.out / "tail_spot_check.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "shot", "chord", "r_tan_m", "frame", "best", "model", "sigma_fit", "peak_snr",
                    "resid_best_shape", "resid_model_shape", "low_signal", "best_isolated_in_time", "n_neighbour_fits"])
        w.writerows([q[:14] for q in rows])
    for t in TARGETS:
        R = [q for q in rows if q[0] == t]
        rb = np.array([q[9] for q in R]); rm = np.array([q[10] for q in R])
        ok = np.isfinite(rb) & np.isfinite(rm)
        model_better = (rm < rb)[ok]
        low = np.array([q[11] for q in R]); iso = np.array([q[12] for q in R])
        sigrel = np.array([abs(q[6] - q[5]) / q[7] for q in R])
        print(f"{t}: {len(R)} tail cells | spectrum closer to the model's line shape: {model_better.mean():.0%} "
              f"| low signal (S/N<30): {low.mean():.0%} | BEST isolated in time: {iso.mean():.0%} "
              f"| |e| < 2 sigma_fit: {np.mean(sigrel < 2):.0%} | R_tan > 1.45 m: {np.mean([q[3] > 1.45 for q in R]):.0%}")
        mb = np.where(ok, rm < rb, False)
        cats = np.where(low == 1, "low signal", np.where(mb, "spectrum supports model", "spectrum supports BEST"))
        for cat in ("low signal", "spectrum supports model", "spectrum supports BEST"):
            print(f"   {cat:24s} {np.mean(cats == cat):.0%}")
    if a.plot:
        plot_examples(a, rows, files, off, sig, geom, epochs)


def plot_examples(a, rows, files, off, sig, geom, epochs):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(2, 4, figsize=(11, 5.2), layout="constrained")
    for row_ax, t in zip(axs, TARGETS):
        R = [q for q in rows if q[0] == t and np.isfinite(q[9]) and np.isfinite(q[10]) and q[11] == 0]
        pick = [R[i] for i in rng.choice(len(R), min(4, len(R)), replace=False)]
        for ax, q in zip(row_ax, pick):
            shot, c, k = q[1], q[2], q[4]
            e = next(f for f in files if f"_{shot}." in f)
            dd = joblib.load(data_path(e))
            spec = np.asarray(dd["input"][c, k], float)
            lam = np.asarray(dd["wavelength_nm"], float)
            ep = next(x for lo, hi, x in epochs if lo <= shot <= hi)
            si, g = sig[(ep, c)], geom[(ep, c)]
            fb = np.asarray(q[14]); fm = np.asarray(q[15])
            rb, cb = shape_residual(spec, lam, si, *fb, g, curve=True)
            rmod, cm = shape_residual(spec, lam, si, *fm, g, curve=True)
            ax.step(lam, spec, where="mid", color="k", lw=0.9, label="spectrum")
            if cb is not None:
                ax.plot(lam, cb, color="#D55E00", lw=1.1, ls="--", label="BEST values")
            if cm is not None:
                ax.plot(lam, cm, color="#0072B2", lw=1.1, label="model values")
            ax.set_title(f"{shot} ch {c} ({q[3]:.2f} m), S/N {q[8]:.0f}\n"
                         f"BEST {fb[0]:.0f} eV, {fb[1]:.0f} km/s | model {fm[0]:.0f} eV, {fm[1]:.0f} km/s",
                         fontsize=6.5, loc="left")
            ax.text(0.02, 0.96, f"tail in {t}\nresidual BEST {rb:.0f}\nresidual model {rmod:.0f}",
                    transform=ax.transAxes, fontsize=6.5, va="top")
            ax.tick_params(labelsize=7)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(a.out / "tail_examples.png", dpi=140)
    fig.savefig(a.out / "tail_examples.pdf")
    print(f"wrote {a.out}/tail_examples.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["percentiles", "coverage", "tail", "all"])
    ap.add_argument("--every", type=int, default=5, help="every n-th test discharge for spectra")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--chords", default="figs/chords_Rtan_137711.csv")
    ap.add_argument("--out", type=Path, default=Path("gallery/error_tail"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    r = np.genfromtxt(a.chords, delimiter=",", names=True)["x"]
    if a.what in ("percentiles", "all"):
        percentiles(a, r)
    if a.what in ("coverage", "all"):
        coverage(a, r)
    if a.what in ("tail", "all"):
        tail(a, r)


if __name__ == "__main__":
    main()
