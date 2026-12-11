"""Where can the NSTX estimates be trusted? Three checks on held-out data.

1. ``coverage``: share of chord-frame cells with a BEST fit, by tangency radius and
   beam state (NBI on, NBI off between the first and last beam-on frame, outside),
   on the NSTX test set.
2. ``perchord``: per-chord error of the zero-shot model (DIII-D model + label-free
   readout) and of the model fine-tuned on all NSTX discharges against BEST:
   median absolute error, signed bias (mean error), R2 and the target spread.
3. ``mask``: masked-chord control. One chord's spectrum is replaced by a flat
   spectrum at its own per-frame median (line removed, continuum kept) during a
   beam-on interval, or for the whole discharge; the model output at that chord is
   compared with the unmasked output and with BEST.

    pixi run --frozen python -u -m cer_transfer.analysis.trust_regions all
"""

from __future__ import annotations

import argparse
import csv
import tempfile
from pathlib import Path

import joblib
import numpy as np

from cer_transfer.configs import data_path
from cer_transfer.figures.common import load_predictions

R_EDGES = (0.0, 1.0, 1.2, 1.3, 1.4, 1.45, 1.5, 9.0)
TARGETS = ("ti", "vtor")
UNIT = {"ti": "eV", "vtor": "km/s"}
DUMPS = {
    "zero-shot": "gallery/zs_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_nstx_test.npz",
    "fine-tuned full": "gallery/ft_test_nstx_rt_init_rfull.npz",
}


def beam_state(p, on_mw=0.5):
    """0 = NBI on, 1 = NBI off between first and last beam-on frame, 2 = outside."""
    on = p > on_mw
    s = np.full(p.shape, 2, np.int8)
    if on.any():
        i0, i1 = np.flatnonzero(on)[[0, -1]]
        s[i0 : i1 + 1] = 1
    s[on] = 0
    return s


def coverage(a, r):
    fl = np.load(a.lengths)
    files, Ts = list(fl["files"]), fl["T"]
    d = load_predictions(DUMPS["fine-tuned full"])
    has = np.isfinite(d.y[..., 0]) | np.isfinite(d.y[..., 1])
    state = np.concatenate(
        [beam_state(np.asarray(joblib.load(data_path(f))["nbi_power_MW"], float)[:T])
         for f, T in zip(files, Ts)]
    )
    rows = []
    rb = np.digitize(r, R_EDGES) - 1
    names = ("NBI on", "NBI off (inside)", "outside NBI")
    print(f"\ncells: {has.size}, with a BEST fit {has.mean():.1%}; "
          f"frames NBI on {np.mean(state == 0):.1%}, off inside {np.mean(state == 1):.1%}, "
          f"outside {np.mean(state == 2):.1%}")
    print(f"{'R_tan (m)':>12s} {'chords':>6s} " + " ".join(f"{n:>17s}" for n in names) + f" {'all':>7s}")
    for b in range(len(R_EDGES) - 1):
        cs = np.flatnonzero(rb == b)
        if not cs.size:
            continue
        fr = [has[cs][:, state == s].mean() for s in range(3)]
        tot = has[cs].mean()
        lab = f"{R_EDGES[b]:.2f}-{R_EDGES[b + 1]:.2f}".replace("0.00-", "<").replace("-9.00", "+")
        print(f"{lab:>12s} {cs.size:6d} " + " ".join(f"{f:17.1%}" for f in fr) + f" {tot:7.1%}")
        rows.append([lab, cs.size, *fr, tot])
    fr = [has[:, state == s].mean() for s in range(3)]
    print(f"{'all':>12s} {len(r):6d} " + " ".join(f"{f:17.1%}" for f in fr) + f" {has.mean():7.1%}")
    rows.append(["all", len(r), *fr, has.mean()])
    with open(a.out / "coverage_nstx_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["r_tan_m", "n_chords", "valid_nbi_on", "valid_nbi_off_inside", "valid_outside", "valid_all"])
        w.writerows(rows)


def perchord(a, r):
    rows = []
    for name, path in DUMPS.items():
        d = load_predictions(path)
        for j, t in enumerate(TARGETS):
            for c in range(d.C):
                y, p = d.y[c, :, j].astype(float), d.pred[c, :, j].astype(float)
                ok = np.isfinite(y) & np.isfinite(p)
                if ok.sum() < 20:
                    continue
                e = p[ok] - y[ok]
                rows.append([name, t, c, r[c], ok.sum(), np.median(np.abs(e)), e.mean(),
                             1 - np.mean(e**2) / np.var(y[ok]), y[ok].std(), np.median(y[ok])])
    with open(a.out / "perchord_nstx_test.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "target", "chord", "r_tan_m", "n", "median_abs_err", "bias", "r2",
                    "target_std", "target_median"])
        w.writerows(rows)
    print("\nper chord, R_tan >= 1.40 m (v_tor in km/s, T_i in eV)")
    print(f"{'model':16s} {'tgt':4s} {'ch':>3s} {'R':>5s} {'n':>7s} {'MedAE':>7s} {'bias':>7s} "
          f"{'R2':>6s} {'std(y)':>7s} {'med(y)':>7s}")
    for row in rows:
        if row[3] >= 1.40:
            print(f"{row[0]:16s} {row[1]:4s} {row[2]:3d} {row[3]:5.2f} {row[4]:7d} {row[5]:7.1f} "
                  f"{row[6]:+7.1f} {row[7]:6.2f} {row[8]:7.1f} {row[9]:7.1f}")


def mask(a, r_unused):
    from cer_transfer.inference import load_model, predict_file

    m = load_model(a.checkpoint, "cpu")
    f = data_path(f"chers_nstx_labeled/chers_{a.shot}.joblib")
    d = joblib.load(f)
    x = np.asarray(d["input"], np.float32)
    T = x.shape[1]
    t = a.t_offset + 0.005 * np.arange(T)  # experimental time as in the figures
    rt = np.array([float(v) for v in np.genfromtxt(a.chords, delimiter=",", names=True)["x"]])
    c = int(np.argmin(np.abs(rt - a.r)))
    win = (t >= a.t_mask[0]) & (t <= a.t_mask[1])
    ev = (t >= a.t_event[0]) & (t <= a.t_event[1])
    out = {}
    with tempfile.TemporaryDirectory(dir=a.out.resolve()) as tmp:
        for name, sel in (("full", None), ("masked interval", win), ("masked discharge", np.ones(T, bool))):
            dd = dict(d)
            if sel is not None:
                xm = x.copy()
                xm[c, sel] = np.median(x[c, sel], axis=-1, keepdims=True)
                dd["input"] = xm
            p = Path(tmp) / f"{name.replace(' ', '_')}.joblib"
            joblib.dump(dd, p)
            out[name] = predict_file(m, p)
    y = out["full"].y
    Tp = y.shape[1]
    win, ev, t = win[:Tp], ev[:Tp], t[:Tp]
    print(f"\nshot {a.shot}, chord {c} (R_tan {rt[c]:.3f} m), masked {a.t_mask[0]}-{a.t_mask[1]} s, "
          f"event {a.t_event[0]}-{a.t_event[1]} s; NBI on in mask window: "
          f"{np.mean(np.asarray(d['nbi_power_MW'])[:Tp][win] > 0.5):.0%}")
    rows = []
    for j, tg in enumerate(TARGETS):
        yy = y[c, :, j]
        full = out["full"].pred[c, :, j]
        for name, res in out.items():
            p = res.pred[c, :, j]
            for wname, w in (("mask window", win), ("event", ev)):
                ok = w & np.isfinite(yy)
                mae = np.median(np.abs(p[ok] - yy[ok])) if ok.any() else np.nan
                bias = np.mean(p[ok] - yy[ok]) if ok.any() else np.nan
                dfull = np.median(np.abs(p[w] - full[w]))
                # change across the event: last minus first third of the event window, model vs BEST
                rows.append([tg, name, wname, ok.sum(), mae, bias, dfull])
                print(f"  {tg:4s} {name:17s} {wname:11s} n_BEST={ok.sum():3d}  MedAE vs BEST "
                      f"{mae:7.1f} {UNIT[tg]}  bias {bias:+7.1f}  median |masked - full| {dfull:6.1f}")
        # neighbours: does masking c change them?
        for cn in (c - 1, c + 1):
            dn = np.median(np.abs(out["masked interval"].pred[cn, win, j] - out["full"].pred[cn, win, j]))
            print(f"  {tg:4s} neighbour chord {cn} (R {rt[cn]:.3f} m): median |masked - full| {dn:.2f} {UNIT[tg]}")
    with open(a.out / f"mask_{a.shot}_chord{c}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["target", "variant", "window", "n_best", "median_abs_err", "bias", "median_abs_diff_to_full"])
        w.writerows(rows)
    np.savez_compressed(a.out / f"mask_{a.shot}_chord{c}.npz", t=t, chord=c, r_tan=rt[c], y=y[c],
                        **{k.replace(" ", "_"): v.pred[c] for k, v in out.items()},
                        **{k.replace(" ", "_") + "_sigma": v.pred_sigma[c] for k, v in out.items()},
                        mask_window=np.array(a.t_mask), event_window=np.array(a.t_event))
    plot_mask(a, t, c, rt[c], y[c], out, win)


def plot_mask(a, t, c, rc, y, out, win):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cer_transfer.figures import style

    col = {"full": style.COLORS["finetuned"], "masked interval": style.COLORS["scratch"],
           "masked discharge": style.COLORS["zero_shot"]}
    fig, axs = plt.subplots(2, 1, figsize=(6.5, 4.6), sharex=True, layout="constrained")
    for ax, j, tg in zip(axs, (1, 0), ("vtor", "ti")):
        ax.axvspan(*a.t_mask, color="0.92", lw=0, label="chord masked")
        sc = style.TARGET_SCALE[tg]  # T_i eV -> keV
        for name, res in out.items():
            ax.plot(t, res.pred[c, :, j] * sc, color=col[name], lw=1.2, label=f"model, {name}")
        ok = np.isfinite(y[:, j])
        ax.errorbar(t[ok], y[ok, j] * sc, yerr=out["full"].sigma[c, ok, j] * sc, fmt="o", ms=3, color="k",
                    lw=0.8, label="BEST fit")
        ax.set_ylabel(f"{style.TARGET_LABEL[tg]}")
        ax.set_xlim(a.t_mask[0] - 0.1, a.t_mask[1] + 0.1)
    axs[-1].set_xlabel(style.TIME_LABEL)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside upper center", ncol=3, frameon=False, fontsize="small")
    axs[0].set_title(f"NSTX {a.shot}, chord {c} ($R_\\mathrm{{tan}}$ = {rc:.2f} m)", fontsize="medium", loc="left")
    for ext in ("pdf", "png"):
        fig.savefig(a.out / f"mask_{a.shot}_chord{c}.{ext}", dpi=150)
    print(f"wrote {a.out}/mask_{a.shot}_chord{c}.pdf")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["coverage", "perchord", "mask", "all"])
    ap.add_argument("--lengths", default="gallery/test_file_lengths.npz")
    ap.add_argument("--chords", default="figs/chords_Rtan_137711.csv")
    ap.add_argument("--checkpoint", default="cer_ckpts/nstx_rt_init_rfull.pt")
    ap.add_argument("--shot", type=int, default=116939)
    ap.add_argument("--r", type=float, default=1.10, help="R_tan of the masked chord (m)")
    ap.add_argument("--mask-chords", default="figs/chords_Rtan_116939.csv")
    ap.add_argument("--t-offset", type=float, default=-0.235)
    ap.add_argument("--t-mask", type=float, nargs=2, default=(0.33, 0.47))
    ap.add_argument("--t-event", type=float, nargs=2, default=(0.37, 0.445))
    ap.add_argument("--out", type=Path, default=Path("gallery/trust_regions"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    r = np.genfromtxt(a.chords, delimiter=",", names=True)["x"]
    if a.what in ("coverage", "all"):
        coverage(a, r)
    if a.what in ("perchord", "all"):
        perchord(a, r)
    if a.what in ("mask", "all"):
        a.chords = a.mask_chords
        mask(a, r)


if __name__ == "__main__":
    main()
