"""Representative NSTX spectra on the native pixels: foreground view (the network
input), the matched background view, the components of the Section 9.7 line fit
and the line shape implied by the BEST fit.

    pixi run --frozen python -m cer_transfer.figures.nstx_spectra_views --shot 137711
"""

from __future__ import annotations

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from joblib import load
from scipy.optimize import least_squares

from cer_transfer.analysis.label_free_calibration import C_KMS, K_EV_PER_NM2, LAMBDA0_NM
from cer_transfer.configs import data_path

PASSIVE_OFFSET = 2  # chord i of the 48-chord active/passive files is chord i + 2 of the 51-chord file


def fits(y, lam, si):
    """The two fits of label_free_calibration.fit_block, returning their parameters."""
    l0 = lam.mean()
    w = 1 / np.sqrt(np.maximum(y - y.min() + 10, 10))
    bg, ip = np.percentile(y, 10), int(np.argmax(y))

    def g(a, mu, t):
        return a * np.exp(-0.5 * (lam - mu) ** 2 / (si**2 + max(t, 0) / K_EV_PER_NM2))

    def active(p):
        return p[0] + p[1] * (lam - l0) + g(*p[2:5])

    def full(p):
        return active(p[:5]) + g(*p[5:8])

    r1 = least_squares(lambda p: (active(p) - y) * w, [bg, 0, y.max() - bg, lam[ip], 300.0],
                       bounds=([-np.inf, -np.inf, 0, lam[0], 0], [np.inf, np.inf, np.inf, lam[-1], 2e4]),
                       max_nfev=200)
    r2 = least_squares(lambda p: (full(p) - y) * w,
                       [bg, 0, y.max() - bg, lam[ip], 300.0, 0.1 * (y.max() - bg), LAMBDA0_NM, 30.0],
                       bounds=([-np.inf, -np.inf, 0, lam[0], 0, 0, LAMBDA0_NM - 0.03, 0],
                               [np.inf, np.inf, np.inf, lam[-1], 2e4, np.inf, LAMBDA0_NM + 0.03, 150.0]),
                       max_nfev=300)
    return r1.x, r2.x, g, l0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", type=int, default=137711)
    ap.add_argument("--chords", type=int, nargs=2, default=(4, 33), help="core, edge (51-chord index)")
    ap.add_argument("--tmin", type=float, default=0.2)
    ap.add_argument("--tmax", type=float, default=0.7)
    ap.add_argument("--rtan", default="figs/chords_Rtan_137711.csv")
    ap.add_argument("--instrument-csv", default="instrument_function_nstx_chers.csv")
    ap.add_argument("--geometry-csv", default="chord_geometric_factor_nstx.csv")
    ap.add_argument("--out", default="figs/nstx_spectra_views")
    a = ap.parse_args()

    f = f"chers_{a.shot}.joblib"
    L = load(data_path(f"chers_nstx_labeled/{f}"))
    P = load(data_path(f"chers_nstx_passive/{f}"))
    lam = np.asarray(L["wavelength_nm"], np.float64)
    t = np.asarray(L["time_s"])
    y_best = np.asarray(L["target"], np.float64) * np.array([1000.0, 1.0])  # T_i eV, v_tor km/s
    r_tan = np.array([float(r["x"]) for r in csv.DictReader(open(a.rtan))])
    cal = list(csv.DictReader(open(a.instrument_csv)))
    ep = next(r["epoch"] for r in cal
              if int(r["valid_from"].split()[1]) <= a.shot <= int(r["valid_to"].split()[1]))
    sig = {int(r["chord_id"][1:]): float(r["sigma_inst_nm"]) for r in cal if r["epoch"] == ep}
    geo = {int(r["chord"]): float(r["g"]) for r in csv.DictReader(open(a.geometry_csv))
           if r["epoch"] == ep and r["is_analysis_radius"] == "1"}

    # one frame for both chords: BEST fits on both, brightest core line in the window
    c0, c1 = a.chords
    x = np.asarray(L["input"], np.float64)
    ok = (t >= a.tmin) & (t <= a.tmax) & np.isfinite(y_best[[c0, c1], :, 0]).all(0)
    bright = x[c0].max(-1) - np.median(x[c0], -1)
    k = int(np.flatnonzero(ok)[np.argmax(bright[ok])])

    plt.rcParams.update({"font.size": 9})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, c, name in zip(axs, (c0, c1), ("core", "edge")):
        fg = x[c, k]
        bgv = np.asarray(P["input"], np.float64)[c - PASSIVE_OFFSET, k]
        si, gg = sig[c], geo[c]
        p1, p2, g, l0 = fits(fg, lam, si)
        lf = np.linspace(lam[0], lam[-1], 600)

        def comp(a_, mu, tt):
            return a_ * np.exp(-0.5 * (lf - mu) ** 2 / (si**2 + max(tt, 0) / K_EV_PER_NM2))

        base = p2[0] + p2[1] * (lf - l0)
        act, pas = comp(*p2[2:5]), comp(*p2[5:8])
        ti_b, v_b = y_best[c, k]
        mu_b = LAMBDA0_NM * (1 + v_b * gg / C_KMS)
        best = base + comp(p2[2], mu_b, ti_b)
        ax.step(lam, fg, where="mid", color="k", lw=1.0, label="foreground view (network input)")
        ax.step(lam, bgv, where="mid", color="0.55", lw=1.0, label="background view (matched chord)")
        ax.plot(lf, base + act + pas, color="#0072B2", lw=1.3, label="9.7 fit: total")
        ax.plot(lf, base + act, color="#E69F00", lw=1.0, ls="-", label="9.7 fit: baseline + active")
        ax.plot(lf, base + pas, color="#CC79A7", lw=1.0, ls="-", label="9.7 fit: baseline + passive at rest")
        ax.plot(lf, best, color="#D55E00", lw=1.0, ls="--", label="BEST $T_i$, $v_{tor}$ (fit amplitude)")
        ax.axvline(LAMBDA0_NM, color="0.7", lw=0.6, ls=":")
        ax.set_xlabel("wavelength (nm), native pixels")
        ax.set_title(f"{name}: $R_{{tan}}$ = {r_tan[c]:.2f} m, t = {t[k]:.3f} s\n"
                     f"9.7 fit: {p1[4]:.0f} eV, "
                     f"{C_KMS * (p2[3] - LAMBDA0_NM) / LAMBDA0_NM / gg:.0f} km/s; "
                     f"BEST: {ti_b:.0f} eV, {v_b:.0f} km/s", fontsize=8, loc="left")
    axs[0].set_ylabel("counts")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, frameon=False, fontsize=7.5)
    fig.savefig(a.out + ".pdf")
    fig.savefig(a.out + ".png", dpi=150)
    print(f"shot {a.shot}, frame {k} (t = {t[k]:.3f} s), epoch {ep}: wrote {a.out}.pdf/.png")


if __name__ == "__main__":
    main()
