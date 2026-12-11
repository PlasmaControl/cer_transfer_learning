"""Joint training vs fine-tuning vs training from scratch (ICML 2027, section 1).

Reads the rows that cer_transfer.analysis.mae_eval appended to
gallery/icml/mae_nstx_val.csv and gallery/icml/mae_d3d_val.csv, assigns each model to a
family by its name, and writes
    gallery/icml/joint_summary.csv   family, machine, n, target, median, lowest and highest (and
                                     mean, std) of the median absolute error over the paired seeds
                                     (the figure: median over the seeds, bars to the lowest and
                                     highest seed), seeds
    figs/icml_joint_mae.{pdf,png}    MAE vs number of NSTX training discharges; top row on
                                     NSTX validation (panels a, b of Fig. 4, drawn by the same
                                     function, plots.scaling_panel), bottom row on DIII-D validation
                                     (log scale, the DIII-D model as a line)
Families (only the paired, seeded subsets; the full set has one run per family):
    finetuned      nstx_rt_init_r<n>_s<k>      DIII-D model fine-tuned on NSTX
    scratch        nstx_scratch64_r<n>_s<k>    NSTX only, from scratch
    joint_init     joint_init_r<n>_s<k>        DIII-D model, then DIII-D + NSTX together
    joint_scratch  joint_scratch_r<n>_s<k>     DIII-D + NSTX together from random weights
    l2sp_a<alpha>  nstx_l2sp_a<alpha>_r<n>_s<k>  fine-tuned with the L2-SP penalty alpha
    d3d            d3d_fixed_dg_rt             the DIII-D model (DIII-D row only, a line)
Runs with another NSTX share (suffix _a<frac>), per-machine normalization (_pm), a fixed
number of epochs (_e<N>) or the plain recipe (_plain) are kept in the summary under their own
family name. The figure shows the families of FIG_FAMILIES: joint training with recipe A2
(joint_init_pm_e200_cos: per-device normalization, NSTX share 0.5, 200 epochs, cosine lr) and L2-SP with
alpha = L2SP_ALPHA.
"MAE" is the median absolute error: T_i in eV, v_tor in km/s.

    pixi run --frozen python -m cer_transfer.analysis.joint_mae
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

N_FULL = 7307
PAT = re.compile(
    r"^(?P<fam>nstx_rt_init|nstx_scratch64|nstx_l2sp_a[0-9.e-]+|joint_init|joint_scratch(?:_plain)?)"
    r"_r(?P<n>\d+|full)(?:_s(?P<s>\d+))?(?P<extra>(?:_a[0-9.]+)?(?:_pm)?(?:_e\d+)?(?:_cos)?)$"
)
FAMILY = {"nstx_rt_init": "finetuned", "nstx_scratch64": "scratch",
          "joint_init": "joint_init", "joint_scratch": "joint_scratch",
          "joint_scratch_plain": "joint_scratch_plain"}
L2SP_ALPHA = "1e-4"  # the strongest penalty that matches fine-tuning on NSTX at 2600 discharges
# (family, role, fmt) in the figure; fmt as in Fig. 4 (scratch "s-" with an open marker,
# fine-tuned "o-"); the role sets color, name and legend order (cer_transfer.figures.style)
FIG_FAMILIES = (("scratch", "scratch", "s-"), ("finetuned", "finetuned", "o-"),
                (f"l2sp_a{L2SP_ALPHA}", "l2sp", "v-"), ("joint_init_pm_e200_cos", "joint_init", "^-"),
                ("joint_scratch", "joint_scratch", "D-"))
D3D_TICKS = {"ti": (50, 100, 200, 500, 1000), "vtor": (2, 5, 10, 20, 50)}  # log y, DIII-D row
SCALING_MAE = Path("gallery/paper/scaling_mae_val.csv")  # the DIII-D model on NSTX (Fig. 4)

def classify(model: str):
    if model == "d3d_fixed_dg_rt":
        return "d3d", np.nan, np.nan
    m = PAT.match(model)
    if not m:
        return None, np.nan, np.nan
    base = m["fam"]
    fam = ("l2sp_" + base[len("nstx_l2sp_"):]) if base.startswith("nstx_l2sp_") else FAMILY[base]
    fam += m["extra"] or ""
    n = N_FULL if m["n"] == "full" else int(m["n"])
    return fam, n, float(m["s"]) if m["s"] else np.nan


def summarise(paths) -> pd.DataFrame:
    frames = [pd.read_csv(p) for p in paths if Path(p).exists()]
    if not frames:
        raise SystemExit("no input rows yet")
    df = pd.concat(frames, ignore_index=True)
    # a model evaluated twice on the same list (requeue): keep the last row
    df = df.drop_duplicates(subset=["model", "machine", "list", "target"], keep="last")
    cls = df["model"].map(classify)
    df["family"] = [c[0] for c in cls]
    df["n"] = [c[1] for c in cls]
    df["seed"] = [c[2] for c in cls]
    df = df[df["family"].notna()]
    # full set: one run per family; subsets: only the paired seeded draws
    df = df[(df["family"] == "d3d") | (df["n"] == N_FULL) | df["seed"].notna()]
    g = df.groupby(["family", "machine", "n", "target"], dropna=False)["mae"]
    out = g.agg(mae_median="median", mae_min="min", mae_max="max", mae_mean="mean",
                mae_std="std", seeds="count").reset_index()
    return out.sort_values(["machine", "target", "family", "n"])


def figure(s: pd.DataFrame, out: Path):
    """Top row: panels a, b of the scaling figure (plots.scaling_panel, as Fig. 4), with the
    joint and L2-SP families added. Bottom row: the same models on DIII-D validation, log y,
    the DIII-D model as a dash-dot line in the panel. Legend above the panels."""
    import matplotlib.pyplot as plt

    from cer_transfer.figures import style
    from cer_transfer.figures.paperfig import PAPER_W
    from cer_transfer.figures.plots import _render, _yerr, scaling_panel

    keys = ("ti", "vtor")
    unit = {"ti": "eV", "vtor": "km/s"}
    xs = sorted(s.loc[s.family != "d3d", "n"].dropna().astype(int).unique())
    zero_nstx = {}  # the DIII-D model on NSTX (label-free readout), the line of Fig. 4
    if SCALING_MAE.exists():
        z = pd.read_csv(SCALING_MAE)
        zero_nstx = z[z.model == "zero_shot"].set_index("target").mae.to_dict()

    def series(mach, k):
        out = []
        for fam, role, fmt in FIG_FAMILIES:
            d = s[(s.machine == mach) & (s.target == k) & (s.family == fam)].sort_values("n")
            if not d.empty:
                out.append((role, fmt, style.NAMES[role],
                            [(int(r.n), r.mae_median, (r.mae_median - r.mae_min, r.mae_max - r.mae_median),
                              r.seeds)
                             for r in d.itertuples()]))
        return out

    def build(ctx):
        small = "xx-small" if ctx == "paper" else "x-small"
        eb = dict(capsize=3, capthick=1.2, elinewidth=1.2, lw=1.5)
        fig = plt.figure(figsize=(PAPER_W, 6.4) if ctx == "paper" else (14, 11), layout="constrained")
        # rows: strip (NSTX), NSTX panels, DIII-D panels
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 5, 5])
        tops, lows, hs = [], [], []
        for i, k in enumerate(keys):
            sym = style.TARGET_SYMBOL[k]
            up, ax, h = scaling_panel(
                fig, gs[1, i], gs[0, i], series("nstx", k), zero_nstx.get(k), style.NAMES["zero_shot"],
                strip_above=True, xs=xs, ctx=ctx, ylabel=f"median error on NSTX,\n{sym} ({unit[k]})",
                zero_tick=lambda z: f"{z:.3g}")
            if i == 0:
                hs = h
            tops.append(up)
            # DIII-D: one log-scaled panel; the errors span a factor of ten, the DIII-D model
            # (no NSTX training) is the dash-dot line inside it
            ax = fig.add_subplot(gs[2, i], sharex=ax)
            ref = s[(s.machine == "d3d_tangential_fixed") & (s.target == k) & (s.family == "d3d")]
            if not ref.empty:
                ax.axhline(float(ref.mae_median.iloc[0]), color=style.COLORS["zero_shot"], ls="-.", lw=1.3)
            for role, fmt, lab, a in series("d3d_tangential_fixed", k):
                ax.errorbar([n for n, *_ in a], [m for _, m, _, _ in a],
                            yerr=_yerr(a), fmt=fmt, color=style.COLORS[role],
                            mfc="none" if role == "scratch" else None,
                            ms=4 if ctx == "paper" else 6, **eb)
            ax.set_yscale("log")
            ax.set_yticks(D3D_TICKS[k], [f"{t:g}" for t in D3D_TICKS[k]])
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
            ax.tick_params(axis="x", rotation=40, labelsize=small if ctx == "paper" else None)
            ax.set_xlabel("NSTX discharges")
            ax.set_ylabel(f"median error on DIII-D,\n{sym} ({unit[k]})")
            lows.append(ax)
        style.ordered_legend(fig, handles=hs, loc="outside upper center", ncol=5,
                             frameon=False, fontsize=small)
        style.panel_letters(tops, x=-0.18, y=1 + 0.16 * 5)  # as Fig. 4
        style.panel_letters(lows, start="c", x=-0.18, y=1.04)
        return fig

    _render(build, out.parent, out.name)

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+",
                    default=["gallery/icml/mae_nstx_val.csv", "gallery/icml/mae_d3d_val.csv"])
    ap.add_argument("--summary", type=Path, default=Path("gallery/icml/joint_summary.csv"))
    ap.add_argument("--fig", type=Path, default=Path("figs/icml_joint_mae"))
    a = ap.parse_args()
    s = summarise(a.inputs)
    s.to_csv(a.summary, index=False)
    with pd.option_context("display.width", 140, "display.max_rows", 200):
        print(s.to_string(index=False))
    print(f"wrote {a.summary}")
    figure(s, a.fig)


if __name__ == "__main__":
    main()
