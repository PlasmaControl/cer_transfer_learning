"""Joint training vs fine-tuning vs training from scratch (ICML 2027, section 1).

Reads the rows that cer_transfer.analysis.mae_eval appended to
gallery/icml/mae_nstx_val.csv and gallery/icml/mae_d3d_val.csv, assigns each model to a
family by its name, and writes
    gallery/icml/joint_summary.csv   family, machine, n, target, mean and std of the median
                                     absolute error over the paired seeds, seeds
    figs/icml_joint_mae.{pdf,png}    MAE vs number of NSTX training discharges; top row on
                                     NSTX validation, bottom row on DIII-D validation; the
                                     conventions of the scaling figure (cer_transfer.figures.style)
Families (only the paired, seeded subsets; the full set has one run per family):
    finetuned      nstx_rt_init_r<n>_s<k>      DIII-D model fine-tuned on NSTX
    scratch        nstx_scratch64_r<n>_s<k>    NSTX only, from scratch
    joint_init     joint_init_r<n>_s<k>        DIII-D model, then DIII-D + NSTX together
    joint_scratch  joint_scratch_r<n>_s<k>     DIII-D + NSTX together from random weights
    d3d            d3d_fixed_dg_rt             the DIII-D model (DIII-D row only, a line)
Runs with another NSTX share (suffix _a<frac>) or the plain recipe (_plain) are kept in the
summary under their own family name and left out of the figure.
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
    r"^(?P<fam>nstx_rt_init|nstx_scratch64|joint_init|joint_scratch(?:_plain)?)"
    r"_r(?P<n>\d+|full)(?:_s(?P<s>\d+))?(?P<extra>_a[0-9.]+)?$"
)
FAMILY = {"nstx_rt_init": "finetuned", "nstx_scratch64": "scratch",
          "joint_init": "joint_init", "joint_scratch": "joint_scratch",
          "joint_scratch_plain": "joint_scratch_plain"}
# colours, names and legend order come from cer_transfer.figures.style (as every paper
# figure); marker per family, open marker for training from scratch (as in Fig. 4)
FIG_FAMILIES = (("scratch", "s"), ("finetuned", "o"), ("joint_init", "^"),
                ("joint_scratch", "D"))


def classify(model: str):
    if model == "d3d_fixed_dg_rt":
        return "d3d", np.nan, np.nan
    m = PAT.match(model)
    if not m:
        return None, np.nan, np.nan
    fam = FAMILY[m["fam"]] + (m["extra"] or "")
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
    out = g.agg(mae_mean="mean", mae_std="std", seeds="count").reset_index()
    return out.sort_values(["machine", "target", "family", "n"])


def figure(s: pd.DataFrame, out: Path):
    """Same conventions as the MAE panels of the scaling figure (plots.cmd_scaling_targets)."""
    import matplotlib.pyplot as plt

    from cer_transfer.figures import style
    from cer_transfer.figures.paperfig import PAPER_W
    from cer_transfer.figures.plots import _render

    rows = [("nstx", "NSTX"), ("d3d_tangential_fixed", "DIII-D")]
    keys = ("ti", "vtor")
    unit = {"ti": "eV", "vtor": "km/s"}
    names = {**style.NAMES, "scratch": "NSTX model (from scratch)",
             "finetuned": "DIII-D+NSTX model (DIII-D model fine-tuned)"}
    xs = sorted(s.loc[s.family != "d3d", "n"].dropna().astype(int).unique())

    def build(ctx):
        small = "xx-small" if ctx == "paper" else "x-small"
        fig, axes = plt.subplots(2, 2, figsize=(PAPER_W, 4.6) if ctx == "paper" else (14, 9),
                                 sharex=True, layout="constrained")
        eb = dict(capsize=3, capthick=1.2, elinewidth=1.2, lw=1.5)
        hs = {}
        for r, (mach, mname) in enumerate(rows):
            for c, k in enumerate(keys):
                ax = axes[r, c]
                sub = s[(s.machine == mach) & (s.target == k)]
                ref = sub[sub.family == "d3d"]
                if not ref.empty:
                    hs["zero_shot"] = ax.axhline(float(ref.mae_mean.iloc[0]),
                                                 color=style.COLORS["zero_shot"], ls="-.",
                                                 lw=1.3, label=style.NAMES["zero_shot"])
                for fam, mk in FIG_FAMILIES:
                    d = sub[sub.family == fam].sort_values("n")
                    if d.empty:
                        continue
                    hs[fam] = ax.errorbar(d.n, d.mae_mean, yerr=d.mae_std.fillna(0), fmt=f"{mk}-",
                                          color=style.COLORS[fam],
                                          mfc="none" if fam == "scratch" else None,
                                          ms=4 if ctx == "paper" else 6, label=names[fam], **eb)
                ax.set_xscale("log")
                if xs:
                    ax.set_xticks(xs)
                ax.get_xaxis().set_major_formatter(plt.ScalarFormatter())
                ax.minorticks_off()
                ax.tick_params(axis="x", rotation=40, labelsize=small if ctx == "paper" else None)
                ax.set_ylabel(f"{mname}: median error,\n{style.TARGET_SYMBOL[k]} ({unit[k]})")
                if r == 1:
                    ax.set_xlabel("NSTX discharges")
        order = [k for k in style.LEGEND_ORDER if k in hs]
        fig.legend([hs[k] for k in order], [hs[k].get_label() for k in order],
                   loc="outside upper center", ncol=2, frameon=False, fontsize=small)
        style.panel_letters(axes, x=-0.18)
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
