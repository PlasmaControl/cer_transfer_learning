"""Figure of the MAST study (ICML 2027, fig:mast): median error on the MAST test set against
the number of MAST training discharges.

Reads gallery/icml/mae_mast_test.csv (cer_transfer.analysis.mae_eval on splits/mast_test.txt,
written by slurm/mast_test_eval.sbatch) and draws one panel per target (T_i, v_tor). One line
per start of the MAST training, colored as that start model in the other figures
(cer_transfer.figures.style): from scratch vermillion with open squares, the DIII-D model
orange, the DIII-D+NSTX model (the DIII-D model fine-tuned on all NSTX data) blue, the joint
DIII-D+NSTX model green. Markers: median over the draws (subsets) or training seeds (all
discharges); bars: lowest and highest. Log x axis. Starts without results, and points whose draws are not all
evaluated yet, are left out.

    pixi run --frozen python -m cer_transfer.figures.mast_scaling_fig \
        [--input gallery/icml/mae_mast_test.csv] [--out figs/icml_mast_scaling]
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

DRAWS = 3  # draws per subset size, training seeds with all discharges
N_FULL = 3198  # MAST training discharges after removing the corrupt files
PAT = re.compile(r"^mast_(?P<mode>scratch|ft_d3d|ft_nstx|ft_joint)_r(?P<n>\d+|full)_s(?P<s>\d+)$")
# mode -> (color role in style.COLORS, marker, legend name)
STARTS = {
    "scratch": ("scratch", "s", "from scratch"),
    "ft_d3d": ("zero_shot", "D", "fine-tuned from the DIII-D model"),
    "ft_nstx": ("finetuned", "o", "fine-tuned from the DIII-D+NSTX model"),
    "ft_joint": ("joint_init", "^", "fine-tuned from the joint model"),
}


def summarise(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path).drop_duplicates(["model", "target"], keep="last")
    m = df.model.str.extract(PAT)
    df = df.assign(mode=m["mode"], n=m["n"].map(lambda v: N_FULL if v == "full" else float(v)))
    df = df.dropna(subset=["mode"])
    s = (df.groupby(["mode", "n", "target"]).mae
         .agg(median="median", lo="min", hi="max", count="count").reset_index())
    # a point is drawn once all its draws (training seeds) are evaluated
    part = s[s["count"] < DRAWS]
    if not part.empty:
        print("not drawn yet (incomplete):", sorted({(m, int(n), c) for m, n, c in
                                                   zip(part["mode"], part.n, part["count"])}))
    return s[s["count"] >= DRAWS]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("gallery/icml/mae_mast_test.csv"))
    ap.add_argument("--out", type=Path, default=Path("figs/icml_mast_scaling"))
    a = ap.parse_args()
    s = summarise(a.input)
    print(s.to_string(index=False))

    import matplotlib.pyplot as plt

    from cer_transfer.figures import style
    from cer_transfer.figures.paperfig import PAPER_W
    from cer_transfer.figures.plots import _render

    unit = {"ti": "eV", "vtor": "km/s"}
    xs = sorted(s.n.unique())

    def build(ctx):
        small = "xx-small" if ctx == "paper" else "x-small"
        eb = dict(capsize=2, capthick=1.0, elinewidth=1.0, lw=1.3)
        fig, axes = plt.subplots(1, 2, figsize=(PAPER_W, 2.6) if ctx == "paper" else (14, 5.5),
                                 layout="constrained", sharex=True)
        hs = []
        for ax, k in zip(axes, ("ti", "vtor")):
            for mode, (role, marker, name) in STARTS.items():
                d = s[(s["mode"] == mode) & (s.target == k)].sort_values("n")
                if d.empty:
                    continue
                h = ax.errorbar(d.n, d["median"], yerr=[d["median"] - d.lo, d.hi - d["median"]],
                                fmt=marker + "-", color=style.COLORS[role], label=name,
                                mfc="none" if role == "scratch" else None,
                                ms=3.5 if ctx == "paper" else 7, **eb)
                if k == "ti":
                    hs.append(h)
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{int(x)}" for x in xs])
            ax.xaxis.set_minor_formatter(plt.NullFormatter())
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_ylim(bottom=0)
            ax.set_xlabel("MAST discharges")
            ax.set_ylabel(f"median error on MAST,\n{style.TARGET_SYMBOL[k]} ({unit[k]})")
        fig.legend(hs, [h.get_label() for h in hs], loc="outside upper center", ncol=4,
                   frameon=False, fontsize=small)
        style.panel_letters(axes, x=-0.1, y=1.03)
        return fig

    _render(build, a.out.parent, a.out.name)


if __name__ == "__main__":
    main()
