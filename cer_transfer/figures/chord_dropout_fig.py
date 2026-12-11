"""Figure of the missing-chord study (ICML 2027, section 2).

Reads the CSVs of cer_transfer.analysis.chord_dropout_eval on the NSTX test set
(gallery/icml/chord_dropout_test_*.csv, as tab:chords) and draws the median absolute error against the fraction of chords removed: one column per
removal pattern; rows: T_i on the remaining chords, T_i on the removed chords, then the same
for v_tor. The interpolation baselines (chords == dropped_fitinterp, dropped_interp) stay in the
CSV and in the summary only; the figure shows the models. On the removed chords only the models
trained with removed chords are drawn: a model trained with all chords never saw zeroed spectra,
so its estimate there is meaningless and would only stretch the axis. Training seeds of one model
(<stem>_s<n>, the stem itself being the first seed) are combined: markers at the median over
the seeds, bars from the lowest to the highest seed.
Conventions of the journal figures (cer_transfer.figures.style, plots._render), no new colour:
one fixed encoding per factor, so the models form a 2 x 2 chain.
  start   -> colour and marker of the journal role: from the DIII-D model (fine-tuned) blue,
             filled circles; from scratch vermillion, open squares;
  training -> line style: dashed = the journal training (all chords present),
             solid = trained with removed chords and the chord radius.
Legend order: from scratch before fine-tuned (style.LEGEND_ORDER), journal
training before chord training. Linear axes, legend at the top, panel letters.
A summary CSV lists, per model, pattern and target, the largest drop fraction at which the
remaining-chord MAE stays below 1.5 times its value with all chords present.

    pixi run --frozen python -m cer_transfer.figures.chord_dropout_fig \
        [--inputs gallery/icml/chord_dropout_test_*.csv] [--out figs/icml_chord_dropout]
"""

from __future__ import annotations

import argparse
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd

LIMIT = 1.5  # tolerated increase of the kept-chord MAE
# checkpoint -> (role: colour and marker, training: line style, legend name)
MODELS = {
    "nstx_scratch64_rfull": ("scratch", "journal", "NSTX (7307 discharges) model"),
    "nstx_chord_sc_maskpos_rfull": ("scratch", "chords",
                                    "NSTX (7307 discharges) model, trained with removed chords"),
    "nstx_rt_init_rfull": ("finetuned", "journal", "DIII-D+NSTX (7307 discharges) model"),
    "nstx_chord_ft_pos_rfull": ("finetuned", "chords",
                                "DIII-D+NSTX (7307 discharges) model, trained with removed chords"),
    "nstx_rt_init_r325_s1": ("finetuned", "journal", "DIII-D+NSTX (325 discharges) model"),
    "nstx_scratch64_r325_s1": ("scratch", "journal", "NSTX (325 discharges) model"),
    # MAST (--models mast_ft_d3d_rfull mast_chord_d3d_rfull): both fine-tuned from the DIII-D model
    "mast_ft_d3d_rfull": ("zero_shot", "journal", "DIII-D+MAST (3198 discharges) model"),
    "mast_chord_d3d_rfull": ("zero_shot", "chords",
                             "DIII-D+MAST (3198 discharges) model, trained with removed chords"),
}
DEFAULT_MODELS = ("nstx_scratch64_rfull", "nstx_chord_sc_maskpos_rfull",
                  "nstx_rt_init_rfull", "nstx_chord_ft_pos_rfull")
MARKER = {"finetuned": "o", "scratch": "s", "zero_shot": "D"}  # as Fig. 4 and fig:mast
# trained with all chords: dashed, no markers (markers would hide the dashes); trained with
# removed chords: solid with the role's markers
LINESTYLE = {"journal": (0, (5, 2.5)), "chords": "-"}
HAS_MARKER = {"journal": False, "chords": True}
PATTERN_LABEL = {"random": "random chords", "block": "block of neighbors",
                 "core": "innermost chords", "edge": "outermost chords",
                 "stride": "regular gaps"}


def combine_seeds(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (model stem, pattern, target, chords, drop fraction): median, lowest and
    highest MAE over the training seeds (<stem>_s<n>; the stem alone is a seed too)."""
    df = df.assign(model=df.model.map(lambda m: re.sub(r"_s\d+$", "", m)))
    keys = ["model", "pattern", "target", "chords", "drop_frac"]
    g = df.groupby(keys)
    out = g.agg(mae=("mae", "median"), mae_min=("mae", "min"), mae_max=("mae", "max"),
                actual_frac=("actual_frac", "median"), seeds=("mae", "count")).reset_index()
    return out


def tolerance_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    kept = df[df.chords == "kept"]
    for (model, pat, tgt), d in kept.groupby(["model", "pattern", "target"]):
        d = d.sort_values("actual_frac")
        base = d[d.drop_frac == 0.0].mae
        if base.empty:
            continue
        ok = d[d.mae <= LIMIT * float(base.iloc[0])]
        rows.append({"model": model, "pattern": pat, "target": tgt,
                     "mae_all_chords": float(base.iloc[0]),
                     f"max_drop_frac_within_{LIMIT}x": float(ok.actual_frac.max())})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", nargs="+", default=None)
    ap.add_argument("--models", nargs="+", default=None, help="subset and order of models")
    ap.add_argument("--patterns", nargs="+", default=["random", "block", "edge"])
    ap.add_argument("--out", type=Path, default=Path("figs/icml_chord_dropout"))
    ap.add_argument("--summary", type=Path,
                    default=Path("gallery/icml/chord_dropout_tolerance.csv"))
    a = ap.parse_args()
    paths = a.inputs or sorted(glob.glob("gallery/icml/chord_dropout_test_*.csv"))
    df = combine_seeds(pd.concat([pd.read_csv(p) for p in paths], ignore_index=True))
    print(df.groupby("model").seeds.max().to_string())
    models = a.models or [m for m in DEFAULT_MODELS if m in set(df.model)]

    tol = tolerance_table(df)
    tol.to_csv(a.summary, index=False)
    print(tol.to_string(index=False))
    print(f"wrote {a.summary}")

    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    from cer_transfer.figures import style
    from cer_transfer.figures.paperfig import PAPER_W
    from cer_transfer.figures.plots import _render

    unit = {"ti": "eV", "vtor": "km/s"}
    rows = [(k, part) for k in ("ti", "vtor") for part in ("kept", "dropped")]
    part_name = {"kept": "remaining chords", "dropped": "removed chords"}

    def build(ctx):
        small = "xx-small" if ctx == "paper" else "x-small"
        ms = 4 if ctx == "paper" else 6
        eb = dict(lw=1.5)
        fig, axes = plt.subplots(len(rows), len(a.patterns), squeeze=False, sharex=True, sharey="row",
                                 figsize=(PAPER_W, 6.8) if ctx == "paper" else (16, 14),
                                 layout="constrained")
        hs = {}
        top = [0.0] * len(rows)  # y from 0 to the largest value of the row
        for c, pat in enumerate(a.patterns):
            for r, (k, part) in enumerate(rows):
                ax = axes[r, c]
                for mdl in models:
                    role, train, lab = MODELS.get(mdl, ("finetuned", "chords", mdl))
                    if part == "dropped" and train == "journal":
                        continue  # never saw zeroed chords: its estimate there is meaningless
                    e = df[(df.model == mdl) & (df.pattern == pat) & (df.target == k)
                           & (df.chords == part)].sort_values("actual_frac")
                    mk = dict(marker=MARKER[role], ms=ms, mfc="none" if role == "scratch" else None) \
                        if HAS_MARKER[train] else dict(marker="none")
                    ax.errorbar(e.actual_frac, e.mae, yerr=[e.mae - e.mae_min, e.mae_max - e.mae],
                                ls=LINESTYLE[train], color=style.COLORS[role], capsize=2,
                                elinewidth=1.0, **mk, **eb)
                    # legend sample: the line and marker only (an error bar would hide the dashes)
                    hs[mdl] = Line2D([], [], ls=LINESTYLE[train], color=style.COLORS[role], label=lab,
                                     **mk, **eb)
                top[r] = max(top[r], ax.dataLim.y1)
                if c == 0:
                    ax.set_ylabel(f"{style.TARGET_SYMBOL[k]} ({unit[k]}),\n{part_name[part]}")
                if r == len(rows) - 1:
                    ax.set_xlabel(f"fraction removed:\n{PATTERN_LABEL.get(pat, pat)}")
        for r in range(len(rows)):
            axes[r, 0].set_ylim(0, 1.05 * top[r])
        fig.legend([hs[m] for m in models], [hs[m].get_label() for m in models],
                   loc="outside upper center", ncol=2, frameon=False, fontsize=small,
                   handlelength=4)
        fig.supylabel("median error")
        style.panel_letters(axes, x=-0.12)
        return fig

    _render(build, a.out.parent, a.out.name)


if __name__ == "__main__":
    main()
