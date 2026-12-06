"""Figure of the missing-chord study (ICML 2027, section 2).

Reads the CSVs of cer_transfer.analysis.chord_dropout_eval (gallery/icml/chord_dropout_val_*.csv)
and draws the median absolute error against the fraction of chords removed: one column per
drop pattern, one row per target. Per model: solid line = kept chords, dashed = dropped chords
(the model's own output there). The two baselines for the dropped chords are drawn for the
first model only: dash-dot = its outputs at the kept chords interpolated in radius, black
dotted = targets (conventional fits) of the kept chords interpolated in radius (no model).
Conventions of the paper figures: cer_transfer.figures.style and plots._render.
A summary CSV lists, per model, pattern and target, the largest drop fraction at which the
kept-chord MAE stays below 1.5 times its value with all chords present.

    pixi run --frozen python -m cer_transfer.figures.chord_dropout_fig \
        [--inputs gallery/icml/chord_dropout_val_*.csv] [--out figs/icml_chord_dropout]
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

LIMIT = 1.5  # tolerated increase of the kept-chord MAE
# colours and names from cer_transfer.figures.style (as every paper figure); the run size
# by marker: filled = all NSTX data, open = 325 discharges
MODELS = {  # checkpoint -> (role, label, open marker)
    "nstx_rt_init_rfull": ("finetuned", "DIII-D+NSTX model, all NSTX data", False),
    "nstx_scratch64_rfull": ("scratch", "NSTX model, all NSTX data", False),
    "nstx_rt_init_r325_s1": ("finetuned", "DIII-D+NSTX model, 325 discharges", True),
    "nstx_scratch64_r325_s1": ("scratch", "NSTX model, 325 discharges", True),
}
MARKER = {"finetuned": "o", "scratch": "s"}
PATTERN_LABEL = {"random": "random chords", "block": "block of neighbours",
                 "core": "innermost chords", "edge": "outermost chords",
                 "stride": "regular gaps"}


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
    paths = a.inputs or sorted(glob.glob("gallery/icml/chord_dropout_val_*.csv"))
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    models = a.models or list(dict.fromkeys(df.model))

    tol = tolerance_table(df)
    tol.to_csv(a.summary, index=False)
    print(tol.to_string(index=False))
    print(f"wrote {a.summary}")

    import matplotlib.ticker
    import matplotlib.pyplot as plt

    from cer_transfer.figures import style
    from cer_transfer.figures.paperfig import PAPER_W
    from cer_transfer.figures.plots import _render

    unit = {"ti": "eV", "vtor": "km/s"}

    def build(ctx):
        small = "xx-small" if ctx == "paper" else "x-small"
        ms = 3 if ctx == "paper" else 6
        fig, axes = plt.subplots(2, len(a.patterns), squeeze=False, sharex=True, sharey="row",
                                 figsize=(PAPER_W, 4.6) if ctx == "paper" else (16, 9),
                                 layout="constrained")
        for c, pat in enumerate(a.patterns):
            for r, k in enumerate(("ti", "vtor")):
                ax = axes[r, c]
                for i, mdl in enumerate(models):
                    role, lab, hollow = MODELS.get(mdl, ("finetuned", mdl, False))
                    col = style.COLORS[role]
                    d = df[(df.model == mdl) & (df.pattern == pat) & (df.target == k)]
                    for part, ls, what in (("kept", "-", "kept chords"),
                                           ("dropped", "--", "removed chords")):
                        e = d[d.chords == part].sort_values("actual_frac")
                        ax.plot(e.actual_frac, e.mae, ls, color=col, marker=MARKER[role], ms=ms,
                                mfc="none" if hollow else None, lw=1.2, label=f"{lab}: {what}")
                    if i == 0:  # baselines for the removed chords
                        e = d[d.chords == "dropped_interp"].sort_values("actual_frac")
                        ax.plot(e.actual_frac, e.mae, "-.", color=col, lw=1.2,
                                label=f"{lab}: its kept-chord outputs interpolated in radius")
                        e = d[d.chords == "dropped_fitinterp"].sort_values("actual_frac")
                        ax.plot(e.actual_frac, e.mae, ":", color=style.COLORS["fit"], lw=1.3,
                                label="targets of the kept chords interpolated in radius")
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
                ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
                ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
                if c == 0:
                    ax.set_ylabel(f"median error, {style.TARGET_SYMBOL[k]} ({unit[k]})")
                if r == 1:
                    ax.set_xlabel(f"fraction removed:\n{PATTERN_LABEL.get(pat, pat)}")
        h, l_ = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l_, loc="outside upper center", ncol=2, frameon=False, fontsize=small)
        style.panel_letters(axes, x=-0.12)
        return fig

    _render(build, a.out.parent, a.out.name)


if __name__ == "__main__":
    main()
