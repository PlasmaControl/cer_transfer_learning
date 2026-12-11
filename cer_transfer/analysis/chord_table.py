"""Table of the missing-chord study (ICML 2027): median error on the removed chords.

Reads the CSVs of cer_transfer.analysis.chord_dropout_eval and writes, for each removal
pattern and fraction, the median absolute error of T_i (eV) and v_tor (km/s) on the removed
chords for the models of the figure (cer_transfer.figures.chord_dropout_fig) and for the
interpolation in radius of the last model's own outputs on the remaining chords (needs no
fit; the interpolation of the targets, dropped_fitinterp, stays in the CSVs only). A last block gives the error on the remaining chords. Outputs a CSV and a
LaTeX tabular (booktabs) in the layout of icml2027.tex (T_i block, then v_tor block): the
lowest median of each column and part is bold. Training seeds of a model (<stem>_s<n>, the
stem being the first seed) are combined: median +- standard deviation over the seeds, rounded
by cer_transfer.analysis.rounding. Tables: <out>_main.tex (all patterns, --main-fracs; the main
text) and <out>_full_<pattern>.tex (one pattern, --fracs; the appendix). Rows are grouped by
model: "standard" (trained with all chords) and "with chord removal".

    pixi run --frozen python -m cer_transfer.analysis.chord_table \
        [--split test] [--out gallery/icml/chord_table]
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

from cer_transfer.analysis.rounding import pm

from cer_transfer.figures.chord_dropout_fig import DEFAULT_MODELS, combine_seeds

INTERP_OWN = "interpolation of the model's outputs"  # of the last model, no targets
PATTERN = {"random": "random", "block": "block", "edge": "outermost"}
SHORT = {  # model -> row name in the CSV
    "nstx_scratch64_rfull": "NSTX model",
    "nstx_chord_sc_maskpos_rfull": "NSTX model, trained with removed chords",
    "nstx_rt_init_rfull": "DIII-D+NSTX model",
    "nstx_chord_ft_pos_rfull": "DIII-D+NSTX model, trained with removed chords",
    "mast_ft_d3d_rfull": "DIII-D+MAST model",
    "mast_chord_d3d_rfull": "DIII-D+MAST model, trained with removed chords",
}
GROUP = {  # CSV row name -> (group heading, indented row label) in the LaTeX tables
    "NSTX model": ("NSTX model", "standard"),
    "NSTX model, trained with removed chords": ("NSTX model", "with chord removal"),
    "DIII-D+NSTX model": ("DIII-D+NSTX model", "standard"),
    "DIII-D+NSTX model, trained with removed chords": ("DIII-D+NSTX model", "with chord removal"),
    "DIII-D+MAST model": ("DIII-D+MAST model", "standard"),
    "DIII-D+MAST model, trained with removed chords": ("DIII-D+MAST model", "with chord removal"),
    INTERP_OWN: (None, "interpolation"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    ap.add_argument("--patterns", nargs="+", default=["random", "block", "edge"])
    ap.add_argument("--fracs", nargs="+", type=float, default=[0.1, 0.3, 0.5])
    ap.add_argument("--main-fracs", nargs="+", type=float, default=[0.3, 0.5])
    ap.add_argument("--out", type=Path, default=Path("gallery/icml/chord_table"))
    ap.add_argument("--tabcolsep", type=float, default=3, help="column padding (pt)")
    a = ap.parse_args()
    raw = pd.concat([pd.read_csv(p) for p in sorted(glob.glob(
        f"gallery/icml/chord_dropout_{a.split}_*.csv"))], ignore_index=True)
    raw = raw.assign(stem=raw.model.str.replace(r"_s\d+$", "", regex=True))
    raw = raw[raw.stem.isin(a.models)]
    missing = set(a.models) - set(raw.stem)
    if missing:
        raise SystemExit(f"no CSV for {sorted(missing)}")
    keys = ["stem", "pattern", "target", "chords", "drop_frac"]
    df = raw.groupby(keys).mae.agg(["median", "std", "count"]).reset_index()
    print(raw.groupby("stem").model.nunique().rename("seeds").to_string())

    def cell(model, chords, pat, frac, tgt):
        m = df[(df.stem == model) & (df.chords == chords) & (df.pattern == pat)
               & (df.target == tgt) & ((df.drop_frac - frac).abs() < 1e-9)]
        if not len(m):
            return float("nan"), float("nan")
        r = m.iloc[0]
        return float(r["median"]), float(r["std"]) if r["count"] > 1 else float("nan")

    cols = [(p, f, t) for t in ("ti", "vtor") for p in a.patterns for f in a.fracs]
    rows = []
    for part, models in (("removed", [INTERP_OWN] + a.models), ("remaining", a.models)):
        for mdl in models:
            r = {"chords": part, "model": SHORT.get(mdl, mdl)}
            for p, f, t in cols:
                if mdl == INTERP_OWN:
                    v, sd = cell(a.models[-1], "dropped_interp", p, f, t)
                else:
                    v, sd = cell(mdl, "dropped" if part == "removed" else "kept", p, f, t)
                r[f"{t}_{p}_{f:g}"] = v
                r[f"{t}_{p}_{f:g}_std"] = sd
            rows.append(r)
    tab = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tab.to_csv(a.out.with_suffix(".csv"), index=False)

    # also the resolution of the medians (histogram bins of 0.25 eV and 0.025 km/s in
    # chord_dropout_eval): no more decimals than that
    default_dec = {"ti": 1, "vtor": 2}

    def render(patterns, fracs):
        """One tabular: columns pattern x fraction; rows grouped by model (see GROUP)."""
        n = len(patterns) * len(fracs)
        lines = [rf"\setlength{{\tabcolsep}}{{{a.tabcolsep}pt}}",
                 r"\begin{tabular}{l" + "r" * n + "}", r"\toprule"]
        if len(patterns) > 1:
            lines += [" & " + " & ".join(rf"\multicolumn{{{len(fracs)}}}{{c}}{{{PATTERN.get(p, p)}}}"
                                         for p in patterns) + r" \\",
                      "".join(rf"\cmidrule(lr){{{2 + i * len(fracs)}-{1 + (i + 1) * len(fracs)}}}"
                              for i in range(len(patterns)))]
        lines += [r"chords removed (\si{\percent}) & " + " & ".join(
                      rf"\num{{{int(round(100 * f))}}}" for p in patterns for f in fracs) + r" \\",
                  r"\midrule"]
        for t, sym, unit in (("ti", r"$\Ti$", r"\si{\eV}"), ("vtor", r"$\vtor$", r"\si{\km\per\s}")):
            if t == "vtor":
                lines.append(r"\midrule")
            lines.append(rf"\multicolumn{{{n + 1}}}{{l}}{{{sym} ({unit})}} \\")
            for part in ("removed", "remaining"):
                sub = tab[tab.chords == part]
                if part == "remaining":
                    lines.append(r"\midrule")
                lines.append(rf"\multicolumn{{{n + 1}}}{{l}}{{\emph{{{part} chords}}}} \\")
                last_group = None
                for _, r in sub.iterrows():
                    group, label = GROUP.get(r["model"], (None, r["model"]))
                    if group is not None and group != last_group:
                        lines.append(rf"\multicolumn{{{n + 1}}}{{l}}{{{group}}} \\")
                    last_group = group
                    vals = []
                    for p in patterns:
                        for f in fracs:
                            k = f"{t}_{p}_{f:g}"
                            sd = r[k + "_std"]
                            s = pm(r[k], None if np.isnan(sd) else sd, default_dec[t], max_dec=default_dec[t])
                            vals.append(rf"\textbf{{{s}}}" if r[k] == sub[k].min() else s)
                    lines.append((r"\quad " if group else "") + f"{label} & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", ""]
        return "\n".join("    " + l if l.startswith(("\\begin", "\\end", "\\setlength")) else "        " + l
                         for l in lines)

    outs = {"main": render(a.patterns, a.main_fracs)}
    for p in a.patterns:
        outs[f"full_{p}"] = render([p], a.fracs)
    for name, text in outs.items():
        out = a.out.parent / f"{a.out.name}_{name}.tex"
        out.write_text(text)
        print(f"wrote {out}")
    print(f"wrote {a.out.with_suffix('.csv')}")


if __name__ == "__main__":
    main()
