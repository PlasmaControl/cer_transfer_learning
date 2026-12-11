"""Errors in physical units next to the fit uncertainty, for the paper's models.

    d3d   DIII-D model on the DIII-D validation set (the dump of Figure 2): per chord and
          pooled, on all targets and on the consistent targets of Figure 2 (a-c):
          R2, median |error|, median fit sigma, median |error| / fit sigma, target std.
    nstx  NSTX test set: zero-shot, fine-tuned and scratch (325, five draws, and all
          discharges): R2, median |error|, median fit sigma, median |error| / fit sigma.

Units: T_i in eV, v_tor in km/s (as in the dumps).

    pixi run --frozen python -m cer_transfer.analysis.error_vs_fit_sigma d3d
    pixi run --frozen python -m cer_transfer.analysis.error_vs_fit_sigma nstx
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from cer_transfer.analysis.coverage import label_classes
from cer_transfer.figures.common import load_predictions

TARGETS = ("ti", "vtor")
OUT = Path("gallery/error_vs_fit_sigma")

NSTX = {
    "zero-shot": ["gallery/zs_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_nstx_test.npz"],
    "fine-tuned 325": [f"gallery/test_nstx_rt_init_r325_s{s}.npz" for s in range(1, 6)],
    "scratch 325": [f"gallery/test_nstx_scratch64_r325_s{s}.npz" for s in range(1, 6)],
    "fine-tuned full": ["gallery/ft_test_nstx_rt_init_rfull.npz"],
    "scratch full": ["gallery/scratch_test_nstx_scratch64_rfull.npz"],
}


def r2(p, y):
    """Coefficient of determination of p against y."""
    return float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))


def stats(y, p, s):
    """Score of predictions p against targets y with fit sigma s (1-D, finite)."""
    e = np.abs(p - y)
    ok = s > 0
    return {
        "n": int(y.size),
        "r2": r2(p, y),
        "mae": float(np.median(e)),
        "sigma_fit": float(np.median(s[ok])),
        "mae_over_sigma": float(np.median(e[ok] / s[ok])),
        "frac_within_sigma": float(np.mean(e[ok] <= s[ok])),
        "target_std": float(np.std(y)),
    }


def write(rows, path):
    """Rows (dicts) to CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def d3d(a):
    """Per-chord and pooled DIII-D statistics."""
    d = load_predictions(a.preds)
    xr = np.full(d.C, np.nan)
    for r in csv.DictReader(open(a.chords)):
        xr[int(r["chord"])] = float(r["x"])
    rows = []
    for t, name in enumerate(TARGETS):
        y, p, s = d.y[..., t], d.pred[..., t], d.sigma[..., t]
        ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(s)
        cons = ok & (label_classes(y) == 0)
        for subset, m in (("all", ok), ("consistent", cons)):
            rows.append({"target": name, "subset": subset, "chord": "pooled", "R_m": "",
                         **stats(y[m], p[m], s[m])})
            for c in range(d.C):
                mc = m[c]
                if mc.sum() <= 100:
                    continue
                rows.append({"target": name, "subset": subset, "chord": c,
                             "R_m": f"{xr[c]:.3f}" if np.isfinite(xr[c]) else "",
                             **stats(y[c][mc], p[c][mc], s[c][mc])})
    write(rows, OUT / "d3d_validation_per_chord.csv")
    # summary by radius band, consistent and all targets
    for subset in ("all", "consistent"):
        for name in TARGETS:
            sel = [r for r in rows if r["target"] == name and r["subset"] == subset
                   and r["chord"] != "pooled" and r["R_m"]]
            pooled = next(r for r in rows if r["target"] == name and r["subset"] == subset
                          and r["chord"] == "pooled")
            print(f"\n{name} {subset}: pooled R2 {pooled['r2']:.3f}, MAE {pooled['mae']:.3g}, "
                  f"sigma_fit {pooled['sigma_fit']:.3g}, MAE/sigma {pooled['mae_over_sigma']:.2f}")
            for r in sorted(sel, key=lambda r: float(r["R_m"])):
                print(f"  ch{r['chord']:>2} R {r['R_m']} n {r['n']:>8} R2 {r['r2']:6.3f} "
                      f"MAE {r['mae']:7.3g} sigma {r['sigma_fit']:7.3g} "
                      f"MAE/sig {r['mae_over_sigma']:5.2f} std {r['target_std']:7.3g}")


def nstx(a):
    """Pooled NSTX test statistics per model (mean over draws where there are several)."""
    rows = []
    for model, paths in NSTX.items():
        per = {name: [] for name in TARGETS}
        for path in paths:
            d = np.load(path)
            for t, name in enumerate(TARGETS):
                y, p, s = d["y"][:, t], d["pred"][:, t], d["sigma"][:, t]
                ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(s)
                per[name].append(stats(y[ok], p[ok], s[ok]))
        for name in TARGETS:
            st = per[name]
            row = {"model": model, "target": name, "draws": len(st)}
            for k in st[0]:
                v = np.array([x[k] for x in st], float)
                row[k] = float(v.mean())
                if len(st) > 1:
                    row[k + "_sd"] = float(v.std(ddof=1))
            rows.append(row)
            print(f"{model:16s} {name:5s} R2 {row['r2']:.4f} MAE {row['mae']:.3g} "
                  f"sigma_fit {row['sigma_fit']:.3g} MAE/sigma {row['mae_over_sigma']:.2f} "
                  f"within sigma {row['frac_within_sigma']:.3f} n {row['n']:.0f}")
    keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[-1]).index(k)
                  if k in rows[-1] else 99)
    rows = [{k: r.get(k, "") for k in keys} for r in rows]
    write(rows, OUT / "nstx_test_models.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["d3d", "nstx"])
    ap.add_argument("--preds", default="gallery/d3d/d3d_heldout.npz")
    ap.add_argument("--chords", default="figs/chords_R_d3d_tangential.csv")
    a = ap.parse_args()
    {"d3d": d3d, "nstx": nstx}[a.what](a)


if __name__ == "__main__":
    main()
