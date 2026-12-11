"""Do the NSTX targets lie inside the range of the DIII-D targets?

Compares the distributions of T_i and |v_tor| of the DIII-D targets (validation dump of
the DIII-D model, a random 10 % of the DIII-D discharges) with the NSTX test targets, and
scores the zero-shot and fine-tuned models separately on the NSTX targets inside and
outside the DIII-D range (central 98 %, i.e. 1st to 99th percentile).

    pixi run --frozen python -m cer_transfer.analysis.target_ranges
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

D3D = "gallery/d3d/d3d_heldout.npz"
NSTX = {
    "zero-shot": "gallery/zs_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_nstx_test.npz",
    "fine-tuned full": "gallery/ft_test_nstx_rt_init_rfull.npz",
}
PCT = (0.1, 1, 5, 25, 50, 75, 95, 99, 99.9)
OUT = Path("gallery/target_ranges")


def r2(p, y):
    return float(1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dy = np.load(D3D)["y"]
    zs = np.load(NSTX["zero-shot"])
    ny = zs["y"]
    rows = []
    for t, name, f in ((0, "ti", lambda x: x), (1, "|vtor|", np.abs)):
        a = f(dy[:, t][np.isfinite(dy[:, t])])
        b = f(ny[:, t][np.isfinite(ny[:, t])])
        pa, pb = np.percentile(a, PCT), np.percentile(b, PCT)
        for q, x, y in zip(PCT, pa, pb):
            rows.append({"target": name, "percentile": q, "d3d": x, "nstx": y})
        print(f"\n{name}: n DIII-D {a.size}, n NSTX {b.size}")
        print("  pct    " + " ".join(f"{q:>8}" for q in PCT))
        print("  DIII-D " + " ".join(f"{x:8.1f}" for x in pa))
        print("  NSTX   " + " ".join(f"{x:8.1f}" for x in pb))
        lo, hi = np.percentile(a, [1, 99])
        lo0, hi0 = a.min(), a.max()
        print(f"  NSTX below DIII-D p1 ({lo:.1f}): {np.mean(b < lo):.4f}, above p99 ({hi:.1f}): "
              f"{np.mean(b > hi):.4f}; outside DIII-D min-max ({lo0:.1f}..{hi0:.1f}): "
              f"{np.mean((b < lo0) | (b > hi0)):.5f}")
        # model scores inside / outside the DIII-D central 98 %
        for model, path in NSTX.items():
            d = zs if model == "zero-shot" else np.load(path)
            y, p = d["y"][:, t], d["pred"][:, t]
            ok = np.isfinite(y) & np.isfinite(p)
            y, p = y[ok], p[ok]
            fy = f(y)
            inside = (fy >= lo) & (fy <= hi)
            for lab, m in (("inside", inside), ("outside", ~inside), ("below", fy < lo),
                           ("above", fy > hi)):
                if m.sum() < 100:
                    print(f"  {model:15s} {lab:7s} n {m.sum()}")
                    continue
                e = np.abs(p[m] - y[m])
                print(f"  {model:15s} {lab:7s} n {m.sum():8d} ({m.mean():.3f}) MAE {np.median(e):7.2f} "
                      f"bias {np.median(p[m] - y[m]):7.2f} R2 {r2(p[m], y[m]):.3f}")
    with open(OUT / "percentiles.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {OUT / 'percentiles.csv'}")


if __name__ == "__main__":
    main()
