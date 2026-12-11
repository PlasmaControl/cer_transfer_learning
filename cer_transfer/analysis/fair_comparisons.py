"""Paired, discharge-resampled comparisons of NSTX models (reviewer requests on Fig. 4,
Table 1, Figs. 6/10 and the NSTX-U table).

Subcommands
-----------
paired    two (or 2 x n draws) prediction dumps on the same list: pooled R2, median and
          mean absolute error, bias per model; paired difference with a 95 % interval from
          resampling discharges (2000 resamples, the same resample for both models).
          With several draws per model the spread across draws (training-draw
          variability) and the interval of the draw-mean difference (test-discharge
          uncertainty) are reported separately.
chrono    chronological models and the random-split reference scored on the SAME
          discharges: the test discharges of each later campaign (the random-split model
          never trained on them, the chronological model trained on earlier campaigns).
campaign  per-campaign conditions on the test discharges: target spread, line signal
          (peak S/N of the raw spectra on BEST frames), fit coverage during NBI, and
          lithium evaporated before the shot (LITHIUM::TOP.LITER.SHOT_TO_SHOT:LI_EVAP_TOT).

    pixi run --frozen python -m cer_transfer.analysis.fair_comparisons paired \
        --list splits/nstx_test.txt --a gallery/ft_test_nstx_rt_init_rfull.npz \
        --b gallery/scratch_test_nstx_scratch64_rfull.npz --names FT scratch
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import joblib
import numpy as np

from cer_transfer.configs import data_path
from cer_transfer.figures.common import load_predictions

TARGETS = ("ti", "vtor")
UNIT = {"ti": "eV", "vtor": "km/s"}
NBOOT = 2000


def read_list(p):
    return [ln.strip() for ln in open(p) if ln.strip() and not ln.startswith("#")]


def shot_of(e):
    return int(re.search(r"(\d{6})", e).group(1))


def file_lengths(files, cache=None):
    """Frames per discharge as concatenated by eval_checkpoint (whole file)."""
    if cache and Path(cache).exists():
        z = np.load(cache)
        if list(z["files"]) == list(files):
            return z["T"]
    T = np.array([joblib.load(data_path(f), mmap_mode="r")["input"].shape[1] for f in files])
    if cache:
        np.savez(cache, files=np.array(files), T=T)
    return T


def per_shot_stats(y, p, shot_idx, n_shots):
    """Sufficient statistics per discharge for pooled R2 and mean |error|: n, sum y,
    sum y^2, sum e^2, sum |e|, sum e."""
    ok = np.isfinite(y) & np.isfinite(p)
    y, e, s = y[ok], p[ok] - y[ok], shot_idx[ok]
    st = np.zeros((n_shots, 6))
    for k, v in enumerate((np.ones_like(y), y, y * y, e * e, np.abs(e), e)):
        st[:, k] = np.bincount(s, weights=v, minlength=n_shots)
    return st, np.abs(e)


def r2(st):
    n, sy, syy, see = st[..., 0], st[..., 1], st[..., 2], st[..., 3]
    return 1 - see / (syy - sy * sy / n)


def boot_idx(n_shots, rng):
    return rng.integers(0, n_shots, (NBOOT, n_shots))


def summarize(st_by_model, absE, names, unit, idx, label):
    """Point values, paired differences (first minus second model or draw groups)."""
    out = {}
    for name, st in st_by_model.items():
        tot = st.sum(0)
        out[name] = dict(r2=float(r2(tot)), mae_mean=float(tot[4] / tot[0]),
                         bias=float(tot[5] / tot[0]), medae=float(np.median(absE[name])),
                         n=int(tot[0]))
    return out


def paired(a):
    files = read_list(a.list)
    T = file_lengths(files, a.lengths)
    sidx = np.repeat(np.arange(len(files)), T)
    keep_shot = np.ones(len(files), bool)
    if a.subset:
        sub = set(read_list(a.subset))
        keep_shot = np.array([f in sub for f in files])
        print(f"subset {a.subset}: {keep_shot.sum()} of {len(files)} discharges")
    groups = {a.names[0]: a.a, a.names[1]: a.b}
    rng = np.random.default_rng(0)
    kept = np.flatnonzero(keep_shot)
    bi = kept[rng.integers(0, kept.size, (NBOOT, kept.size))]
    rows = []
    for j, t in enumerate(TARGETS):
        stats, absE, y_ref = {}, {}, None
        for g, paths in groups.items():
            for k, pth in enumerate(paths):
                d = load_predictions(pth)
                if d.T != T.sum():
                    raise SystemExit(f"{pth}: {d.T} frames, list has {T.sum()}")
                y = d.y[..., j].copy()
                y[:, ~keep_shot[sidx]] = np.nan  # discharges outside the subset are not scored
                y = y.ravel(order="C")
                if y_ref is None:
                    y_ref = d.y[..., j]
                elif not np.array_equal(d.y[..., j], y_ref, equal_nan=True):
                    raise SystemExit(f"{pth}: targets differ")
                sid = np.broadcast_to(sidx, d.y.shape[:2]).ravel()
                st, ae = per_shot_stats(y, d.pred[..., j].ravel(), sid, len(files))
                stats[(g, k)], absE[(g, k)] = st, ae
        g0, g1 = a.names
        n0, n1 = len(groups[g0]), len(groups[g1])
        # per draw point values
        pv = {key: dict(r2=float(r2(st.sum(0))), mae=float(st.sum(0)[4] / st.sum(0)[0]),
                        bias=float(st.sum(0)[5] / st.sum(0)[0]), medae=float(np.median(absE[key])))
              for key, st in stats.items()}
        # bootstrap of the draw-mean R2 and mean |e| per group, same resampled discharges
        def boot(g, n):
            r = np.stack([r2(stats[(g, k)][bi].sum(1)) for k in range(n)]).mean(0)
            m = np.stack([(lambda s: s[:, 4] / s[:, 0])(stats[(g, k)][bi].sum(1)) for k in range(n)]).mean(0)
            return r, m
        r0, m0 = boot(g0, n0)
        r1, m1 = boot(g1, n1)
        dr, dm = r0 - r1, m0 - m1
        mean = lambda g, n, q: np.mean([pv[(g, k)][q] for k in range(n)])
        sd = lambda g, n, q: np.std([pv[(g, k)][q] for k in range(n)], ddof=1) if n > 1 else np.nan
        print(f"\n{t} ({UNIT[t]}), {keep_shot.sum()} discharges, {stats[(g0, 0)].sum(0)[0]:.0f} chord-frames")
        for g, n in ((g0, n0), (g1, n1)):
            print(f"  {g:22s} R2 {mean(g, n, 'r2'):.4f} (draws sd {sd(g, n, 'r2'):.4f})  "
                  f"MedAE {mean(g, n, 'medae'):7.2f}  mean|e| {mean(g, n, 'mae'):7.2f}  bias {mean(g, n, 'bias'):+7.2f}")
        d_draw = [pv[(g0, k)]["r2"] - pv[(g1, k)]["r2"] for k in range(min(n0, n1))] if n0 == n1 else []
        dR = mean(g0, n0, "r2") - mean(g1, n1, "r2")
        dM = mean(g0, n0, "mae") - mean(g1, n1, "mae")
        dMed = mean(g0, n0, "medae") - mean(g1, n1, "medae")
        print(f"  difference {g0} - {g1}: R2 {dR:+.4f} [{np.percentile(dr, 2.5):+.4f}, {np.percentile(dr, 97.5):+.4f}] "
              f"(test discharges, 95 %)" + (f"; per draw {', '.join(f'{x:+.4f}' for x in d_draw)}" if d_draw else ""))
        print(f"  difference mean|e| {dM:+.2f} [{np.percentile(dm, 2.5):+.2f}, {np.percentile(dm, 97.5):+.2f}] {UNIT[t]}; "
              f"MedAE {dMed:+.2f} {UNIT[t]}")
        rows.append([t, g0, g1, n0, n1, mean(g0, n0, "r2"), sd(g0, n0, "r2"), mean(g1, n1, "r2"), sd(g1, n1, "r2"),
                     dR, np.percentile(dr, 2.5), np.percentile(dr, 97.5),
                     mean(g0, n0, "medae"), mean(g1, n1, "medae"), mean(g0, n0, "mae"), mean(g1, n1, "mae"),
                     dM, np.percentile(dm, 2.5), np.percentile(dm, 97.5),
                     mean(g0, n0, "bias"), mean(g1, n1, "bias"), ";".join(f"{x:.4f}" for x in d_draw)])
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["target", "model_a", "model_b", "draws_a", "draws_b", "r2_a", "r2_a_draw_sd", "r2_b",
                        "r2_b_draw_sd", "d_r2", "d_r2_lo", "d_r2_hi", "medae_a", "medae_b", "meanae_a",
                        "meanae_b", "d_meanae", "d_meanae_lo", "d_meanae_hi", "bias_a", "bias_b", "d_r2_per_draw"])
            w.writerows(rows)
        print(f"wrote {a.csv}")


def chrono(a):
    test = set(read_list("splits/nstx_test.txt"))
    ref_files = read_list("splits/nstx_test.txt")
    ref_T = np.load("gallery/test_file_lengths.npz")["T"]
    ref_off = dict(zip(ref_files, np.r_[0, np.cumsum(ref_T)][:-1]))
    refs = {"finetune": load_predictions("gallery/ft_test_nstx_rt_init_rfull.npz"),
            "scratch": load_predictions("gallery/scratch_test_nstx_scratch64_rfull.npz")}
    rows = []
    cache = Path("gallery/chrono/lengths")
    cache.mkdir(exist_ok=True)
    for f in sorted(Path("gallery/chrono").glob("nstx_chrono_*_on_FY20??.npz")):
        m = re.match(r"nstx_chrono_(finetune|scratch)_(.+)_on_(FY20\d\d)", f.stem)
        mode, win, camp = m.groups()
        files = read_list(f"splits/chrono/nstx_{camp}.txt")
        T = file_lengths(files, cache / f"{camp}.npz")
        off = np.r_[0, np.cumsum(T)]
        d = load_predictions(f)
        if d.T != T.sum():
            print(f"skip {f.name}: {d.T} frames vs {T.sum()}")
            continue
        sel = [i for i, e in enumerate(files) if e in test]
        cols = np.concatenate([np.arange(off[i], off[i + 1]) for i in sel])
        rcols = np.concatenate([np.arange(ref_off[files[i]], ref_off[files[i]] + T[i]) for i in sel])
        ref = refs[mode]
        for j, t in enumerate(TARGETS):
            y, p = d.y[:, cols, j], d.pred[:, cols, j]
            yr, pr = ref.y[:, rcols, j], ref.pred[:, rcols, j]
            assert np.array_equal(y, yr, equal_nan=True), f.name
            ok = np.isfinite(y)
            res = []
            for q in (p, pr):
                e = q[ok] - y[ok]
                res += [1 - np.mean(e**2) / np.var(y[ok]), np.median(np.abs(e)), np.mean(e)]
            ea = d.y[:, :, j]
            okall = np.isfinite(ea)
            eall = d.pred[:, :, j][okall] - ea[okall]
            r2_all = 1 - np.mean(eall**2) / np.var(ea[okall])
            rows.append([mode, win, camp, t, len(sel), *res, r2_all])
    with open(a.out / "chrono_on_test_shots.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["mode", "window", "campaign", "target", "n_test_discharges", "r2_chrono", "medae_chrono",
                    "bias_chrono", "r2_random", "medae_random", "bias_random", "r2_chrono_all_campaign_discharges"])
        w.writerows(rows)
    print(f"{'mode':8s} {'window':14s} {'camp':6s} {'tgt':4s} {'n':>4s} {'R2 chrono':>9s} {'R2 random':>9s} "
          f"{'MedAE ch':>8s} {'MedAE rd':>8s} {'bias ch':>8s} {'R2 all-shots':>12s}")
    for r in rows:
        print(f"{r[0]:8s} {r[1]:14s} {r[2]:6s} {r[3]:4s} {r[4]:4d} {r[5]:9.3f} {r[8]:9.3f} {r[6]:8.1f} {r[9]:8.1f} "
              f"{r[7]:+8.1f} {r[11]:12.3f}")


def campaign(a):
    import h5py

    test = read_list("splits/nstx_test.txt")
    T = np.load("gallery/test_file_lengths.npz")["T"]
    off = np.r_[0, np.cumsum(T)]
    d = load_predictions("gallery/ft_test_nstx_rt_init_rfull.npz")
    camp_of = {}
    for c in ("FY2005", "FY2006", "FY2007", "FY2008", "FY2009", "FY2010"):
        for e in read_list(f"splits/chrono/nstx_{c}.txt"):
            camp_of[e] = c
    h5dir = Path("/scratch/gpfs/NSTX-U/nstx-equilibrium-actuators-good-20261114-r2/nstx_data")
    per = []
    for i, e in enumerate(test):
        s = shot_of(e)
        x = np.asarray(joblib.load(data_path(e))["input"], np.float32)
        p_nbi = np.asarray(joblib.load(data_path(e), mmap_mode="r")["nbi_power_MW"], float)
        y = d.y[:, off[i] : off[i + 1]]
        pred = d.pred[:, off[i] : off[i + 1]]
        has = np.isfinite(y[..., 0])
        bg = np.percentile(x, 10, -1)
        pk = x.max(-1) - bg
        noise = np.median(np.abs(np.diff(x, axis=-1)), -1) + 1e-9
        snr = (pk / noise)[has]
        on = p_nbi[: y.shape[1]] > 0.5
        li = np.nan
        f = h5dir / f"{s}.h5"
        if f.exists():
            try:
                with h5py.File(f, "r") as h:
                    k = f"actuators_native/{s}/LITHIUM/\\LITHIUM::TOP.LITER.SHOT_TO_SHOT:LI_EVAP_TOT"
                    if k in h:
                        li = float(np.nanmax(np.asarray(h[k]["data"], float)))
            except OSError:
                pass
        err = (pred - y)[has]
        per.append(dict(shot=s, campaign=camp_of.get(e, "?"), n=int(has.sum()),
                        cov_nbi=float(has[:, on].mean()) if on.any() else np.nan,
                        snr_med=float(np.median(snr)) if snr.size else np.nan,
                        ti=y[..., 0][has], vt=y[..., 1][has], ae_ti=np.abs(err[:, 0]), ae_vt=np.abs(err[:, 1]),
                        li=li))
    with open(a.out / "campaign_conditions_test.json", "w") as fh:
        json.dump([{k: v for k, v in r.items() if k not in ("ti", "vt", "ae_ti", "ae_vt")} for r in per], fh)
    print(f"{'campaign':8s} {'shots':>5s} {'cov NBI':>7s} {'S/N':>6s} {'std Ti':>7s} {'std vt':>7s} "
          f"{'MedAE Ti':>8s} {'MedAE vt':>8s} {'Li>0':>6s} {'Li mg med':>9s}")
    for c in ("FY2005", "FY2006", "FY2007", "FY2008", "FY2009", "FY2010"):
        g = [r for r in per if r["campaign"] == c]
        cat = lambda k: np.concatenate([r[k] for r in g])
        lis = np.array([r["li"] for r in g])
        print(f"{c:8s} {len(g):5d} {np.nanmean([r['cov_nbi'] for r in g]):7.1%} "
              f"{np.nanmedian([r['snr_med'] for r in g]):6.0f} {np.std(cat('ti')):7.0f} {np.std(cat('vt')):7.1f} "
              f"{np.median(cat('ae_ti')):8.1f} {np.median(cat('ae_vt')):8.2f} "
              f"{np.mean(lis > 0) if np.isfinite(lis).any() else np.nan:6.0%} {np.nanmedian(lis):9.1f}"
              f"  (Li record for {np.isfinite(lis).sum()} shots)")
        if c == "FY2008" and np.isfinite(lis).any():
            for lab, sel in (("Li = 0", lis == 0), ("Li > 0", lis > 0)):
                gg = [r for r, s_ in zip(g, sel) if s_]
                if gg:
                    print(f"   FY2008 {lab}: {len(gg)} shots, MedAE Ti {np.median(np.concatenate([r['ae_ti'] for r in gg])):.1f} eV, "
                          f"v_tor {np.median(np.concatenate([r['ae_vt'] for r in gg])):.2f} km/s, "
                          f"S/N {np.nanmedian([r['snr_med'] for r in gg]):.0f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("what", choices=["paired", "chrono", "campaign"])
    ap.add_argument("--list", default="splits/nstx_test.txt")
    ap.add_argument("--lengths", default=None, help="cache of the per-discharge frame counts")
    ap.add_argument("--a", nargs="+", help="dumps of model A (one per draw)")
    ap.add_argument("--b", nargs="+", help="dumps of model B (one per draw)")
    ap.add_argument("--subset", default=None, help="score only the discharges of this list")
    ap.add_argument("--names", nargs=2, default=("A", "B"))
    ap.add_argument("--csv", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path("gallery/fair_comparisons"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    {"paired": paired, "chrono": chrono, "campaign": campaign}[a.what](a)


if __name__ == "__main__":
    main()
