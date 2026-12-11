"""Convert the FairMAST charge-exchange data (``fetch_mast.py`` output) to the training format.

One file per discharge and beam view (SS, SW; 64 chords each, nearly the same radii):
``<out>/mast_<shot>_<view>.joblib`` with the keys of the NSTX files,

* ``input`` (C, T, W) float32: the measured spectra on one fixed wavelength grid,
* ``target``, ``target_error`` (C, T, 2) float32: T_i (eV) and the line-of-sight velocity
  (km/s) of the conventional fit with its error, NaN where the fit is invalid,
* ``end_index``: number of frames up to the last one with a valid target,
* ``time_s`` (T,), ``wavelength_nm`` (W,), plus ``shot``, ``view``, ``rest_pixel_native``.

Wavelength axis. FairMAST stores the spectra without a wavelength axis. The fitted spectra
of two test discharges give a dispersion of 0.0421 nm per pixel for every chord and both
views, twice over: from the line shift against the fitted velocity (taken as the
line-of-sight Doppler velocity, C VI 529.05 nm) and from the line width against the fitted
T_i (carbon mass). The pixel of the unshifted line differs between discharges (30.28 and
29.62), so it is estimated per discharge and view from the measured spectra: the centroid of
the line in each valid (frame, chord), minus its Doppler shift from the fitted velocity,
median over all of them. Each spectrum is then resampled (linear) onto the fixed grid
529.05 nm + (q - REST_Q) * DISP, q = 0 .. W-1, so the rest wavelength sits at pixel REST_Q
in every file. Positive velocity is taken as a shift to longer wavelength (receding), as on
NSTX; verify with the zero-shot sign of the DIII-D model.

Valid fit: finite, 0 < T_i < 10 keV, 0 < err(T_i) < T_i, |v| < 500 km/s,
0 < err(v) < 100 km/s (FairMAST marks failed fits with sentinels and overflows), and the
view's own beam on in that frame: the SS view looks at the south beam, the SW view at the
south-west beam (FairMAST ``anb``, ``fetch_mast.py --group anb``); without that beam there is
no active charge-exchange light, so a fit there is not a measurement (shot 28000: 19 SS
frames with a "valid" fit and the south beam off). Beam on: mean injected power of the
frame (5 ms around its time) above BEAM_ON_MW. The beam power of the view is stored as
``nbi_power_MW`` (T,), as in the NSTX files. Without ``anb_<shot>.npz`` the shot is skipped.

    pixi run --frozen python -m cer_transfer.datasets.make_mast \
        --raw /scratch/gpfs/EKOLEMEN/ps9551/mast_act/raw \
        --out /scratch/gpfs/EKOLEMEN/ps9551/mast_act/labeled [--workers 16]
A manifest ``<out>/manifest.csv`` lists every (shot, view) with its status and calibration.
"""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cer_transfer.configs import get_machine

REF_R = np.asarray(get_machine("mast").chord_radius, dtype=np.float64)  # m, radius order

LAM0 = 529.05  # C VI (nm)
C_KMS = 299792.458
DISP = 0.0421  # nm per native pixel (fitted spectra, see module docstring)
W = 60  # native pixels
REST_Q = 30.0  # pixel of LAM0 on the fixed grid
GRID_NM = LAM0 + (np.arange(W) - REST_Q) * DISP
VIEWS = ("ss", "sw")
# Chords are placed by their stored radius (<view>_R), not by their zarr slot: the archive
# numbers the same 64 chords differently between discharges (interleaved or contiguous), while
# the radii agree with configs.MAST.chord_radius within 1.3 mm in every campaign. A chord more
# than R_TOL from every reference radius, or two chords on one radius, mark the view "bad_radius".
R_TOL = 0.005  # m
# The rest position of the line moves between campaigns (native pixel ~35 in the SS view before
# shot ~23000, ~30 after); views within REST_TOL native pixels of REST_Q are resampled onto the grid.
REST_TOL = 8.0
N_CHORDS = 64
BEAM_ON_MW = 0.1  # the MAST beams inject 1.5-2.5 MW when on
FRAME_S = 0.005
MIN_VALID = 50  # (frame, chord) pairs with a valid fit, else the view is skipped
FIELDS = ["shot", "view", "status", "frames", "beam_frames", "end_index", "valid",
          "valid_beam_off", "nonfinite", "chords_valid", "rest_pixel", "rest_pixel_fits", "file"]


def frame_power(t_frames, t_beam, p_beam):
    """Mean beam power (MW) in the 5 ms around each frame time."""
    c = np.concatenate([[0.0], np.cumsum((p_beam[1:] + p_beam[:-1]) / 2 * np.diff(t_beam))])
    lo = np.clip(t_frames - FRAME_S / 2, t_beam[0], t_beam[-1])
    hi = np.clip(t_frames + FRAME_S / 2, t_beam[0], t_beam[-1])
    with np.errstate(invalid="ignore", divide="ignore"):
        m = (np.interp(hi, t_beam, c) - np.interp(lo, t_beam, c)) / (hi - lo)
    return np.where(hi > lo, m, 0.0).astype(np.float32)


def valid_mask(ti, ti_err, vel, vel_err):
    """Valid conventional fits; ti, ti_err in eV; vel, vel_err in m/s."""
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(ti) & np.isfinite(ti_err) & np.isfinite(vel) & np.isfinite(vel_err)
        ok &= (ti > 0) & (ti < 1e4) & (ti_err > 0) & (ti_err < ti)
        ok &= (np.abs(vel) < 5e5) & (vel_err > 0) & (vel_err < 1e5)
    return ok


def line_centroid(spec, guess, half=4.0):
    """Centroid (pixels) of the line in each row of spec (N, W) within guess +- half pixels,
    after subtracting the median of the 10 lowest pixels."""
    p = np.arange(spec.shape[1], dtype=np.float64)
    s = spec - np.median(np.sort(spec, axis=1)[:, :10], axis=1, keepdims=True)
    win = np.abs(p[None, :] - guess[:, None]) <= half
    w = np.clip(s, 0, None) * win
    tot = w.sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0, (w * p).sum(1) / tot, np.nan)


def rest_pixel(spec, vel_kms, ok, rest0=30.0, iters=3):
    """Pixel of the unshifted line: median of centroid - Doppler shift over valid points."""
    x = spec[ok].astype(np.float64)  # (N, W)
    shift = vel_kms[ok] * LAM0 / C_KMS / DISP
    r = rest0
    for _ in range(iters):  # re-centre the window on the current estimate
        est = line_centroid(x, r + shift) - shift
        est = est[np.isfinite(est)]
        if est.size == 0:
            return float("nan")
        r = float(np.median(est))
    return r


def to_grid(spec, rest):
    """Resample spectra (..., W) whose line rest sits at native pixel ``rest`` onto the fixed
    grid (rest at REST_Q); linear, edge values outside."""
    p = np.arange(W) - REST_Q + rest  # native position of each grid pixel
    lo = np.clip(np.floor(p).astype(int), 0, W - 1)
    hi = np.clip(lo + 1, 0, W - 1)
    f = np.clip(p - np.floor(p), 0, 1)
    f = np.where(p <= 0, 0.0, np.where(p >= W - 1, 0.0, f))
    lo = np.where(p >= W - 1, W - 1, lo)
    return (spec[..., lo] * (1 - f) + spec[..., hi] * f).astype(np.float32)


def convert(npz: Path, out: Path) -> list[dict]:
    import joblib

    shot = int(npz.stem.split("_")[1])
    d = np.load(npz)
    rows = []
    anb = npz.parent / f"anb_{shot}.npz"
    if not anb.exists():
        return [{"shot": shot, "view": v, "status": "no_beam_power"} for v in VIEWS]
    b = np.load(anb)
    for v in VIEWS:
        r = {"shot": shot, "view": v}
        if f"{v}_spectra" not in d.files:
            rows.append({**r, "status": "no_view"})
            continue
        rad = np.asarray(d[f"{v}_R"], dtype=np.float64).ravel()
        dist = np.abs(rad[:, None] - REF_R[None, :])
        idx = dist.argmin(1)
        if (not np.all(np.isfinite(rad)) or dist.min(1).max() > R_TOL
                or len(set(idx.tolist())) != idx.size):
            rows.append({**r, "status": "bad_radius"})
            continue
        T, C = d["time"].size, N_CHORDS

        def place(a, fill):  # (T, c[, W]) at the chords' radius positions -> (T, 64[, W])
            o = np.full((T, C) + a.shape[2:], fill, np.float32)
            o[:, idx] = a
            return o

        spec = place(d[f"{v}_spectra"], 0.0)  # (T, C, W)
        ti, tie = place(d[f"{v}_ti"], np.nan), place(d[f"{v}_ti_err"], np.nan)
        vel, vele = place(d[f"{v}_vel"], np.nan), place(d[f"{v}_vel_err"], np.nan)
        power = frame_power(d["time"].astype(np.float64), b["time"].astype(np.float64),
                            np.nan_to_num(b[f"{v}_power"].astype(np.float64)))
        on = power > BEAM_ON_MW
        # frames the archive stores as NaN (whole frames in a few discharges): zero spectrum,
        # as a missing chord, and no target there
        finite = np.isfinite(spec).all(-1)
        spec[~finite] = 0.0
        fit_ok = valid_mask(ti, tie, vel, vele) & finite
        ok = fit_ok & on[:, None]
        r.update(frames=T, beam_frames=int(on.sum()), valid=int(ok.sum()),
                 valid_beam_off=int((fit_ok & ~on[:, None]).sum()),
                 nonfinite=int((~finite).sum()),
                 chords_valid=int(ok.any(0).sum()))
        if ok.sum() < MIN_VALID:
            rows.append({**r, "status": "few_valid"})
            continue
        rest = rest_pixel(spec, vel / 1e3, ok)
        r["rest_pixel"] = round(rest, 3)
        if f"{v}_fits" in d.files:  # the same estimate from the fitted spectra
            r["rest_pixel_fits"] = round(rest_pixel(place(d[f"{v}_fits"], 0.0), vel / 1e3, ok), 3)
        if not np.isfinite(rest) or abs(rest - REST_Q) > REST_TOL:
            rows.append({**r, "status": "bad_calibration"})
            continue
        x = to_grid(spec, rest).transpose(1, 0, 2)  # (C, T, W)
        tgt = np.full((C, T, 2), np.nan, np.float32)
        err = np.full((C, T, 2), np.nan, np.float32)
        okT = ok.T
        tgt[..., 0] = np.where(okT, ti.T, np.nan)
        tgt[..., 1] = np.where(okT, vel.T / 1e3, np.nan)
        err[..., 0] = np.where(okT, tie.T, np.nan)
        err[..., 1] = np.where(okT, vele.T / 1e3, np.nan)
        end = int(np.nonzero(ok.any(1))[0].max()) + 1
        f = out / f"mast_{shot}_{v}.joblib"
        joblib.dump({"input": np.ascontiguousarray(x), "target": tgt, "target_error": err,
                     "end_index": end, "time_s": d["time"].astype(np.float64),
                     "wavelength_nm": GRID_NM, "nbi_power_MW": power, "shot": shot, "view": v,
                     "rest_pixel_native": rest}, f)
        rows.append({**r, "status": "ok", "end_index": end, "file": f.name})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    files = sorted(a.raw.glob("act_*.npz"))
    if a.limit:
        files = files[: a.limit]
    man = a.out / "manifest.csv"
    n_ok = 0
    with man.open("w", newline="") as fh, ProcessPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        for i, rows in enumerate(ex.map(convert, files, [a.out] * len(files), chunksize=4), 1):
            for r in rows:
                w.writerow({k: r.get(k, "") for k in FIELDS})
                n_ok += r["status"] == "ok"
            if i % 200 == 0 or i == len(files):
                print(f"{i}/{len(files)} shots, {n_ok} files written", flush=True)
    print(f"wrote {man}")


if __name__ == "__main__":
    main()
