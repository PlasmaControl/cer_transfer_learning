"""Download the MAST charge-exchange data (FairMAST level 1, source ``act``) per shot.

FairMAST stores the analysed CXRS data of MAST (IDA3 file ``act``) in a public S3 bucket
(endpoint https://s3.echo.stfc.ac.uk, bucket ``mast``, ``level1/shots/<shot>.zarr/act``).
For the two toroidal views, SS beam and SW beam, it holds per (frame, chord):
the measured spectrum (60 pixels, photo-electrons), the fitted carbon temperature (eV) and
velocity (m/s) with errors, and the chord major radius. Invalid fits carry sentinels
(temperature -515.5, velocity -3e8).

The zarr arrays have 160 chord slots shared by all views, and the spectra are filled in all
of them; the slots of a view are the ones with at least one valid temperature fit. Each shot is written to ``<out>/act_<shot>.npz`` with,
per view v in (ss, sw): ``v_spectra`` (T, C, 60), ``v_ti``, ``v_ti_err``, ``v_vel``,
``v_vel_err`` (T, C), ``v_slots``, ``v_R`` (C,), and ``time`` (T,). ``--with-fits N`` also
stores ``v_fits`` (the fitted spectra, for the wavelength calibration) for the first N shots.
A manifest ``<out>/manifest.csv`` records every shot (ok / no_spectra / error).

Needs zarr<3 and s3fs, which are not in the project environment; run it in a temporary one
(compute nodes have no internet: run on the login or the data-transfer node):

    pixi exec --spec "zarr<3" --spec s3fs --spec numpy --spec pandas --spec pyarrow \
        python -I cer_transfer/datasets/fetch_mast.py --out /scratch/.../mast_act/raw \
        --shots-from-meta <l1_sources.parquet> [--limit 20] [--workers 8] [--with-fits 300]
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ENDPOINT = "https://s3.echo.stfc.ac.uk"
VIEWS = ("ss", "sw")


def open_act(fs, shot: int):
    import zarr

    return zarr.open_group(fs.get_mapper(f"mast/level1/shots/{shot}.zarr/act"), mode="r")


def fetch_one(fs, shot: int, out: Path, with_fits: bool) -> dict:
    dst = out / f"act_{shot}.npz"
    if dst.exists():
        return {"shot": shot, "status": "exists"}
    try:
        g = open_act(fs, shot)
    except Exception as e:  # noqa: BLE001 - zarr raises GroupNotFoundError / KeyError
        if "not found" in str(e).lower() or isinstance(e, KeyError):
            return {"shot": shot, "status": "no_act"}
        raise
    keys = set(g.array_keys())
    if not any(f"{v}_spectra" in keys for v in VIEWS):
        return {"shot": shot, "status": "no_spectra"}
    arr = {"time": np.asarray(g["time"][...], np.float32)}
    R = np.asarray(g["majorradius"][...], np.float32)
    info = {"shot": shot, "status": "ok", "frames": arr["time"].size}
    for v in VIEWS:
        if f"{v}_spectra" not in keys:
            info[f"n_{v}"] = 0
            continue
        ti = np.asarray(g[f"{v}_temperature"][...], np.float32)  # (T, 160)
        valid = np.isfinite(ti) & (ti > 0)  # sentinel -515.5 marks no fit
        slots = np.where(valid.any(axis=0))[0]
        info[f"n_{v}"] = int(slots.size)
        if slots.size == 0:
            continue
        s = np.asarray(g[f"{v}_spectra"][...], np.float32)  # (T, 160, 60)
        arr[f"{v}_slots"] = slots.astype(np.int16)
        arr[f"{v}_R"] = R[slots]
        arr[f"{v}_spectra"] = s[:, slots]
        for src, name in (("temperature", "ti"), ("temperature_error", "ti_err"),
                          ("velocity", "vel"), ("velocity_error", "vel_err")):
            arr[f"{v}_{name}"] = np.asarray(g[f"{v}_{src}"][...], np.float32)[:, slots]
        if with_fits and f"{v}_fits" in keys:
            arr[f"{v}_fits"] = np.asarray(g[f"{v}_fits"][...], np.float32)[:, slots]
    if info.get("n_ss", 0) == 0 and info.get("n_sw", 0) == 0:
        info["status"] = "no_spectra"
        return info
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, dst)
    return info


def fetch_anb(fs, shot: int, out: Path, with_fits: bool = False) -> dict:
    """Beam power of the two neutral beams (FairMAST ``anb``): ``<out>/anb_<shot>.npz`` with
    ``time`` and ``ss_power`` (south beam), ``sw_power`` (south-west beam), total injected
    power in MW. The SS view of ``act`` sees the south beam, the SW view the south-west one."""
    dst = out / f"anb_{shot}.npz"
    if dst.exists():
        return {"shot": shot, "status": "exists"}
    import zarr

    try:
        g = zarr.open_group(fs.get_mapper(f"mast/level1/shots/{shot}.zarr/anb"), mode="r")
    except Exception as e:  # noqa: BLE001
        if "not found" in str(e).lower() or isinstance(e, KeyError):
            return {"shot": shot, "status": "no_anb"}
        raise
    keys = set(g.array_keys())
    arr = {"time": np.asarray(g["time"][...], np.float32)}
    for v in VIEWS:
        k = f"{v}_sum_power"
        arr[f"{v}_power"] = (np.asarray(g[k][...], np.float32) if k in keys
                             else np.zeros_like(arr["time"]))
    tmp = dst.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **arr)
    os.replace(tmp, dst)
    return {"shot": shot, "status": "ok", "frames": arr["time"].size}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shots-from-meta", type=Path, default=None,
                    help="FairMAST fairmast-meta/l1_sources.parquet: all shots with source act")
    ap.add_argument("--shots", type=int, nargs="*", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--with-fits", type=int, default=0,
                    help="also store the fitted spectra for the first N shots")
    ap.add_argument("--group", choices=["act", "anb"], default="act",
                    help="act: CXRS spectra and fits; anb: beam power (shots with act data "
                         "in <out>/manifest.csv only, unless --shots)")
    a = ap.parse_args()

    import s3fs

    if a.shots:
        shots = sorted(a.shots)
    elif a.shots_from_meta:
        import pandas as pd

        s = pd.read_parquet(a.shots_from_meta, columns=["shot_id", "name"])
        shots = sorted(int(x) for x in s.loc[s.name == "act", "shot_id"].unique())
    else:
        sys.exit("give --shots or --shots-from-meta")
    if a.group == "anb" and not a.shots:  # only shots whose act data were fetched
        with (a.out / "manifest.csv").open() as fh:
            have = {int(r["shot"]) for r in csv.DictReader(fh) if r["status"] == "ok"}
        shots = [s for s in shots if s in have]
    if a.limit:
        shots = shots[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    fits_for = set(shots[: a.with_fits])

    man = a.out / ("manifest.csv" if a.group == "act" else "manifest_anb.csv")
    fetch = fetch_one if a.group == "act" else fetch_anb
    done = set()
    if man.exists():
        with man.open() as fh:
            done = {int(r["shot"]) for r in csv.DictReader(fh) if r["status"] != "error"}
    todo = [s for s in shots if s not in done]
    print(f"{len(shots)} shots, {len(done)} in the manifest, {len(todo)} to fetch", flush=True)

    fs = s3fs.S3FileSystem(anon=True, client_kwargs={"endpoint_url": ENDPOINT})
    fields = ["shot", "status", "frames", "n_ss", "n_sw", "error"]
    new = not man.exists()
    t0 = time.time()
    with man.open("a", newline="") as fh, ThreadPoolExecutor(a.workers) as ex:
        w = csv.DictWriter(fh, fieldnames=fields)
        if new:
            w.writeheader()
        futs = {ex.submit(fetch, fs, s, a.out, s in fits_for): s for s in todo}
        for i, f in enumerate(as_completed(futs), 1):
            s = futs[f]
            try:
                r = f.result()
            except Exception as e:  # noqa: BLE001 - record and continue
                r = {"shot": s, "status": "error", "error": repr(e)[:200]}
            if r["status"] != "exists":
                w.writerow({k: r.get(k, "") for k in fields})
                fh.flush()
            if i % 25 == 0 or i == len(todo):
                dt = time.time() - t0
                print(f"{i}/{len(todo)} shots, {dt / i:.1f} s/shot, last {s}: {r['status']}",
                      flush=True)


if __name__ == "__main__":
    main()
