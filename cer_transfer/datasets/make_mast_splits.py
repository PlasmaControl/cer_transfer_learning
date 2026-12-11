r"""MAST splits by discharge (ICML 2027): both beam views of a discharge stay in one split.

Reads the manifest of cer_transfer.datasets.make_mast (status "ok" rows), splits the
discharges 70/15/15 into training, validation and test (seed 42), and writes lists of files
relative to the data root (the converted folder is linked there as ``mast_labeled``):

    splits/mast_train.txt, splits/mast_val.txt, splits/mast_test.txt
    splits/mast_train_r<K>_s<S>.txt   seeded subsets of K training discharges (all their views);
                                      for each seed the subsets are nested (the first K
                                      discharges of one random order), as draw_subsets does
    splits/mast_split_report.txt      counts per split, campaign and view; target medians

    pixi run --frozen python -m cer_transfer.datasets.make_mast_splits
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PREFIX = "mast_labeled"
EARLY = 23000  # before: the SS line sits at native pixel ~35 (see make_mast)


def write(path: Path, files):
    path.write_text("".join(f"{PREFIX}/{f}\n" for f in files))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", type=Path,
                    default=Path("/scratch/gpfs/EKOLEMEN/ps9551/mast_act/labeled/manifest.csv"))
    ap.add_argument("--out", type=Path, default=Path("splits"))
    ap.add_argument("--sizes", type=int, nargs="+", default=[100, 200, 400, 800, 1600])
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    a = ap.parse_args()

    m = pd.read_csv(a.manifest)
    m = m[m.status == "ok"].sort_values(["shot", "view"])
    shots = np.array(sorted(m.shot.unique()))
    rng = np.random.default_rng(42)
    order = rng.permutation(shots.size)
    n_tr, n_va = int(round(0.70 * shots.size)), int(round(0.15 * shots.size))
    part = {"train": np.sort(shots[order[:n_tr]]),
            "val": np.sort(shots[order[n_tr:n_tr + n_va]]),
            "test": np.sort(shots[order[n_tr + n_va:]])}
    files = m.groupby("shot").file.apply(list).to_dict()

    def flat(sh):
        return [f for s in sh for f in files[s]]

    for k, sh in part.items():
        write(a.out / f"mast_{k}.txt", flat(sh))
    for seed in a.seeds:
        perm = np.random.default_rng(1000 + seed).permutation(part["train"])
        for k in a.sizes:
            if k > perm.size:
                raise SystemExit(f"size {k} > {perm.size} training discharges")
            write(a.out / f"mast_train_r{k}_s{seed}.txt", flat(np.sort(perm[:k])))

    rep = [f"MAST splits by discharge: seed 42, 70/15/15 of {shots.size} discharges with a "
           f"usable view; subsets {a.sizes} x seeds {a.seeds} (nested per seed)", ""]
    for k, sh in part.items():
        d = m[m.shot.isin(sh)]
        rep.append(f"{k:5s}: {sh.size:5d} discharges, {len(d):5d} files "
                   f"(SS {int((d.view == 'ss').sum())}, SW {int((d.view == 'sw').sum())}), "
                   f"before shot {EARLY}: {int((sh < EARLY).sum())} discharges, "
                   f"valid beam-on fits {int(d.valid.sum())}")
    (a.out / "mast_split_report.txt").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))


if __name__ == "__main__":
    main()
