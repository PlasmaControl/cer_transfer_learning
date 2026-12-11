"""Joint training of one agnostic model on several machines (ICML 2027, section 1).

The first machine is the anchor: its validation list selects the model, and its share of
the training batches is ``--anchor-frac``. Typical use: anchor NSTX (a seeded subset),
second machine DIII-D (all training discharges).

    # J-init: start from the causal DIII-D model, continue on DIII-D + NSTX
    pixi run --frozen python joint.py --checkpoint cer_ckpts/joint_init_r325_s1.pt \
        --machines nstx d3d_tangential_fixed \
        --train-lists splits/nstx_train_r325_s1.txt DIR \
        --val-list splits/nstx_val.txt --init cer_ckpts/d3d_fixed_dg_rt.pt

    # J-scratch: same architecture (read from the DIII-D checkpoint), random weights,
    # with the DIII-D model's augmentations
    pixi run --frozen python joint.py --checkpoint cer_ckpts/joint_scratch_r325_s1.pt \
        --machines nstx d3d_tangential_fixed --train-lists splits/nstx_train_r325_s1.txt DIR \
        --val-list splits/nstx_val.txt --arch-from cer_ckpts/d3d_fixed_dg_rt.pt \
        --randconv randconv --randconv-max-shift 30 --consistency-w 5 --mirror-augment 0.5 \
        --steps-per-epoch 2000

``DIR`` as a training list means the machine's default training directory (configs.py).
Batch size and subsequence length are set per machine (defaults: NSTX 32 x 64 frames,
DIII-D 8 x 256 frames, the settings of the existing runs; both 2048 frames per batch).
Target normalisation: pooled over all training targets of all machines (--norm pooled,
default), or one per machine (--norm per-machine: each batch is normalised with the statistics
of its machine, as fine-tuning uses the target machine's own; the checkpoint keeps both).
The model must be causal: a non-causal --init / --arch-from checkpoint is refused.
"""

from __future__ import annotations

import argparse
import dataclasses
from pathlib import Path

import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from cer_transfer.configs import ModelConfig, TrainConfig, get_machine
from cer_transfer.data import FullShotSampler, ShotDataset, worker_init_fn
from cer_transfer.joint import JointBatchSampler, JointDataset
from cer_transfer.logging_utils import CSVLogger
from cer_transfer.models import build_model, load_state_allow_new_chord_params
from cer_transfer.training import (
    Trainer,
    compute_norm_stats_joint,
    compute_norm_stats_per_machine,
    load_checkpoint,
    load_resume_checkpoint,
    set_random_seed,
)
from train import resolve_files

DEFAULT_BS = {"nstx": 32, "d3d_tangential_fixed": 8}
DEFAULT_SUBSEQ = {"nstx": 64, "d3d_tangential_fixed": 256}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--machines", nargs="+", required=True, help="anchor machine first")
    p.add_argument("--train-lists", nargs="+", required=True,
                   help="one file list per machine, or DIR for the machine's default directory")
    p.add_argument("--val-list", type=Path, required=True, help="anchor machine validation")
    p.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    p.add_argument("--subseq-lens", type=int, nargs="+", default=None)
    p.add_argument("--anchor-frac", type=float, default=0.5,
                   help="share of training batches from the anchor machine")
    p.add_argument("--steps-per-epoch", type=int, default=0,
                   help="0: one pass over the anchor machine per epoch")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--init", type=Path, help="start from this checkpoint's weights")
    g.add_argument("--arch-from", type=Path,
                   help="random weights, architecture of this checkpoint")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--lr-schedule", choices=("plateau", "cosine"), default="plateau",
                   help="plateau: halve the lr when the anchor validation score stalls for 10 "
                        "epochs; cosine: decay from --lr to 0 over --epochs")
    p.add_argument("--norm", choices=("pooled", "per-machine"), default="pooled",
                   help="target normalisation: pooled over the machines, or one per machine")
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--no-mmap", action="store_true")
    p.add_argument("--randconv", choices=["randconv", "instrument"], default=None)
    p.add_argument("--randconv-max-shift", type=int, default=0)
    p.add_argument("--consistency-w", type=float, default=0.0)
    p.add_argument("--mirror-augment", type=float, default=0.0)
    # missing chords (section 2b)
    p.add_argument("--chord-masking", action="store_true")
    p.add_argument("--chord-position", action="store_true")
    p.add_argument("--chord-drop-max", type=float, default=0.0)
    p.add_argument("--chord-drop-block-p", type=float, default=0.5)
    p.add_argument("--chord-drop-loss", choices=["all", "kept"], default="all")
    p.add_argument("--limit-files", type=int, default=0,
                   help="smoke tests: only the first N files of every list")
    a = p.parse_args()

    machines = [get_machine(m) for m in a.machines]
    nm = len(machines)
    if len(a.train_lists) != nm:
        raise SystemExit("one --train-lists entry per machine")
    bs = a.batch_sizes or [DEFAULT_BS.get(m.name, 32) for m in machines]
    sub = a.subseq_lens or [DEFAULT_SUBSEQ.get(m.name, 64) for m in machines]
    set_random_seed(a.seed)

    resume = a.checkpoint.exists()
    src = load_resume_checkpoint(a.checkpoint) if resume else load_checkpoint(a.init or a.arch_from)
    cfg = dict(src["model_config"])
    cfg["chord_masking"] = cfg.get("chord_masking", False) or a.chord_masking
    cfg["chord_position"] = cfg.get("chord_position", False) or a.chord_position
    model_cfg = ModelConfig(**cfg)
    if not model_cfg.causal:
        raise SystemExit(f"non-causal model config in {a.init or a.arch_from or a.checkpoint}")
    if not model_cfg.agnostic:
        raise SystemExit("joint training needs an agnostic model")

    model = build_model(machines[0], model_cfg)
    norm_stats, best, start_epoch, opt_state, sch_state = None, None, 0, None, None
    stats_by_machine = None
    if resume:
        if src.get("finished"):
            print(f"{a.checkpoint} finished ({src['finished']}); nothing to resume")
            return
        model.load_state_dict(src["model_state"])
        norm_stats, best = src["norm_stats"], src["best_score"]
        if src.get("norm_stats_by_machine"):
            stats_by_machine = [src["norm_stats_by_machine"][m.name] for m in machines]
        start_epoch = src["epoch"] + 1
        opt_state, sch_state = src.get("optimizer_state"), src.get("scheduler_state")
        print(f"resumed {a.checkpoint} at epoch {start_epoch}")
    elif a.init:
        fresh = load_state_allow_new_chord_params(model, src["model_state"])
        print(f"initialised from {a.init}" + (f"; zero-initialised {fresh}" if fresh else ""))
    else:
        print(f"random weights, architecture of {a.arch_from}")

    train_cfg = TrainConfig(
        lr=a.lr, weight_decay=a.weight_decay, batch_size=bs[0], subseq_len=sub[0],
        num_epochs=a.epochs, patience=a.patience, accumulation_steps=a.accumulation_steps,
        seed=a.seed, num_workers=a.num_workers, scheduler_monitor="val_score",
        lr_schedule=a.lr_schedule,
        randconv=a.randconv, randconv_max_shift=a.randconv_max_shift,
        consistency_w=a.consistency_w, chord_drop_max=a.chord_drop_max,
        chord_drop_block_p=a.chord_drop_block_p, chord_drop_loss=a.chord_drop_loss,
    )

    sets = []
    for m, lst, s in zip(machines, a.train_lists, sub):
        files = resolve_files(None, None if lst == "DIR" else Path(lst), m.train_dir,
                              "train")
        if a.limit_files:
            files = files[: a.limit_files]
        print(f"{m.name}: {len(files)} training discharges, subsequences of {s} frames")
        sets.append(ShotDataset(files, m, subseq_len=s, mmap=not a.no_mmap,
                                resample_w=model_cfg.resample_w,
                                mirror_p=a.mirror_augment, causal=model_cfg.causal))
    joint = JointDataset(sets)
    gen = torch.Generator().manual_seed(a.seed)
    sampler = JointBatchSampler(joint, bs, anchor_frac=a.anchor_frac,
                                steps_per_epoch=a.steps_per_epoch, generator=gen)
    kw = dict(pin_memory=True, num_workers=a.num_workers, worker_init_fn=worker_init_fn,
              persistent_workers=a.num_workers > 0,
              prefetch_factor=4 if a.num_workers > 0 else None)
    train_loader = DataLoader(joint, batch_sampler=sampler, **kw)
    val_files = resolve_files(None, a.val_list, None, "val")
    if a.limit_files:
        val_files = val_files[: a.limit_files]
    val_set = ShotDataset(val_files, machines[0], subseq_len=-1, mmap=not a.no_mmap,
                          resample_w=model_cfg.resample_w, causal=model_cfg.causal)
    val_loader = DataLoader(val_set, batch_sampler=FullShotSampler(val_set), **kw)
    print(f"epoch: {len(sampler)} batches, anchor share {a.anchor_frac}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.norm == "per-machine":
        if stats_by_machine is None:
            stats_by_machine = compute_norm_stats_per_machine(sets, tuple(machines[0].targets))
        norm_stats = stats_by_machine[0]
        for m, st in zip(machines, stats_by_machine):
            print(f"normalisation ({m.name}): "
                  + ", ".join(f"{k} {float(v):.4g}" for k, v in st.items()))
    else:
        if norm_stats is None:
            norm_stats = compute_norm_stats_joint(sets, tuple(machines[0].targets))
        print("normalisation (pooled): "
              + ", ".join(f"{k} {float(v):.4g}" for k, v in norm_stats.items()))
    trainer = Trainer(
        model, machines[0], model_cfg, train_cfg,
        optimizer=optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay),
        device=device, checkpoint_path=a.checkpoint, norm_stats=norm_stats,
        initial_best_score=best, start_epoch=start_epoch, optimizer_state=opt_state,
        scheduler_state=sch_state, machines=machines, norm_stats_by_machine=stats_by_machine,
        early_stop_counter=src.get("es_counter", 0) if resume else 0,
        loggers=[CSVLogger(a.checkpoint.with_suffix(".metrics.csv"))],
        log_extra={"phase": "joint"},
    )
    best = trainer.fit(train_loader, val_loader)
    print(f"best anchor validation score: {best:.4f}")


if __name__ == "__main__":
    main()
