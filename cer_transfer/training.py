"""Trainer, EarlyStopping, checkpoint I/O.

Checkpoint is a single self-describing dict:
    {model_state, backbone_state, head_state, norm_stats, machine,
     model_config, best_score, epoch}
so weights can never be separated from the normalization stats and machine
they belong to. Loading DIII-D weights for NSTX fine-tuning therefore
carries the DIII-D stats explicitly — and target stats are recomputed from
target data, never reused.
"""

from __future__ import annotations

import dataclasses
import math
import time as _time
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from .augment import AugmentationPipeline
from .configs import MachineConfig, ModelConfig, TrainConfig
from .losses import MaskedGaussianNLL, MaskedR2Score, MaskedRMSE, combined_score
from .models import CERModel

# --------------------------------------------------------------------------
# Checkpoint I/O
# --------------------------------------------------------------------------


def save_checkpoint(
    path: Path,
    model: CERModel,
    norm_stats: dict[str, torch.Tensor],
    machine: MachineConfig,
    model_config: ModelConfig,
    best_score: float,
    epoch: int,
    optimizer_state: Optional[dict] = None,
    scheduler_state: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    """Write a checkpoint with everything needed to evaluate or resume.

    Parameters
    ----------
    path : Path
        Destination file.
    model : CERModel
        Model whose weights are saved.
    norm_stats : dict of str -> Tensor
        Target normalization statistics used in training.
    machine : MachineConfig
        Machine the model was trained for.
    model_config : ModelConfig
        Architecture settings, needed to rebuild the model.
    best_score : float
        Validation score of the saved weights.
    epoch : int
        Epoch at which the weights were saved.
    optimizer_state, scheduler_state : dict, optional
        States for exact resumption.
    extra : dict, optional
        Further keys (e.g. the early-stopping counter of a last-epoch checkpoint).

    """
    torch.save(
        {
            "model_state": model.state_dict(),
            "backbone_state": model.backbone.state_dict(),
            "head_state": model.head.state_dict(),
            "norm_stats": {k: v.cpu() for k, v in norm_stats.items()},
            "machine": dataclasses.asdict(machine),
            "model_config": dataclasses.asdict(model_config),
            "best_score": best_score,
            "epoch": epoch,
            "optimizer_state": optimizer_state,
            "scheduler_state": scheduler_state,
            **(extra or {}),
        },
        path,
    )


def last_path(path: Path) -> Path:
    """Last-epoch checkpoint next to the best one: <name>.last.pt."""
    path = Path(path)
    return path.with_name(path.stem + ".last.pt")


def load_resume_checkpoint(path: Path) -> dict:
    """Checkpoint to resume from: the last-epoch one if it is newer than the best.

    The best checkpoint (``path``) holds the selected weights; the Trainer also
    writes ``last_path(path)`` after every epoch (weights, optimizer, scheduler,
    best score so far, early-stopping counter ``es_counter``). Resuming from the
    last epoch keeps the epochs trained since the best one, so a job that is
    requeued every few hours still reaches its early stop. A finished run is
    returned as is (its ``finished`` key stops the resume).
    """
    best = load_checkpoint(path)
    lp = last_path(path)
    if best.get("finished") or not lp.exists():
        return best
    last = load_checkpoint(lp)
    return last if last["epoch"] >= best["epoch"] else best


def load_checkpoint(path: Path, map_location="cpu") -> dict:
    """Load a checkpoint written by ``save_checkpoint``.

    Parameters
    ----------
    path : Path
        Checkpoint file.
    map_location : str, default='cpu'
        Torch device the tensors are loaded onto.

    Returns
    -------
    dict
        Keys ``model_state``, ``norm_stats``, ``machine``, ``model_config``,
        ``best_score``, ``epoch``, optional ``optimizer_state``,
        ``scheduler_state`` and ``finished``.

    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if isinstance(ckpt.get("model_config"), dict):
        # saved before ModelConfig.causal existed: a non-causal model
        ckpt["model_config"].setdefault("causal", False)
    return ckpt


def mark_finished(path: Path, reason: str) -> None:
    """Mark a checkpoint as finished.

    Record in an existing checkpoint that its run completed (early stop or
    epoch limit). --resume then refuses to continue it unless forced.
    """
    if path is None or not Path(path).exists():
        return
    ckpt = load_checkpoint(path)
    ckpt["finished"] = reason
    torch.save(ckpt, path)


# --------------------------------------------------------------------------
# Early stopping
# --------------------------------------------------------------------------


class EarlyStopping:
    """Maximizes `score`. NaN is checked FIRST and never becomes best_score.

    `best_score` can be seeded from a previous run so that resuming never
    overwrites a better checkpoint with a worse model.
    """

    def __init__(
        self,
        patience: int,
        delta: float = 0.0,
        best_score: Optional[float] = None,
        on_improve: Optional[Callable[[float], None]] = None,
        verbose: bool = False,
    ):
        self.patience = patience
        self.delta = delta
        self.best_score = best_score
        self.on_improve = on_improve
        self.verbose = verbose
        self.counter = 0
        self.early_stop = False
        self.improved = False

    def step(self, score: float) -> bool:
        """Return True if this score is a new best."""
        if score is None or (isinstance(score, float) and math.isnan(score)):
            self.improved = False
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            return False

        if self.best_score is None or score > self.best_score + self.delta:
            self.best_score = score
            self.counter = 0
            self.improved = True
            if self.on_improve is not None:
                self.on_improve(score)
            return True

        self.improved = False
        self.counter += 1
        if self.verbose:
            print(f"EarlyStopping: {self.counter}/{self.patience}")
        if self.counter >= self.patience:
            self.early_stop = True
        return False


# --------------------------------------------------------------------------
# Normalization stats
# --------------------------------------------------------------------------


def compute_norm_stats_per_chord(dataset, targets):
    """Compute per-chord normalization statistics of the targets.

    Per-chord mean/std of each target over the dataset (canonical units).
    Returns {"mean": (C, n_t), "std": (C, n_t)} float32 tensors. NaN labels
    ignored; chords with <100 labeled points fall back to global stats.
    """
    from joblib import load as _load

    chord_idx = (
        None
        if dataset.machine.chord_indices is None
        else np.asarray(dataset.machine.chord_indices)
    )
    scale = np.asarray(dataset.machine.target_scale, dtype=np.float64)
    n_t = len(targets)
    C = dataset.machine.n_chords
    n = np.zeros((C, n_t))
    s1 = np.zeros((C, n_t))
    s2 = np.zeros((C, n_t))
    for fp in tqdm(dataset.file_paths, desc="per-chord norm stats", mininterval=30):
        d = _load(fp, mmap_mode="r" if dataset.mmap else None)
        end = int(d["end_index"])
        if end <= 0:
            continue
        tgt = np.asarray(d["target"][:, :end, :], dtype=np.float64)
        if chord_idx is not None:
            tgt = tgt[chord_idx]
        tgt = tgt * scale
        m = np.isfinite(tgt)
        n += m.sum(axis=1)
        s1 += np.where(m, tgt, 0.0).sum(axis=1)
        s2 += np.where(m, tgt**2, 0.0).sum(axis=1)
    mean = s1 / np.maximum(n, 1)
    var = np.maximum(s2 / np.maximum(n, 1) - mean**2, 1e-12)
    std = np.sqrt(var)
    g_mean = s1.sum(0) / np.maximum(n.sum(0), 1)
    g_var = np.maximum(s2.sum(0) / np.maximum(n.sum(0), 1) - g_mean**2, 1e-12)
    g_std = np.sqrt(g_var)
    starved = n < 100
    mean = np.where(starved, g_mean, mean)
    std = np.where(starved, g_std, std)
    return {
        "mean": torch.tensor(mean, dtype=torch.float32),
        "std": torch.tensor(std, dtype=torch.float32),
    }


def compute_norm_stats(dataset, targets: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """Per-target mean/std over non-NaN TRAIN targets.

    Reads ONLY the target arrays directly from the joblib mmaps — never the
    spectrograms and never through the DataLoader. Targets are ~0.4% of the
    file bytes, so this is orders of magnitude faster than iterating the
    training pipeline (which would load and log-preprocess every input just
    to discard it).

    Note: statistics cover all end_index samples per shot (the training
    pipeline's subseq chunking drops each shot's tail remainder; including
    it here is harmless and marginally more correct).
    """
    sums, sqs, cnts = _target_sums(dataset, targets)
    return _stats_from_sums(sums, sqs, cnts, targets)


def compute_norm_stats_joint(datasets, targets: tuple[str, ...]) -> dict[str, torch.Tensor]:
    """Per-target mean/std pooled over the training targets of several datasets
    (joint training on several machines; canonical units on every machine)."""
    tot = None
    for ds in datasets:
        part = _target_sums(ds, targets)
        tot = part if tot is None else tuple(a + b for a, b in zip(tot, part))
    return _stats_from_sums(*tot, targets)


def compute_norm_stats_per_machine(datasets, targets: tuple[str, ...]) -> list[dict[str, torch.Tensor]]:
    """Per-target mean/std of each dataset separately (joint training with one normalisation
    per machine, as fine-tuning computes the target machine's own statistics)."""
    return [_stats_from_sums(*_target_sums(ds, targets), targets) for ds in datasets]


def _stats_from_sums(sums, sqs, cnts, targets):
    stats = {}
    for i, t in enumerate(targets):
        mean = sums[i] / cnts[i]
        stats[f"{t}_mean"] = torch.tensor(mean, dtype=torch.float32)
        stats[f"{t}_std"] = torch.tensor(
            float(np.sqrt(sqs[i] / cnts[i] - mean**2)), dtype=torch.float32
        )
    return stats


def _target_sums(dataset, targets):
    """Sums, sums of squares and counts of the non-NaN training targets per target."""
    from joblib import load as _load

    chord_idx = (
        None
        if dataset.machine.chord_indices is None
        else np.asarray(dataset.machine.chord_indices)
    )
    scale = np.asarray(dataset.machine.target_scale, dtype=np.float64)
    sums = np.zeros(len(targets), dtype=np.float64)
    sqs = np.zeros(len(targets), dtype=np.float64)
    cnts = np.zeros(len(targets), dtype=np.float64)
    for fp in tqdm(
        dataset.file_paths, desc="normalization stats", mininterval=30, miniters=1
    ):
        d = _load(fp, mmap_mode="r")
        tgt = np.array(d["target"][:, : d["end_index"], :], dtype=np.float64)
        del d
        if chord_idx is not None:
            tgt = tgt[chord_idx]
        tgt = tgt * scale  # canonical units (ti: eV, vtor: km/s)
        for i in range(len(targets)):
            v = tgt[..., i]
            m = ~np.isnan(v)
            v = v[m]
            sums[i] += v.sum()
            sqs[i] += (v**2).sum()
            cnts[i] += m.sum()
    return sums, sqs, cnts


def normalize_targets(target, stats, targets):
    """Map labels to normalized units.

    Parameters
    ----------
    target : Tensor of shape (..., n_targets)
        Labels in canonical units (NaN allowed).
    stats : dict of str -> Tensor
        From ``compute_norm_stats`` or ``compute_norm_stats_per_chord``.
    targets : sequence of str
        Target names in column order.

    Returns
    -------
    Tensor
        ``(target - mean) / std``, per target (and per chord if the statistics
        are per chord).

    """
    if "mean" in stats:
        # per-chord stats: mean/std are (C, n_t); target is (.., C, T, n_t)
        return (target - stats["mean"].unsqueeze(-2)) / stats["std"].unsqueeze(-2)
    out = target.clone()
    for i, t in enumerate(targets):
        out[..., i] = (target[..., i] - stats[f"{t}_mean"]) / stats[f"{t}_std"]
    return out


def normalize_sigmas(err, stats, targets):
    """Scale label sigmas into normalized-target units (divide by std)."""
    if "mean" in stats:
        return err / stats["std"].unsqueeze(-2)
    out = err.clone()
    for i, t in enumerate(targets):
        out[..., i] = err[..., i] / stats[f"{t}_std"]
    return out


def denormalize_mu_sigma(mu, sigma, stats, targets):
    """Map predicted means and sigmas back to canonical units.

    Parameters
    ----------
    mu, sigma : Tensor of shape (..., n_targets)
        Normalized-unit predictions.
    stats : dict of str -> Tensor
        Normalization statistics.
    targets : sequence of str
        Target names in column order.

    Returns
    -------
    mu, sigma : Tensor
        ``mu * std + mean`` and ``sigma * std``.

    """
    if "mean" in stats:
        std = stats["std"].unsqueeze(-2)
        return mu * std + stats["mean"].unsqueeze(-2), sigma * std
    mu_d, sigma_d = mu.clone(), sigma.clone()
    for i, t in enumerate(targets):
        mu_d[..., i] = mu[..., i] * stats[f"{t}_std"] + stats[f"{t}_mean"]
        sigma_d[..., i] = sigma[..., i] * stats[f"{t}_std"]
    return mu_d, sigma_d


# --------------------------------------------------------------------------
# Trainer
# --------------------------------------------------------------------------


class Trainer:
    """Training loop with validation, early stopping and checkpointing.

    Parameters
    ----------
    model : CERModel
    machine : MachineConfig
    model_config : ModelConfig
    train_config : TrainConfig
        Optimization settings (epochs, patience, scheduler, augmentation).
    optimizer : torch.optim.Optimizer
    device : str, default='cuda'
    checkpoint_path : Path, optional
        Where the best model is written; ``None`` disables checkpointing.
    norm_stats : dict of str -> Tensor, optional
        Target normalization statistics (computed from the loader if absent).
    initial_best_score : float, optional
        Seed for early stopping, so that a resumed or probed run never
        overwrites a better checkpoint with a worse model.
    start_epoch : int, default=0
        First epoch index (for resumption).
    early_stop_counter : int, default=0
        Epochs without improvement so far (resumed from a last-epoch checkpoint).
    optimizer_state, scheduler_state : dict, optional
        States restored before training (for resumption).
    loggers : list, optional
        Objects with ``log(row)`` and ``close()`` (CSV, TensorBoard).
    log_extra : dict, optional
        Columns added to every logged row (e.g. the fine-tuning phase).

    """

    def __init__(
        self,
        model: CERModel,
        machine: MachineConfig,
        model_config: ModelConfig,
        train_config: TrainConfig,
        optimizer: optim.Optimizer,
        device: str = "cuda",
        checkpoint_path: Optional[Path] = None,
        norm_stats: Optional[dict[str, torch.Tensor]] = None,
        initial_best_score: Optional[float] = None,
        start_epoch: int = 0,
        early_stop_counter: int = 0,
        optimizer_state: Optional[dict] = None,
        scheduler_state: Optional[dict] = None,
        loggers: Optional[list] = None,
        log_extra: Optional[dict] = None,
        machines: Optional[list] = None,
        norm_stats_by_machine: Optional[list] = None,
        l2sp_ref: Optional[dict] = None,
        l2sp_alpha: float = 0.0,
    ):
        self.model = model.to(device)
        # L2-SP (Li et al. 2018): penalty alpha * sum ||w - w_source||^2 over the parameters
        # that the source model has, added to the training loss of every batch
        self._l2sp = None
        if l2sp_ref and l2sp_alpha > 0:
            named = dict(self.model.named_parameters())
            self._l2sp = [(named[k], v.to(device)) for k, v in l2sp_ref.items() if k in named]
            self._l2sp_alpha = float(l2sp_alpha)
        self.machine = machine
        self.model_config = model_config
        self.cfg = train_config
        self.optimizer = optimizer
        self.criterion = MaskedGaussianNLL()
        self.scheduler_monitor = getattr(train_config, "scheduler_monitor", "val_loss")
        self.lr_schedule = getattr(train_config, "lr_schedule", "plateau")
        if self.lr_schedule == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=train_config.num_epochs, eta_min=0.0
            )
        elif self.lr_schedule == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="max" if self.scheduler_monitor == "val_score" else "min",
                factor=0.5,
                patience=train_config.scheduler_patience,
            )
        else:
            raise ValueError(f"unknown lr_schedule {self.lr_schedule!r}")
        self.device = device
        self.augment = (
            AugmentationPipeline(
                train_config.wavelength_mask_param, train_config.time_mask_param
            ).to(device)
            if train_config.augment
            else None
        )
        self.randconv = None
        if getattr(train_config, "randconv", None):
            from cer_transfer.randconv import RandConv1d

            self.randconv = RandConv1d(
                kernel_sizes=train_config.randconv_kernels,
                mode=train_config.randconv,
                mixing=train_config.randconv_mixing,
                identity_prob=train_config.randconv_identity_prob,
                max_shift=train_config.randconv_max_shift,
            ).to(device)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self.norm_stats = (
            {k: v.to(device) for k, v in norm_stats.items()} if norm_stats else None
        )
        # joint training with one normalisation per machine: entry i for ``machines[i]``;
        # validation runs on machines[0], whose statistics are ``norm_stats``
        self._stats_by_mid = None
        if norm_stats_by_machine:
            self._stats_by_mid = [{k: v.to(device) for k, v in st.items()}
                                  for st in norm_stats_by_machine]
            self.norm_stats = self._stats_by_mid[0]
        self.early_stopping = EarlyStopping(
            patience=train_config.patience,
            best_score=initial_best_score,
            verbose=True,
        )
        self.early_stopping.counter = early_stop_counter  # resumed from a last epoch
        if optimizer_state is not None:
            self.optimizer.load_state_dict(optimizer_state)
        if scheduler_state is not None and self.lr_schedule == "cosine":
            if "T_max" in scheduler_state:  # resumed cosine run
                self.scheduler.load_state_dict(scheduler_state)
            else:  # e.g. the source model's plateau state: start the cosine fresh
                print("note: source scheduler state is not cosine; cosine starts fresh")
        elif scheduler_state is not None:
            if scheduler_state.get("mode") == self.scheduler.mode:
                self.scheduler.load_state_dict(scheduler_state)
            else:
                print(
                    "warning: checkpoint scheduler mode "
                    f"'{scheduler_state.get('mode')}' != configured "
                    f"'{self.scheduler.mode}' — scheduler restarted fresh "
                    "(LR history not restored)"
                )
        self.loggers = loggers or []
        self.log_extra = log_extra or {}
        # joint training: batches carry a 5th element, the index into
        # ``machines`` of the machine they come from (cer_transfer.joint)
        self.machines = list(machines) if machines else [machine]
        from cer_transfer.chord_mask import radius_order

        self._chord_order = [radius_order(m) for m in self.machines]
        self._current_mid = 0
        self._chord_gen = torch.Generator().manual_seed(
            getattr(train_config, "seed", 42) + 7
        )
        tnames = machine.targets
        self.r2 = {t: MaskedR2Score().to(device) for t in tnames}
        self.rmse = {t: MaskedRMSE().to(device) for t in tnames}
        self.epoch = start_epoch

    # -- helpers for joint training and chord dropout ------------------------

    def _stats_extra(self) -> dict:
        """Checkpoint key ``norm_stats_by_machine`` {machine name: statistics} when every
        machine has its own normalisation (read by inference.load_model)."""
        if not self._stats_by_mid:
            return {}
        return {"norm_stats_by_machine": {
            m.name: {k: v.cpu() for k, v in st.items()}
            for m, st in zip(self.machines, self._stats_by_mid)}}

    def _unpack(self, batch):
        """(inputs, targets, t_err, moments) and the machine index of a batch; switches
        the model's chord geometry when the machine changes."""
        inputs, targets, t_err, moments = batch[:4]
        mid = int(batch[4][0]) if len(batch) > 4 else 0
        if mid != self._current_mid:
            # the model was built for machines[0]; only chord geometry differs
            if getattr(self.model_config, "chord_position", False):
                self.model.set_machine(self.machines[mid])
            self._current_mid = mid
        return inputs, targets, t_err, moments, mid

    def _chord_dropout(self, inputs, targets, mid):
        """Zero a random set of chords per sample (TrainConfig.chord_drop_*); returns
        inputs, targets (dropped chords NaN with chord_drop_loss='kept'), the kept-chord
        mask (None when chord dropout is off) and the mask passed to the model (only for
        a model with chord_masking, else None)."""
        mx = getattr(self.cfg, "chord_drop_max", 0.0)
        if mx <= 0:
            return inputs, targets, None, None
        from cer_transfer.chord_mask import sample_chord_mask

        keep = sample_chord_mask(
            inputs.shape[0], self._chord_order[mid], mx,
            getattr(self.cfg, "chord_drop_block_p", 0.5), self._chord_gen,
        ).to(inputs.device)
        inputs = inputs * keep[:, :, None, None].to(inputs.dtype)
        if getattr(self.cfg, "chord_drop_loss", "all") == "kept":
            targets = targets.masked_fill(~keep[:, :, None, None], float("nan"))
        mask = keep if getattr(self.model_config, "chord_masking", False) else None
        return inputs, targets, keep, mask

    # -- one epoch ---------------------------------------------------------

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total, steps = 0.0, 0
        accum = max(1, self.cfg.accumulation_steps)
        self.optimizer.zero_grad(set_to_none=True)
        bar = tqdm(loader, desc=f"epoch {self.epoch}", mininterval=30, miniters=1)
        profile = getattr(self.cfg, "profile", False)
        _cuda = "cuda" in str(self.device)
        t_data = t_h2d = t_compute = 0.0
        _t = _time.time() if profile else 0.0
        for k, batch in enumerate(bar):
            inputs, targets, t_err, moments, mid = self._unpack(batch)
            if profile:
                _now = _time.time()
                t_data += _now - _t
                _t = _now
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            if profile:
                if _cuda:
                    torch.cuda.synchronize()
                _now = _time.time()
                t_h2d += _now - _t
                _t = _now
            if self.augment is not None:
                inputs = self.augment(inputs)
            moments_d = moments.to(self.device, non_blocking=True)
            clean = inputs
            if self.randconv is not None:
                # RandConv: a new random kernel every step, one for the batch
                self.randconv.randomize()
                inputs = self.randconv(clean)
            inputs, targets, keep, chord_mask = self._chord_dropout(inputs, targets, mid)
            if keep is not None:
                # the consistency views below must miss the same chords
                clean = clean * keep[:, :, None, None].to(clean.dtype)
            mu, sigma = self.model(inputs, moments_d, chord_mask=chord_mask)
            stats = self._stats_by_mid[mid] if self._stats_by_mid else self.norm_stats
            targets_n = normalize_targets(
                targets, stats, self.machine.targets
            )
            err_n = None
            if getattr(self.cfg, "noise_aware_nll", False):
                err_n = normalize_sigmas(
                    t_err.to(self.device, non_blocking=True),
                    stats,
                    self.machine.targets,
                )
            loss = self.criterion(mu, sigma, targets_n, err_n)
            cw = getattr(self.cfg, "consistency_w", 0.0)
            if self.randconv is not None and cw > 0:
                # RandConv consistency: two more random views of the same input
                from cer_transfer.randconv import gaussian_consistency_loss

                mus, sigs = [mu], [sigma]
                for _ in range(2):
                    self.randconv.randomize()
                    m_, s_ = self.model(
                        self.randconv(clean), moments_d, chord_mask=chord_mask
                    )
                    mus.append(m_)
                    sigs.append(s_)
                loss = loss + cw * gaussian_consistency_loss(mus, sigs)
            if self._l2sp is not None:
                loss = loss + self._l2sp_alpha * sum(
                    ((p - p0) ** 2).sum() for p, p0 in self._l2sp)
            loss = loss / accum
            loss.backward()
            if (k + 1) % accum == 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
            total += loss.item() * accum
            steps += 1
            if profile:
                if _cuda:
                    torch.cuda.synchronize()
                _now = _time.time()
                t_compute += _now - _t
                _t = _now
                if (k + 1) % 200 == 0:
                    tot = max(t_data + t_h2d + t_compute, 1e-9)
                    print(
                        f"[profile] batches {k-198}-{k+1}: "
                        f"data_wait {t_data:.1f}s ({100*t_data/tot:.0f}%), "
                        f"h2d {t_h2d:.1f}s ({100*t_h2d/tot:.0f}%), "
                        f"compute {t_compute:.1f}s "
                        f"({100*t_compute/tot:.0f}%)",
                        flush=True,
                    )
                    t_data = t_h2d = t_compute = 0.0
        if steps % accum != 0:  # flush remainder
            nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.grad_clip)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
        return total / max(steps, 1)

    @torch.no_grad()
    def validate(self, loader: DataLoader):
        """Evaluate the model on a loader.

        Parameters
        ----------
        loader : DataLoader
            Validation data, one full discharge per batch.

        Returns
        -------
        dict
            ``val_loss`` and per-target R2 / RMSE in canonical units, plus the
            combined ``val_score`` used for model selection.

        """
        self.model.eval()
        for m in (*self.r2.values(), *self.rmse.values()):
            m.reset()
        val_loss, steps = 0.0, 0
        for batch in loader:
            inputs, targets, t_err, moments, _ = self._unpack(batch)
            inputs = inputs.to(self.device, non_blocking=True)
            targets = targets.to(self.device, non_blocking=True)
            mu_n, sigma_n = self.model(
                inputs, moments.to(self.device, non_blocking=True)
            )
            mu, _ = denormalize_mu_sigma(
                mu_n, sigma_n, self.norm_stats, self.machine.targets
            )
            for i, t in enumerate(self.machine.targets):
                self.r2[t].update(mu[..., i], targets[..., i])
                self.rmse[t].update(mu[..., i], targets[..., i])
            targets_n = normalize_targets(
                targets, self.norm_stats, self.machine.targets
            )
            err_n = None
            if getattr(self.cfg, "noise_aware_nll", False):
                err_n = normalize_sigmas(
                    t_err.to(self.device, non_blocking=True),
                    self.norm_stats,
                    self.machine.targets,
                )
            val_loss += self.criterion(mu_n, sigma_n, targets_n, err_n).item()
            steps += 1
        per_r2 = {t: float(self.r2[t].compute().cpu()) for t in self.machine.targets}
        per_rmse = {
            t: float(self.rmse[t].compute().cpu()) for t in self.machine.targets
        }
        return {
            "score": combined_score(per_r2),
            "r2": per_r2,
            "rmse": per_rmse,
            "val_loss": val_loss / max(steps, 1),
        }

    # -- full run ----------------------------------------------------------

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        report_fn: Optional[Callable[[dict], None]] = None,
        final: bool = True,
    ) -> float:
        """Run the training loop.

        Train until early stopping or the epoch limit. With ``final`` the
        checkpoint is marked finished afterwards (not for a probe phase that
        is followed by further training).
        """
        if self.norm_stats is None and getattr(self.cfg, "per_chord_norm", False):
            self.norm_stats = {
                k: v.to(self.device)
                for k, v in compute_norm_stats_per_chord(
                    train_loader.dataset, self.machine.targets
                ).items()
            }
        if self.norm_stats is None:
            self.norm_stats = {
                k: v.to(self.device)
                for k, v in compute_norm_stats(
                    train_loader.dataset, tuple(self.machine.targets)
                ).items()
            }
            # Persist immediately: stats are expensive to recompute and
            # must never be lost to a crash before the first best epoch.
            # best_score=None marks "no validated weights yet"; any real
            # score later overwrites this checkpoint.
            if self.checkpoint_path is not None:
                save_checkpoint(
                    self.checkpoint_path,
                    self.model,
                    self.norm_stats,
                    self.machine,
                    self.model_config,
                    best_score=None,
                    epoch=-1,
                )

        for self.epoch in range(self.epoch, self.cfg.num_epochs):
            _t0 = _time.time()
            train_loss = self._train_epoch(train_loader)
            metrics = self.validate(val_loader)
            epoch_seconds = _time.time() - _t0
            if self.lr_schedule == "cosine":
                self.scheduler.step()
            else:
                self.scheduler.step(
                    metrics["score"]
                    if self.scheduler_monitor == "val_score"
                    else metrics["val_loss"]
                )

            is_best = self.early_stopping.step(metrics["score"])
            if is_best and self.checkpoint_path is not None:
                save_checkpoint(
                    self.checkpoint_path,
                    self.model,
                    self.norm_stats,
                    self.machine,
                    self.model_config,
                    best_score=self.early_stopping.best_score,
                    epoch=self.epoch,
                    optimizer_state=self.optimizer.state_dict(),
                    scheduler_state=self.scheduler.state_dict(),
                    extra=self._stats_extra(),
                )

            log = {
                **self.log_extra,
                "epoch": self.epoch,
                "lr": self.optimizer.param_groups[0]["lr"],
                "epoch_seconds": round(epoch_seconds, 1),
                "train_loss": train_loss,
                # CURRENT epoch score — never best-so-far, or ASHA can't
                # observe degradation and the scheduler is defeated.
                "val_score": metrics["score"],
                "val_loss": metrics["val_loss"],
                **{f"r2_{t}": v for t, v in metrics["r2"].items()},
                **{f"rmse_{t}": v for t, v in metrics["rmse"].items()},
            }
            print(
                " | ".join(
                    f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                    for k, v in log.items()
                )
            )
            for lg in self.loggers:
                lg.log(log)
            if report_fn is not None:
                report_fn(log)
            if self.checkpoint_path is not None:  # resume point for requeued jobs
                save_checkpoint(
                    last_path(self.checkpoint_path),
                    self.model,
                    self.norm_stats,
                    self.machine,
                    self.model_config,
                    best_score=self.early_stopping.best_score,
                    epoch=self.epoch,
                    optimizer_state=self.optimizer.state_dict(),
                    scheduler_state=self.scheduler.state_dict(),
                    extra={"es_counter": self.early_stopping.counter, **self._stats_extra()},
                )

            if self.early_stopping.early_stop:
                break

        for lg in self.loggers:
            lg.close()
        if final:
            mark_finished(
                self.checkpoint_path,
                "early_stop" if self.early_stopping.early_stop else "max_epochs",
            )
            if self.checkpoint_path is not None:
                last_path(self.checkpoint_path).unlink(missing_ok=True)
        return (
            self.early_stopping.best_score
            if self.early_stopping.best_score is not None
            else float("nan")
        )


def set_random_seed(seed: int, deterministic: bool = False) -> None:
    """Seed all random number generators.

    Seed RNGs. deterministic=True additionally forces deterministic cuDNN
    kernels — bitwise reproducibility at a substantial per-batch GPU cost
    (deterministic conv algorithms are often 1.5-3x slower). The original
    training script never enabled this (it seeded nothing); default False
    matches that behavior. Note: cudnn.benchmark stays False because input
    shapes vary per shot (variable W), which would trigger continuous
    re-benchmarking.
    """
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
