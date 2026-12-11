# Plan: ICML 2027 experiments (branch `icml2027`)

State of 2026-12-05. Branch `icml2027` was cut from `dev-rt` (local only, not pushed).
All rules of `CLAUDE.md` apply: every model is causal (`model_config["causal"]`), heavy jobs
run on Slurm (`--account=kolemen`), "MAE" is the median absolute error (T_i in eV, v_tor in km/s),
paired seeded subsets `splits/nstx_train_r{n}_s{1..5}.txt`.

## What the code already gives us

- The causal DIII-D model `cer_ckpts/d3d_fixed_dg_rt.pt` is chord-agnostic (`agnostic=True`):
  one stem shared by all chords, a chord-mean merge into a shared trunk, 2 transformer blocks
  over the set of chords (no positional embedding) and one readout shared by all chords.
  It accepts any number of chords, which is what joint training and chord dropout need.
- Batches are per discharge, so a batch always comes from one machine.
- Cost: DIII-D pretraining takes about 3080 s per epoch (13 143 discharges), about 38 GPU-h
  for 44 epochs. An NSTX fine-tune takes about 33 s per epoch at 1300 discharges, about 2 GPU-h.
- A zeroed raw spectrum becomes a constant 0 after preprocessing (running-min offset, log10).
- Two consequences for the missing-chord study:
  1. Zeroed chords still enter the chord mean, so they change the shared trunk input.
  2. Chords carry no identity (no position), so every dropped chord gets the same prediction.
     The current model cannot reconstruct the profile at a dropped chord; it can only
     keep the remaining chords correct. Imputation needs a chord-position input (section 2).
- No chord geometry is stored in `configs.py`. NSTX tangency radii exist in
  `chord_geometric_factor_nstx.csv`; DIII-D radii still have to be found.
- No MAST/FairMAST code or data exists yet. NSTX-U data exists (`chers_nstxu_*`).

## 1. Joint training on DIII-D + NSTX

Question: does joint training match or beat "pretrain on DIII-D, then fine-tune on NSTX"
at the same number of NSTX discharges? Does it keep DIII-D accuracy (no forgetting)?

Code
- `cer_transfer/joint.py`: a `MultiMachineDataset` that holds one `ShotDataset` per machine
  (each with its own preprocessing and chord map) and a batch sampler that draws per-discharge
  batches from each machine with a set NSTX fraction `alpha`.
- Target normalisation: one shared set of statistics (default) vs one per machine (ablation).
- Validation on both machines; model selection on NSTX validation; DIII-D validation logged.
- `train.py --joint d3d_tangential_fixed:<list>,nstx:<list> --nstx-frac alpha`.

Runs (all causal)
- J-init (cheap, full grid): start from `d3d_fixed_dg_rt.pt`, continue on DIII-D + NSTX
  together ("fine-tuning with rehearsal"). 5 subset sizes x 5 seeds = 25 runs, about 4 GPU-h each.
- J-scratch (expensive): joint training from random weights, compute-matched to
  pretrain + fine-tune. Full grid: 5 subset sizes x 5 seeds = 25 runs, about 40 GPU-h each.
- Ablation of `alpha` (0.1, 0.25, 0.5) at r1300, seed 1.

Outputs
- `gallery/icml/joint_mae_val.csv`, same format as `scaling_mae_val.csv`, extended by
  DIII-D MAE per model.
- Figure: NSTX MAE vs number of NSTX discharges for scratch, fine-tuned, J-init, J-scratch;
  second panel: DIII-D MAE of each model.

## 2. Robustness to missing chords

Questions: (a) when chords are zeroed, do the remaining chords stay accurate? (b) can the
model infer T_i and v_tor at the zeroed chords from the other chords? (c) how many chords
can be dropped before the MAE exceeds a set limit?

2a. Evaluation only, existing models (no training)
- Models: NSTX fine-tuned (`nstx_rt_init_*` full data), NSTX from scratch
  (`nstx_scratch64_*`), DIII-D zero-shot with the label-free readout.
- Drop patterns: random chords; a contiguous block in radius; core only; edge only;
  a whole fibre bundle / spectrometer (realistic failure, mapping to be checked).
- Drop fraction 0, 5, 10, 20, ..., 90 %; 10 random draws per point; NSTX validation set.
- Metric: MAE on kept chords and on dropped chords, vs drop fraction.
- Script: `cer_transfer/analysis/chord_dropout_eval.py`, job `slurm/chord_dropout.sbatch`.

2b. Training for missing chords
- Mask-aware model: dropped chords left out of the chord mean and masked as keys in the
  chord attention (`key_padding_mask`); the dropped chord is still a query, so it gets a
  prediction.
- Chord position input: normalised tangency radius per chord, added as a small embedding,
  zero-initialised so the existing DIII-D checkpoint loads unchanged and learns it during
  fine-tuning (no DIII-D retraining needed). Needs DIII-D chord radii for the DIII-D side.
- Training augmentation: chord dropout with random fraction p ~ U(0, 0.6), mixed random and
  block patterns; the loss is kept on dropped chords (imputation loss).
- Compare: zero-filling vs explicit mask; with vs without position input; fine-tuned vs scratch.
- Baseline for imputation: interpolation in radius of the model predictions at kept chords
  (and of the conventional fits), so the gain of the network is measured against a simple
  method.

Outputs: MAE vs drop fraction curves, kept and dropped chords separately; the drop fraction
at which the MAE reaches 1.5x the intact MAE.

## 3. Transfer to a third device: MAST (FairMAST)

Step 0. Feasibility (first, about 2 days, before any code)
- Check what FairMAST publishes for the MAST CXRS: raw spectra (not only fitted profiles),
  wavelength calibration, instrument function, chord geometry, fitted T_i / v_tor with
  uncertainties as targets, number of discharges with CXRS, time resolution.
- Check the line (C VI 529 nm as on DIII-D and NSTX?) and the beam timing.
- Della compute nodes have no internet: downloads go through the login / data-transfer node.
- If raw spectra are missing: fallback to NSTX-U (data present, a sister device of NSTX) and
  ask UKAEA for the raw CXRS data. Decision with you at this point.

Step 1. Data
- `cer_transfer/datasets/make_mast.py`: FairMAST -> joblib in the existing format
  (`input` (C,T,W), `target`, `target_error`, `end_index`, `time_s`), causal time axis.
- `MachineConfig("mast")` in `configs.py`: chord map, wavelength flip/scale/shift, rest pixel,
  target units. Check with `tests/convention_check.py`.
- Chronological train/val/test split; paired seeded subsets as for NSTX.

Step 2. Experiments
- Zero-shot with label-free calibration (`label_free_select.py` on unlabelled MAST spectra)
  from: DIII-D model, NSTX fine-tuned model, joint DIII-D+NSTX model.
- Fine-tuning from the same three sources, from scratch as baseline; scaling over subset
  sizes x 5 seeds.
- Main question for ICML: does a source trained on two devices transfer better to a third
  than a source trained on one device?

## Order and time

| week | work |
|---|---|
| 1 | 2a evaluation (no training); FairMAST feasibility; joint data loader + J-init runs start |
| 2 | 2b code + runs; J-scratch runs; MAST ingest if feasible |
| 3 | MAST zero-shot + fine-tune grid |
| 4 | figures, tables, ICML draft (separate tex file, not `main.tex`) |

The ICML 2027 deadline is expected in late January 2027 (to be confirmed).
Rough GPU budget: J-init 100 GPU-h, J-scratch 1000 GPU-h, chord dropout 60 GPU-h,
MAST 100-150 GPU-h.

## Decisions (2026-12-05)

1. J-scratch: full grid, 5 subset sizes x 5 seeds (about 1000 GPU-h).
2. Missing chords: both goals (kept chords stay accurate, and imputation at dropped chords).
3. FairMAST is public: fetch it.
4. ICML paper: a new tex file, never committed; the user works on Overleaf.

## Status (2026-12-05, evening)

Done without training or MAST data:
- Section 2a: `cer_transfer/analysis/chord_dropout_eval.py` (patterns random / block / core /
  edge / stride, in radius order; MAE on kept and removed chords; two baselines for removed
  chords: model outputs of the kept chords interpolated in radius, and the targets of the
  kept chords interpolated in radius). Job `slurm/chord_dropout.sbatch` (4 existing causal
  models, NSTX validation, 10 masks per setting) -> `gallery/icml/chord_dropout_val_*.csv`;
  figure `cer_transfer/figures/chord_dropout_fig.py` -> `figs/icml_chord_dropout.*`.
- Section 2b code: `ModelConfig.chord_masking` / `chord_position`, `TrainConfig.chord_drop_*`,
  flags in `train.py`, `finetune.py`, `joint.py`; chord radii in `configs.py` (DIII-D 32 of 48
  chords, from `figs/chords_R_d3d_tangential.csv`; NSTX FY2010 tangency radii). New parameters
  start at zero: `d3d_fixed_dg_rt.pt` loads unchanged (`tests/chord_masking_check.py`, also
  checks that removed chords leak nothing and that the model stays causal;
  `tests/causality_check.py` passes). Job `slurm/chord_train.sbatch` (5 variants), not submitted.
- Section 1 code: `cer_transfer/joint.py` (dataset + batch sampler), `joint.py` (entry point),
  pooled normalisation `compute_norm_stats_joint`. Job `slurm/joint.sbatch`, not submitted.
  Smoke tests of J-init and J-scratch passed on a GPU test node.
- Evaluation without dumps: `cer_transfer/analysis/mae_eval.py` (exact median of all
  absolute errors, R2 from running sums; on NSTX validation equal to `scaling_mae_val.csv`).
  DIII-D validation = the 1737 discharges of `test_set_30` that pre-training validated on
  (`splits/d3d_val.txt` names 3 more that are not on disk; they are skipped). Reference
  curves (existing fine-tuned and from-scratch models on NSTX validation; fine-tuned models
  and the DIII-D model on DIII-D validation) in job `slurm/mae_baselines.sbatch`.
  Summary and figure: `cer_transfer/analysis/joint_mae.py` -> `figs/icml_joint_mae.*`.
- Figures use the paper conventions (`cer_transfer/figures/style.py`, `plots._render`); the
  joint families have their own roles there (`joint_init` green, `joint_scratch` purple).
- Section 3: `cer_transfer/datasets/fetch_mast.py` (resumable, temporary environment with
  zarr). Only 2 test shots fetched (24600, 28000); no bulk download without approval.
- `icml2027.tex`: skeleton, uncommitted, numbers as \todoval placeholders.

Findings so far
- FairMAST `act` (IDA3, 7970 shots listed, 15020-30471; some without data): SS and SW beam
  views, 64 chords each (R 0.78-1.43 m), 5 ms frames, 60-pixel spectra (photo-electrons,
  no wavelength axis: calibrate rest pixel and dispersion from the fitted velocities),
  carbon T_i (eV), velocity (m/s), errors; sentinels -515.5 / -3e8 for missing fits.
  About 1.5-3 MB per shot; compute nodes have no internet; `sai-dtn` needs its host key
  accepted once.
- The `nstx_scratch64` baselines used the plain recipe (no augmentations). J-scratch
  defaults to the DIII-D recipe (`RECIPE=transfer`); `RECIPE=plain` is available.

Revised compute estimate for section 1 (DIII-D batches cost ~0.23 s, NSTX ~0.03 s):
- J-init with one NSTX pass per epoch and NSTX share 0.5: about 39 n seconds per run
  (n = NSTX discharges), i.e. ~190 GPU-h per seed, ~950 GPU-h for 5 seeds. With NSTX share
  0.75 about a third of that.
- J-scratch with 4000 batches per epoch, at most 200 epochs: ~33 GPU-h per run,
  ~830 GPU-h for 25 runs.

## Runs submitted (2026-12-05, night)

The cluster caps jobs at 24 h until the maintenance of 2026-12-08 (06:00-18:00), and
gpu-short / gpu-medium allow 10 submitted jobs per user. `slurm/icml_feeder.sbatch` (a 1-CPU
job) therefore submits the 58 lines of `slurm/icml_queue.txt` in order: with the script's own
time limit (gpu-long) when the cluster accepts it again, else as 4 h gpu-short pieces (at most
8 of the 10 slots; gpu-medium is left to the nstx-u jobs). Every script requeues itself 5 min
before its limit and resumes from `<checkpoint>.last.pt` (written after every epoch: weights,
optimizer, scheduler, best score, early-stopping counter), so no epoch is lost.
Submitted lines with job ids: `slurm/icml_queue.submitted`; log `slurm/logs/icml_feeder.log`.

Defaults where no choice was made: NSTX share 0.5; J-scratch with the DIII-D recipe.
- `chord_train.sbatch`, all NSTX data: ft_zero, ft_mask, ft_pos, ft_maskpos, sc_maskpos.
- `joint.sbatch` MODE=init, seeds 1-5 x sizes 325-5200, and all NSTX data (seed 1).
- `joint.sbatch` MODE=scratch, the same grid.
- NSTX-share ablation at 1300 discharges, seed 1: J-init with share 0.25 and 0.75.
MAST: no download yet (waiting for approval).

2026-12-06: the first submission (jobs 78600-78690) failed at once. The feeder passed its own
`SLURM_MEM_PER_NODE` to the runs (`--export=ALL`), next to their `--mem-per-cpu`, and every
srun refused to start; the jobs still showed COMPLETED. Fixed: the feeder clears all `SLURM_*`
variables before it submits, and the run scripts start each step through `step()`, which
ends the job as FAILED when a step fails (and stops after a requeue). The queue was restarted
from the top at 13:24 (feeder 78840).

## Status and decisions (2026-12-07)

Missing chords (section 2b, all NSTX data, validation): the model fine-tuned with removed
chords and the chord-radius embedding (`nstx_chord_ft_pos_rfull`) is the result. T_i median
error 14.1 eV with all chords (journal model 16.1), 14.6 eV on the remaining chords with half
of them removed (journal 38.4), 19.9 eV on chords removed at random (30 %) and 24.4 / 30.4 eV
on removed blocks of 30 / 50 % (journal 247 / 241 / 221). The radius makes the imputation;
the mask token adds nothing. Figure `figs/icml_chord_dropout`: 2 x 2 chain (colour/marker =
start, journal roles; dashed = journal training, solid = trained with removed chords),
no interpolation line (user, 2026-12-07). The interpolation of the fits goes into a table.

Joint training at 325 NSTX discharges: keeps DIII-D accurate (85-160 eV against ~800 eV after
fine-tuning) but does not beat fine-tuning on NSTX yet (24.9-57.9 eV against 22.7-24.1 eV).
Test runs (jobs 79429-79434, seeds 2 and 3, 200 epochs without early stopping): pooled
normalisation, per-machine normalisation, per-machine with NSTX share 0.75. Decision rule:
lowest NSTX error with DIII-D T_i <= 230 eV; then the full grid. Fallback C: joint, then a
short NSTX-only phase.

Baselines (user decisions, 2026-12-07)
- Journal model (fine-tuned and from scratch): in place. The journal paper is submitted
  first; it is cited as prior work, and its fine-tuning-vs-scratch result is not an ICML
  contribution (dual-submission rule).
- Runtime against the conventional fit: not needed (ICML does not focus on real time).
- Missing chords: a table (`cer_transfer/analysis/chord_table.py` ->
  `gallery/icml/chord_table.{csv,tex}`) with two interpolations in radius next to the models:
  of the fits of the remaining chords (uses targets) and of the model's own outputs there.
- Moment estimate (line centroid -> v, width -> T_i, no fit): optional, CPU only.
- NSTX zero-shot: not needed (journal). MAST zero-shot: optional (also checks the sign of the
  MAST velocity).
- Architecture without the chord set: no run; argued in the text (a fixed-input model cannot
  be applied to 48 / 51 / 64 chords). One ablation run at full NSTX data if a reviewer asks.
- Required for every result: NSTX test-set numbers and seeds (error bars).
- Joint vs fine-tuning: one regularised fine-tuning baseline that needs no DIII-D data at
  training time (L2-SP: penalty on the distance to the DIII-D weights), 5 sizes x seeds 1-3.
- MAST experiments (all planned):
  1. Fine-tuning from the DIII-D model.
  2. Fine-tuning from the NSTX (journal) model.
  3. Fine-tuning from the joint DIII-D+NSTX model. Central question: does a source trained
     on two devices transfer better to a third than a source trained on one?
  4. From scratch on MAST.
  5. Zero-shot (DIII-D model and joint model, label-free calibration): optional, cheap.
  6. Missing chords on MAST with the radius model: same evaluation as on NSTX.
  Sizes: paired seeded subsets as on NSTX (depending on the number of MAST discharges).

MAST data (user OK on 2026-12-07): download all FairMAST `act` shots (<= 7970, ~15-22 GB) to
`/scratch/gpfs/EKOLEMEN/ps9551/mast_act/raw` on the data-transfer node, then convert to the
training format (`cer_transfer/datasets/make_mast.py`): per shot and beam view (SS, SW: 64
chords each, about the same radii), causal time axis, targets T_i (eV) and v_tor (km/s),
invalid fits NaN, wavelength axis calibrated from the fitted spectra (rest pixel from the
velocities, dispersion from the line widths against T_i).
Calibration (2 test discharges): 0.0421 nm per pixel for every chord and view, from the
line shift and from the line width alike (the fitted velocity is the line-of-sight Doppler
velocity); rest pixel 29.6-30.3, estimated per discharge and view from the measured spectra
(agrees with the fitted spectra within 0.04 px), then every spectrum is resampled onto a
fixed grid with C VI at pixel 30. `MachineConfig("mast")`: stretch 1.194, shift -26, rest
pixel 104.6 (line test against NSTX: slope 1.00). Converted size ~4.3 MB per discharge.

MAST views (user decision, 2026-12-07): both beam views as separate samples, each with its
own beam-on frames only. SS = view of the south beam, SW = view of the south-west beam
(FairMAST `anb` metadata). A fit counts only if it is valid and the view's beam injects
> 0.1 MW in that 5 ms frame (beam power from `anb`, stored as `nbi_power_MW`); both views
of a discharge go into the same split. In the downloaded sample, 92 % of the usable shots
have SS data and about half have SW data; T_i and velocity ranges are similar.

### 2026-12-07: L2-SP penalty chosen (alpha = 1e-4)
NSTX validation, seed 1, median error T_i (eV) / v_tor (km/s); DIII-D validation T_i (eV):
- r325: fine-tuned 23.1 / 2.57, DIII-D 838; alpha 1e-4: 24.8 / 2.67, 756; 1e-3: 23.6 / 2.58, 553;
  1e-2: 28.1 / 2.88, 654.
- r2600: fine-tuned 18.0 / 2.10, DIII-D 754; alpha 1e-4: 18.0 / 2.04, 640; 1e-3: 21.2 / 2.38, 488;
  1e-2: 26.7 / 3.19, 537.
alpha 1e-4 is the strongest penalty that does not cost NSTX accuracy at larger sizes; at equal
NSTX accuracy L2-SP keeps DIII-D far worse than joint training (85 eV at r325). Grid: sizes
325..5200 x seeds 1-3 (13 new runs, queue lines after the joint r1300 lines).

### 2026-12-07: MAST data ready
- Download: 4849 act shots with spectra, 4833 with beam power (anb); 16 without are skipped.
- Conversion (make_mast): chords placed by their stored radius (the archive numbers the same
  64 chords differently between discharges; radii agree within 1.3 mm in every campaign); line
  rest within 8 native px of the grid center (SS ~35 before shot ~23000, ~30 after).
  6714 files (SS 4115, SW 2599) from 4570 discharges, 11 GB, linked as data root `mast_labeled`.
- Fitted spectra exist only for shots 17527-17654; there the rest pixel from the fits differs by
  2-3 px when the raw line sits at 34-35 (agrees exactly at 30). Training files use the raw
  spectra and target velocities. Report MAST errors also before/after shot 23000.
- Splits by discharge (make_mast_splits, seed 42): train 3199, val 686, test 685 discharges;
  subsets 100, 200, 400, 800, 1600 x seeds 1-5 (nested per seed); splits/mast_split_report.txt.

### 2026-12-07: joint training A2 at r325, all five seeds (NSTX / DIII-D validation, median error)
- A2: NSTX 24.2 +- 1.3 eV, 2.62 +- 0.08 km/s; DIII-D 94 +- 16 eV, 2.7 +- 0.4 km/s.
- Fine-tuned (same subsets): NSTX 24.0 +- 1.5 eV, 2.64 +- 0.10 km/s; DIII-D 782 +- 39 eV, 34 +- 10 km/s.
- Joint training matches fine-tuning on NSTX (the seeds 2-3 hint of a gain was noise) and keeps
  DIII-D below the DIII-D model's own 154 eV.

### 2026-12-07 evening: decisions
1. Joint training: cosine lr decay over the 200 epochs (`joint.py --lr-schedule cosine`,
   `SCHED=cosine`, tag `_cos`). Cause: with ReduceLROnPlateau (patience 10) two of five seeds at
   r650 froze early (lr < 1e-4 by epoch ~70; NSTX 31-33 eV against 21-25 eV). The plateau runs
   at r1300 were cancelled; r325, r650, r1300 and the larger sizes rerun with cosine. The plateau
   results at r325/r650 stay in the CSVs under their own tag (`_pm_e200`).
2. Joint training from scratch (J-scratch): dropped for now, kept in the backlog (#BACKLOG lines).
3. MAST fine-tuned from the NSTX model: queued (5 sizes x 3 seeds + all data).
4. MAST zero-shot (label-free calibration): after the maintenance.
5. MAST radius model (missing chords on MAST): one run on all data (`mast.sbatch MODE=chord_d3d`).
6. L2-SP on all NSTX data (alpha 1e-4): one run queued.
7. Manuscript: contributions, fig:joint caption, abstract "three to five", Section 5.2 block
   sentence, Impact Statement.
8-10. Open: overview figure (hero_layout_mockup), RandConv citation, literature.bib for main.tex.
11. Commit the code after the maintenance.

### 2026-12-08: aggregation over draws
All families are summarized by the median over the paired draws, with the lowest and highest
draw as the range (figure bars and table brackets). No reruns; checkpoints stay selected by the
R2-based validation score for every family. Cosine joint r325: draws 1 and 5 at 39.0 and 36.9 eV
(median 23.6 eV, range 22.0-39.0); r650: 22.0-23.9 eV.

### 2026-12-08: MAST zero-shot dropped
FAIR-MAST has no instrument function (no physics estimate of T_i), and the MAST wavelength axis
is set from the fitted velocities and widths, so a zero-shot on MAST could not be label-free.

### 2026-12-09: MAST runs restarted
All MAST runs up to 2026-12-09 were invalid: one validation file (mast_23308_ss) holds corrupt
counts (~1e24) that become non-finite in preprocessing, so the validation R2 was NaN in every
epoch; fine-tunes saved no checkpoint, scratch runs kept their untrained weights. Six such
files (4 train, 1 val, 1 test) are removed from all MAST splits
(splits/mast_excluded_nonfinite.txt). Old checkpoints and results archived in
slurm/tmp/mast_invalid_20261209/; all MAST queue lines resubmitted.

### 2026-12-09: MAST training pieces stay at 64 frames
MAST discharges are short (median 85 frames with targets vs 156 on NSTX), so with
--subseq-len 64 about 16 % of the MAST training files (774/4713) give no training piece; on
NSTX 1 %. Validation and test use whole discharges. Decision: keep 64 frames for MAST, as on
NSTX (no restart of the MAST runs).
