#!/bin/bash
#SBATCH --job-name=cer_chord
#SBATCH --account=kolemen
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --time=2-00:00:00
#SBATCH --array=0-4
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
# ICML 2027, section 2b: models trained for missing chords (causal only).
# Array task = variant; all use chord dropout (per sample up to 60 % of the chords zeroed,
# half of the samples as a block in radius) with the loss kept on the dropped chords.
#   0 ft_zero     fine-tuned from the DIII-D model, zero-filled chords only
#   1 ft_mask     + masking (dropped chords left out of the chord average and attention keys)
#   2 ft_pos      + chord position (normalised radius)
#   3 ft_maskpos  + masking + position (the full model)
#   4 sc_maskpos  as 3, but trained from scratch (the nstx_scratch64 recipe: plain,
#                 no augmentations)
# N = NSTX training set: full (default) or a size with SEED (paired subset s<SEED>).
#   sbatch slurm/chord_train.sbatch                        # full data, 5 variants
#   sbatch --array=1,3,4 --export=ALL,N=1300,SEED=1 slurm/chord_train.sbatch
# Then evaluated with chord_dropout_eval (NSTX validation) into gallery/icml/.
module purge
export PATH="$HOME/.pixi/bin:$PATH"
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
mkdir -p slurm/logs gallery/icml
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
RUN="pixi run --frozen"
N=${N:-full}
SEED=${SEED:-}
SRC=cer_ckpts/d3d_fixed_dg_rt.pt
VARIANTS=(ft_zero ft_mask ft_pos ft_maskpos sc_maskpos)
V=${VARIANTS[${SLURM_ARRAY_TASK_ID:?array task}]}
FLAGS=(""  "--chord-masking"  "--chord-position"  "--chord-masking --chord-position" \
       "--chord-masking --chord-position")
F=${FLAGS[$SLURM_ARRAY_TASK_ID]}
DROP="--chord-drop-max 0.6 --chord-drop-block-p 0.5 --chord-drop-loss all"
TAG=nstx_chord_${V}_r${N}${SEED:+_s$SEED}
LIST=splits/nstx_train_r$N${SEED:+_s$SEED}.txt; [ "$N" = full ] && LIST=splits/nstx_train.txt
SEEDFLAG=""; [ -n "$SEED" ] && SEEDFLAG="--seed $((42 + SEED))"
CKPT=cer_ckpts/$TAG.pt
LOG="slurm/logs/${SLURM_JOB_NAME}_${TAG}"
exec >>"$LOG.out" 2>>"$LOG.err"
RESUME=""; [ -f "$CKPT" ] && RESUME="--resume"
REQUEUED=0
trap 'echo "USR1: requeue"; REQUEUED=1; scontrol requeue $SLURM_JOB_ID' USR1
step() {  # srun one step in the background, so the USR1 trap fires during it
  srun "$@" &
  local pid=$!
  wait $pid; local rc=$?
  if [ $REQUEUED = 1 ]; then wait $pid; exit 0; fi  # requeued: resumes in a new job
  [ $rc = 0 ] || { echo "=== step failed (exit $rc): $*" >&2; exit $rc; }  # job state FAILED
}
$RUN python -c "
import torch,sys; c=torch.load('$SRC',map_location='cpu',weights_only=False)['model_config']
sys.exit(0 if c.get('causal') else 'non-causal source $SRC')" || exit 1

echo "=== $TAG: $V on $LIST ($F $DROP)"
if [ "${V%%_*}" = ft ]; then
  step $RUN python -u finetune.py $RESUME $SEEDFLAG --source-checkpoint "$SRC" --machine nstx \
      --checkpoint "$CKPT" --train-list "$LIST" --val-list splits/nstx_val.txt \
      --subseq-len 64 --batch-size 32 --accumulation-steps 8 --num-workers 16 --no-mmap \
      --probe-epochs 0 --backbone-lr 1e-3 --late-backbone-lr 1e-3 --head-lr 1e-3 \
      --epochs 300 $F $DROP
else
  step $RUN python -u train.py $RESUME $SEEDFLAG --machine nstx --checkpoint "$CKPT" \
      --train-list "$LIST" --val-list splits/nstx_val.txt --epochs 300 \
      --agnostic --chord-attention --chord-attention-depth 2 --resample-w 256 \
      --feature-width 128 --hidden-dim 8 --kernel-size 3 --head-type mlp --norm group \
      --batch-size 32 --accumulation-steps 8 --subseq-len 64 --num-workers 16 --no-mmap \
      $F $DROP
fi
echo "=== $TAG: missing-chord evaluation on the NSTX validation list"
step $RUN python -u -m cer_transfer.analysis.chord_dropout_eval --checkpoints "$CKPT" \
    --list splits/nstx_val.txt --draws 10 --out gallery/icml/chord_dropout_val_$TAG.csv
