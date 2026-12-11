#!/bin/bash
#SBATCH --job-name=cer_mast
#SBATCH --account=kolemen
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --qos=gpu-short
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
# ICML 2027, section 3: MAST as a third device, causal models only. Both beam views of a
# discharge are separate samples (files) of the same split (cer_transfer.datasets.make_mast_splits).
# MODE=scratch   from random weights, the recipe of the NSTX from-scratch baseline
#                (nstx_scratch64: no augmentations, subsequences of 64 frames, 300 epochs)
# MODE=ft_d3d    fine-tune the DIII-D model (cer_ckpts/d3d_fixed_dg_rt.pt)
# MODE=ft_nstx   fine-tune the NSTX model (DIII-D model fine-tuned on all NSTX data)
# MODE=ft_joint  fine-tune the joint DIII-D+NSTX model (A2 recipe, all NSTX data)
# MODE=chord_d3d the radius model: fine-tune the DIII-D model with the chord radius and up to
#                60 % of the chords removed in training (the recipe of nstx_chord_ft_pos_rfull);
#                then the missing-chord evaluation on the MAST validation list
#   fine-tuning: the recipe of nstx_rt_init (all parameters, lr 1e-3, no probe, 300 epochs)
# Array task = MAST training size (1..5: 100, 200, 400, 800, 1600 discharges; 6: all 3199);
# SEED = paired subset splits/mast_train_r<K>_s<SEED>.txt and training seed 42+SEED.
#   sbatch --array=1-5 --export=ALL,MODE=scratch,SEED=1 slurm/mast.sbatch
# Then the median absolute error on the MAST validation list (gallery/icml/mae_mast_val.csv).
module purge
export PATH="$HOME/.pixi/bin:$PATH"
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
mkdir -p slurm/logs gallery/icml
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
MODE=${MODE:?MODE=scratch|ft_d3d|ft_nstx|ft_joint|chord_d3d}
SEED=${SEED:?SEED=1..5}
case $MODE in
  scratch) SRC="" ;;
  ft_d3d) SRC=cer_ckpts/d3d_fixed_dg_rt.pt ;;
  ft_nstx) SRC=cer_ckpts/nstx_rt_init_rfull.pt ;;
  ft_joint) SRC=cer_ckpts/joint_init_rfull_s1_pm_e200_cos.pt ;;
  chord_d3d) SRC=cer_ckpts/d3d_fixed_dg_rt.pt ;;
  *) echo "unknown MODE $MODE"; exit 1 ;;
esac
RUNGS=(0 100 200 400 800 1600 full)
K=${RUNGS[${SLURM_ARRAY_TASK_ID:?array task}]}
TAG=mast_${MODE}_r${K}_s${SEED}
LOG="slurm/logs/${SLURM_JOB_NAME}_${TAG}"
exec >>"$LOG.out" 2>>"$LOG.err"
LIST=splits/mast_train_r${K}_s${SEED}.txt; [ "$K" = full ] && LIST=splits/mast_train.txt
CKPT=cer_ckpts/$TAG.pt
RUN="pixi run --frozen"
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
if [ -n "$SRC" ]; then
  [ -f "$SRC" ] || { echo "missing source $SRC" >&2; exit 1; }
  $RUN python -c "
import torch,sys; c=torch.load('$SRC',map_location='cpu',weights_only=False)['model_config']
sys.exit(0 if c.get('causal') else 'non-causal source $SRC')" || exit 1
fi

N=$(grep -c . "$LIST")
CHORD=""; [ "$MODE" = chord_d3d ] && CHORD="--chord-position --chord-drop-max 0.6 --chord-drop-block-p 0.5 --chord-drop-loss all"
if [ "$MODE" = scratch ]; then
  echo "=== $TAG: from scratch, $N MAST files ($LIST)"
  step $RUN python -u train.py $RESUME --seed $((42 + SEED)) --machine mast --checkpoint "$CKPT" \
      --train-list "$LIST" --val-list splits/mast_val.txt --epochs ${EPOCHS:-300} \
      --agnostic --chord-attention --chord-attention-depth 2 --resample-w 256 \
      --feature-width 128 --hidden-dim 8 --kernel-size 3 --head-type mlp --norm group \
      --batch-size 32 --accumulation-steps 8 --subseq-len 64 --num-workers 16 --no-mmap
else
  echo "=== $TAG: fine-tune $SRC, $N MAST files ($LIST)"
  step $RUN python -u finetune.py $RESUME --seed $((42 + SEED)) --source-checkpoint "$SRC" \
      --machine mast --checkpoint "$CKPT" --train-list "$LIST" --val-list splits/mast_val.txt \
      --subseq-len 64 --batch-size 32 --accumulation-steps 8 --num-workers 16 --no-mmap \
      --probe-epochs 0 --backbone-lr 1e-3 --late-backbone-lr 1e-3 --head-lr 1e-3 \
      --epochs ${EPOCHS:-300} $CHORD
fi

echo "=== $TAG: median absolute error on the MAST validation list"
step $RUN python -u -m cer_transfer.analysis.mae_eval --checkpoints "$CKPT" \
    --machine mast --list splits/mast_val.txt --out gallery/icml/mae_mast_val.csv
if [ "$MODE" = chord_d3d ]; then
  echo "=== $TAG: missing-chord evaluation on the MAST validation list"
  step $RUN python -u -m cer_transfer.analysis.chord_dropout_eval --checkpoints "$CKPT" \
      --list splits/mast_val.txt --draws 10 --out gallery/icml/chord_dropout_val_$TAG.csv
fi
