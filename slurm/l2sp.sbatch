#!/bin/bash
#SBATCH --job-name=cer_l2sp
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
# ICML 2027, baseline for joint training: L2-SP fine-tuning of the causal DIII-D model on
# NSTX (the journal recipe of nstx_rt_init: all parameters, lr 1e-3, no probe, 300 epochs,
# subsequences of 64 frames) with the penalty ALPHA * sum ||w - w_DIII-D||^2 instead of
# weight decay. Keeps the source without DIII-D data at training time.
# Array task = NSTX size (1..5: 325..5200, 6: all); SEED = paired subset s<SEED>.
#   sbatch --array=1,4 --export=ALL,ALPHA=1e-3,SEED=1 slurm/l2sp.sbatch
# Then the median absolute error on the NSTX and DIII-D validation lists (mae_eval).
module purge
export PATH="$HOME/.pixi/bin:$PATH"
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
mkdir -p slurm/logs gallery/icml
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
ALPHA=${ALPHA:?ALPHA=...}
SEED=${SEED:?SEED=1..5}
SRC=cer_ckpts/d3d_fixed_dg_rt.pt
RUNGS=(0 325 650 1300 2600 5200 full)
K=${RUNGS[${SLURM_ARRAY_TASK_ID:?array task}]}
TAG=nstx_l2sp_a${ALPHA}_r${K}_s${SEED}
LOG="slurm/logs/${SLURM_JOB_NAME}_${TAG}"
exec >>"$LOG.out" 2>>"$LOG.err"
LIST=splits/nstx_train_r${K}_s${SEED}.txt; [ "$K" = full ] && LIST=splits/nstx_train.txt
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
$RUN python -c "
import torch,sys; c=torch.load('$SRC',map_location='cpu',weights_only=False)['model_config']
sys.exit(0 if c.get('causal') else 'non-causal source $SRC')" || exit 1

echo "=== $TAG: L2-SP alpha $ALPHA, NSTX $LIST"
step $RUN python -u finetune.py $RESUME --seed $((42 + SEED)) --source-checkpoint "$SRC" \
    --machine nstx --checkpoint "$CKPT" --train-list "$LIST" --val-list splits/nstx_val.txt \
    --subseq-len 64 --batch-size 32 --accumulation-steps 8 --num-workers 16 --no-mmap \
    --probe-epochs 0 --backbone-lr 1e-3 --late-backbone-lr 1e-3 --head-lr 1e-3 \
    --epochs 300 --l2sp "$ALPHA"

echo "=== $TAG: median absolute error on the NSTX and DIII-D validation lists"
step $RUN python -u -m cer_transfer.analysis.mae_eval --checkpoints "$CKPT" \
    --list splits/nstx_val.txt --out gallery/icml/mae_nstx_val.csv
step $RUN python -u -m cer_transfer.analysis.mae_eval --checkpoints "$CKPT" \
    --machine d3d_tangential_fixed --list splits/d3d_val.txt --out gallery/icml/mae_d3d_val.csv
