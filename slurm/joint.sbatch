#!/bin/bash
#SBATCH --job-name=cer_joint
#SBATCH --account=kolemen
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --gres=gpu:1
#SBATCH --time=3-18:00:00
#SBATCH --array=1-5
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
# ICML 2027, section 1: joint training on DIII-D + NSTX (anchor NSTX), causal models only.
# Array task = NSTX training size (1..5: 325, 650, 1300, 2600, 5200 discharges; 6: all),
# SEED = paired seeded subset splits/nstx_train_r<K>_s<SEED>.txt and training seed 42+SEED,
# the same draws as the fine-tuned (nstx_rt_init_*) and from-scratch (nstx_scratch64_*) runs.
#   MODE=init    (J-init) start from the causal DIII-D model, lr 1e-3 everywhere, no
#                augmentation (the nstx_rt_init recipe); one NSTX pass per epoch
#   MODE=scratch (J-scratch) random weights with the DIII-D model's architecture and
#                augmentations; fixed epoch of STEPS batches
#                RECIPE=transfer (default): the DIII-D model's augmentations;
#                RECIPE=plain: none (the recipe of the nstx_scratch64 baseline)
#   FRAC = NSTX share of the training batches (default 0.5)
#   NORM=per-machine: targets normalised per machine (tag suffix _pm); default pooled
#   SCHED=cosine: cosine learning-rate decay over the epochs (tag suffix _cos); default:
#             halve the lr when the NSTX validation score stalls for 10 epochs
#   EPOCHS=N: train N epochs without early stopping (tag suffix _e<N>); the best NSTX
#             validation epoch is still the one kept. Default: joint.py's early stopping
#   for s in 1 2 3 4 5; do sbatch --export=ALL,MODE=init,SEED=$s slurm/joint.sbatch; done
#   for s in 1 2 3 4 5; do sbatch --export=ALL,MODE=scratch,SEED=$s slurm/joint.sbatch; done
#   alpha ablation: sbatch --array=3 --export=ALL,MODE=init,SEED=1,FRAC=0.25 slurm/joint.sbatch
# Every task then appends the median absolute error on the NSTX and the DIII-D validation
# lists to gallery/icml/mae_{nstx,d3d}_val.csv (cer_transfer.analysis.mae_eval).
module purge
export PATH="$HOME/.pixi/bin:$PATH"
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
mkdir -p slurm/logs gallery/icml
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
MODE=${MODE:?MODE=init or MODE=scratch}
SEED=${SEED:?SEED=1..5}
FRAC=${FRAC:-0.5}
STEPS=${STEPS:-4000}
SRC=cer_ckpts/d3d_fixed_dg_rt.pt
RUNGS=(0 325 650 1300 2600 5200 full)
K=${RUNGS[${SLURM_ARRAY_TASK_ID:?array task}]}
FTAG=""; [ "$FRAC" != 0.5 ] && FTAG=_a${FRAC}
RTAG=""; [ "$MODE" = scratch ] && [ "${RECIPE:-transfer}" = plain ] && RTAG=_plain
NTAG=""; NARG=""; [ "${NORM:-pooled}" = per-machine ] && NTAG=_pm && NARG="--norm per-machine"
ETAG=""; EARG=""; [ -n "${EPOCHS:-}" ] && ETAG=_e$EPOCHS && EARG="--epochs $EPOCHS --patience $((EPOCHS + 1))"
CTAG=""; CARG=""; [ "${SCHED:-plateau}" = cosine ] && CTAG=_cos && CARG="--lr-schedule cosine"
TAG=joint_${MODE}${RTAG}_r${K}_s${SEED}${FTAG}${NTAG}${ETAG}${CTAG}
LOG="slurm/logs/${SLURM_JOB_NAME}_${TAG}"
exec >>"$LOG.out" 2>>"$LOG.err"
LIST=splits/nstx_train_r$K${SEED:+_s$SEED}.txt; [ "$K" = full ] && LIST=splits/nstx_train.txt
CKPT=cer_ckpts/$TAG.pt
RUN="pixi run --frozen"
REQUEUED=0
trap 'echo "USR1: requeue"; REQUEUED=1; scontrol requeue $SLURM_JOB_ID' USR1
step() {  # srun one step in the background, so the USR1 trap fires during it
  srun "$@" &
  local pid=$!
  wait $pid; local rc=$?
  if [ $REQUEUED = 1 ]; then wait $pid; exit 0; fi  # requeued: resumes in a new job
  [ $rc = 0 ] || { echo "=== step failed (exit $rc): $*" >&2; exit $rc; }  # job state FAILED
}

# causal-only rule: refuse a non-causal source
$RUN python -c "
import torch,sys; c=torch.load('$SRC',map_location='cpu',weights_only=False)['model_config']
sys.exit(0 if c.get('causal') else 'non-causal source $SRC')" || exit 1

if [ "$MODE" = init ]; then
  ARGS="--init $SRC"
else
  ARGS="--arch-from $SRC --steps-per-epoch $STEPS --epochs 200"
  [ "${RECIPE:-transfer}" = transfer ] && ARGS="$ARGS --randconv randconv \
        --randconv-max-shift 30 --consistency-w 5 --mirror-augment 0.5"
fi
echo "=== $TAG: joint $MODE, NSTX $LIST + DIII-D training directory, NSTX share $FRAC"
step $RUN python -u joint.py --checkpoint "$CKPT" --seed $((42 + SEED)) \
    --machines nstx d3d_tangential_fixed --train-lists "$LIST" DIR \
    --val-list splits/nstx_val.txt --anchor-frac "$FRAC" $NARG $ARGS $EARG $CARG \
    --accumulation-steps 8 --num-workers 16 --no-mmap

echo "=== $TAG: median absolute error on the NSTX and DIII-D validation lists"
step $RUN python -u -m cer_transfer.analysis.mae_eval --checkpoints "$CKPT" \
    --list splits/nstx_val.txt --out gallery/icml/mae_nstx_val.csv
step $RUN python -u -m cer_transfer.analysis.mae_eval --checkpoints "$CKPT" \
    --machine d3d_tangential_fixed --list splits/d3d_val.txt --out gallery/icml/mae_d3d_val.csv
