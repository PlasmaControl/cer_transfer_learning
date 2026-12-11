#!/bin/bash
#SBATCH --job-name=cer_d3d_control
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
# ICML 2027, control for "joint training improves DIII-D": continue training the causal
# DIII-D model on DIII-D ALONE with the DIII-D share of the all-data joint run
# (joint_init_rfull_s<SEED>_pm_e200_cos): the same start, the same 7272 DIII-D batches per
# epoch (batch 8, 256 frames; half of its 14544 batches), 200 epochs, cosine decay from
# lr 1e-3, per-machine normalization, accumulation 8, training seed 42+SEED. Only the NSTX
# batches are left out. If the DIII-D error drops as far as with joint training (154 ->
# 62-68 eV), the gain comes from the extra DIII-D training, not from NSTX.
# Model selection: per epoch on splits/d3d_val_sel174.txt, a tenth of the DIII-D validation
# list on which the result is reported. This favors the control, so the test is
# conservative for the joint result.
#   sbatch --export=ALL,SEED=1 slurm/d3d_control.sbatch
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export PATH="$HOME/.pixi/bin:$PATH"
mkdir -p slurm/logs gallery/icml
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
SEED=${SEED:-1}
SRC=cer_ckpts/d3d_fixed_dg_rt.pt
TAG=d3d_control_s${SEED}_pm_e200_cos
LOG="slurm/logs/${SLURM_JOB_NAME}_${TAG}"
exec >>"$LOG.out" 2>>"$LOG.err"
CKPT=cer_ckpts/$TAG.pt
RUN="pixi run --frozen"
REQUEUED=0
trap 'echo "USR1: requeue"; REQUEUED=1; scontrol requeue $SLURM_JOB_ID' USR1
step() {  # srun one step in the background, so the USR1 trap fires during it
  srun "$@" &
  local pid=$!
  wait $pid; local rc=$?
  if [ $REQUEUED = 1 ]; then wait $pid; exit 0; fi  # requeued: resumes in a new job
  [ $rc = 0 ] || { echo "=== step failed (exit $rc): $*" >&2; exit $rc; }
}

# causal-only rule: refuse a non-causal source
$RUN python -c "
import torch,sys; c=torch.load('$SRC',map_location='cpu',weights_only=False)['model_config']
sys.exit(0 if c.get('causal') else 'non-causal source $SRC')" || exit 1

echo "=== $TAG: DIII-D only, 7272 batches per epoch, 200 epochs, cosine"
step $RUN python -u joint.py --checkpoint "$CKPT" --seed $((42 + SEED)) \
    --machines d3d_tangential_fixed --train-lists DIR \
    --val-list splits/d3d_val_sel174.txt --anchor-frac 1.0 --steps-per-epoch 7272 \
    --init "$SRC" --norm per-machine --epochs 200 --patience 201 --lr-schedule cosine \
    --accumulation-steps 8 --num-workers 16 --no-mmap

echo "=== $TAG: median absolute error on the DIII-D validation list"
step $RUN python -u -m cer_transfer.analysis.mae_eval --checkpoints "$CKPT" \
    --machine d3d_tangential_fixed --list splits/d3d_val.txt --out gallery/icml/mae_d3d_val.csv
