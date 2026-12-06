#!/bin/bash
#SBATCH --job-name=mae_baselines
#SBATCH --account=kolemen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu-short --time=04:00:00
#SBATCH --array=1-6
#SBATCH --output=slurm/logs/mae_baselines_%A_%a.log
# ICML 2027, section 1 baselines, evaluation only (no training). Array task = NSTX size
# (1..5: 325 .. 5200, 6: all). Appends to gallery/icml/mae_{nstx,d3d}_val.csv:
#   NSTX validation: fine-tuned (nstx_rt_init_*) and from-scratch (nstx_scratch64_*) models,
#                    paired seeds 1-5 (full: the single run each)
#   DIII-D validation: the fine-tuned models (what fine-tuning costs on DIII-D) and, in
#                    task 6, the causal DIII-D model itself
#   sbatch slurm/mae_baselines.sbatch                          # both validation sets
#   sbatch --export=ALL,PART=d3d slurm/mae_baselines.sbatch    # only one (nstx | d3d)
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
RUN="pixi run --frozen python -u -m cer_transfer.analysis.mae_eval"
RUNGS=(0 325 650 1300 2600 5200 full)
K=${RUNGS[$SLURM_ARRAY_TASK_ID]}
if [ "$K" = full ]; then
  FT=(cer_ckpts/nstx_rt_init_rfull.pt); SC=(cer_ckpts/nstx_scratch64_rfull.pt)
  D3D=(cer_ckpts/d3d_fixed_dg_rt.pt)
else
  FT=(cer_ckpts/nstx_rt_init_r${K}_s{1,2,3,4,5}.pt); SC=(cer_ckpts/nstx_scratch64_r${K}_s{1,2,3,4,5}.pt)
  D3D=()
fi
PART=${PART:-both}
[ "$PART" != d3d ] && $RUN --checkpoints "${FT[@]}" "${SC[@]}" --list splits/nstx_val.txt --out gallery/icml/mae_nstx_val.csv
[ "$PART" != nstx ] && $RUN --checkpoints "${FT[@]}" "${D3D[@]}" --machine d3d_tangential_fixed \
    --list splits/d3d_val.txt --out gallery/icml/mae_d3d_val.csv
