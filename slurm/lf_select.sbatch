#!/bin/bash
#SBATCH --job-name=lf_select
#SBATCH --account=kolemen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/lf_select_%j.log
# Zero-shot without any NSTX target: re-select the input calibrations on physics estimates
# (label_free_select), then dump the zero-shot model on the NSTX validation and test sets.
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
RO=cer_ckpts/d3d_fixed_dg_rt_labelfree_phys_nstx.npz
RUN="pixi run --frozen python -u"
[ -f $RO ] || $RUN -m cer_transfer.analysis.label_free_select --checkpoint cer_ckpts/d3d_fixed_dg_rt.pt \
    --threads 32 --save-readout $RO || exit 1
for split in val test; do
  $RUN eval_checkpoint.py --checkpoint cer_ckpts/d3d_fixed_dg_rt.pt --machine nstx \
      --list splits/nstx_$split.txt --readout $RO \
      --dump-preds gallery/zs_d3d_fixed_dg_rt_labelfree_phys_nstx_$split.npz 2>&1 | grep -E "checkpoint:|overall"
done
