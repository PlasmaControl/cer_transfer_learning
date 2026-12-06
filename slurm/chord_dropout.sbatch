#!/bin/bash
#SBATCH --job-name=chord_dropout
#SBATCH --account=kolemen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --qos=gpu-short --time=04:00:00
#SBATCH --array=0-3
#SBATCH --output=slurm/logs/chord_dropout_%A_%a.log
# ICML 2027, section 2a: robustness of existing causal NSTX models to missing chords
# (zeroed spectra), no training. One array task per model; NSTX validation set.
#   sbatch slurm/chord_dropout.sbatch
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
MODELS=(nstx_rt_init_rfull nstx_scratch64_rfull nstx_rt_init_r325_s1 nstx_scratch64_r325_s1)
M=${MODELS[$SLURM_ARRAY_TASK_ID]}
pixi run --frozen python -u -m cer_transfer.analysis.chord_dropout_eval \
    --checkpoints cer_ckpts/$M.pt --list splits/nstx_val.txt --draws 10 \
    --out gallery/icml/chord_dropout_val_$M.csv
