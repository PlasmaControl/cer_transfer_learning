#!/bin/bash
#SBATCH --job-name=cer_mast_test
#SBATCH --account=kolemen
#SBATCH --output=slurm/logs/%x_%j.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
# ICML 2027: median absolute error on the MAST TEST list for the checkpoints of MODELS
# (space-separated stems), appended to gallery/icml/mae_mast_test.csv.
#   sbatch --qos=gpu-test --export=ALL,MODELS="mast_scratch_r100_s1 ..." slurm/mast_test_eval.sbatch
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export PATH="$HOME/.pixi/bin:$PATH"
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
read -ra LIST <<<"${MODELS:?MODELS=\"stem1 stem2 ...\"}"
CK=(); for m in "${LIST[@]}"; do CK+=("cer_ckpts/$m.pt"); done
srun pixi run --frozen python -u -m cer_transfer.analysis.mae_eval --checkpoints "${CK[@]}" \
    --machine mast --list splits/mast_test.txt --out gallery/icml/mae_mast_test.csv
