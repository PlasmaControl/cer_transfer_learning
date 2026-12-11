#!/bin/bash
#SBATCH --job-name=cer_test_eval
#SBATCH --account=kolemen
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
# ICML 2027: median absolute error on the NSTX TEST list for the models of a list file
# (one stem per line), CHUNK models per array task, one CSV per task (merged afterwards).
#   sbatch --qos=gpu-test --array=0-4 --export=ALL,MODELS=slurm/test_models_tab_joint.txt slurm/test_eval.sbatch
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export PATH="$HOME/.pixi/bin:$PATH"
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
CHUNK=${CHUNK:-5}
mapfile -t ALL < "${MODELS:?MODELS=file with one stem per line}"
T=${SLURM_ARRAY_TASK_ID:?array task}
SEL=("${ALL[@]:$((T * CHUNK)):$CHUNK}")
[ ${#SEL[@]} -eq 0 ] && exit 0
CK=(); for m in "${SEL[@]}"; do CK+=("cer_ckpts/$m.pt"); done
mkdir -p gallery/icml/test_parts
srun pixi run --frozen python -u -m cer_transfer.analysis.mae_eval --checkpoints "${CK[@]}" \
    --list splits/nstx_test.txt --out gallery/icml/test_parts/mae_nstx_test_$(basename "$MODELS" .txt)_$T.csv
