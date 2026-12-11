#!/bin/bash
#SBATCH --job-name=cer_chord_test
#SBATCH --account=kolemen
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=10:00:00
# ICML 2027: missing-chord evaluation on the TEST list (final numbers), one array task
# per model of MODELS (space-separated checkpoint stems); no training. Causal only.
# PATTERNS=random or core+edge+stride: only these patterns (gpu-test pieces of ~20 min); output
#   chord_dropout_test_<stem>_part_<PART>.csv, to be concatenated (masks do not depend on the split).
# TESTLIST: test list (default splits/nstx_test.txt; MAST: TESTLIST=splits/mast_test.txt).
#   sbatch --array=0-3 --export=ALL,MODELS="nstx_rt_init_rfull nstx_scratch64_rfull ..." \
#       slurm/chord_test.sbatch
#   MAST: sbatch --array=0-5 --export=ALL,TESTLIST=splits/mast_test.txt,MODELS="mast_chord_d3d_rfull_s1 ..." slurm/chord_test.sbatch
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export PATH="$HOME/.pixi/bin:$PATH"
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
read -ra LIST <<<"${MODELS:?MODELS=\"stem1 stem2 ...\"}"
M=${LIST[${SLURM_ARRAY_TASK_ID:?array task}]}
pixi run --frozen python -c "
import torch,sys; c=torch.load('cer_ckpts/$M.pt',map_location='cpu',weights_only=False)['model_config']
sys.exit(0 if c.get('causal') else 'non-causal checkpoint $M')" || exit 1
srun pixi run --frozen python -u -m cer_transfer.analysis.chord_dropout_eval \
    --checkpoints cer_ckpts/$M.pt --list "${TESTLIST:-splits/nstx_test.txt}" --draws 10 \
    ${PATTERNS:+--patterns ${PATTERNS//+/ }} --out gallery/icml/chord_dropout_test_$M${PART:+_part_$PART}.csv
