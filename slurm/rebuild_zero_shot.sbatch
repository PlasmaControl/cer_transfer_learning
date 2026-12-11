#!/bin/bash
#SBATCH --job-name=rebuild_zs
#SBATCH --account=kolemen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=slurm/logs/rebuild_zs_%j.log
# Rebuild every zero-shot output with the physics-only readout (label_free_select):
# old readout-dependent dumps are moved to *.oldreadout, then make_paper.sh redraws all figures.
set -u
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
export CER_DATA_ROOT=/scratch/gpfs/EKOLEMEN/ps9551/data_root_fixed
RUN="pixi run --frozen python -u"
RO=cer_ckpts/d3d_fixed_dg_rt_labelfree_phys_nstx.npz
for f in gallery/137711/zero_shot_readout.npz gallery/paper/beamoff_checks.npz gallery/paper/beamoff_bridge.npz \
         gallery/agnostic_scaling/nstx_rt_init_zero_shot.npz; do
  [ -e $f ] && [ ! -L $f ] && mv $f $f.oldreadout
done
# validation zero-shot dump of make_paper section 1 and test dump of section 2: the dumps of lf_select
ln -sfn zs_d3d_fixed_dg_rt_labelfree_phys_nstx_val.npz gallery/agnostic_scaling/nstx_rt_init_zero_shot.npz 2>/dev/null
cp -n gallery/zs_d3d_fixed_dg_rt_labelfree_phys_nstx_val.npz gallery/agnostic_scaling/zs_d3d_fixed_dg_rt_labelfree_phys_nstx_val.npz
ln -sfn zs_d3d_fixed_dg_rt_labelfree_phys_nstx_test.npz gallery/zs_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_phys_nstx_test.npz
grep -E "checkpoint:|overall" slurm/logs/lf_select_76373.log | tail -2 > gallery/paper/zero_shot_test_raw_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_phys_nstx.txt
cp gallery/paper/zero_shot_test_raw_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_phys_nstx.txt gallery/paper/zero_shot_test_d3d_fixed_dg_rt_d3d_fixed_dg_rt_labelfree_phys_nstx.txt
# scaling figure: zero-shot validation MAE of the new readout
$RUN -m cer_transfer.analysis.scaling_mae --zero-shot gallery/zs_d3d_fixed_dg_rt_labelfree_phys_nstx_val.npz | tail -3
# beam-off bridge (beam-off figure overlay)
$RUN -m cer_transfer.analysis.beamoff_bridge --model "DIII-D=cer_ckpts/d3d_fixed_dg_rt.pt:$RO" \
    --model "DIII-D+NSTX=cer_ckpts/nstx_rt_init_rfull.pt" \
    --list splits/nstx_val.txt splits/nstx_test.txt splits/nstx_train.txt \
    --out gallery/paper/beamoff_bridge.npz 2>&1 | grep -v WARN | tail -20
READOUT=$RO TEST=1 scripts/make_paper.sh 2>&1 | grep -v WARN | tail -60
