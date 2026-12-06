#!/bin/bash
#SBATCH --job-name=icml_feeder
#SBATCH --account=kolemen
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=23:50:00
#SBATCH --output=slurm/logs/icml_feeder.log
#SBATCH --open-mode=append
# ICML 2027: submits the runs of slurm/icml_queue.txt as the queue limits allow.
# Each line: "VARS|ARRAY|SCRIPT" (VARS = comma-separated exports, may be empty).
# For each line, in order:
#   1. try the script's own time limit (gpu-long, no submit limit; refused while the
#      cluster caps jobs at 24 h, e.g. before a maintenance);
#   2. else gpu-short (4 h pieces; every script requeues itself 5 min before its limit and
#      resumes from its last-epoch checkpoint), with at most MAX_SHORT of this user's
#      gpu-short jobs, so the remaining slots stay free for other work.
# Submitted lines go to slurm/icml_queue.submitted with the job id. The feeder resubmits
# itself before its own time limit while lines are left. Stop it with: scancel -n icml_feeder
#   sbatch slurm/icml_feeder.sbatch
cd /scratch/gpfs/EKOLEMEN/ps9551/cer_transfer_learning
# Runs are submitted with --export=ALL; without this they inherit the feeder's own job
# variables (e.g. SLURM_MEM_PER_NODE next to their --mem-per-cpu) and every srun refuses to start.
for v in $(compgen -e | grep '^SLURM_'); do unset "$v"; done
QUEUE=slurm/icml_queue.txt
DONE=slurm/icml_queue.submitted
MAX_SHORT=${MAX_SHORT:-8}
touch "$DONE"
END=$(( $(date +%s) + 23 * 3600 + 30 * 60 ))

pending_lines() {  # queue lines not yet submitted
  grep -v '^\s*#' "$QUEUE" | grep -v '^\s*$' | while IFS= read -r ln; do
    grep -qxF "$ln" <(cut -d' ' -f2- "$DONE") || echo "$ln"
  done
}

while [ "$(date +%s)" -lt "$END" ]; do
  left=0
  while IFS= read -r ln; do
    [ -z "$ln" ] && continue
    left=$((left + 1))
    IFS='|' read -r vars arr script <<<"$ln"
    exp="ALL${vars:+,$vars}"
    if id=$(sbatch --parsable --export="$exp" --array="$arr" "$script" 2>/dev/null); then
      qos=long
    else
      n=$(squeue -u "$USER" -h -q gpu-short -r -o %i | wc -l)
      [ "$n" -ge "$MAX_SHORT" ] && break
      id=$(sbatch --parsable --qos=gpu-short --time=04:00:00 --export="$exp" --array="$arr" \
           "$script" 2>&1) || { echo "$(date '+%F %T') refused: $ln: $id"; break; }
      qos=gpu-short
    fi
    echo "$id $ln" >>"$DONE"
    echo "$(date '+%F %T') submitted $id ($qos): $ln"
    left=$((left - 1))
  done < <(pending_lines)
  if [ -z "$(pending_lines)" ]; then
    echo "$(date '+%F %T') queue empty; feeder done"
    exit 0
  fi
  sleep 300
done
echo "$(date '+%F %T') time limit near; resubmitting the feeder"
sbatch slurm/icml_feeder.sbatch
