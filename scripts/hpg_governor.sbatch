#!/bin/bash
#SBATCH --job-name=fedtry-governor
#SBATCH --account=gaitor_club
#SBATCH --qos=gaitor_club-b
#SBATCH --cpus-per-task=1
#SBATCH --mem=1gb
#SBATCH --time=4-00:00:00
#SBATCH --output=logs/%x.out
#SBATCH --open-mode=append
# Runs scripts/gpu_governor.sh for the given training arrays (in order of priority):
#   sbatch scripts/hpg_governor.sbatch ARRAY_JOB_ID [ARRAY_JOB_ID ...]
# On the burst QOS, so its one CPU does not count against the group's 32 (all 8 GPU
# tasks need 4 each). Burst jobs last at most 4 days: it resubmits itself before then
# while any array is left. Stop it with:  scancel -n fedtry-governor
cd "$SLURM_SUBMIT_DIR"
UNTIL=$(( $(date +%s) + 4 * 86400 - 1800 )) bash scripts/gpu_governor.sh "$@" &
wait $!
rc=$?
if [ "$rc" -eq 3 ]; then
  sbatch scripts/hpg_governor.sbatch "$@"
fi
