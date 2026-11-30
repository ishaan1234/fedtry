#!/bin/bash
#SBATCH --job-name=fedtry-prep-kits
#SBATCH --account=gaitor_club
#SBATCH --cpus-per-task=8
#SBATCH --mem=48gb
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
trap 'bash scripts/push_results.sh "$SLURM_JOB_NAME $SLURM_JOB_ID ended" || true' EXIT
source env/bin/activate
python scripts/prepare_kits.py --src data/kits19/data --out data/kits19_prep --workers 8
