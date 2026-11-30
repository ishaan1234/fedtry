#!/bin/bash
#SBATCH --job-name=fedtry-prep-hecktor
#SBATCH --account=gaitor_club
#SBATCH --cpus-per-task=12
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
trap 'bash scripts/push_results.sh "$SLURM_JOB_NAME $SLURM_JOB_ID ended" || true' EXIT
source env/bin/activate
python scripts/prepare_hecktor.py --src data/hecktor --out data/hecktor_prep --workers 12
cp data/hecktor_prep/label_report.csv logs/hecktor_label_report.csv
