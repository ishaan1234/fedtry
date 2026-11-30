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
# HECKTOR licence: only listed participants may access the data. Keep both folders
# private to you, including against other members of the group.
umask 077
mkdir -p data/hecktor_prep
chmod -R go-rwx data/hecktor data/hecktor_prep
python scripts/prepare_hecktor.py --src data/hecktor --out data/hecktor_prep --workers 12
chmod -R go-rwx data/hecktor_prep
# Only the aggregate summary printed above goes to the log (and GitHub);
# the per-case label report with tumour volumes stays in data/hecktor_prep.
