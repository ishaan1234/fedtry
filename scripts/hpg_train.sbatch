#!/bin/bash
#SBATCH --job-name=fedtry-train
#SBATCH --account=gaitor_club
#SBATCH --partition=hpg-b200
#SBATCH --gres=gpu:b200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32gb
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x-%A_%a.out
#SBATCH --open-mode=append
#SBATCH --requeue
# One array task = one line of the grid file (default experiments/pilot.txt).
# Finished runs are skipped, interrupted runs resume, and a run already being
# trained by another job is left alone, so resubmitting is safe.
# 4 CPUs and 32 GB per task: 3 tasks use about 40% of the group limit
# (32 CPUs, 250 GB, 8 GPUs). Loader workers = CPUs - 1.
#
# Node-local disk (STAGE=1, the default): the dataset is copied once, in one sequential
# read, to the job's $TMPDIR, and the run trains and checkpoints there. The run folder is
# copied back to runs/ on /blue every SYNC_EVERY seconds and when the job ends. Training
# then never reads or writes /blue: /blue handles large sequential transfers well and
# many small random reads badly, and a /blue outage no longer stalls the GPU.
# STAGE=0 reads and writes /blue directly, as before.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env/bin/activate
GRID="${GRID:-experiments/pilot.txt}"
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$GRID")
echo "task $SLURM_ARRAY_TASK_ID: $ARGS"
DATASET="${DATASET:-brats}"
case "$DATASET" in
  hecktor) DATA=data/hecktor_prep; PART=data/hecktor_prep/partition.csv ;;
  kits)    DATA=data/kits19_prep;  PART=partitions/kits19/partition.csv ;;
  isles)   DATA=data/isles_prep;   PART=data/isles_prep/partition.csv ;;
  *)       DATA=data/fets2022_prep; PART=partitions/fets2022/partitioning_1.csv ;;
esac
STAGE="${STAGE:-1}"
SYNC_EVERY="${SYNC_EVERY:-900}"
PUSH_EVERY="${PUSH_EVERY:-7200}"
JOB="${SLURM_JOB_ID:-local}"
RUN=$(python - --dataset "$DATASET" --data_dir "$DATA" --partition "$PART" $ARGS <<'EOF'
import sys
from pflseg.train import parse_args, run_name
print(run_name(parse_args(sys.argv[1:])))
EOF
)
BLUE_RUN="runs/$RUN"

# Finished, or being trained by another live job: nothing to do.
if [ -f "$BLUE_RUN/summary.json" ]; then echo "[skip] $RUN already finished"; exit 0; fi
if [ -f "$BLUE_RUN/lock" ]; then
  owner=$(awk '{print $1; exit}' "$BLUE_RUN/lock")
  age=$(( $(date +%s) - $(stat -c %Y "$BLUE_RUN/lock") ))
  if [ "$owner" != "$JOB" ] && [ "$age" -lt 1800 ]; then
    echo "[busy] $RUN is being run by job $owner"; exit 0
  fi
fi
mkdir -p "$BLUE_RUN"
echo "$JOB $(hostname -s)" > "$BLUE_RUN/lock"
trap 'rm -f "$BLUE_RUN/lock"' EXIT

LDATA="$DATA"; LRUNS=runs
if [ "$STAGE" = 1 ] && [ -n "${TMPDIR:-}" ] && [ -d "${TMPDIR:-}" ]; then
  need_kb=$(du -sk "$DATA/" | cut -f1)
  free_kb=$(df -Pk "$TMPDIR" | awk 'NR == 2 {print $4}')
  if [ "$free_kb" -gt $(( need_kb + 40 * 1024 * 1024 )) ]; then
    t0=$SECONDS
    mkdir -p "$TMPDIR/data" "$TMPDIR/runs/$RUN"
    rm -f "$BLUE_RUN"/.*.part
    if timeout 2700 cp -r "$DATA/." "$TMPDIR/data/" &&
       timeout 1200 cp -a "$BLUE_RUN/." "$TMPDIR/runs/$RUN/"; then    # resume from the last copy
      rm -f "$TMPDIR/runs/$RUN/lock"
      LDATA="$TMPDIR/data"; LRUNS="$TMPDIR/runs"
      echo "staged $DATA ($(( need_kb / 1024 / 1024 )) GB) to local disk in $(( SECONDS - t0 )) s"
    else
      echo "staging failed: reading and writing /blue directly"; rm -rf "$TMPDIR/data" "$TMPDIR/runs"
    fi
  else
    echo "only $(( free_kb / 1024 / 1024 )) GB free on local disk: reading $DATA from /blue"
  fi
fi

sync_run() {   # local run folder -> /blue; keeps our lock fresh
  if [ "$LRUNS" != runs ]; then
    timeout "$1" bash scripts/sync_run.sh "$LRUNS/$RUN" "$BLUE_RUN" || echo "copy to /blue failed or timed out"
  fi
  if [ -f "$BLUE_RUN/lock" ]; then timeout 60 touch "$BLUE_RUN/lock" 2>/dev/null || true; fi
}
# Every push is time-limited (scripts/push_results.sh), so a slow GitHub never leaves the GPU idle.
( while sleep "$SYNC_EVERY"; do sync_run 600; done ) &
SYNCER=$!
( while sleep "$PUSH_EVERY"; do timeout 600 bash scripts/push_results.sh "progress: array task $SLURM_ARRAY_TASK_ID" || true; done ) &
PUSHER=$!
FINISHED=0
finish() {   # runs once: at the end, or when Slurm cancels the job (SIGTERM, ~30 s before SIGKILL)
  set +e                     # never stop half-way: a helper that already exited makes kill fail
  [ "$FINISHED" = 1 ] && return; FINISHED=1
  for p in $SYNCER $PUSHER; do pkill -P "$p" 2>/dev/null; kill "$p" 2>/dev/null; done
  sync_run 900
  if [ "$(timeout 60 awk '{print $1; exit}' "$BLUE_RUN/lock" 2>/dev/null)" = "$JOB" ]; then timeout 60 rm -f "$BLUE_RUN/lock"; fi
  timeout 600 bash scripts/push_results.sh "array task $SLURM_ARRAY_TASK_ID ended" || true
}
trap finish EXIT
trap 'finish; exit 143' TERM INT

python -m pflseg.train --dataset "$DATASET" --data_dir "$LDATA" --partition "$PART" \
  --workers $(( ${SLURM_CPUS_PER_TASK:-4} - 1 )) --out "$LRUNS" $ARGS
