#!/bin/bash
# Find this project's training tasks that hold a GPU without using it, and (with --fix) free it.
#
#   bash scripts/stuck_tasks.sh          # report only
#   bash scripts/stuck_tasks.sh --fix    # requeue stalled tasks, cancel finished-but-stuck ones
#
# HiPerGator cancels a job whose GPU sits at 0% for an hour. A training run touches its
# runs/<name>/lock file at every batch and every evaluated case, so:
# - lock untouched for STALL minutes (default 15): training is stalled -> requeue; the task
#   restarts and resumes from its last checkpoint;
# - run finished (summary.json written) more than DONE minutes ago (default 20) but the job
#   is still running: stuck after training (e.g. on the final upload) -> cancel; nothing is
#   lost, the results are on disk and the next push from any job uploads them.
# Run from the repository folder (the governor does this every 5 minutes).
set -u
cd "$(dirname "$0")/.."
FIX=0; [ "${1:-}" = "--fix" ] && FIX=1
STALL="${STALL:-15}"; DONE="${DONE:-20}"
now=$(date +%s)
n=0
while read -r jobid task elapsed; do
  base=${task%_*}; idx=${task##*_}
  log="logs/fedtry-train-${base}_${idx}.out"
  [ -f "$log" ] || continue
  run=$(grep -m1 '^run ' "$log" | sed 's/^run \([^:]*\):.*/\1/')
  [ -n "$run" ] || continue                       # not started training yet
  d="runs/$run"
  if [ -f "$d/summary.json" ] && [ ! -f "$d/lock" ]; then
    age=$(( (now - $(stat -c %Y "$d/summary.json")) / 60 ))
    if [ "$age" -ge "$DONE" ]; then
      echo "$task ($jobid): run $run finished $age min ago, job still running -> cancel"
      n=$((n + 1))
      [ $FIX = 1 ] && scancel "$jobid"
    fi
  elif [ -f "$d/lock" ]; then
    age=$(( (now - $(stat -c %Y "$d/lock")) / 60 ))
    if [ "$age" -ge "$STALL" ]; then
      echo "$task ($jobid): run $run idle for $age min -> requeue (resumes from its checkpoint)"
      n=$((n + 1))
      if [ $FIX = 1 ]; then
        scontrol update JobId="$jobid" Requeue=1 >/dev/null 2>&1
        scontrol requeue "$jobid" || scancel "$jobid"
      fi
    fi
  fi
done < <(squeue -u "${USER:-$(id -un)}" -h -t RUNNING -n fedtry-train -o "%A %i %M" 2>/dev/null)
[ $n -eq 0 ] && [ "${QUIET:-0}" != 1 ] && echo "no stuck training tasks"
exit 0
