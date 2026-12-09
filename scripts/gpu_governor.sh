#!/bin/bash
# Elastic share of the group's GPUs for this project's training arrays.
#
#   bash scripts/gpu_governor.sh ARRAY_JOB_ID [ARRAY_JOB_ID ...]     (normally via hpg_governor.sbatch)
#
# Every EVERY seconds:
# - If anyone else in ACCOUNT has a job waiting for the group's resources, or a GPU job
#   running, the named arrays shrink to LOW GPUs in total (3 = 40% of the group's 8)
#   at once: the throttle drops and the extra running tasks are requeued. A requeued task
#   resumes from its last checkpoint (saved every 10 rounds, a few minutes of work).
# - Once nobody else has needed the group for COOLDOWN seconds, they grow back to HIGH (8).
# GPUs held by your other running jobs (arrays not named here) count against the total.
# Every STUCK_EVERY seconds it also runs scripts/stuck_tasks.sh --fix, so a training task
# that holds a GPU without using it is requeued or cancelled long before HiPerGator's
# one-hour idle-GPU limit. Arrays are served in the order given. The script never cancels anything: it only changes
# throttles, holds/releases pending tasks and requeues running ones. When it stops, it
# leaves the arrays throttled to LOW.
set -u
ACCOUNT="${ACCOUNT:-gaitor_club}"
HIGH="${HIGH:-8}"
LOW="${LOW:-3}"
EVERY="${EVERY:-60}"
COOLDOWN="${COOLDOWN:-1200}"
UNTIL="${UNTIL:-0}"          # stop at this epoch time with exit code 3 (the sbatch wrapper resubmits)
LOOPS="${LOOPS:-0}"          # for tests: stop after this many checks
STUCK_EVERY="${STUCK_EVERY:-300}"
ME="${USER:-$(id -un)}"
managed=("$@")
[ ${#managed[@]} -gt 0 ] || { echo "usage: $0 ARRAY_JOB_ID [ARRAY_JOB_ID ...]" >&2; exit 2; }

log() { echo "$(date '+%F %T') $*"; }
gpus() { awk -F'|' '{ g = 0; if ($NF ~ /gpu/) { n = split($NF, a, ":"); g = (a[n] ~ /^[0-9]+$/) ? a[n] : 1 } s += g } END { print s + 0 }'; }
is_managed() { local x; for x in "${managed[@]}"; do [ "$x" = "$1" ] && return 0; done; return 1; }

declare -A last_alloc held
for a in "${managed[@]}"; do
  scontrol update JobId="$a" Requeue=1 >/dev/null 2>&1 || true
  last_alloc[$a]=-1; held[$a]=0
done

last_busy=0
mode=""
shutdown() {   # first live array back to LOW, any others to 1, nothing held: nothing grows unattended
  local thr=$LOW
  for a in "${managed[@]}"; do
    if [ -n "$(squeue -h -j "$a" -o %i 2>/dev/null | head -1)" ]; then
      scontrol update JobId="$a" ArrayTaskThrottle="$thr" >/dev/null 2>&1 || true
      [ "${held[$a]}" = 1 ] && scontrol release "$a" >/dev/null 2>&1
      thr=1
    fi
  done
  log "stopped; arrays left throttled (first $LOW, others 1)"
}
trap 'shutdown; exit 0' TERM INT

loops=0
last_stuck=0
while :; do
  now=$(date +%s)
  if [ "$STUCK_EVERY" -gt 0 ] && [ $(( now - last_stuck )) -ge "$STUCK_EVERY" ]; then
    last_stuck=$now
    QUIET=1 bash "$(dirname "$0")/stuck_tasks.sh" --fix 2>&1 | while read -r l; do log "stuck: $l"; done
  fi
  alive=()
  for a in "${managed[@]}"; do
    [ -n "$(squeue -h -j "$a" -o %i 2>/dev/null | head -1)" ] && alive+=("$a")
  done
  if [ ${#alive[@]} -eq 0 ]; then log "all arrays finished"; exit 0; fi

  # Someone else needs the group: a job of theirs waiting on group resources (not on a
  # dependency, a hold or a start time; burst-QOS jobs draw on other capacity), or a GPU job running.
  waiting=$(squeue -A "$ACCOUNT" -h -t PENDING -o "%u|%q|%r" 2>/dev/null |
    awk -F'|' -v me="$ME" '$1 != me && $2 !~ /-b$/ && $3 !~ /^(Dependency|DependencyNeverSatisfied|JobHeld|BeginTime)/' | wc -l)
  their_gpus=$(squeue -A "$ACCOUNT" -h -t RUNNING -o "%u|%b" 2>/dev/null | awk -F'|' -v me="$ME" '$1 != me' | gpus)
  busy=0
  if [ "$waiting" -gt 0 ] || [ "$their_gpus" -gt 0 ]; then busy=1; last_busy=$now; fi
  if [ $busy = 1 ] || [ $(( now - last_busy )) -lt "$COOLDOWN" ]; then
    target=$LOW; new_mode=shared
  else
    target=$HIGH; new_mode=alone
  fi
  # My other GPU jobs: running ones, plus one waiting to start (e.g. the next task of an array
  # whose last task just ended), so the arrays here do not grab that GPU for a minute.
  mine_other=$( { squeue -u "$ME" -h -t RUNNING -o "%F|%b" 2>/dev/null
                  squeue -u "$ME" -h -t PENDING -o "%F|%r|%b" 2>/dev/null |
                    awk -F'|' '$2 !~ /^(JobArrayTaskLimit|Dependency|DependencyNeverSatisfied|JobHeld|BeginTime)/ {print $1 "|" $3}'
                } | while IFS='|' read -r base gres; do is_managed "$base" || echo "$base|$gres"; done | gpus)
  budget=$(( target - mine_other )); [ $budget -lt 0 ] && budget=0
  if [ "$new_mode" != "$mode" ]; then
    log "mode $new_mode: others waiting $waiting, others' GPUs $their_gpus, my other GPUs $mine_other -> $budget for the arrays"
    mode=$new_mode
  fi

  for a in "${alive[@]}"; do
    running=$(squeue -h -j "$a" -t RUNNING -o "%i|%S" 2>/dev/null | sort -t'|' -k2 -r)
    n_run=$(printf '%s' "$running" | grep -c . || true)
    n_pend=$(squeue -h -r -j "$a" -t PENDING -o %i 2>/dev/null | grep -c . || true)
    alloc=$(( n_run + n_pend )); [ $alloc -gt $budget ] && alloc=$budget
    budget=$(( budget - alloc ))
    if [ "$alloc" -gt 0 ]; then
      if [ "${held[$a]}" = 1 ]; then scontrol release "$a" >/dev/null 2>&1; held[$a]=0; log "$a released"; fi
      if [ "${last_alloc[$a]}" != "$alloc" ]; then
        scontrol update JobId="$a" ArrayTaskThrottle="$alloc" >/dev/null 2>&1 && log "$a throttle $alloc"
      fi
    elif [ "$n_pend" -gt 0 ] && [ "${held[$a]}" = 0 ]; then
      scontrol hold "$a" >/dev/null 2>&1; held[$a]=1; log "$a pending tasks held"
    fi
    last_alloc[$a]=$alloc
    excess=$(( n_run - alloc ))
    if [ "$excess" -gt 0 ]; then
      cmd=requeue; [ "$alloc" -eq 0 ] && cmd=requeuehold
      for task in $(printf '%s\n' "$running" | head -n "$excess" | cut -d'|' -f1); do
        scontrol "$cmd" "$task" >/dev/null 2>&1 && log "$task $cmd (resumes from its checkpoint)"
      done
    fi
  done

  loops=$(( loops + 1 ))
  if [ "$LOOPS" -gt 0 ] && [ $loops -ge "$LOOPS" ]; then exit 0; fi
  if [ "$UNTIL" -gt 0 ] && [ "$(date +%s)" -ge "$UNTIL" ]; then log "time limit reached"; shutdown; exit 3; fi
  sleep "$EVERY" & wait $!
done
