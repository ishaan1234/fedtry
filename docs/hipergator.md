# Running on HiPerGator

## One-time setup

```bash
cd /blue/gaitor_club/$USER && git clone https://github.com/ishaan1234/fedtry && cd fedtry
```

```bash
module load python && python -m venv env && source env/bin/activate
```

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128 && pip install -r requirements.txt
```

After every `git pull`, rerun `pip install -r requirements.txt`; `run_all.sh` refuses to submit if a package is missing.

Results reach GitHub through a deploy key with write access, added at
https://github.com/ishaan1234/fedtry/settings/keys/new, with `origin` set to `git@github.com:ishaan1234/fedtry.git`.

## Submitting

```bash
GRID=experiments/round2.txt bash run_all.sh
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `GRID` | `experiments/pilot.txt` | grid file, one run per line |
| `DATASET` | `brats` | `brats`, `kits`, `isles` or `hecktor` |
| `MAXPAR` | `3` | tasks of this array running at once |
| `CPUS`, `MEM` | `4`, `32gb` | per task; below 24 GB validation volumes are read from disk instead of RAM |
| `PARTITION`, `GPU` | `hpg-b200`, `b200:1` | e.g. `PARTITION=hpg-turin GPU=l4:1` |
| `QOS` | none | another QOS; the group's burst QOS does not cover GPUs |
| `AFTER` | none | job IDs (`111:222`) that preprocessing and training wait for |
| `ARRAY` | all lines | grid lines to submit, 0-based, e.g. `2-29` |
| `SYNAPSE_AUTH_TOKEN` | none | needed only to download FeTS 2022 |

Write job IDs as plain digits: `AFTER=53579366`, never with angle brackets.

## Using idle GPUs without hogging them

`ELASTIC=1` starts a small watcher job, `scripts/gpu_governor.sh`, next to the training array:

```bash
ELASTIC=1 MEM=30gb GRID=experiments/round3.txt bash run_all.sh
```

- While nobody else in gaitor_club has a job waiting or a GPU job running, the array grows to all 8 GPUs.
- As soon as someone does, it shrinks to 3 (40%) within a minute: the throttle drops and the newest extra tasks are
  requeued. A requeued task restarts and resumes from its last checkpoint (every 10 rounds), losing a few
  minutes; one caught in fine-tuning or testing redoes that phase.
- It grows back only after nobody else has needed the group for 20 minutes.
- Your other running GPU jobs (arrays it was not given) count against the 3 or 8.
- `MEM=30gb` lets 8 tasks fit in the group's 250 GB (8 × 32 GB does not); validation volumes stay cached above 24 GB.

The watcher runs on the burst QOS (1 CPU, 1 GB), so it does not take one of the 32 CPUs the 8 tasks need, and it
resubmits itself every 4 days while the array has work left. It never cancels anything.

```bash
tail -f logs/fedtry-governor.out        # what it decided and when
scancel -n fedtry-governor              # stop it; the array is left at 3 at a time
sbatch scripts/hpg_governor.sbatch 54684524 54684539   # attach it to arrays already submitted (priority order)
```

Settings (environment variables when submitting): `HIGH` (8), `LOW` (3), `COOLDOWN` (1200 s), `EVERY` (60 s).

## Idle-GPU policy

HiPerGator cancels any job whose GPU sits at 0% utilization for an hour
([policy](https://docs.rc.ufl.edu/scheduler/idle_gpu_policy/)); deliberately keeping a GPU busy with fake work gets the
account suspended. Two safeguards keep training jobs clear of it:

- Uploads to GitHub never hang: every git network step has a timeout and a whole push gives up after 8 minutes
  (`scripts/push_results.sh`). A training job that cannot upload ends anyway; its results stay on disk and the next
  successful push from any job sends them.
- `scripts/stuck_tasks.sh` finds training tasks that hold a GPU without using it: training stalled for 15 minutes
  (requeued; resumes from its checkpoint) or a run finished 20 minutes ago whose job has not ended (cancelled; nothing
  is lost). The governor runs it with `--fix` every 5 minutes; by hand: `bash scripts/stuck_tasks.sh [--fix]`.

## Quotas

`gaitor_club` may run at most 32 CPUs, 250 GB and 8 GPUs at once across all members. Three tasks at the defaults use 12 CPUs, 96 GB and 3 GPUs.

| Command | Shows |
| --- | --- |
| `module load ufrc && slurmInfo gaitor_club` | the group's limits and current use, and how busy each GPU type is |
| `squeue -u $USER -r -t PENDING -o "%.16i %.10T %.30R"` | why tasks wait (`QOSGrpMemLimit`, `QOSGrpGRES`, `Resources`, `Dependency`, `JobArrayTaskLimit`) |
| `scontrol update JobId=<array> ArrayTaskThrottle=<n>` | change how many tasks of an array run at once |
| `sshare -A gaitor_club -u $USER` | fair-share priority |
| `blue_quota` | storage |

## Monitoring

```bash
python scripts/progress.py --grid experiments/shift.txt
```

```bash
tail -f logs/fedtry-train-*.out
```

Training tasks push their run files every 2 hours and when they end; preprocessing jobs push their logs. From a login node, `bash scripts/push_results.sh` pushes anything still unsent.

## Grids

See `experiments/README.md`. Every run directory is named from its settings, so a resubmitted grid skips finished runs,
resumes interrupted ones from `runs/<name>/ckpt.pt`, and leaves alone runs another job is training (a lock older than
30 minutes is treated as stale).

## Troubleshooting

| Symptom | Cause and fix |
| --- | --- |
| Tasks pending with `QOSGrpMemLimit` | group memory full; wait, or submit with `MEM=16gb` |
| `sbatch: error: QOSGrpGRES` with a burst QOS | burst QOS has no GPUs; use the normal QOS |
| Training array never starts after a preprocessing job | preprocessing failed; read its log in `logs/`, cancel the array, fix, resubmit |
| `ModuleNotFoundError` in a job | `pip install -r requirements.txt` in `env` |
| A task prints `[busy]` and exits | another job holds that run's lock; it is picked up on the next submission after 30 minutes |
| `bash: ...: No such file or directory` around `AFTER=<...>` | angle brackets are shell redirection; write the number only |
