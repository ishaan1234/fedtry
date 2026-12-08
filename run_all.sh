#!/bin/bash
# Submit the whole pipeline on HiPerGator: download -> preprocess -> training grid.
#   export SYNAPSE_AUTH_TOKEN='...'      # only needed if the data is not downloaded yet
#   bash run_all.sh                       # pilot grid, 30 runs, 3 GPUs at a time
#   GRID=experiments/full.txt bash run_all.sh
#   ARRAY=2-29 bash run_all.sh            # only these grid lines (0-based)
#   GRID=experiments/round2.txt bash run_all.sh   # 141 runs: 5 folds + split+fine-tuning
#   GRID=experiments/seed1.txt bash run_all.sh    # 120 runs: key methods again with seed 1
#   GRID=experiments/shift.txt bash run_all.sh    # 60 runs: injected input vs output heterogeneity
#   GRID=experiments/cap.txt bash run_all.sh      # 75 runs: large hospitals capped to 5-80 cases
#   GRID=experiments/matched.txt bash run_all.sh  # 30 runs: 128-parameter normalization pair
#   GRID=experiments/modassign.txt bash run_all.sh # 48 runs: other missing-sequence assignments
#   GRID=experiments/seed1_rest.txt bash run_all.sh # 45 runs: seed 1 for local/encoder/decoder
#   GRID=experiments/round3.txt bash run_all.sh   # 382 runs: size controls, PLayer-FL + prefix space,
#                                                 #   late fusion, architecture x norm, baselines
#   DATASET=isles GRID=experiments/isles_round3.txt bash run_all.sh  # 75 runs: PLayer-FL, late fusion
#   DATASET=kits GRID=experiments/kits_round3.txt bash run_all.sh    # 5 runs: PLayer-FL
#   DATASET=kits GRID=experiments/kits.txt bash run_all.sh       # KiTS19 under data/kits19
#   DATASET=isles GRID=experiments/isles.txt bash run_all.sh     # ISLES 2022 under data/isles
#   DATASET=hecktor GRID=experiments/hecktor.txt bash run_all.sh # HECKTOR under data/hecktor
#   AFTER=51723502 GRID=... bash run_all.sh       # start only after that job has ended
#   AFTER=111:222 ...                             # after both jobs 111 and 222 have ended
#   PARTITION=hpg-turin GPU=l4:1 GRID=... bash run_all.sh   # another GPU type
#   ELASTIC=1 MEM=30gb GRID=... bash run_all.sh  # all 8 GPUs while nobody else in the group needs
#                                     # them, back to 3 within a minute when someone does
#                                     # (scripts/gpu_governor.sh; 30gb so 8 tasks fit in 250 GB)
# Defaults keep this project at about 40% of the group quota:
#   MAXPAR=3 tasks at once x (CPUS=4, MEM=32gb, 1 GPU) = 12 CPUs, 96 GB, 3 GPUs.
# When the training jobs finish:  python scripts/analyze.py
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs

# Fail now, not hours later inside a job, if the environment is missing a package.
if ! env/bin/python -c "import torch, monai, nibabel, numpy, scipy, pandas, SimpleITK" 2>/dev/null; then
  echo "The env is missing packages. Run:  source env/bin/activate && pip install -r requirements.txt" >&2
  exit 1
fi
DATASET="${DATASET:-brats}"
GRID="${GRID:-experiments/pilot.txt}"
MAXPAR="${MAXPAR:-3}"
CPUS="${CPUS:-4}"
MEM="${MEM:-32gb}"                     # below 24 GB, validation volumes are read from disk
PARTITION="${PARTITION:-hpg-b200}"     # GPU partition, e.g. hpg-b200, hpg-turin
GPU="${GPU:-b200:1}"                   # gres type:count, e.g. b200:1, l4:1
QOS="${QOS:-}"                         # e.g. gaitor_club-b (burst: idle capacity, low priority, 4 days)
N=$(grep -c . "$GRID")
ARRAY="${ARRAY:-0-$((N - 1))}"
# AFTER: job ID(s), colon-separated, that everything below waits for (any end state).
after_dep=""
[ -n "${AFTER:-}" ] && after_dep="--dependency=afterany:$AFTER"
dep="$after_dep"

# Datasets other than BraTS: raw files must already be under data/<name>; preprocess once.
prep_if_needed() {  # $1 prepared index, $2 raw folder, $3 file pattern, $4 prepare job, $5 hint
  if [ ! -f "$1" ]; then
    if [ -z "$(find "$2" -name "$3" -print -quit 2>/dev/null)" ]; then
      if [ -z "${AFTER:-}" ]; then
        echo "No $3 files under $2. $5" >&2; exit 1
      fi
      echo "No $3 files under $2 yet; assuming job(s) $AFTER will provide them."
    fi
    # Preprocessing waits for AFTER (e.g. a download job), training waits for preprocessing.
    j=$(sbatch --parsable $after_dep "$4")
    echo "prepare job   $j"; dep="--dependency=afterok:$j"
  fi
}
if [ "$DATASET" = "hecktor" ]; then
  prep_if_needed data/hecktor_prep/index.csv data/hecktor '*__CT.nii.gz' scripts/hpg_prepare_hecktor.sbatch \
    "Download and unpack the HECKTOR training data there first."
elif [ "$DATASET" = "kits" ]; then
  prep_if_needed data/kits19_prep/index.csv data/kits19/data 'imaging.nii.gz' scripts/hpg_prepare_kits.sbatch \
    "Clone https://github.com/neheller/kits19 into data/kits19 and run its starter_code.get_imaging."
elif [ "$DATASET" = "isles" ]; then
  prep_if_needed data/isles_prep/index.csv data/isles '*_msk.nii.gz' scripts/hpg_prepare_isles.sbatch \
    "Unzip ISLES-2022.zip into data/isles."
elif [ ! -f data/fets2022_prep/index.csv ]; then
  if [ -z "$(find data/fets2022 -name '*_seg.nii.gz' -print -quit 2>/dev/null)" ]; then
    if [ -z "${SYNAPSE_AUTH_TOKEN:-}" ]; then
      echo "FeTS data not found and SYNAPSE_AUTH_TOKEN is not set." >&2; exit 1
    fi
    j=$(sbatch --parsable scripts/hpg_get_data.sbatch)
    echo "download job  $j"; dep="--dependency=afterok:$j"
  fi
  j=$(sbatch --parsable $dep scripts/hpg_prepare.sbatch)
  echo "prepare job   $j"; dep="--dependency=afterok:$j"
fi

j=$(sbatch --parsable $dep --export=ALL,GRID="$GRID",DATASET="$DATASET" --array="$ARRAY"%"$MAXPAR" \
  --cpus-per-task="$CPUS" --mem="$MEM" --partition="$PARTITION" --gres="gpu:$GPU" ${QOS:+--qos="$QOS"} scripts/hpg_train.sbatch)
echo "training array $j: tasks $ARRAY of $N in $GRID, $MAXPAR at a time, $CPUS CPUs + $MEM + gpu:$GPU on $PARTITION each"
if [ -n "${AFTER:-}" ]; then echo "waits for job $AFTER to end"; fi
if [ "${ELASTIC:-0}" = 1 ]; then
  g=$(sbatch --parsable --export=ALL,LOW="$MAXPAR" scripts/hpg_governor.sbatch "${j%%;*}")
  echo "governor job  $g: up to 8 GPUs while the group is otherwise idle, $MAXPAR as soon as anyone else needs it"
  echo "         log: tail -f logs/fedtry-governor.out    stop: scancel -n fedtry-governor"
fi
echo "watch:   squeue -u \$USER"
echo "results: python scripts/analyze.py   (works on finished runs at any time)"
