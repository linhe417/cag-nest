#!/usr/bin/env bash
# Runs every rule evaluation on one world cache.
# Usage: bash scripts/run_rules.sh <name> <worlds file under results/> <menu, comma-separated> [wild|noshift]
# Each call appends a line (name, worlds file, mode, menu, start time) to
# results/runs.tsv; scripts/pack_results.py uses it to check that every
# evaluated cache and all its outputs are packed.
# Environment: WORKERS (default: number of cores), PREP_CACHE (split cache directory),
#              REPS (seen splits per N, default 20), SHIFT_REPS (default 5),
#              NS (labelled-domain counts, default 20,64,160,240),
#              SPLITS (subset of seen,heldout,shift to build, default all; e.g.
#              SPLITS=shift under a new name evaluates only the shift scenarios).
# With "wild" as fourth argument, held-out and shift splits are skipped (the
# wild streams have no single corruption per world and no batch-size or
# severity scenarios). With "noshift", held-out splits are kept and the shift
# scenarios are skipped (for caches without regime, batch or severity keys).
set -euo pipefail
NAME=$1
FILE=$2
MENU=$3
MODE=${4:-standard}
cd "$(dirname "$0")/../experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS=${WORKERS:-$(nproc)}
export EXTRA_WORLDS="${NAME}=${FILE}:${MENU}"
export SETTINGS=$NAME
export NS=${NS:-20,64,160,240}
LOG=../results/logs/$NAME
mkdir -p "$LOG"
if [ "$MODE" = wild ]; then
  export HELDOUT=0 SHIFT=0
elif [ "$MODE" = noshift ]; then
  export HELDOUT=1 SHIFT=0
else
  export HELDOUT=1 SHIFT=1 SHIFT_REPS=${SHIFT_REPS:-5}
fi
step() { echo "[$(date +%H:%M:%S)] $NAME: $1"; }
printf '%s\t%s\t%s\t%s\t%s\n' "$NAME" "$FILE" "$MODE" "$MENU" "$(date +%Y-%m-%dT%H:%M:%S)" >> ../results/runs.tsv
step "prep_cache";  python -u prep_cache.py "${REPS:-20}" > "$LOG/prep_cache.log" 2>&1
step "prep_aux";    python -u prep_aux.py > "$LOG/prep_aux.log" 2>&1
step "pair_point";  python -u pair_point.py > "$LOG/pair_point.log" 2>&1
for m in 2 5 20 50; do
  step "pair_point M=$m"; PAIR_M=$m KEYS=__${NAME}__ python -u pair_point.py > "$LOG/pair_point_m$m.log" 2>&1
done
for s in rules_extra rules_v3 rules_support rules_mondrian rules_sens rules_local baselines_cached; do
  step "$s"; python -u $s.py "__${NAME}__" > "../results/${s}_${NAME}.txt" 2> "$LOG/$s.err"
done
step "done"
