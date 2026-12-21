#!/usr/bin/env bash
# Rules pipeline for an ACS world cache on the official FlipBench splits (flipbench/flipbench/protocols.py):
# seen N in {20, 64, 160, 240} x 20 splits, each census division held out twice, four shift
# scenarios x 5 splits (118 splits). The registered ACS protocols used a reduced subset of these
# splits (protocol_acs.md, protocol_acs_replace.md); this run evaluates the same rules on all
# official splits so that the paper's leaderboard and the FlipBench harness share one protocol.
# Usage: WORKERS=n bash scripts/run_rules_acs_full.sh <name> <worlds file under results/> <menu>
set -euo pipefail
NAME=$1
FILE=$2
MENU=$3
cd "$(dirname "$0")/../experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS=${WORKERS:-4}
export EXTRA_WORLDS="${NAME}=${FILE}:${MENU}" SETTINGS=$NAME NS=20,64,160,240
export HELDOUT=1 HELDOUT_REPS=2 SHIFT=1 SHIFT_REPS=5
export PREP_CACHE=${PREP_CACHE:-$(cd ../../.. && pwd)/cache/prep_cache_$NAME}
LOG=../results/logs/$NAME
mkdir -p "$LOG" "$PREP_CACHE"
step() { echo "[$(date +%H:%M:%S)] $NAME: $1"; }
printf '%s\t%s\t%s\t%s\t%s\n' "$NAME" "$FILE" "official" "$MENU" "$(date +%Y-%m-%dT%H:%M:%S)" >> ../results/runs.tsv
step "prep_cache";  python -u prep_cache.py 20 > "$LOG/prep_cache.log" 2>&1
step "prep_aux";    python -u prep_aux.py > "$LOG/prep_aux.log" 2>&1
step "pair_point";  python -u pair_point.py > "$LOG/pair_point.log" 2>&1
for s in rules_v3 rules_support rules_mondrian rules_local baselines_cached; do
  step "$s"; python -u $s.py "__${NAME}__" > "../results/${s}_${NAME}.txt" 2> "$LOG/$s.err"
done
step "done"
