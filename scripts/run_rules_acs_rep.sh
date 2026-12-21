#!/usr/bin/env bash
# Rules pipeline for the ACS model-replacement worlds (results/protocol_acs_replace.md), with the
# reduced protocol of the ACS method task: seen N in {64, 160} x 10 splits, each census division
# held out once, four shift scenarios x 3 splits. Same steps as the ACS method task (no point-model
# sensitivity runs). Usage: WORKERS=n bash scripts/run_rules_acs_rep.sh
set -euo pipefail
NAME=acs_rep
FILE=acs_income_replace_worlds.pkl
MENU=mlp_seed1,mlp_seed2,mlp_wide,mlp_small,logreg,gbdt,rf,int8,prune50
cd "$(dirname "$0")/../experiments"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS=${WORKERS:-4}
export EXTRA_WORLDS="${NAME}=${FILE}:${MENU}" SETTINGS=$NAME NS=64,160
export HELDOUT=1 HELDOUT_REPS=1 SHIFT=1 SHIFT_REPS=3
export PREP_CACHE=${PREP_CACHE:-$(cd ../../.. && pwd)/cache/prep_cache_acsrep}
LOG=../results/logs/$NAME
mkdir -p "$LOG" "$PREP_CACHE"
step() { echo "[$(date +%H:%M:%S)] $NAME: $1"; }
printf '%s\t%s\t%s\t%s\t%s\n' "$NAME" "$FILE" "reduced" "$MENU" "$(date +%Y-%m-%dT%H:%M:%S)" >> ../results/runs.tsv
step "prep_cache";  python -u prep_cache.py 10 > "$LOG/prep_cache.log" 2>&1
step "prep_aux";    python -u prep_aux.py > "$LOG/prep_aux.log" 2>&1
step "pair_point";  python -u pair_point.py > "$LOG/pair_point.log" 2>&1
for s in rules_v3 rules_support rules_mondrian rules_local baselines_cached; do
  step "$s"; python -u $s.py "__${NAME}__" > "../results/${s}_${NAME}.txt" 2> "$LOG/$s.err"
done
step "done"
