#!/bin/bash
# 5-arm methodology ablation of the standalone SorcarCCL research loop (simulator only).
# Each arm switches one loop stage off in code (harness/run_sorcar_search.py --disable):
#   FULL  -> nothing disabled      NOA   -> ideation (no batched ideas + pairwise judging)
#   NOB   -> iterate (one round, no ledger feedback)
#   NOC   -> convergence (no plateau stop)   NOADV -> adversarial (no adversarial tests)
# Problems x seeds run in parallel; arms run one after another.
# Env knobs: SEEDS (default "0 1 2"), PAR (default 8), ARMS (default all 5),
#            ABLATION_RUN (output root, default ./ablation_run), MAX_BUDGET (USD per run, default 5),
#            SORCAR_SPEND_LEDGER + SORCAR_SPEND_CAP_USD (optional global cap across all runs),
#            PROBLEMS (space-separated subset of problem names; default all 40),
#            RUN_TIMEOUT (seconds per run, default 3600; needs `timeout` or `gtimeout`).
# Needs ANTHROPIC_API_KEY (or SORCAR_LLM_BACKEND=bedrock). Then:
#   python3 scripts/collect_results.py --run "$ABLATION_RUN" --out .
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
PY="${PY:-python3}"
RUN="${ABLATION_RUN:-$PWD/ablation_run}"
SEEDS="${SEEDS:-0 1 2}"
PAR="${PAR:-8}"
ARMS="${ARMS:-FULL NOA NOB NOC NOADV}"
MAX_BUDGET="${MAX_BUDGET:-5.0}"
RUN_TIMEOUT="${RUN_TIMEOUT:-3600}"
TIMEOUT_BIN="$(command -v timeout || command -v gtimeout || true)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

disabled_stage() {
  case "$1" in
    FULL) echo "" ;; NOA) echo "ideation" ;; NOB) echo "iterate" ;;
    NOC) echo "convergence" ;; NOADV) echo "adversarial" ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
  esac
}

run_one() {
  local P="$1" S="$2" OUT="$RUN/$ARM/$1/seed_$2"
  mkdir -p "$OUT"
  ${TIMEOUT_BIN:+"$TIMEOUT_BIN" "$RUN_TIMEOUT"} "$PY" "$REPO/harness/run_sorcar_search.py" --problem "$P" --seed "$S" \
    --output-dir "$OUT" --max-budget "$MAX_BUDGET" --disable "$DISABLE" > "$OUT/run.log" 2>&1
  echo "[$(date -u +%H:%M:%S)] done $ARM $P seed_$S rc=$?"
}
export -f run_one
export RUN PY REPO MAX_BUDGET RUN_TIMEOUT TIMEOUT_BIN

NAMES="${PROBLEMS:-$("$PY" -c "import json; print(' '.join(r['name'] for r in json.load(open('$REPO/data/problem_names.json'))))")}"
for ARM in $ARMS; do
  DISABLE="$(disabled_stage "$ARM")"
  export ARM DISABLE
  echo "[$(date -u +%H:%M:%S)] ===== ARM $ARM (disable='$DISABLE') seeds=[$SEEDS] par=$PAR ====="
  for P in $NAMES; do for S in $SEEDS; do printf '%s %s\n' "$P" "$S"; done; done |
    xargs -P "$PAR" -L 1 bash -c 'run_one "$0" "$1"'
done
echo "[$(date -u +%H:%M:%S)] ALL ARMS DONE"
