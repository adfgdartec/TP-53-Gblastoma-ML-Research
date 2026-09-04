#!/usr/bin/env bash
# Reproduce every result from the committed inputs, logging every command and
# all of its output to ONE file. Writes only into reports/reproduction/.
#
#   bash scripts/reproduce_all.sh            # everything except the 3 long runs
#   bash scripts/reproduce_all.sh --with-long-runs
set -uo pipefail

cd "$(dirname "$0")/.."
ROOT="reports/reproduction"
LOG="$ROOT/reproduce.log"
mkdir -p "$ROOT"
: > "$LOG"

export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/$ROOT/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/$ROOT/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

STEP=0
run() {
  STEP=$((STEP + 1))
  {
    echo ""
    echo "==============================================================================="
    echo "STEP $STEP  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "\$ $*"
    echo "==============================================================================="
  } >> "$LOG"
  "$@" >> "$LOG" 2>&1
  local status=$?
  echo "--- exit $status ---" >> "$LOG"
  echo "step $STEP exit $status : $*"
  return $status
}

{
  echo "REPRODUCTION LOG"
  echo "started      : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host         : $(uname -a)"
  echo "python       : $(python -V 2>&1)"
  echo "git commit   : $(git rev-parse HEAD)"
  echo "git branch   : $(git rev-parse --abbrev-ref HEAD)"
  echo "output root  : $ROOT"
} >> "$LOG"

# --- 1. static checks --------------------------------------------------------
run python -m pytest -q
run ruff check .
run mypy src scripts

# --- 2. frozen inputs are byte-identical -------------------------------------
run python scripts/verify_pilot_inputs.py --output "$ROOT/input_verification.json"

# --- 3. measured throughput and the deadline gate ----------------------------
run python scripts/benchmark_scgpt.py \
  --config config/model_m4_cpu_three_day_pilot.yaml \
  --output "$ROOT/cpu/scgpt_benchmark.json"
run python scripts/project_week3_runtime.py \
  --config config/week3_adit_m4_three_day_pilot_projection.yaml \
  --benchmark "$ROOT/cpu/scgpt_benchmark.json" \
  --output "$ROOT/cpu/runtime_projection.json"

# --- 4. scGPT matrix ---------------------------------------------------------
ARMS=(--ablation all_on --ablation grn_off --ablation mc_dropout_off)
if [ "${1:-}" = "--with-long-runs" ]; then
  ARMS=()   # all four arms, including the ~90-minute validator_off runs
fi
run python scripts/run_week3_experiments.py \
  --config config/week3_adit_m4_three_day_pilot.yaml \
  --output "$ROOT/week3_experiments" "${ARMS[@]}"

# --- 5. evaluation and summary ----------------------------------------------
run python scripts/evaluate_week3_matrix.py \
  --week3-dir "$ROOT/week3_experiments" \
  --splits data/pilot/three_day/patient_splits.json \
  --config config/evaluation.yaml \
  --output "$ROOT/week3_evaluation"
run python scripts/summarize_three_day_pilot.py \
  --week3-dir "$ROOT/week3_experiments" \
  --evaluation-dir "$ROOT/week3_evaluation" \
  --output "$ROOT/summary"

# --- 6. validator, evidence ablations, gate ----------------------------------
run python scripts/run_validator_evidence_ablations.py \
  --records data/pilot/three_day/stage34_records.jsonl \
  --candidates data/pilot/three_day/candidates.jsonl \
  --config config/stage34.yaml \
  --output "$ROOT/validator_evidence_ablations.json"

# --- 7. donor/batch audit -----------------------------------------------------
run python scripts/run_full_donor_batch_audit.py --output "$ROOT/donor_batch_audit"

# --- 8. external cohort and significance --------------------------------------
run python scripts/run_cross_cohort.py \
  --config config/cross_cohort.yaml --pilot-scope \
  --tcga data/pilot/three_day/cross_cohort/tcga_10patient.h5ad \
  --full-cohort data/pilot/three_day/cross_cohort/neftel9_cgga10.h5ad \
  --verdicts data/pilot/three_day/cross_cohort_verdicts.csv \
  --output "$ROOT/cross_cohort_pilot"
run python scripts/run_cross_cohort_significance.py \
  --runs "$ROOT/cross_cohort_pilot/runs.jsonl" \
  --output "$ROOT/cross_cohort_pilot/significance.json" \
  --bootstrap-replicates 2000 --permutation-replicates 10000 \
  --minimum-seeds 3 --seed 20260903

# --- 9. external validator metrics and the compiled manifest -------------------
run python scripts/run_external_validator_metrics.py --output "$ROOT/external_validator"
run python scripts/build_paper_results_manifest.py \
  --output "$ROOT/paper_results.json" \
  --week3 "$ROOT/week3_experiments/manifest.json" \
  --cross-cohort "$ROOT/cross_cohort_pilot/results.json" \
  --significance "$ROOT/cross_cohort_pilot/significance.json" \
  --cohort reports/cohort_characteristics_manifest.json \
  --validator reports/stage34/combined_full_candidate_run.json \
  --validator-ablations "$ROOT/validator_evidence_ablations.json" \
  --external-validator "$ROOT/external_validator/results.json"

# --- 10. status board and the flat results table -------------------------------
run python scripts/report_paper_task_status.py --run-root "$ROOT" --layout pilot
run python scripts/dump_all_results_table.py --root "$ROOT" --output "$ROOT/ALL_RESULTS.txt"

echo "" >> "$LOG"
echo "finished     : $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
echo ""
echo "log    : $LOG"
echo "tables : $ROOT/ALL_RESULTS.txt"
