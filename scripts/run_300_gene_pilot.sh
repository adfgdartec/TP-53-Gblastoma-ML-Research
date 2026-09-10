#!/usr/bin/env bash
# Run the 300-candidate-gene pilot as independent lanes that can be started in
# separate terminals at the same time. Writes only into reports/three-day-pilot-300/
# and never touches the frozen 128-gene results in reports/three-day-pilot/.
#
# Measured on this machine (reports/three-day-pilot-300/cpu/thread_scaling.json):
# scGPT CPU inference saturates at 3 threads, so one 10-thread worker cannot use
# the box. Three 3-thread seed lanes run concurrently instead, ~3.5x faster.
#
#   Terminal 1: bash scripts/run_300_gene_pilot.sh checks
#   Terminal 2: bash scripts/run_300_gene_pilot.sh seed 17
#   Terminal 3: bash scripts/run_300_gene_pilot.sh seed 42
#   Terminal 4: bash scripts/run_300_gene_pilot.sh seed 101
#   Terminal 5: bash scripts/run_300_gene_pilot.sh side
#   then, once every seed lane has exited 0:
#   Terminal 1: bash scripts/run_300_gene_pilot.sh finish
set -uo pipefail

cd "$(dirname "$0")/.."
LANE="${1:?usage: run_300_gene_pilot.sh LANE, where LANE is checks, seed <N>, side or finish}"
ROOT="reports/three-day-pilot-300"
CONFIG="config/week3_adit_m4_three_day_pilot_300.yaml"
DATA="data/pilot/three_day_300"
LEGACY="data/pilot/three_day"   # cohort-level inputs the gene panel does not change
LOG_DIR="$ROOT/logs"
mkdir -p "$LOG_DIR" "$ROOT/cpu"
LOG="$LOG_DIR/${LANE}${2:+_$2}.log"
: > "$LOG"

export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/$ROOT/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/$ROOT/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"
PY="${PY:-.venv-scgpt/bin/python}"

STEP=0
FAILED=0
run() {
  STEP=$((STEP + 1))
  {
    echo ""
    echo "==============================================================================="
    echo "LANE $LANE  STEP $STEP  $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "\$ $*"
    echo "==============================================================================="
  } >> "$LOG"
  "$@" >> "$LOG" 2>&1
  local status=$?
  echo "--- exit $status ---" >> "$LOG"
  echo "[$LANE] step $STEP exit $status : $*"
  [ $status -ne 0 ] && FAILED=1
  return $status
}

{
  echo "300-GENE PILOT LANE: $LANE ${2:-}"
  echo "started    : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "host       : $(uname -a)"
  echo "git commit : $(git rev-parse HEAD)"
  echo "config     : $CONFIG"
  echo "output root: $ROOT"
} >> "$LOG"

case "$LANE" in
  checks)
    run "$PY" -m pytest -q
    run "$PY" -m ruff check src scripts tests
    run "$PY" -m mypy src scripts
    run "$PY" scripts/benchmark_scgpt.py \
      --config config/model_m4_cpu_three_day_pilot_300.yaml \
      --output "$ROOT/cpu/scgpt_benchmark.json"
    run "$PY" scripts/project_week3_runtime.py \
      --config config/week3_adit_m4_three_day_pilot_projection_300.yaml \
      --benchmark "$ROOT/cpu/scgpt_benchmark.json" \
      --output "$ROOT/cpu/runtime_projection.json"
    ;;

  seed)
    SEED="${2:?seed lane needs a seed - 17, 42 or 101}"
    # All four arms for one seed. Arm-major inside the lane, so the cheap arms
    # land within a minute and only validator_off is long.
    run "$PY" scripts/run_week3_experiments.py \
      --config "$CONFIG" --output "$ROOT/week3_experiments" --seed "$SEED"
    ;;

  side)
    # Nothing here depends on the scGPT matrix, so it runs while the seeds do.
    run "$PY" scripts/run_validator_evidence_ablations.py \
      --records "$DATA/stage34_records.jsonl" \
      --candidates "$DATA/candidates.jsonl" \
      --config config/stage34.yaml \
      --output "$ROOT/validator_evidence_ablations.json"
    run "$PY" scripts/run_full_donor_batch_audit.py --output "$ROOT/donor_batch_audit"
    # This step exits 2 by design: cross-cohort reports completed_with_blockers
    # because independent ClinVar/DMS labels are absent. The frozen 128-gene run
    # reports the same status, so a 2 here is the expected result, not a break.
    run "$PY" scripts/run_cross_cohort.py \
      --config config/cross_cohort.yaml --pilot-scope \
      --tcga "$LEGACY/cross_cohort/tcga_10patient.h5ad" \
      --full-cohort "$LEGACY/cross_cohort/neftel9_cgga10.h5ad" \
      --verdicts "$DATA/cross_cohort_verdicts.csv" \
      --output "$ROOT/cross_cohort_pilot"
    run "$PY" scripts/run_cross_cohort_significance.py \
      --runs "$ROOT/cross_cohort_pilot/runs.jsonl" \
      --output "$ROOT/cross_cohort_pilot/significance.json" \
      --bootstrap-replicates 2000 --permutation-replicates 10000 \
      --minimum-seeds 3 --seed 20260903
    run "$PY" scripts/run_external_validator_metrics.py --output "$ROOT/external_validator"
    ;;

  finish)
    run "$PY" scripts/evaluate_week3_matrix.py \
      --week3-dir "$ROOT/week3_experiments" \
      --splits "$DATA/patient_splits.json" \
      --config config/evaluation.yaml \
      --output "$ROOT/week3_evaluation"
    run "$PY" scripts/summarize_three_day_pilot.py \
      --week3-dir "$ROOT/week3_experiments" \
      --evaluation-dir "$ROOT/week3_evaluation" \
      --output "$ROOT/summary"
    # Size-matched control: the confirmed panel is 2 genes either way, so the
    # draws stay cheap even though the pool grew from 126 to 298 genes.
    run "$PY" scripts/run_pilot_size_matched_control.py \
      --config "$CONFIG" --draws 20 --seed 20260903 \
      --work-dir "$DATA/size_matched_control" \
      --output "$ROOT/size_matched_control" \
      --confirmed-summary "$ROOT/summary/summary.json"
    run "$PY" scripts/build_paper_results_manifest.py \
      --output "$ROOT/paper_results.json" \
      --week3 "$ROOT/week3_experiments/manifest.json" \
      --cross-cohort "$ROOT/cross_cohort_pilot/results.json" \
      --significance "$ROOT/cross_cohort_pilot/significance.json" \
      --cohort reports/cohort_characteristics_manifest.json \
      --validator reports/stage34/combined_full_candidate_run.json \
      --validator-ablations "$ROOT/validator_evidence_ablations.json" \
      --external-validator "$ROOT/external_validator/results.json"
    run "$PY" scripts/report_paper_task_status.py --run-root "$ROOT" --layout pilot
    # --compare-root puts the frozen 128-gene run side by side in TABLE 20.
    run "$PY" scripts/dump_all_results_table.py \
      --root "$ROOT" --compare-root reports/three-day-pilot \
      --output "$ROOT/ALL_RESULTS.txt"
    ;;

  *)
    echo "unknown lane: $LANE (expected checks, seed, side or finish)" >&2
    exit 2
    ;;
esac

echo "finished   : $(date -u +%Y-%m-%dT%H:%M:%SZ)" >> "$LOG"
echo "[$LANE] done; log: $LOG"
exit $FAILED
