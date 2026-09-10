#!/usr/bin/env bash
# Wait for the 12-run matrix to land, then compile every paper-facing artifact.
# Runs unattended: the matrix finishes whenever it finishes, and this picks up
# the moment it does rather than waiting for someone to notice.
set -uo pipefail
cd "$(dirname "$0")/.."

ROOT=reports/cpu-run
EVID=reports/cpu-evidence
LOG="$ROOT/logs/finish.log"
SPLITS=splits/combined_full_cohort_neftel_patient_splits.json
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/$ROOT/cache/matplotlib"
PY=.venv-scgpt/bin/python
mkdir -p "$ROOT/logs" "$MPLCONFIGDIR"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }
run() {
  local name="$1"; shift
  say "START $name"
  "$@" >> "$ROOT/logs/finish_$name.log" 2>&1
  say "END   $name (exit $?)"
}

say "waiting for 12 completed runs in $ROOT/week3_experiments"
while :; do
  done_count=$(find "$ROOT/week3_experiments" -name run.json 2>/dev/null | wc -l | tr -d ' ')
  # BSD pgrep has no -c, so count lines. Getting this wrong makes the watcher
  # think the matrix already died and compile an empty result set.
  alive=$(pgrep -f run_week3_experiments 2>/dev/null | wc -l | tr -d ' ')
  [ -z "$alive" ] && alive=0
  [ "$done_count" -ge 12 ] && { say "all 12 runs present"; break; }
  say "waiting: $done_count/12 runs, $alive worker(s) alive"
  if [ "$alive" -eq 0 ]; then
    say "matrix workers exited with only $done_count/12 runs; compiling what exists"
    break
  fi
  sleep 120
done

run week3_evaluation "$PY" scripts/evaluate_week3_matrix.py \
  --week3-dir "$ROOT/week3_experiments" --splits "$SPLITS" \
  --config config/evaluation.yaml --output "$ROOT/week3_evaluation"
run week3_summary "$PY" scripts/summarize_three_day_pilot.py \
  --week3-dir "$ROOT/week3_experiments" \
  --evaluation-dir "$ROOT/week3_evaluation" --output "$ROOT/summary"

# Stage 3/4 rerun with the AlphaMissense thresholds. The pipeline's earlier pass
# used the ESM1b defaults and recorded zero confirmed genes, which contradicts
# the outcomes the matrix actually ran on.
run stage34_alphamissense "$PY" scripts/run_stage34_validation.py \
  --records "$EVID/stage34_records.jsonl" \
  --candidates data/pilot/internal_candidate_universe.jsonl \
  --config config/stage34_alphamissense.yaml \
  --output "$ROOT/paper-pipeline/stage34/results.json"
run evidence_ablations "$PY" scripts/run_validator_evidence_ablations.py \
  --records "$EVID/stage34_records.jsonl" \
  --candidates data/pilot/internal_candidate_universe.jsonl \
  --config config/stage34_alphamissense.yaml \
  --output "$ROOT/paper-pipeline/stage34/evidence_ablations.json"

run paper_results "$PY" scripts/build_paper_results_manifest.py \
  --output "$ROOT/paper_results.json" \
  --week3 "$ROOT/week3_experiments/manifest.json" \
  --cross-cohort "$ROOT/paper-pipeline/cross_cohort/results.json" \
  --significance "$ROOT/paper-pipeline/cross_cohort/significance.json" \
  --cohort "$ROOT/paper-pipeline/cohort_characteristics/manifest.json" \
  --validator "$ROOT/paper-pipeline/stage34/results.json" \
  --validator-ablations "$ROOT/paper-pipeline/stage34/evidence_ablations.json" \
  --external-validator "$EVID/external_validator/results.json"
run figures "$PY" scripts/generate_paper_figures.py --output "$ROOT/paper_figures"
run status_board "$PY" scripts/report_paper_task_status.py --run-root "$ROOT" --layout full
run results_table "$PY" scripts/dump_all_results_table.py \
  --root "$ROOT" --compare-root reports/three-day-pilot --output "$ROOT/ALL_RESULTS.txt"
run paper_numbers "$PY" scripts/build_paper_writing_pack.py \
  --root "$ROOT" --evidence "$EVID" --output "$ROOT/PAPER_NUMBERS.txt"
run snapshot "$PY" scripts/snapshot_run.py --run-root "$ROOT" \
  --output-dir "$ROOT/snapshots" --label finished

# A sentinel any later session can read in one line, without re-deriving state.
{
  echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "completed_runs=$(find "$ROOT/week3_experiments" -name run.json 2>/dev/null | wc -l | tr -d ' ')"
  echo "results_table=$ROOT/ALL_RESULTS.txt"
  echo "paper_numbers=$ROOT/PAPER_NUMBERS.txt"
} > "$ROOT/MATRIX_DONE"
say "FINISHED. Read $ROOT/PAPER_NUMBERS.txt first, then $ROOT/ALL_RESULTS.txt."
