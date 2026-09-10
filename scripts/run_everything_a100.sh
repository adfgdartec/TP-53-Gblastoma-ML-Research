#!/usr/bin/env bash
# ONE command: every Week 3 and Week 4 technical task, sized to finish inside a
# wall-clock budget, GPU and CPU lanes running in parallel.
#
#   bash scripts/run_everything_a100.sh
#   bash scripts/run_everything_a100.sh --hours 24 --output /mnt/persistent/gbm-24h
#
# Phases:
#   0  environment + fail-closed preflight + MEASURED benchmark        (serial)
#   1  size the candidate panel to the remaining budget                (serial)
#   2  GPU lanes (one per seed) ‖ CPU pipeline ‖ CPU baselines
#      ‖ hourly snapshots                                             (PARALLEL)
#   3  evaluation, control, manifest, figures, ALL_RESULTS.txt         (serial)
#
# Evidence inputs are passed through the environment: PROTEIN_EVIDENCE, CLINVAR,
# DMS, ABSTENTION_GOLD, and STAGE34_CONFIG. Set STAGE34_CONFIG whenever the
# variant-effect scores are not ESM1b -- the default thresholds assume they are.
#
# Snapshots: at :45 of every hour -- 15 minutes before the hour turns -- and
# again 15 minutes before the budget expires, the run packages everything
# finished so far into ONE atomic archive under <output>/snapshots/. Upload
# whatever `snapshots/LATEST` names; it is complete and readable on its own.
# Change the minute with --snapshot-minute MM, add embeddings with
# --snapshot-large.
#
# Phase 2 is the parallel part. The seeds are independent, so they shard across
# however many GPUs `nvidia-smi -L` reports; the Week 3/4 CPU work and the
# baselines never touch the GPU, so they run alongside for free.
#
# Rerun the identical command after any interruption: every phase skips work
# whose artifact already exists, and the gene ranking resumes per gene.
set -uo pipefail

cd "$(dirname "$0")/.."
REPO="$PWD"

HOURS=24
OUTPUT="${GBM_PERSISTENT_OUTPUT_DIR:-$REPO/reports/a100-run}"
GPU_WORKERS=""
SKIP_BOOTSTRAP=0
SNAPSHOT_MINUTE=45          # :45 of every hour -- 15 minutes before the hour turns
SNAPSHOT_LARGE=0
DEVICE=auto                 # auto | cuda | cpu
CONTROL_DRAWS=0             # 0 reuses the pilot-scale control; see --control-draws
need() { [ $# -ge 2 ] || { echo "$1 needs a value" >&2; exit 2; }; }
while [ $# -gt 0 ]; do
  case "$1" in
    --hours)        need "$@"; HOURS="$2"; shift 2 ;;
    --output)       need "$@"; OUTPUT="$2"; shift 2 ;;
    --gpu-workers)  need "$@"; GPU_WORKERS="$2"; shift 2 ;;
    --skip-bootstrap) SKIP_BOOTSTRAP=1; shift ;;
    --snapshot-minute) need "$@"; SNAPSHOT_MINUTE="$2"; shift 2 ;;
    --snapshot-large)  SNAPSHOT_LARGE=1; shift ;;
    --device)          need "$@"; DEVICE="$2"; shift 2 ;;
    --control-draws)   need "$@"; CONTROL_DRAWS="$2"; shift 2 ;;
    -h|--help) sed -n '2,24p' "$0"; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$HOURS" in
  ''|*[!0-9.]*) echo "--hours must be a number, got: $HOURS" >&2; exit 2 ;;
esac
case "$SNAPSHOT_MINUTE" in
  ''|*[!0-9]*) echo "--snapshot-minute must be 0-59, got: $SNAPSHOT_MINUTE" >&2; exit 2 ;;
esac
[ "$SNAPSHOT_MINUTE" -ge 60 ] && { echo "--snapshot-minute must be 0-59" >&2; exit 2; }

mkdir -p "$OUTPUT"/{logs,cpu}
OUTPUT="$(cd "$OUTPUT" && pwd)"
MAIN="$OUTPUT/logs/main.log"
export PYTHONPATH="$REPO/src:$REPO"
export MPLCONFIGDIR="$OUTPUT/cache/matplotlib"
export XDG_CACHE_HOME="$OUTPUT/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$MAIN"; }
run() {
  local name="$1"; shift
  say "START $name"
  "$@" >> "$OUTPUT/logs/$name.log" 2>&1
  local status=$?
  say "END   $name (exit $status)"
  return $status
}

# --- phase 0: environment, preflight, measured benchmark ----------------------
case "$DEVICE" in
  auto) command -v nvidia-smi >/dev/null 2>&1 && DEVICE=cuda || DEVICE=cpu ;;
  cuda|cpu) ;;
  *) echo "--device must be auto, cuda or cpu" >&2; exit 2 ;;
esac

if [ "$DEVICE" = cpu ]; then SKIP_BOOTSTRAP=1; fi
if [ "$SKIP_BOOTSTRAP" -eq 0 ] && [ -z "${VIRTUAL_ENV:-}" ]; then
  export GBM_A100_SCRATCH="${GBM_A100_SCRATCH:-/mnt/localssd/gbm-a100-scratch}"
  export PYTHON_BIN="${PYTHON_BIN:-python3.11}"
  say "bootstrapping into $GBM_A100_SCRATCH"
  bash scripts/bootstrap_a100.sh >> "$OUTPUT/logs/bootstrap.log" 2>&1 || {
    say "FATAL bootstrap failed; see $OUTPUT/logs/bootstrap.log"; exit 1; }
  # shellcheck disable=SC1091
  source "$GBM_A100_SCRATCH/venv-a100/bin/activate"
fi
if [ "$DEVICE" = cpu ] && [ -z "${PY:-}" ] && [ -x .venv-scgpt/bin/python ]; then
  PY=.venv-scgpt/bin/python
fi
PY="${PY:-python}"

if [ -n "$GPU_WORKERS" ]; then
  WORKERS="$GPU_WORKERS"
elif [ "$DEVICE" = cuda ]; then
  WORKERS=$(nvidia-smi -L 2>/dev/null | grep -c '^GPU ' || echo 1)
else
  # Measured on this M4: scGPT CPU inference saturates at 3 threads, so one
  # worker cannot use the machine. Give each worker 3 cores.
  CORES=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 3)
  WORKERS=$(( CORES / 3 ))
fi
[ "$WORKERS" -lt 1 ] && WORKERS=1
[ "$WORKERS" -gt 3 ] && WORKERS=3       # three seeds; a fourth worker has nothing to do
say "device $DEVICE | budget ${HOURS}h | workers $WORKERS | output $OUTPUT"

if [ "$DEVICE" = cpu ]; then
  MODEL_CONFIG=config/model_m4_cpu_3thread.yaml
  BASE_WEEK3=config/week3_adit_m4_cpu_3thread.yaml
else
  # 40 GB profile unless the visible card reports less.
  MEM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [ -n "${MEM_MB:-}" ] && [ "$MEM_MB" -lt 30000 ] 2>/dev/null; then
    MODEL_CONFIG=config/model_a100_20gb.yaml; BASE_WEEK3=config/week3_adit_20gb.yaml
  else
    MODEL_CONFIG=config/model_a100_local.yaml; BASE_WEEK3=config/week3_adit.yaml
  fi
fi
say "profile $MODEL_CONFIG / $BASE_WEEK3"

if [ "$DEVICE" = cuda ]; then
  run preflight "$PY" scripts/a100_preflight.py \
    --config "$MODEL_CONFIG" --output "$OUTPUT/preflight.json" \
    ${GBM_A100_SCRATCH:+--scratch "$GBM_A100_SCRATCH"} \
    || { say "FATAL preflight refused to start; see $OUTPUT/logs/preflight.log"; exit 1; }
else
  run environment_check "$PY" scripts/check_environment.py \
    --config "$MODEL_CONFIG" --json-out "$OUTPUT/preflight.json"
fi

BENCH="$OUTPUT/cpu/scgpt_benchmark.json"
if [ ! -s "$BENCH" ]; then
  run benchmark "$PY" scripts/benchmark_scgpt.py --config "$MODEL_CONFIG" --output "$BENCH" \
    || { say "FATAL benchmark failed"; exit 1; }
fi
mkdir -p results/compute && cp "$BENCH" results/compute/current_scgpt_benchmark.json

# --- phase 1: size the panel to what is actually left -------------------------
# Reserve for phase 0 already spent plus phase 3 postprocessing.
MATRIX_HOURS=$("$PY" - "$HOURS" <<'PY'
import sys
budget = float(sys.argv[1])
# Phase 3 (evaluation, control, manifest, figures, tables) plus slack.
print(max(0.5, budget - 2.5))
PY
)
say "matrix budget ${MATRIX_HOURS}h of ${HOURS}h"

RUNTIME_CONFIG="$OUTPUT/runtime_week3.yaml"
if [ -s "$RUNTIME_CONFIG" ] && [ -s "$OUTPUT/candidate_panel.jsonl" ]; then
  # A rerun must not resize. The resume fingerprint covers the resolved gene
  # list, so a different panel would refuse every existing checkpoint and throw
  # away the ranking already done. Delete runtime_week3.yaml to force a resize.
  say "reusing the panel from a previous run of this output tree ($RUNTIME_CONFIG)"
else
  run size_panel "$PY" scripts/size_week3_panel.py \
    --config "$BASE_WEEK3" --benchmark "$BENCH" \
    --budget-hours "$MATRIX_HOURS" --gpu-workers "$WORKERS" \
    --panel-output "$OUTPUT/candidate_panel.jsonl" \
    --config-output "$RUNTIME_CONFIG" \
    --output "$OUTPUT/panel_decision.json"
  if [ $? -ne 0 ] || [ ! -s "$RUNTIME_CONFIG" ]; then
    say "FATAL no panel fits ${MATRIX_HOURS}h; see $OUTPUT/panel_decision.json"
    exit 1
  fi
fi
PANEL=$("$PY" -c "import json;print(json.load(open('$OUTPUT/panel_decision.json'))['chosen_panel_size'])" 2>/dev/null || echo unknown)
say "panel sized to $PANEL genes"

# --- phase 2: everything that can run at the same time ------------------------
say "PHASE 2 starting: $WORKERS GPU lane(s) + cpu_pipeline + baselines"
PIDS=(); NAMES=()

SEEDS=(17 42 101)
for index in "${!SEEDS[@]}"; do
  SEED="${SEEDS[$index]}"
  SLOT=$(( index % WORKERS ))
  (
    [ "$DEVICE" = cuda ] && export CUDA_VISIBLE_DEVICES="$SLOT"
    # Phase 1 already sized this panel from a clean, uncontended benchmark.
    # The lane's own gate re-benchmarks while every other lane is competing for
    # the same cores, measures a throughput nothing will actually run at, and
    # refuses the matrix. Keep its checkpointing, drop its duplicate gate.
    "$PY" scripts/run_a100_week3.py --allow-deadline-overrun \
      --config "$MODEL_CONFIG" \
      ${GBM_A100_SCRATCH:+--scratch "$GBM_A100_SCRATCH"} \
      --results "$OUTPUT" --session-id "week3-seed$SEED" --run-week3 \
      --week3-config "$RUNTIME_CONFIG" \
      --week3-output "$OUTPUT/week3_experiments" \
      --week3-seed "$SEED"
  ) >> "$OUTPUT/logs/gpu_seed$SEED.log" 2>&1 &
  PIDS+=($!); NAMES+=("gpu_seed$SEED")
done

# Week 3/4 non-GPU pipeline: stage 3/4 validator, mutation join, cohort table,
# donor audit, cross-cohort, significance, external validator metrics.
(
  "$PY" scripts/run_remaining_paper_pipeline.py \
    --compute-device cuda --skip-compute \
    --output "$OUTPUT/paper-pipeline" --hours "$HOURS" \
    ${PROTEIN_EVIDENCE:+--protein-evidence "$PROTEIN_EVIDENCE"} \
    ${CLINVAR:+--clinvar "$CLINVAR"} \
    ${DMS:+--dms "$DMS"} \
    ${ABSTENTION_GOLD:+--abstention-gold "$ABSTENTION_GOLD"} \
    ${STAGE34_CONFIG:+--stage34-config "$STAGE34_CONFIG"}
) >> "$OUTPUT/logs/cpu_pipeline.log" 2>&1 &
PIDS+=($!); NAMES+=("cpu_pipeline")

# Conventional baselines: the bar the system has to clear. CPU only.
(
  ADATA="data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad"
  SPLITS=splits/combined_full_cohort_neftel_patient_splits.json
  for METHOD in pca_logreg harmony_knn scvi_probe; do
    for SEED in 17 42 101; do
      DEST="$OUTPUT/baselines/${METHOD}_seed${SEED}"
      [ -s "$DEST/predictions.jsonl" ] && continue
      "$PY" scripts/run_baseline.py --method "$METHOD" --adata "$ADATA" --splits "$SPLITS" \
        --fold 0 --seed "$SEED" --config config/baselines_pilot.yaml --output "$DEST"
      [ -s "$DEST/predictions.jsonl" ] || continue
      "$PY" scripts/run_evaluation.py --predictions "$DEST/predictions.jsonl" \
        --splits "$SPLITS" --config config/evaluation.yaml \
        --output "$OUTPUT/baselines/eval/${METHOD}_seed${SEED}"
    done
  done
) >> "$OUTPUT/logs/baselines.log" 2>&1 &
PIDS+=($!); NAMES+=("baselines")

# Snapshot lane: wakes at :$SNAPSHOT_MINUTE of every hour so a partial result is
# always retrievable, plus a final one 15 minutes before the budget expires. It
# only reads the run tree, so it never blocks a GPU lane.
SNAP_DIR="$OUTPUT/snapshots"
mkdir -p "$SNAP_DIR"
SNAP_ARGS=""
[ "$SNAPSHOT_LARGE" -eq 1 ] && SNAP_ARGS="--include-large"
DEADLINE_EPOCH=$(( $(date -u +%s) + $("$PY" -c "print(int(float('$HOURS')*3600))") ))
(
  while :; do
    now=$(date -u +%s)
    minute=$(date -u +%-M)
    # Seconds until the next :MM, then the deadline snapshot if that comes first.
    if [ "$minute" -lt "$SNAPSHOT_MINUTE" ]; then
      wait_for=$(( (SNAPSHOT_MINUTE - minute) * 60 - $(date -u +%-S) ))
    else
      wait_for=$(( (60 - minute + SNAPSHOT_MINUTE) * 60 - $(date -u +%-S) ))
    fi
    final_at=$(( DEADLINE_EPOCH - 900 ))
    label=hourly
    if [ $(( now + wait_for )) -gt "$final_at" ] && [ "$now" -lt "$final_at" ]; then
      wait_for=$(( final_at - now )); label=deadline
    fi
    [ "$wait_for" -lt 1 ] && wait_for=1
    sleep "$wait_for"
    "$PY" scripts/snapshot_run.py --run-root "$OUTPUT" --output-dir "$SNAP_DIR" \
      --label "$label" $SNAP_ARGS >> "$OUTPUT/logs/snapshots.log" 2>&1 \
      && echo "[$(date -u +%H:%M:%SZ)] snapshot $label -> $(cat "$SNAP_DIR/LATEST" 2>/dev/null)" \
         | tee -a "$MAIN"
    [ "$label" = deadline ] && break
  done
) &
SNAP_PID=$!
# Prove the mechanism now rather than discovering at :45 that it is broken.
run snapshot_start "$PY" scripts/snapshot_run.py --run-root "$OUTPUT" \
  --output-dir "$SNAP_DIR" --label phase2-start $SNAP_ARGS
say "snapshot lane armed: :$SNAPSHOT_MINUTE every hour, plus 15 min before the ${HOURS}h deadline"

FAILED=0
for index in "${!PIDS[@]}"; do
  wait "${PIDS[$index]}"; status=$?
  say "lane ${NAMES[$index]} exit $status"
  # 2 means "completed with scientific blockers", which is a result, not a break.
  [ $status -ne 0 ] && [ $status -ne 2 ] && FAILED=1
done
kill "$SNAP_PID" 2>/dev/null; wait "$SNAP_PID" 2>/dev/null
run snapshot_phase2 "$PY" scripts/snapshot_run.py --run-root "$OUTPUT" \
  --output-dir "$SNAP_DIR" --label matrix-complete $SNAP_ARGS
say "PHASE 2 done (lane failures: $FAILED)"

# --- phase 3: collect, evaluate, compile --------------------------------------
SPLITS=splits/combined_full_cohort_neftel_patient_splits.json
run week3_evaluation "$PY" scripts/evaluate_week3_matrix.py \
  --week3-dir "$OUTPUT/week3_experiments" --splits "$SPLITS" \
  --config config/evaluation.yaml --output "$OUTPUT/week3_evaluation"
run week3_summary "$PY" scripts/summarize_three_day_pilot.py \
  --week3-dir "$OUTPUT/week3_experiments" \
  --evaluation-dir "$OUTPUT/week3_evaluation" --output "$OUTPUT/summary"
# Each control draw is a whole validator_off run, and the 20 MC embedding passes
# over every cell cost the same no matter how small the panel is. At full cohort
# scale 20 draws therefore cost far more than the matrix itself, so the control
# is opt-in; without it the paper keeps the completed pilot-scale control.
if [ "$CONTROL_DRAWS" -gt 0 ] 2>/dev/null; then
  run size_matched_control "$PY" scripts/run_pilot_size_matched_control.py \
    --config "$RUNTIME_CONFIG" --draws "$CONTROL_DRAWS" --seed 20260903 \
    --work-dir "$OUTPUT/control_work" --output "$OUTPUT/size_matched_control" \
    --confirmed-summary "$OUTPUT/summary/summary.json"
else
  say "size-matched control skipped (--control-draws 0); reusing reports/three-day-pilot/size_matched_control"
fi
run bootstrap_diagnosis "$PY" scripts/diagnose_bootstrap_interval.py \
  --predictions "$OUTPUT/baselines/pca_logreg_seed17/predictions.jsonl" \
  --output "$OUTPUT/bootstrap_interval_diagnosis.json"

PIPE="$OUTPUT/paper-pipeline"
run paper_results "$PY" scripts/build_paper_results_manifest.py \
  --output "$OUTPUT/paper_results.json" \
  --week3 "$OUTPUT/week3_experiments/manifest.json" \
  --cross-cohort "$PIPE/cross_cohort/results.json" \
  --significance "$PIPE/cross_cohort/significance.json" \
  --cohort "$PIPE/cohort_characteristics/manifest.json" \
  --validator "$PIPE/stage34/results.json" \
  --validator-ablations "$PIPE/stage34/evidence_ablations.json" \
  --external-validator "$PIPE/external_validator/results.json"
run figures "$PY" scripts/generate_paper_figures.py --output "$OUTPUT/paper_figures"
run status_board "$PY" scripts/report_paper_task_status.py --run-root "$OUTPUT" --layout full
run results_table "$PY" scripts/dump_all_results_table.py \
  --root "$OUTPUT" --compare-root reports/three-day-pilot \
  --output "$OUTPUT/ALL_RESULTS.txt"
run readiness "$PY" scripts/audit_execution_readiness.py \
  --output "$OUTPUT/execution_readiness.json"

run snapshot_final "$PY" scripts/snapshot_run.py --run-root "$OUTPUT" \
  --output-dir "$SNAP_DIR" --label final $SNAP_ARGS
say "FINISHED. Read $OUTPUT/ALL_RESULTS.txt and $OUTPUT/paper_results.json"
say "upload: $SNAP_DIR/$(cat "$SNAP_DIR/LATEST" 2>/dev/null)"
say "panel $PANEL genes | GPU workers $WORKERS | logs in $OUTPUT/logs"
exit $FAILED
