# Separate-terminal paper run

These commands use one shared, resumable result root:

```text
reports/paper-final
```

Do not point two commands at the same output directory at the same time. On one
M4, run the short workstreams first and start the scGPT terminal afterward;
scGPT uses all ten CPU threads. A nonzero result marked
`completed_with_blockers` is a scientific outcome, not permission to fabricate
the missing metric.

Before the final paper run, satisfy `docs/final_dataset_requirements.md`.
The production commands below name every independent input explicitly so
auto-discovery cannot select the wrong file.

## What has already been executed

The three-day M4 pilot has since run to completion; its measured results are
in `docs/three_day_pilot_results.md` and its commands in
`docs/three_day_m4_pilot_runbook.md`. The list below is the full-scale
pipeline's prior state.

The repository currently contains the following prior artifacts:

- Cohort table: completed. It reports 27 Neftel patients/6,576 cells, 160 frozen
  TCGA pilot patients, and 1,018 CGGA bulk samples.
- Donor/batch audit: completed on the exact Neftel scGPT input. Donor separation
  exceeded state separation in the 20-dimensional PCA audit.
- Mutation/CNA join: completed for the frozen 160-patient TCGA H5AD. It contains
  5,792 joined rows, 33 patients with calls, and 4,493 genes.
- Stage 3/4 validator: executed for 2,503 candidates, but scientifically
  incomplete: 2,454 abstained, 49 were data-deficient, and zero were confirmed.
- Historical Week 3 manifest: executed but produced zero completed runs and 12
  blocked runs. It is not a result table.
- Historical CPU cross-cohort feature-mask analysis: all 12 tabular runs were
  executed, but it is not the scGPT matrix and used an older two-gene verdict
  set. Regenerate it from the current Stage 3/4 output before using it.
- M4 scGPT preflight, real-checkpoint benchmark, encoder equivalence, and MC
  smoke test: passed. The measured full CPU matrix does not fit 72 hours.
- Software validation: 157 tests pass; Ruff and strict mypy pass.

The commands below regenerate everything into `reports/paper-final`, leaving
the historical artifacts untouched.

## Terminal 0 — one-time M4 setup

Run this first and let it finish before opening the workstream terminals.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
bash scripts/bootstrap_m4_cpu.sh
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/reports/paper-final/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/reports/paper-final/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

python scripts/check_environment.py \
  --config config/model_m4_cpu.yaml \
  --json-out reports/paper-final/m4_environment.json

python scripts/benchmark_scgpt.py \
  --config config/model_m4_cpu.yaml \
  --output reports/paper-final/m4_benchmark.json

python -m pytest
```

Completed when `m4_environment.json` and `m4_benchmark.json` both say
`"status": "passed"` or `"status": "completed"`, and pytest reports 157
passing tests.

## Terminal 1 — cohort table and donor/batch audit

This terminal is independent after Terminal 0.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/reports/paper-final/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/reports/paper-final/cache"
RUN_ROOT="$PWD/reports/paper-final"

python scripts/build_table_cohort.py \
  --tcga data/external/tcga_full_expression_clinical.h5ad \
  --output-txt "$RUN_ROOT/cohort_characteristics/cohort_characteristics.txt" \
  --output-tex "$RUN_ROOT/cohort_characteristics/cohort_characteristics.tex" \
  --output-json "$RUN_ROOT/cohort_characteristics/manifest.json"

python scripts/run_full_donor_batch_audit.py \
  --output "$RUN_ROOT/donor_batch_audit"

python scripts/audit_execution_readiness.py \
  --output "$RUN_ROOT/execution_readiness.json"
```

This completes the cohort-characteristics table, state distribution, donor/batch
audit, audit figure, patient split overlap check, and full execution-readiness
report. The split audit must report no patient overlap.

## Terminal 2 — TCGA mutation mapping and join QC

This terminal is independent after Terminal 0. Run its commands in order.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
RUN_ROOT="$PWD/reports/paper-final"

python scripts/extract_tcga_sources.py \
  --archive-root data \
  --output "$RUN_ROOT/raw_tcga"

python scripts/build_tcga_pilot_mutation_join.py \
  --pilot data/external/tcga_full_expression_clinical.h5ad \
  --mutations "$RUN_ROOT/raw_tcga/data_mutations.txt" \
  --cna "$RUN_ROOT/raw_tcga/data_cna.txt" \
  --output "$RUN_ROOT/stage34/patient_gene_mutation_join.csv"

python scripts/audit_mutation_join_coverage.py \
  --join "$RUN_ROOT/stage34/patient_gene_mutation_join.csv" \
  --candidates data/pilot/internal_candidate_universe.jsonl \
  --output "$RUN_ROOT/stage34/mutation_join_coverage.json"
```

This completes full mutation/CNA extraction for the configured frozen TCGA
cohort, candidate-gene mapping, and the required QC count of candidate genes
with at least one variant call.

## Terminal 3 — validator, shuffled control, and evidence ablations

Start only after Terminal 2 has produced
`stage34/patient_gene_mutation_join.csv`.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
RUN_ROOT="$PWD/reports/paper-final"

python gate.py \
  --input data/external/validator_gate.production.jsonl \
  --config config/validator.yaml \
  --output "$RUN_ROOT/stage34/four_gene_gate.json"

python scripts/build_stage34_inputs_from_combined_data.py \
  --mutations "$RUN_ROOT/stage34/patient_gene_mutation_join.csv" \
  --protein-evidence data/external/protein_evidence.production.csv \
  --output "$RUN_ROOT/stage34/records.jsonl"

python scripts/run_stage34_validation.py \
  --records "$RUN_ROOT/stage34/records.jsonl" \
  --candidates data/pilot/internal_candidate_universe.jsonl \
  --gold-outcomes data/external/stage34_gold_outcomes.jsonl \
  --config config/stage34.yaml \
  --seed 17 \
  --output "$RUN_ROOT/stage34/results.json"

python scripts/build_week3_validator_outcomes.py \
  --stage34-report "$RUN_ROOT/stage34/results.json" \
  --output "$RUN_ROOT/stage34/week3_validator_outcomes.jsonl"

python scripts/run_validator_evidence_ablations.py \
  --records "$RUN_ROOT/stage34/records.jsonl" \
  --candidates data/pilot/internal_candidate_universe.jsonl \
  --config config/stage34.yaml \
  --output "$RUN_ROOT/stage34/evidence_ablations.json"

python run_coverage_audit.py \
  --stage34-report "$RUN_ROOT/stage34/results.json" \
  --output "$RUN_ROOT/stage34/coverage.json"

python scripts/build_cross_cohort_verdicts.py \
  --stage34-report "$RUN_ROOT/stage34/results.json" \
  --output "$RUN_ROOT/stage34/cross_cohort_verdicts.csv"
```

`run_stage34_validation.py` may return exit code 2 while still writing a valid
`completed_with_blockers` report. Continue only when `results.json` exists and
contains all 2,503 assignments. With the currently available files, zero
confirmed genes is expected and validator-on scGPT arms remain blocked. The
production evidence file should use the versioned
`schemas/protein_evidence.schema.json` contract. Header-only CSV templates are
under `docs/input_templates/`.

## Terminal 4 — independent ClinVar, DMS, abstention metrics

This can run alongside Terminals 1 and 2 after setup.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
RUN_ROOT="$PWD/reports/paper-final"

python scripts/run_external_validator_metrics.py \
  --clinvar data/external/clinvar_validator_eval.csv \
  --dms data/external/dms_validator_eval.csv \
  --abstention data/external/abstention_validator_eval.csv \
  --bootstrap-iterations 2000 \
  --seed 17 \
  --output "$RUN_ROOT/external_validator"
```

This produces normalized prediction tables, variant AUROCs, abstention metrics,
and calibration bins when compatible independent inputs are discoverable. A
metric is marked non-estimable when the required gold labels or model scores
are absent; validator predictions are never reused as truth.

## Terminal 5 — scGPT embeddings, rankings, and four ablations

Start only after Terminal 3 has produced
`stage34/week3_validator_outcomes.jsonl`. Do not run a second scGPT terminal on
the same M4: each run is configured for all ten CPU threads.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/reports/paper-final/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/reports/paper-final/cache"
RUN_ROOT="$PWD/reports/paper-final"

caffeinate -dimsu python scripts/run_a100_week3.py \
  --config config/model_m4_cpu.yaml \
  --results "$RUN_ROOT" \
  --session-id cpu \
  --run-week3 \
  --week3-config config/week3_adit_m4_cpu.yaml \
  --week3-validator-outcomes "$RUN_ROOT/stage34/week3_validator_outcomes.jsonl" \
  --week3-output "$RUN_ROOT/week3_experiments" \
  --week3-ablation mc_dropout_off \
  --week3-ablation all_on \
  --week3-ablation grn_off \
  --week3-ablation validator_off \
  --allow-deadline-overrun
```

The order deliberately attempts the cheap MC-off arm for all three seeds before
the expensive MC arms. The manifest is updated after every arm/seed. Pressing
Control-C is safe; rerun the identical command to resume. On this M4 the exact
full workload is projected at roughly 7,086 raw CPU-hours, so this terminal is
a failover path, not a September 6 completion path.

## Terminal 6 — Week 3 metrics

Run after Terminal 5 has written `week3_experiments/manifest.json`. It can be
rerun whenever another arm finishes.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
RUN_ROOT="$PWD/reports/paper-final"

python scripts/evaluate_week3_matrix.py \
  --week3-dir "$RUN_ROOT/week3_experiments" \
  --splits splits/combined_full_cohort_neftel_patient_splits.json \
  --config config/evaluation.yaml \
  --output "$RUN_ROOT/week3_evaluation"
```

This computes the proposal metrics for every completed prediction artifact and
does not treat blocked or partially written arms as results.

## Terminal 7 — Neftel/TCGA to CGGA and headline comparison

Start after Terminal 3 has produced `cross_cohort_verdicts.csv`. This tabular
cross-cohort path is CPU-friendly and can run while scGPT is active, although
running it before scGPT avoids CPU contention.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
RUN_ROOT="$PWD/reports/paper-final"

python scripts/run_cross_cohort.py \
  --config config/cross_cohort.yaml \
  --tcga data/external/tcga_full_expression_clinical.h5ad \
  --full-cohort "data/import_20260820/TP53 Dataset(preprocessed)/processed/analysis_ready_combined.h5ad" \
  --grn-holdout data/external/grn_holdout.production.csv \
  --verdicts "$RUN_ROOT/stage34/cross_cohort_verdicts.csv" \
  --output "$RUN_ROOT/cross_cohort"

python scripts/run_cross_cohort_significance.py \
  --runs "$RUN_ROOT/cross_cohort/runs.jsonl" \
  --output "$RUN_ROOT/cross_cohort/significance.json" \
  --bootstrap-replicates 2000 \
  --permutation-replicates 10000 \
  --minimum-seeds 3 \
  --seed 20260902
```

This produces internal/external macro-F1, performance-drop comparisons,
confirmed-versus-unconfirmed/shuffled analyses, patient-level confidence
intervals, permutation tests, and multiplicity correction when the confirmed
feature group is estimable. CGGA remains a bulk IDH endpoint; the code will not
mislabel it as AC/MES/NPC/OPC single-cell state truth.

## Terminal 8 — paper result manifest

Run last, then rerun whenever an upstream workstream changes.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
RUN_ROOT="$PWD/reports/paper-final"

python scripts/build_paper_results_manifest.py \
  --output "$RUN_ROOT/paper_results.json" \
  --week3 "$RUN_ROOT/week3_experiments/manifest.json" \
  --cross-cohort "$RUN_ROOT/cross_cohort/results.json" \
  --significance "$RUN_ROOT/cross_cohort/significance.json" \
  --validator "$RUN_ROOT/stage34/results.json" \
  --validator-ablations "$RUN_ROOT/stage34/evidence_ablations.json" \
  --external-validator "$RUN_ROOT/external_validator/results.json" \
  --cohort-characteristics "$RUN_ROOT/cohort_characteristics/manifest.json"

python scripts/report_paper_task_status.py --run-root "$RUN_ROOT"
```

`paper_results.json` is the source-of-truth checklist for which manuscript
numbers are reportable, blocked, or non-estimable. Do not pull numbers from an
older output directory after this manifest has been created.

## Terminal 9 — live status only

This terminal does not alter results and can be used at any time.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

python scripts/report_paper_task_status.py \
  --run-root reports/paper-final
```

For per-gene scGPT progress, inspect:

```bash
python -m json.tool \
  reports/paper-final/week3_experiments/week3-scgpt-seed17-validator_off/checkpoint_status.json
```
