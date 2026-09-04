# Three-day M4 pilot runbook

This is the deadline-safe alternative to the 2,503-gene full matrix. It runs
real scGPT on real Neftel cells and produces concrete **pilot** results. It is
not a substitute for a full-cohort claim.

Frozen scope:

- 9 Neftel patients: 5 train, 2 validation, 2 test;
- 600 real cells: train 360, validation 120, test 120;
- exactly 30/30/30/30 AC/MES/NPC/OPC cells in validation and test, and
  90/90/90/90 in training;
- 128 candidate genes: TP53, IDH1, EGFR, RPRM, one prespecified marker for each
  state, and 120 genes chosen by variance using training cells only;
- scGPT only, three seeds (17, 42, 101), four one-variable-at-a-time arms;
- 20 MC-dropout passes wherever MC dropout is enabled;
- two provisionally confirmed genes from the four-gene feasibility gate;
- every artifact stamped `analysis_scope=pilot_feasibility_not_full_cohort`
  and `publication_ready=false`.

The exact M4 benchmark measured 191.43 cells/second for the 137 input genes.
The conservative matrix projection is 17.04 hours. It includes a 1.35 safety
factor, 3 minutes of fixed overhead for each of 12 runs, and an additional
90 seconds per MC-ranked gene based on the live first-gene timing. The launch
gate allows 64 compute hours and reserves 8 hours for evaluation/recovery.

## Terminal 0 — setup, freeze pilot, benchmark, and deadline gate

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
bash scripts/bootstrap_m4_cpu.sh
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/reports/three-day-pilot/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/reports/three-day-pilot/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

python scripts/build_three_day_neftel_pilot.py \
  --candidate-count 128 \
  --seed 17 \
  --output data/pilot/three_day

python scripts/build_three_day_cross_cohort_pilot.py \
  --per-class 5 \
  --seed 17 \
  --output data/pilot/three_day/cross_cohort

python scripts/benchmark_scgpt.py \
  --config config/model_m4_cpu_three_day_pilot.yaml \
  --output reports/three-day-pilot/cpu/scgpt_benchmark.json

python scripts/project_week3_runtime.py \
  --config config/week3_adit_m4_three_day_pilot_projection.yaml \
  --benchmark reports/three-day-pilot/cpu/scgpt_benchmark.json \
  --output reports/three-day-pilot/cpu/runtime_projection.json

python -c 'import json; p=json.load(open("reports/three-day-pilot/cpu/runtime_projection.json")); assert p["can_start_gpu_matrix"] and p["projected_compute_hours"] < 64; print(p["projected_compute_hours"], "projected hours")'
```

Do not continue if the final assertion fails on the machine actually running
the matrix.

## Terminal 1 — all seeds and all four scGPT arms

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/reports/three-day-pilot/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/reports/three-day-pilot/cache"

caffeinate -dimsu python scripts/run_week3_experiments.py \
  --config config/week3_adit_m4_three_day_pilot.yaml \
  --output reports/three-day-pilot/week3_experiments
```

Rerun the identical command after interruption. Embeddings are reused and gene
ranking resumes from the last completed gene.

## Terminal 2 — progress monitor

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"

while true; do
  clear
  date
  for file in reports/three-day-pilot/week3_experiments/*/checkpoint_status.json; do
    test -f "$file" || continue
    echo "$file"
    jq '{stage,completed_genes,total_genes,completed_ranking_rows}' "$file"
  done
  sleep 60
done
```

## Terminal 3 — cell-state metrics and evidence ablations

Run after Terminal 1 finishes. Terminal 0 already materialized the pilot
Stage 3/4 records.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

python scripts/evaluate_week3_matrix.py \
  --week3-dir reports/three-day-pilot/week3_experiments \
  --splits data/pilot/three_day/patient_splits.json \
  --config config/evaluation.yaml \
  --output reports/three-day-pilot/week3_evaluation

python scripts/run_validator_evidence_ablations.py \
  --records data/pilot/three_day/stage34_records.jsonl \
  --candidates data/pilot/three_day/candidates.jsonl \
  --config config/stage34.yaml \
  --output reports/three-day-pilot/validator_evidence_ablations.json

python scripts/summarize_three_day_pilot.py \
  --week3-dir reports/three-day-pilot/week3_experiments \
  --evaluation-dir reports/three-day-pilot/week3_evaluation \
  --output reports/three-day-pilot/summary
```

This produces cell-level and patient-bootstrap metrics for all 12 completed
runs plus the pLDDT/ESM-1b/delta-delta-G source-removal transitions.

## Terminal 3b — size-matched shuffled-gene control

Run after Terminal 3. The validator-on arms classify with only the
validator-confirmed genes, so they carry a much smaller panel than the
validator-off arm. Without this control the validator difference mixes *which*
genes the validator kept with *how few* it kept.

Each control run is the `validator_off` ablation - GRN on, MC dropout on - on a
seeded random panel of the same size as the confirmed panel, with identical
cells, patients, folds, seeds, and MC passes. Twenty draws are the minimum that
can produce an add-one empirical p-value at or below 0.05.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

caffeinate -dimsu python scripts/run_pilot_size_matched_control.py \
  --config config/week3_adit_m4_three_day_pilot.yaml \
  --draws 20 \
  --seed 20260903 \
  --work-dir data/pilot/three_day/size_matched_control \
  --output reports/three-day-pilot/size_matched_control
```

Each draw runs three seeds and takes roughly 75 seconds on this M4, so twenty
draws finish in well under an hour. Completed draws are skipped on rerun.

## Terminal 4 — pilot TCGA-to-CGGA IDH analysis and significance

This uses 10 patients each from the existing TCGA and CGGA pilot sources, so
its results are feasibility results only. It does not repair the TCGA
barcode/coverage limitation.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

python scripts/run_cross_cohort.py \
  --config config/cross_cohort.yaml \
  --pilot-scope \
  --tcga data/pilot/three_day/cross_cohort/tcga_10patient.h5ad \
  --full-cohort data/pilot/three_day/cross_cohort/neftel9_cgga10.h5ad \
  --verdicts data/pilot/three_day/cross_cohort_verdicts.csv \
  --output reports/three-day-pilot/cross_cohort_pilot

python scripts/run_cross_cohort_significance.py \
  --runs reports/three-day-pilot/cross_cohort_pilot/runs.jsonl \
  --output reports/three-day-pilot/cross_cohort_pilot/significance.json \
  --bootstrap-replicates 2000 \
  --permutation-replicates 10000 \
  --minimum-seeds 3 \
  --seed 20260903
```

## Terminal 5 — compile what is defensible and print the status board

Run last, after Terminals 3, 3b, and 4.

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

python scripts/run_external_validator_metrics.py \
  --output reports/three-day-pilot/external_validator

python scripts/build_paper_results_manifest.py \
  --output reports/three-day-pilot/paper_results.json \
  --week3 reports/three-day-pilot/week3_experiments/manifest.json \
  --cross-cohort reports/three-day-pilot/cross_cohort_pilot/results.json \
  --significance reports/three-day-pilot/cross_cohort_pilot/significance.json \
  --cohort reports/cohort_characteristics_manifest.json \
  --validator reports/stage34/combined_full_candidate_run.json \
  --validator-ablations reports/three-day-pilot/validator_evidence_ablations.json \
  --external-validator reports/three-day-pilot/external_validator/results.json

python scripts/report_paper_task_status.py \
  --run-root reports/three-day-pilot \
  --layout pilot
```

## Results that can be reported

- pilot AC/MES/NPC/OPC macro-F1 and balanced accuracy for each arm and seed;
- patient-bootstrap intervals from the pilot test patients, explicitly noting
  that only two test patients are available;
- pilot validator-on versus validator-off, GRN-on versus GRN-off, and MC-on
  versus MC-off comparisons on identical cells/folds/seeds;
- MC embedding variance and gene-ranking uncertainty;
- 128-gene pilot rankings by state;
- four-gene classification feasibility (4/4 expected outcome pattern);
- descriptive pLDDT, ESM-1b, and delta-delta-G removal transitions;
- exploratory TCGA-pilot-to-CGGA IDH results and corrected significance output;
- the size-matched shuffled-gene control and its add-one empirical p-value,
  which is the only defensible way to read the validator-on comparison here.

## Results that cannot be called full-scale

- full-cohort or genome-wide performance;
- a publication-grade protein validator result until provenance is repaired;
- definitive generalization from only two test patients;
- full TCGA mutation coverage;
- external AC/MES/NPC/OPC transfer to bulk CGGA;
- a paper-grade GRN AUROC from the one-edge holdout;
- a validator-on versus validator-off claim read on its own, without the
  size-matched shuffled-gene control.
