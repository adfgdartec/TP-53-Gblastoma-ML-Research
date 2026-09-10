# A100 / JupyterHub: full Neftel run, Week 3 + Week 4, end to end

Every command is copy-pasteable from the repo root. Numbers are measured or
marked as derived. Read §2 before booking GPU time — two gates decide whether
the run is worth starting.

---

## 1. What "training on Neftel" means in this repo

**scGPT is never fine-tuned.** There is no `backward()`, no optimizer, and no
`.train()` call anywhere in `src/models/`. The pancancer checkpoint is frozen
and used for inference and MC-dropout gene ranking only. If anyone on the team
expects a fine-tuned scGPT, the paper must not claim one.

Two things genuinely train, both on **training patients only** (15 of 27):

| what trains | where | command |
|---|---|---|
| Linear probe on frozen scGPT embeddings — `LogisticRegression(max_iter=2000, class_weight="balanced")`, `src/models/scgpt_internal.py:439` | inside every scGPT run | none; runs automatically inside `run_week3_experiments.py` |
| Conventional baselines — `pca_logreg`, `scvi_probe` (scVI, 100 epochs), `harmony_knn` | `src/baselines/` | `scripts/run_baseline.py`, §5 step 8 |

So "run the training on Neftel" = run the scGPT matrix (the probe trains inside
it) and run the three baselines. Both are in §5.

### The cohort you are training on

`data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad`

- **6,576 cells, 27 patients, 17,268 genes**
- Split `splits/combined_full_cohort_neftel_patient_splits.json`: **15 train / 6 validation / 6 test**, patient-level, no leakage
- States are **imbalanced**: NPC 1,986 · AC 1,929 · MES 1,614 · OPC 1,047. That
  is why every metric is macro-F1 and balanced accuracy, not accuracy.
- Candidate universe is 2,503 genes, of which **1,566** survive the intersection
  with the H5AD and the scGPT vocabulary. 1,566 is the real ranking workload.

---

## 2. Two gates — read before booking the GPU

### Gate 1 — 9 of the 12 runs will block, and a GPU cannot fix it

`data/pilot/week3_validator_outcomes.jsonl` currently holds **zero confirmed
genes** (2,454 `abstain`, 49 `data_deficient`). `config/week3_adit.yaml` sets
`minimum_confirmed_genes: 20`. So the three validator-ON arms — `all_on`,
`grn_off`, `mc_dropout_off` — raise:

```
validator-on ablation is evidence-blocked: retained 0 confirmed candidate genes
but requires at least 20
```

**Today's A100 run produces 3 completed `validator_off` runs and 9 explicitly
blocked runs.** That is the designed, honest behaviour, not a crash. What
unblocks it is one file — `protein_evidence.production.csv` with pLDDT, ESM1b
and ΔΔG per gene (§6). No amount of GPU time creates it.

Run the GPU job anyway if you want the full-cohort `validator_off` numbers,
which is the paper's expression-only headline. Just do not expect 12/12.

### Gate 2 — the full panel is roughly a fortnight of A100 time

The ranking cost is per gene, per seed. Derived from the measured per-gene cost
(**≈4.05 GPU-min/gene/seed**; confirm it against §5 step 4's projection before
committing):

| candidate panel | genes ranked | `validator_off` GPU-hours (3 seeds) | on 1 A100 | on 3 A100s |
|---|---|---|---|---|
| full eligible universe | 1,566 | ~317 | ~13 days | ~4.4 days |
| **300, variance-screened** | 300 | **~61** | ~2.5 days | **~20 h** |
| 128, variance-screened | 128 | ~26 | ~26 h | ~9 h |

The nine validator-ON arms add ~20 h *if* evidence arrives (they rank only
confirmed genes, at most 49).

**Do not shrink the panel with `candidate_limit` on the universe file.** That
file is stored alphabetically, so `candidate_limit: 300` keeps genes A2M
through roughly C — scientifically indefensible. Use the screen instead:

```bash
python scripts/build_internal_candidate_panel.py \
  --output data/pilot/internal_candidate_panel_300.jsonl \
  --panel-size 300
```

It keeps the four gate genes and the four state positive controls, then fills by
descending **training-patient** variance — the same rule the M4 pilot used, so
the full-cohort run stays directly comparable to it.

The 300-gene panel is already built and committed at
`data/pilot/internal_candidate_panel_300.jsonl`: 8 prespecified genes plus 292
screened on the 3,791 training cells of the 15 training patients. Its top
entries are recognisable state markers picked by variance alone (LGALS3,
SPARCL1, ANXA2, MT2A, FABP5, ANXA1, MT3), and it shares **240 of 300** genes
with the M4 pilot's 300-gene panel, which was screened on only 5 patients —
a useful independent check that the screen is stable.

To use it, point the config at it:

```bash
sed -e 's#^candidate_genes_path: .*#candidate_genes_path: data/pilot/internal_candidate_panel_300.jsonl#' \
    -e 's#^estimated_rank_genes: .*#estimated_rank_genes: 300#' \
    config/week3_adit.yaml > config/week3_adit_panel300.yaml
```

then pass `--week3-config config/week3_adit_panel300.yaml` in step 5 and
`--config config/week3_adit_panel300.yaml` in step 4.

---

## 3. Rehearse on CPU first — 10 minutes that protect 3 days of GPU

```bash
python scripts/simulate_week3_environment.py --output data/simulation/week3
python -m pytest tests/test_week3_simulation.py -q
```

This builds a small real-data-derived environment and exercises the failure
paths — resume after interruption, fingerprint mismatch, evidence blocking —
without a GPU. Do this before you touch the allocation.

---

## 4. Upload to JupyterHub

Preserve repository-relative paths. You need:

```
the repository (git clone or upload)
data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad
data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_train_prior.csv
data/import_20260820/TP53 Dataset(preprocessed)/raw/tcga/data_mutations.txt
splits/combined_full_cohort_neftel_patient_splits.json
artifacts/models/scGPT_pancancer/{best_model.pt,vocab.json,args.json}
data/pilot/internal_candidate_universe.jsonl
```

`scripts/build_a100_asset_bundle.py` packages these if you would rather ship one
archive.

---

## 5. The run — step by step

### Step 0 · environment (once per allocation)

```bash
cd /path/to/TP-53-Gblastoma-ML-Research
export GBM_A100_SCRATCH=/mnt/localssd/gbm-a100-scratch      # must be OUTSIDE the repo
export GBM_PERSISTENT_OUTPUT_DIR=/mnt/persistent/gbm-results
export PYTHON_BIN=python3.11
bash scripts/bootstrap_a100.sh
source "$GBM_A100_SCRATCH/venv-a100/bin/activate"
export PYTHONPATH="$PWD/src:."
export HF_HOME="$GBM_A100_SCRATCH/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
nvidia-smi
```

The bootstrap pins torch 2.3.0 (cu121), torchtext 0.18.0 and scGPT 0.2.4 in an
isolated venv. `GBM_A100_SCRATCH` inside the repo is refused on purpose.

### Step 1 · static checks

```bash
python -m pytest -q
python -m ruff check src scripts tests
python -m mypy src scripts
```

### Step 2 · fail-closed preflight

```bash
python scripts/a100_preflight.py \
  --config config/model_a100_local.yaml \
  --scratch "$GBM_A100_SCRATCH" \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/preflight.json"
```

Use `config/model_a100_20gb.yaml` on a 20 GB partition. This verifies CUDA, the
checkpoint hashes, the vocabulary, the split file and scratch placement before
anything expensive starts.

### Step 3 · measured throughput

```bash
python scripts/benchmark_scgpt.py \
  --config config/model_a100_local.yaml \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/scgpt_benchmark.json"
```

### Step 4 · runtime projection — the go/no-go

```bash
python scripts/project_week3_runtime.py \
  --config config/week3_adit.yaml \
  --benchmark "$GBM_PERSISTENT_OUTPUT_DIR/scgpt_benchmark.json" \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/runtime_projection.json"
```

Read `raw_projected_compute_hours` and `status`. **This replaces the derived
table in §2 with a measured one.** If it exceeds your allocation, build a
screened panel (§2) and point `candidate_genes_path` at it before step 5.

Then put the measured benchmark where the matrix config expects it, or the run
records "Week 2 measured scGPT timing is unavailable" and loses the compute
provenance in its manifest:

```bash
mkdir -p results/compute
cp "$GBM_PERSISTENT_OUTPUT_DIR/scgpt_benchmark.json" results/compute/current_scgpt_benchmark.json
```

(`week2_timing_path` in `config/week3_adit.yaml` points at that path.)

### Step 5 · the scGPT matrix

One GPU, everything, resumable:

```bash
python scripts/run_a100_week3.py \
  --config config/model_a100_local.yaml \
  --scratch "$GBM_A100_SCRATCH" \
  --results "$GBM_PERSISTENT_OUTPUT_DIR" \
  --session-id adit-week3-a100 \
  --run-week3 \
  --week3-config config/week3_adit.yaml \
  --week3-output "$GBM_PERSISTENT_OUTPUT_DIR/adit-week3-a100/experiments"
```

**Rerun exactly that command after any interruption.** Every gene is appended to
`ranking_checkpoint.jsonl` with an `fsync`, and the resume fingerprint pins the
seed, fold, checkpoint, vocabulary, gene set and ablation — it refuses to resume
across a config change rather than silently mixing results.

Three GPUs, one seed each — the seeds are independent, so this is a clean 3×:

```bash
# One per GPU. Distinct --session-id, SAME --week3-output.
CUDA_VISIBLE_DEVICES=0 python scripts/run_a100_week3.py ... \
  --session-id adit-week3-seed17  --week3-seed 17
CUDA_VISIBLE_DEVICES=1 python scripts/run_a100_week3.py ... \
  --session-id adit-week3-seed42  --week3-seed 42
CUDA_VISIBLE_DEVICES=2 python scripts/run_a100_week3.py ... \
  --session-id adit-week3-seed101 --week3-seed 101
```

Give each worker its own `--session-id` so they do not race on session files;
they still share `--week3-output` so the manifest and evaluation see all 12.

Writing all three into one `--week3-output` is safe: `run_matrix` accumulates
across invocations keyed on `config_hash`, and JSON writes use process-unique
temporary names. (Both were fixed on 2026-09-04; on an older checkout the
manifest would report only the last worker's runs.)

To run just the cheap arms while evidence is still missing, add
`--week3-ablation validator_off`.

### Step 6 · evaluation and summary

```bash
python scripts/evaluate_week3_matrix.py \
  --week3-dir "$GBM_PERSISTENT_OUTPUT_DIR/adit-week3-a100/experiments" \
  --splits splits/combined_full_cohort_neftel_patient_splits.json \
  --config config/evaluation.yaml \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/week3_evaluation"
```

Bootstrap CIs are patient-clustered, 1,000 replicates. **A CI of width 0 means
one distinct `patient_id` reached the evaluator** — that is Kiran's
`harmony_knn` finding, and it is a split-composition symptom, not a bug.

### Step 7 · everything else in Week 3 + Week 4, one resumable driver

```bash
python scripts/run_remaining_paper_pipeline.py \
  --compute-device cuda \
  --gpu-memory-gb 40 \
  --skip-compute \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/paper-pipeline" \
  --hours 72
```

15 stages, each logged and restartable: cohort characteristics · donor/batch
audit · TCGA source extraction · mutation join · join coverage · Stage 3/4
validator · Week 3 validator outcomes · validator evidence ablations · validator
coverage · (scGPT matrix) · Week 3 evaluation · cross-cohort verdicts ·
cross-cohort · cross-cohort significance · paper results manifest.

`--skip-compute` because step 5 already ran the matrix. Drop it to let the
pipeline run the matrix too. Add the external inputs when you have them:

```bash
  --protein-evidence data/external/protein_evidence.production.csv \
  --clinvar         data/external/clinvar_validator_eval.csv \
  --dms             data/external/dms_validator_eval.csv \
  --abstention-gold data/external/abstention_validator_eval.csv
```

This stage rebuilds the validator outcomes from the raw TCGA MAF, so supplying
`--protein-evidence` here is what turns the 9 blocked runs into runnable ones.

### Step 8 · baselines (the other thing that trains)

```bash
for METHOD in pca_logreg harmony_knn scvi_probe; do
  for SEED in 17 42 101; do
    python scripts/run_baseline.py \
      --method "$METHOD" \
      --adata "data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad" \
      --splits splits/combined_full_cohort_neftel_patient_splits.json \
      --fold 0 --seed "$SEED" \
      --config config/baselines_pilot.yaml \
      --output "$GBM_PERSISTENT_OUTPUT_DIR/baselines/${METHOD}_seed${SEED}"
  done
done
```

**Use `config/baselines_pilot.yaml`, not `config/baselines.yaml`.** The name is
misleading: `baselines_pilot.yaml` is the config for the *real* Neftel H5AD
(`patient_id_key: Sample`, `state_key: derived_state`, `batch_key: CrossSection`),
while `baselines.yaml` targets the synthetic NPZ column names
(`patient_id`/`state`) and fails on this cohort with
`H5AD obs must contain columns: ['patient_id', 'state']`.

`scvi_probe` needs raw integer counts in `layers["counts"]`; the cohort H5AD has
that layer, so all three baselines run. `pca_logreg` selects `C` from
`[0.1, 1.0, 10.0]` on **validation** cells only, then refits on training
patients.

### Step 9 · figures, status board, results table

```bash
python scripts/generate_paper_figures.py --output "$GBM_PERSISTENT_OUTPUT_DIR/paper_figures"
python scripts/report_paper_task_status.py --run-root "$GBM_PERSISTENT_OUTPUT_DIR" --layout full
python scripts/dump_all_results_table.py \
  --root "$GBM_PERSISTENT_OUTPUT_DIR" \
  --compare-root reports/three-day-pilot \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/ALL_RESULTS.txt"
python scripts/audit_execution_readiness.py \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/execution_readiness.json"
```

`--compare-root reports/three-day-pilot` puts the M4 pilot beside the
full-cohort run in TABLE 20, which is the pilot-to-full-scale check reviewers
will ask for.

### Step 10 · get it off the machine

```bash
tar -czf gbm-a100-results.tgz -C "$(dirname "$GBM_PERSISTENT_OUTPUT_DIR")" "$(basename "$GBM_PERSISTENT_OUTPUT_DIR")"
```

Bring back the whole tree — JSON artifacts, their `.txt` companions, logs and
`ALL_RESULTS.txt`. Do not bring back only the summary; the per-run records are
what make the results auditable.

---

## 6. Task-by-task: Week 3 and Week 4

Status is as of 2026-09-04 at pilot scale. "A100 changes it" says whether GPU
time moves the status.

### Week 3

| # | Task | Owner | Now | A100 changes it | Command |
|---|---|---|---|---|---|
| 3.1 | Scale preprocessing, regenerate splits, no leak | Jeffrey | DONE | no | leak assertion in the suite |
| 3.2 | Mutation→gene mapping + join coverage | Jeffrey | DONE (low coverage) | no | step 7 `mutation_join`, `mutation_join_coverage` |
| 3.3 | Donor/batch audit at full size + figure | Jeffrey | DONE | no | step 7 `donor_batch_audit`, step 9 figures |
| 3.4 | Full scGPT + MC dropout; save embeddings, rankings, seeds | **Adit** | pilot scale | **YES — this is the run** | step 5 |
| 3.5 | CellFM + Geneformer if timings allow | Adit | scope decision | no | stays `phase1_scgpt_only`; no adapters configured |
| 3.6 | Ablations, one variable at a time | **Adit** | pilot scale | **YES for 3 of 12** | step 5; 9 arms stay evidence-blocked |
| 3.7 | At least three seeds | Adit | DONE | carries over | 17, 42, 101 everywhere |
| 3.8 | Evidence ablations: drop pLDDT / ESM1b / ΔΔG | Ishaan | DONE (descriptive) | no | step 7 `validator_evidence_ablations` |
| 3.9 | Shuffled control, head-to-head | Ishaan | DONE — null | no | `scripts/run_pilot_size_matched_control.py` |
| 3.10 | Abstention metrics + calibration | Ishaan | **BLOCKED** | **no** | needs `abstention_validator_eval.csv` |
| 3.11 | Variant AUROC vs ClinVar and a DMS assay | Ishaan | **BLOCKED** | **no** | needs `clinvar_validator_eval.csv` **and** `dms_validator_eval.csv` |
| 3.12 | Cohort characteristics table | Alexis | DONE | no | step 7 `cohort_characteristics` |

### Week 4

| # | Task | Owner | Now | A100 changes it | Command |
|---|---|---|---|---|---|
| 4.1 | CGGA preprocessed, frozen thresholds | Jeffrey | DONE | no | same `config/qc.yaml` |
| 4.2 | Internal-vs-external delta table | Jeffrey | DONE | refreshes it | step 7 `cross_cohort` |
| 4.3 | Train internal → test CGGA, five metrics | **Adit** | **3 of 5** | no | macro-F1 ✅ drop ✅ GRN edge AUROC ✅ (one edge); variant AUROC ❌ abstention ❌ |
| 4.4 | Headline: drop for confirmed vs unconfirmed | Adit | DONE — **null** | only if evidence arrives | step 7 `cross_cohort` |
| 4.5 | Significance: bootstrap/permutation, Holm | Ishaan | DONE | refreshes it | step 7 `cross_cohort_significance` |
| 4.6 | Re-run the 4-gene gate on the final config | Ishaan | DONE — 4/4 | no | `four_gene_gate.json` |

**The A100 moves exactly three cells in these tables** (3.4, 3.6, and the scale
behind 3.7). Everything still blocked is blocked on data files, not compute.

---

## 7. The five files that unblock everything else

All five templates exist in `docs/input_templates/` with **headers and zero
rows**. That is the complete list of what the project is missing.

| file | unblocks | must contain |
|---|---|---|
| `protein_evidence.production.csv` | 9 validator-ON runs (3.4, 3.6), 4.4, `validator_confirmed_gene_set`, `protein_evidence_ablations` | one preselected variant per gene: `gene`, `protein_accession`, `plddt_score` (AlphaFold), `esm1b_score`, `delta_delta_g`, plus source/version columns. **≥20 confirmed genes** to clear `minimum_confirmed_genes`. |
| `clinvar_validator_eval.csv` | 3.11, `variant_auroc` | `variant_id, gene, mutation, gold_label, model_score, predicted_outcome` |
| `dms_validator_eval.csv` | 3.11 (both are required) | same columns, from a deep-mutational-scanning assay |
| `abstention_validator_eval.csv` | 3.10, `abstention_accuracy_and_calibration` | `candidate_id, patient_id, gene, mutation, alteration_type, gold_abstain, predicted_abstain, abstention_probability` — independently adjudicated, **not** our own output |
| `grn_holdout.production.csv` | a real `grn_edge_auroc` | `source_tf, target_gene, mor, confidence, provenance_db, pubmed_id`. The current prior is 13 hand-curated edges with **one** unique holdout edge — not a publishable AUROC. |

Fill a template, drop it in `data/external/`, and pass it to step 7. The
validator is deliberately fail-closed: it will not invent a confirmed gene, and
`run_external_validator_metrics.py` refuses to score against our own outputs
because that would be circular.

---

## 8. Feeding the results into the paper

Once step 9 has written `ALL_RESULTS.txt`, each paper section has one
authoritative source. Never retype a number — cite the table.

| paper section | source | note |
|---|---|---|
| Methods · cohort | TABLE 17 + `cohort_characteristics/manifest.json` | 27 patients / 6,576 cells / 15-6-6 split |
| Methods · model | §1 above | say **frozen** scGPT + linear probe; do not write "fine-tuned" |
| Results · cell-state classification | TABLE 1, TABLE 4 | quote macro-F1 **with** the patient-clustered CI and the 0.25 chance line |
| Results · per-state behaviour | TABLE 2, TABLE 3 | confusion matrices show which states collapse |
| Results · component ablations | TABLE 5 | paired, same cells and seeds; report per-seed differences, not just the mean |
| Results · **the validator finding** | TABLE 4 + TABLE 7 + TABLE 8 | the raw gap is confounded by panel size. Quote it **only** beside the size-matched control (p = 0.952 at pilot scale). |
| Results · gene ranking | TABLE 6 | MC-dropout ranking recovered HOPX, ANXA2/LGALS3, PLP1/PLLP/CNTN1 with no hand-picking |
| Results · evidence coverage | TABLE 10 | the honest headline: 2 of 128 candidates carried protein evidence at pilot scale |
| Results · evidence ablations | TABLE 12 | drop ESM1b → 0 confirmed; drop pLDDT or ΔΔG → TP53 flips |
| Results · external cohort | TABLE 13, TABLE 14, TABLE 16 | endpoint is **patient-level IDH**, not four-state — say so |
| Results · statistics | TABLE 15 | Holm across 3 arms, 2,000 bootstrap + 10,000 permutation |
| Results · reproducibility | TABLE 20 | two independent executions, identical to the last decimal |
| Limitations | TABLE 19 + §7 | list the four `non_estimable` requirements by name and what each needs |
| Figures | `paper_figures/` | generated only from machine-recorded artifacts |

**Three sentences the paper must contain**, because the artifacts say so and a
reviewer will find them otherwise:

1. scGPT was used frozen; only a linear probe and the conventional baselines
   were trained.
2. The validator-versus-no-validator difference is reported beside a
   size-matched shuffled-gene control, because the two arms do not use the same
   number of genes.
3. Protein evidence covered a small minority of candidates, so the
   validator-confirmed panel is an evidence-coverage result, not a claim that
   structural filtering harms classification.
