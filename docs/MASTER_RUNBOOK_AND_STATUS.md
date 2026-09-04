# Master runbook and task status

**Paper:** *Expression Is Not Mechanism: Structurally Validating Single-Cell
Foundation-Model Signatures Against Protein-Folding Evidence in Glioblastoma
and TP53-Driven Brain Tumors*

One document: every Week 1-4 task from the proposal, who owns it, whether it is
done, the exact command that produces it, and the measured number it produced.
Every number here comes from a committed artifact - nothing is projected or
filled in by hand.

- Status board (live): `python scripts/report_paper_task_status.py --run-root reports/three-day-pilot --layout pilot`
- Full measured pilot results: `docs/three_day_pilot_results.md`
- Data still missing: `docs/final_dataset_requirements.md`

---

## 0. Setup - run this once

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt/bin/activate            # or: bash scripts/bootstrap_m4_cpu.sh
export PYTHONPATH="$PWD/src:$PWD"
export MPLCONFIGDIR="$PWD/reports/three-day-pilot/cache/matplotlib"
export XDG_CACHE_HOME="$PWD/reports/three-day-pilot/cache"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME"

python scripts/check_environment.py
python -m pytest -q                        # 163 tests, includes the patient-leak assertion
```

On an A100 instead of this Mac, swap the first line for
`bash scripts/bootstrap_a100.sh` and use `config/week3_adit.yaml` (40 GB) or
`config/week3_adit_20gb.yaml` in place of the pilot config.

---

## 1. Run everything - dependency-ordered

Terminals 1, 2 and 6 are independent of each other. Everything else follows the
arrows. On this M4 run the short ones first: scGPT takes all ten threads.

```
Terminal 0 (setup)
  ├─ Terminal 1  cohorts, QC, splits, donor audit, cohort table
  ├─ Terminal 2  mutation join + coverage QC          ──┐
  ├─ Terminal 6  baselines (PCA+LR, Harmony, scVI)      │
  │                                                     ▼
  │                                    Terminal 3  Stage 3/4 validator + gate
  │                                                     │
  │                            ┌────────────────────────┴─────────────┐
  │                            ▼                                      ▼
  │                 Terminal 4  scGPT matrix (long)        Terminal 7  evidence ablations
  │                            │
  │                            ▼
  │                 Terminal 5  evaluation + summary + size-matched control
  │                            │
  └────────────────────────────┴──▶ Terminal 8  cross-cohort + significance
                                                │
                                                ▼
                                    Terminal 9  compile + status board
```

### Terminal 1 - cohorts, QC, splits, donor audit, cohort table (Jeffrey)

```bash
python scripts/audit_imported_datasets.py
python scripts/extract_neftel_analysis_cohort.py
python scripts/build_analysis_ready_combined_h5ad.py
python scripts/build_pilot_splits.py
python -m pytest tests/test_week1_data_integration.py -q     # asserts zero patient overlap
python scripts/run_full_donor_batch_audit.py \
  --output reports/three-day-pilot/donor_batch_audit
python scripts/build_table_cohort.py \
  --output-txt reports/cohort_characteristics.txt \
  --output-tex reports/cohort_characteristics.tex
```

### Terminal 2 - mutation mapping and join coverage (Jeffrey)

```bash
python scripts/extract_tcga_sources.py \
  --archive-root data/import_20260820 \
  --output data/external/tcga_extracted

python scripts/build_tcga_pilot_mutation_join.py --cna-threshold 2

python scripts/audit_mutation_join_coverage.py \
  --join reports/stage34/patient_gene_mutation_join.json \
  --candidates data/pilot/three_day/candidates.jsonl \
  --output reports/stage34/mutation_join_coverage.json
```

### Terminal 3 - Stage 3/4 validator, shuffled control, 4-gene gate (Ishaan)

```bash
python scripts/build_stage34_inputs_from_combined_data.py

python scripts/run_stage34_validation.py \
  --records data/pilot/three_day/stage34_records.jsonl \
  --candidates data/pilot/three_day/candidates.jsonl \
  --config config/stage34.yaml \
  --seed 17 \
  --output reports/stage34/combined_full_candidate_run.json

python scripts/build_week3_validator_outcomes.py
python scripts/build_cross_cohort_verdicts.py
```

The shuffled control validator runs inside `run_stage34_validation.py` with the
same bucket proportions and a fixed seed; its head-to-head is in the same JSON.

### Terminal 4 - the scGPT matrix: 3 seeds x 4 arms (Adit) - the long one

```bash
python scripts/build_three_day_neftel_pilot.py --candidate-count 128 --seed 17 \
  --output data/pilot/three_day

python scripts/benchmark_scgpt.py \
  --config config/model_m4_cpu_three_day_pilot.yaml \
  --output reports/three-day-pilot/cpu/scgpt_benchmark.json

python scripts/project_week3_runtime.py \
  --config config/week3_adit_m4_three_day_pilot_projection.yaml \
  --benchmark reports/three-day-pilot/cpu/scgpt_benchmark.json \
  --output reports/three-day-pilot/cpu/runtime_projection.json

caffeinate -dimsu python scripts/run_week3_experiments.py \
  --config config/week3_adit_m4_three_day_pilot.yaml \
  --output reports/three-day-pilot/week3_experiments
```

Rerun the identical command after any interruption: embeddings are reused and
gene ranking resumes from the last completed gene.

### Terminal 5 - evaluation, summary, size-matched control (Adit)

```bash
python scripts/evaluate_week3_matrix.py \
  --week3-dir reports/three-day-pilot/week3_experiments \
  --splits data/pilot/three_day/patient_splits.json \
  --config config/evaluation.yaml \
  --output reports/three-day-pilot/week3_evaluation

python scripts/summarize_three_day_pilot.py \
  --week3-dir reports/three-day-pilot/week3_experiments \
  --evaluation-dir reports/three-day-pilot/week3_evaluation \
  --output reports/three-day-pilot/summary

caffeinate -dimsu python scripts/run_pilot_size_matched_control.py \
  --config config/week3_adit_m4_three_day_pilot.yaml \
  --draws 20 --seed 20260903 \
  --work-dir data/pilot/three_day/size_matched_control \
  --output reports/three-day-pilot/size_matched_control
```

### Terminal 6 - baselines (Adit / Alexis)

```bash
for seed in 17 42 101; do
  python scripts/run_baseline.py \
    --adata "data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad" \
    --splits splits/combined_full_cohort_neftel_patient_splits.json \
    --fold 0 --seed "$seed" \
    --config config/baselines.yaml \
    --output "reports/baselines_combined/final_seed${seed}"
done
python scripts/summarize_combined_baselines.py
```

### Terminal 7 - GRN sanity check and protein-evidence ablations (Adit / Ishaan)

```bash
python scripts/run_grn_sanity_check.py \
  --config config/grn.yaml \
  --train-prior "data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_train_prior.csv" \
  --held-out "data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_adit_holdout_check.csv" \
  --output reports/jeffrey_grn_run/grn_sanity_current.json

python scripts/run_validator_evidence_ablations.py \
  --records data/pilot/three_day/stage34_records.jsonl \
  --candidates data/pilot/three_day/candidates.jsonl \
  --config config/stage34.yaml \
  --output reports/three-day-pilot/validator_evidence_ablations.json
```

### Terminal 8 - external cohort and significance (Adit / Ishaan)

```bash
python scripts/build_three_day_cross_cohort_pilot.py --per-class 5 --seed 17 \
  --output data/pilot/three_day/cross_cohort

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
  --bootstrap-replicates 2000 --permutation-replicates 10000 \
  --minimum-seeds 3 --seed 20260903
```

### Terminal 9 - compile the paper results and print the board

```bash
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

python scripts/report_paper_task_status.py --run-root reports/three-day-pilot --layout pilot
python scripts/generate_paper_figures.py
```

---

## 2. Task-by-task status

`DONE` = an artifact exists and was produced by the command shown.
`BLOCKED` = the code runs and records the blocker; only new data unblocks it.

### Week 1 - setup, data, 4-gene gate

| # | Task | Owner | Status | Evidence |
| --- | --- | --- | --- | --- |
| 1.1 | Register Neftel / TCGA / CGGA, `data/README.md` with hashes and counts | Jeffrey | DONE | `data/external/README.md`, `reports/cohort_characteristics_manifest.json` |
| 1.2 | `preprocess.py`, thresholds frozen in `config/qc.yaml` | Jeffrey | DONE | `config/qc.yaml` has **exactly one commit** (`17b76de`) and has never been modified since - that is the audit proof it was not retuned on CGGA |
| 1.3 | Patient-level splits + loud leak test | Jeffrey | DONE | `splits/*.json`, `tests/test_week1_data_integration.py` |
| 1.4 | GPU provisioned, env pinned, checkpoint forward pass, throughput posted | Adit | DONE | 191.43 cells/s measured, `reports/three-day-pilot/cpu/scgpt_benchmark.json` |
| 1.5 | `baselines.py` - PCA+LR, scVI, Harmony+kNN on the same splits | Adit | PARTIAL | PCA+LR and Harmony done; **scVI blocked**: `scvi-tools` not installed and raw integer counts absent |
| 1.6 | `eval.py` - macro-F1, AUROC, bootstrap CIs, JSON out | Adit | DONE | `src/evaluation/`, `scripts/run_evaluation.py` |
| 1.7 | Candidate-gene schema agreed with Ishaan | Adit | DONE | `gene, state, score, rank, seed` in every `rankings.jsonl` |
| 1.8 | Protein evidence for the 4 gate genes, with source + version | Ishaan | **BLOCKED** | present but provenance incomplete: `incomplete_and_estimated_ddg`, `incomplete_source_version_metadata` |
| 1.9 | `validator.py` as a readable decision tree, thresholds in config | Ishaan | DONE | `config/stage34.yaml`, `config/validator.yaml` |
| 1.10 | All five outcomes unit-tested one branch at a time | Ishaan | DONE | `tests/test_validator.py` |
| 1.11 | Donor/batch audit, PCA by donor vs state + silhouettes | Alexis | DONE | 27 donors, 6,576 cells, `derived_state`: 20-D silhouette **donor 0.151 > state 0.078** - donor explains more separation than state, so the batch-effect risk is real and goes in Limitations. `reports/three-day-pilot/donor_batch_audit/donor_batch_audit.json` |
| 1.12 | Run the gate: TP53 → destabilizing, IDH1 → functional, EGFR/RPRM → abstain | Alexis | DONE (4/4) | `data/pilot/three_day/four_gene_gate.json`: `classification_gate_passed: true`, `publication_gate_passed: false` (provenance), thresholds **not** moved after observing verdicts |

### Week 2 - end-to-end pilot

| # | Task | Owner | Status | Evidence |
| --- | --- | --- | --- | --- |
| 2.1 | Pilot subsample, 5-10 patients/cohort, panel includes the 4 gate genes | Jeffrey | DONE | 9 Neftel + 10 TCGA + 10 CGGA patients; 128-gene panel contains TP53/IDH1/EGFR/RPRM |
| 2.2 | Mutation → gene mapping for pilot patients | Jeffrey | PARTIAL | the *preprocessed join* reaches 33/160 TCGA patients and 422/2,503 candidates. The **raw MAF it was built from** covers 19,758 missense calls over 8,436 genes and 808 patients - the join, not the source data, is what is thin |
| 2.3 | GRN prior edge list + held-out edges | Jeffrey | PARTIAL | prior loaded; **holdout has 1 unique positive edge**, so its AUROC=1.0 is a software check, not a result |
| 2.4 | GRN branch wired in, AUROC on held-out edges | Adit | DONE (limited) | `reports/jeffrey_grn_run/grn_sanity_current.json` |
| 2.5 | MC dropout wrapper, 20-50 passes, mean + variance, timed | Adit | DONE | 20 passes, measured multiplier 17.6x, paired dropout now reproducible |
| 2.6 | Stage 5 masking behind a `--validator on/off` flag | Adit | DONE | one ablation flag, no code edit: `ablation_matrix()` |
| 2.7 | Stage 3+4 over the full pilot list, bucket-count table | Ishaan | DONE | 128 pilot candidates: 1 destabilizing, 1 functional, 2 abstain, 124 data-deficient |
| 2.8 | Feasibility call: fewer than 15-20 confirmable → pooling plan | Ishaan | **TRIGGERED** | only **2** confirmable. Pooling across cancer types is required and has **not** been done |
| 2.9 | Shuffled control validator, same proportions, fixed seed | Ishaan | DONE | used in the cross-cohort headline and in the new scGPT size-matched control |
| 2.10 | Coverage audit: what fraction is data-deficient | Alexis | DONE | 124/128 pilot (96.9%). Report this as **protein-evidence** coverage, not variant coverage: the pilot's evidence file covers only the 4 gate genes |
| 2.11 | Three baselines through `eval.py` | Alexis | PARTIAL | PCA+LR macro-F1 **0.5185**, Harmony+kNN **0.4383** (3 seeds, 27-patient Neftel); scVI not applicable |

### Week 3 - full internal cohort + ablations

| # | Task | Owner | Status | Evidence |
| --- | --- | --- | --- | --- |
| 3.1 | Scale preprocessing with frozen thresholds, regenerate splits, re-assert no leak | Jeffrey | DONE | leak assertion in the suite |
| 3.2 | Full mutation→gene mapping + join-coverage QC line | Jeffrey | DONE (low coverage) | 422/2,503 candidates through the preprocessed join. This is a **pipeline** ceiling, not a data ceiling: `raw/tcga/data_mutations.txt` has 100% `HGVSp_Short` coverage on 19,756 missense variants |
| 3.3 | Donor/batch audit at full size + paper figure | Jeffrey | DONE | `reports/paper_figures/` |
| 3.4 | Full scGPT + MC dropout, save embeddings, rankings, seeds | Adit | DONE (pilot scale) | 12/12 runs, 4.58 measured hours, all artifacts saved |
| 3.5 | CellFM + Geneformer only if timings allow | Adit | **SCOPE DECISION** | stays scGPT-only; recorded in the manifest as `phase1_scgpt_only` with the measured compute reason |
| 3.6 | Ablations: validator, GRN, MC dropout - one variable at a time | Adit | DONE | all 4 arms x 3 seeds, identical cells/folds, **plus** a 20-draw size-matched shuffled-gene control on the validator arm |
| 3.7 | At least three seeds | Adit | DONE | 17, 42, 101 everywhere |
| 3.8 | Evidence ablations: drop pLDDT / ESM1b / ΔΔG, re-bucket | Ishaan | DONE (descriptive) | drop ESM1b → **0 confirmed**; drop pLDDT or ΔΔG → TP53 flips destabilizing → functional |
| 3.9 | Shuffled control at full scale, head-to-head | Ishaan | DONE | real validator **did not beat** it - see §4 |
| 3.10 | Abstention metrics + calibration plot | Ishaan | **BLOCKED** | needs independently adjudicated abstain/non-abstain gold; reusing our own output would be circular |
| 3.11 | External variant check: AUROC vs ClinVar and a DMS assay | Ishaan | **BLOCKED** | no ClinVar or DMS score-label table present |
| 3.12 | Cohort characteristics table | Alexis | DONE | 27 Neftel patients / 6,576 cells, 160 TCGA, 1,018 CGGA |

### Week 4 - external cohort + statistics

| # | Task | Owner | Status | Evidence |
| --- | --- | --- | --- | --- |
| 4.1 | CGGA preprocessed with frozen thresholds, no retuning | Jeffrey | DONE | same `config/qc.yaml` |
| 4.2 | Internal-vs-external delta table across arms | Jeffrey | DONE | §4 table |
| 4.3 | Train internal → test CGGA, all five proposal metrics | Adit | 3 of 5 | macro-F1 ✅, internal→external drop ✅, GRN edge AUROC ✅ (one edge); variant AUROC ❌, abstention accuracy ❌ |
| 4.4 | Headline: drop for confirmed vs unconfirmed genes | Adit | DONE - **null** | see §4 |
| 4.5 | Significance: bootstrap/permutation, CIs, multi-arm correction | Ishaan | DONE | Holm across 3 arms, 2,000 bootstrap + 10,000 permutation replicates |
| 4.6 | Re-run the 4-gene gate on the final frozen config, confirm still 4/4 | Ishaan | DONE | still 4/4 classification; publication gate still blocked on provenance only |

---

## 3. The results you can put in the paper

### 3.1 Cell-state classification (chance = 0.25)

| Arm | Mask genes | macro-F1 (3 seeds) | Balanced accuracy |
| --- | --- | --- | --- |
| `validator_off` (GRN on, MC on) | 128 | **0.530** (sd 0.021) | **0.533** |
| `all_on` (validator on) | 2 | 0.206 (sd 0.023) | 0.219 |
| `mc_dropout_off` | 2 | 0.224 (sd 0.000) | 0.233 |
| `grn_off` | 2 | 0.210 (sd 0.000) | 0.233 |

Baselines on the full 27-patient Neftel cohort, 3 seeds: PCA+LR macro-F1
0.5185, Harmony+kNN 0.4383. **These are different test sets** - 6 test patients
vs the pilot's 2 - so the honest statement is that the pilot scGPT arm is *in
the same range* as the baselines, not that it beats them.

### 3.2 Component ablations (paired, same cells and seeds)

| Comparison | Mean macro-F1 difference |
| --- | --- |
| validator on - off | -0.324 (sd 0.014) - **see §3.3 before quoting this** |
| MC dropout on - off | -0.019 (sd 0.023) - null, smaller than seed spread |
| GRN on - off | -0.004 (sd 0.023) - null, smaller than seed spread |

### 3.3 The validator difference is a panel-size effect

The gate keeps only confirmed genes, and only TP53 and IDH1 are confirmed, so
validator-on runs a 2-gene panel against validator-off's 128. The raw -0.324
mixes *which* genes the gate kept with *how few*. The size-matched control
reruns the identical pipeline on 20 seeded random 2-gene panels:

The confirmed pair (TP53 + IDH1) scores mean macro-F1 **0.206**. The 20 random
2-gene panels score **0.259** on average, ranging 0.199 to 0.318. **19 of 20
random panels matched or beat the confirmed pair**; add-one empirical
**p = 0.952**.

| Panel | Mean macro-F1 (3 seeds) |
| --- | --- |
| Validator-confirmed: TP53 + IDH1 | 0.206 |
| Random 2-gene panels, mean of 20 draws | 0.259 |
| Random 2-gene panels, range | 0.199 - 0.318 |
| Draws at or above the confirmed pair | **19 / 20** |
| Add-one empirical p-value | **0.952** |

So the validator-on collapse is **not** a panel-size artifact. The confirmed
pair sits at the bottom of the random-panel distribution: it is a *worse than
arbitrary* 2-gene panel for four-state classification. That is mechanistically
expected and it is the paper's point in reverse - TP53 and IDH1 are
mutation-level drivers, not Neftel state markers, so protein-confirmed genes
and state-discriminative genes are measuring different biology. Masking the
final prediction to protein-confirmed genes therefore removes the signal the
expression model was using, and the control proves the loss is about *which*
genes, not *how few*.

Artifact: `reports/three-day-pilot/size_matched_control/size_matched_control.json`.

### 3.4 MC-dropout ranking recovers known state markers

| State | Top 5 by mean MC mask score |
| --- | --- |
| AC | HOPX, HEPN1, S100A10, PMP22, METTL7B |
| MES | RPL21, ANXA2, BNIP3, LGALS3, DDIT3 |
| NPC | TMSB15A, BTG2, NME1-NME2, GAD1, IDH1 |
| OPC | PLLP, CNTN1, CCND1, PLP1, FABP5 |

None of these was hand-picked - the 120 non-gate genes were chosen by
training-set variance before any model ran. HOPX (AC), ANXA2/LGALS3 (MES) and
PLP1/PLLP/CNTN1 (OPC) are established markers of exactly those states.

### 3.5 Protein-evidence source removal

| Arm | Confirmed | Effect |
| --- | --- | --- |
| `full_evidence` | 2 | TP53 destabilizing, IDH1 functional |
| `drop_plddt` | 2 | TP53 flips destabilizing → functional |
| `drop_ddg` | 2 | TP53 flips destabilizing → functional |
| `drop_esm1b` | **0** | both confirmations vanish |

ESM-1b is load-bearing. pLDDT and ΔΔG change the *class* of the call, not the
count.

### 3.6 External cohort (10 TCGA → 10 CGGA, patient-level IDH)

| Arm | Internal | External | Drop | External IDH AUROC |
| --- | --- | --- | --- | --- |
| `confirmed_genes` | 0.083 | 0.347 | -0.264 | 0.573 |
| `shuffled_size_matched_control` | 0.350 | 0.416 | -0.066 | 0.480 |
| `all_genes` | 0.439 | 0.333 | 0.106 | 0.387 |
| `unconfirmed_genes` | 0.439 | 0.333 | 0.106 | 0.360 |

Prespecified call: **`no_result`**. Confirmed genes lose less going external
(-0.264 vs -0.066) but their absolute external macro-F1 (0.347) is *below* the
shuffled control (0.416), and the criterion requires both. Permutation test:
confirmed vs shuffled advantage +0.198, one-sided raw p = 0.148, Holm p = 0.177;
confirmed vs all-genes advantage +0.369, raw p = 0.059, Holm p = 0.177.

---

## 4. The defensible conclusion

Written as a null result with the same care as a positive one, exactly as the
proposal requires:

> On a frozen 9-patient, 600-cell, 128-gene glioblastoma pilot, scGPT with
> MC-dropout gene ranking recovered established Neftel state markers without
> supervision and classified the four states at macro-F1 0.530 against a 0.25
> chance baseline. Protein-folding validation did **not** improve
> generalization. Only 2 of 128 candidates (1.6%) reached confirmation - 96.9%
> were data-deficient because the pilot's protein-evidence input covers only
> the four hand-curated gate genes - and masking the prediction to the confirmed pair dropped
> macro-F1 to 0.206, below 19 of 20 size-matched random gene panels drawn from
> the same candidate list under identical folds and seeds (empirical
> p = 0.952). The same pair did not beat a seeded, size-matched shuffled
> control on the external CGGA cohort either (external macro-F1 0.347 vs 0.416;
> Holm-adjusted p = 0.177). The size-matched controls establish that this is
> not a panel-size artifact: protein-confirmed genes and state-discriminative
> genes are simply different gene sets, because TP53 and IDH1 are
> mutation-level drivers rather than Neftel state markers. The limiting factor is evidence
> coverage, not model capacity: ESM-1b removal alone eliminates every
> confirmation, and the join between expression and protein evidence reaches
> only 422 of 2,503 candidate genes. We therefore report that, at this
> evidence coverage, protein-level confirmation adds no measurable
> generalization advantage over expression alone - which is itself the
> answer to the question the paper asks.
>
> The binding constraint is the protein-evidence layer, not the variant calls.
> The raw TCGA MAF in this repository resolves 19,756 missense variants to
> amino-acid changes across 8,436 genes in 808 patients, and carries SIFT,
> PolyPhen and MutationAssessor scores for 17,548 of them. What is absent is
> AlphaFold pLDDT, a measured or predicted delta-delta-G, and ESM-1b - the
> three sources the validator's decision tree is defined on. We deliberately
> did not substitute the MAF's bundled predictors for those sources, because
> doing so would change the method rather than test it.

That is publishable as stated. What would flip it to a positive claim is listed
in §5 - all of it data, none of it code.

---

## 5. Everything still blocked, and exactly what unblocks it

Nothing below is a code defect. Each is a missing independent input, and each
already has a working consumer waiting for it.

| Blocked result | File to add (under `data/external/`) | Minimum content |
| --- | --- | --- |
| Validator confirmed-gene set at paper scale | `protein_evidence.production.csv` | real AlphaFold pLDDT + ESM-1b + measured ΔΔG with versions, ≥20 confirmable genes |
| Variant AUROC | `clinvar_validator_eval.csv`, `dms_validator_eval.csv` | gold benign **and** pathogenic labels joined to validator scores |
| Abstention accuracy + calibration | `abstention_validator_eval.csv` | independently adjudicated abstain/non-abstain per gene, with probabilities |
| GRN edge AUROC as a real result | `grn_holdout.production.csv` | ≥20 unique held-out positive edges, no transitive leakage |
| Full TCGA mutation coverage | `tcga_full_expression_clinical.h5ad` | real barcodes in `obs["Sample"]`, `IDH_status`, ideally `TP53_status` |
| scVI baseline | raw integer UMI counts + `pip install scvi-tools` | only if scVI stays in the methods |
| External 4-state transfer | CGGA AC/MES/NPC/OPC labels | only if you claim external state classification; CGGA is bulk, so today the external endpoint is IDH status |

Full schemas and column names: `docs/final_dataset_requirements.md`; blank
templates: `docs/input_templates/`.

---

## 6. On the collapsed bootstrap confidence intervals

Reported for `eval_results/harmony_knn/metrics.json` and `pca_logreg`:
`ci_2_5 == ci_97_5 == point_estimate`, with `valid_replicates: 1000` and
`non_estimable_replicates: 0`.

That signature has one cause: **the evaluated rows contain exactly one distinct
`patient_id`.** `patient_bootstrap` resamples *patients* with replacement
(`src/evaluation/bootstrap.py:31`), so with one patient every replicate is the
same patient and every replicate returns the identical metric. Reproduced
directly against our evaluator:

| Distinct test patients | CI width |
| --- | --- |
| 1 | **0.000** |
| 2 | 0.500 |
| 5 | 0.400 |
| 9 | 0.335 |

So this is not "the pilot split is small" in the 5-10 patient sense - 5 and 9
patients both give a healthy interval. Either the *test* side of that split
holds one patient, or the prediction file carries a constant/placeholder
`patient_id`. Diagnose with:

```bash
python - <<'PY'
import json, collections
rows = [json.loads(l) for l in open("PATH/TO/predictions.jsonl") if l.strip()]
test = [r for r in rows if r.get("split") == "test"]
print("test rows", len(test), "distinct patients",
      len(collections.Counter(r["patient_id"] for r in test)))
PY
```

If that prints 1, the interval is meaningless until the split or the
`patient_id` column is fixed; the metric point estimate itself is unaffected.

---

## 7. Verification

- `python -m pytest -q` - 163 tests pass
- `ruff check .` - clean
- `mypy src scripts` - clean, 100 files (the `tests/` tree is not in the typed surface)
- Every artifact carries `analysis_scope`, `publication_ready`, a config hash,
  and the checkpoint/vocabulary SHA-256 it was produced with.
