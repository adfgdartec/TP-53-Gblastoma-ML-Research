# Final dataset gate for the paper runs

Audit date: 2026-09-03. This is the authoritative dataset-side launch gate for
the commands in `docs/separate_terminal_commands.md`.

## Bottom line

The checked-in code and the core Neftel/scGPT assets can start the internal
scGPT matrix now. The exact paper result matrix is **not dataset-complete**.
Running every command with only the current files will correctly produce
`completed_with_blockers`, not paper-ready validator and cross-cohort results.

Do not replace missing inputs with synthetic examples, inferred labels, or old
reports. Put the independent inputs at the exact paths below and use the final
commands in the terminal runbook.

## Present and validated

- Neftel: 6,576 cells, 17,268 genes, 27 patients; AC=1,929, MES=1,614,
  NPC=1,986, OPC=1,047.
- Frozen Neftel patient split: 15 train, 6 validation, 6 test, with no patient
  overlap.
- scGPT checkpoint, vocabulary, and model arguments are present. The
  checkpoint vocabulary covers 1,566 of the 2,503 frozen candidate genes;
  937 candidates cannot be directly masked by this checkpoint.
- CGGA: 1,018 rebuilt bulk samples; 966 have IDH labels (531 mutant, 435 WT)
  and 52 have no usable IDH label.
- TCGA mutation MAF, CNA matrix, and clinical-sample table are present.
- Current mutation/CNA join: 5,792 calls across 4,493 genes, but only 33 of the
  160 pilot TCGA IDs have any joined call. Only 422/2,503 candidate genes
  (16.86%) have any call.
- GRN train and holdout files are present, but the holdout contains only one
  unique positive edge (`TP53 -> RPRM`). The whole prior is 13 hand-curated
  edges; it is not a DoRothEA/TRRUST pull.

### What the raw TCGA MAF already contains (audited 2026-09-03)

`raw/tcga/data_mutations.txt` is 126 MB, 30,729 variants, 237 columns. Do not
describe the variant layer as missing - it is not:

| Field | Coverage |
| --- | --- |
| `Hugo_Symbol` | 30,729 (100%) |
| Missense variants | 19,758 |
| `HGVSp_Short` - the real amino-acid change | 19,756 of 19,758 missense (100%) |
| SIFT **and** PolyPhen **and** MutationAssessor scores | 17,548 variants, 8,436 genes, 808 patients |
| `SWISSPROT` / UniProt accession (the AlphaFold lookup key) | 17,263 |
| `data_cna.txt` | 24,775 genes x ~1,000 patients |

Two consequences:

1. Any statement that candidate variants "are not resolved to amino-acid
   changes" is false at the source. It is true only of the *preprocessed join*,
   whose 422/2,503 candidate coverage is a pipeline ceiling.
2. `clinvar_type` in this MAF is a variant **type** code (`M`/`D`/`S`/`I`),
   populated on 547 rows, and carries **no** pathogenicity classification. It
   cannot serve as the ClinVar gold labels for the variant AUROC.

The real reason the join is thin is item 1 below: the TCGA *expression* file
carries sequential placeholder barcodes, so only 21 of its 160 IDs match the
MAF. The gap is on the expression side, not the mutation side.

## Required additions

### 1. Full, real TCGA expression and matching patient identifiers

Place:

```text
data/external/tcga_full_expression_clinical.h5ad
```

Required contents:

- observations are real TCGA samples/patients, not sequential placeholder IDs;
- `obs["Sample"]` contains the original TCGA barcode and maps to the first 12
  characters used by `data_mutations.txt` and `data_cna.txt`;
- `obs["IDH_status"]` is one of `WT`, `Wildtype`, or `Mutant` where known;
- `obs["TP53_status"]` is supplied if the Methods sentence claiming per-patient
  TP53 labels is retained;
- `var_names` are unique HGNC gene symbols matching the MAF/CNA gene symbols;
- `X` is a finite patient-by-gene expression matrix;
- the file includes all TCGA patients claimed in the paper.

The current `tcga_pilot_subsample.h5ad` is 160 x 2,503 and has sequential IDs
`TCGA-06-0001` through `TCGA-06-0160`. Only 21 IDs overlap the raw MAF and 33
overlap the CNA matrix. It must not be described as the full TCGA cohort.

If the intended 160-sample H5AD is legitimate but pseudonymized, supply an
explicit, audited mapping from every H5AD `Sample` value to its original TCGA
barcode instead, plus mutation/CNA data covering those mapped IDs. Do not rely
on coincidental prefix matches.

The paper draft currently says every patient receives known IDH and TP53
status, but none of the current Neftel, TCGA-pilot, or CGGA H5AD files has a
`TP53_status` column. Either add independently sourced patient-to-TP53-status
tables for every cohort covered by that sentence and freeze their joins, or
remove/narrow the claim. The implemented external model currently uses IDH,
not TP53 status.

### 2. Silencing evidence

Place the source used to call gene silencing under:

```text
data/external/tcga_silencing_source.*
```

It must be keyed to the same TCGA patient IDs and gene symbols and include a
documented, frozen call rule. A methylation-derived call or a prevalidated
expression-silencing call is acceptable. The current raw inputs contain only
missense mutation and CNA calls, so the requested silenced-gene abstention
analysis cannot currently be computed.

The current mutation-join script does not invent silencing calls. Integrate an
approved source before adding silencing to the join.

### 3. Real, machine-readable protein evidence

Place:

```text
data/external/protein_evidence.production.csv
```

Each row must validate against `schemas/protein_evidence.schema.json` and
contain exactly one preselected missense variant per candidate gene. Required
fields are:

```text
schema_version,evidence_id,variant_id,gene,protein_accession,evidence_status,
alphafold_source,alphafold_version,plddt_score,esm1b_source,esm1b_version,
esm1b_score,stability_source,stability_version,delta_delta_g
```

Use exact observed variants, fixed software/database versions, and real nulls
when a source is unavailable. Do not enter estimates as measured delta-delta-G.
To make all three one-at-a-time evidence ablations estimable, the evaluated
missense set needs observed pLDDT, ESM-1b, and delta-delta-G values, not just
one of the three.

The existing 1,269-byte human-readable note is not an input table. It contains
only four examples, has incomplete provenance, labels one delta-delta-G as an
estimate, and only IDH1 R132H matches the currently observed TCGA variants.
The production builder now rejects files under `examples/` and rows marked
`synthetic` or `fixture`.

The Stage 3/4 target is at least 15 confirmable primary genes and preferably 20.
Providing 20 rows does not guarantee 20 confirmations: the exact variants must
be candidate-aligned and pass the frozen validator thresholds.

### 4. Publication-grade four-gene gate input

Place:

```text
data/external/validator_gate.production.jsonl
```

It must contain exactly TP53, IDH1, EGFR, and RPRM and validate against
`schemas/validator_gate_record.schema.json`. The paper's stated gate requires
TP53 and IDH1 to confirm and EGFR amplification and RPRM silencing to abstain.
For both missense rows, include exact source URLs, AlphaFold/ESM-1b/stability
tool versions, access date, and `provenance_status: "complete"`. For the EGFR
and RPRM rows, cite the independent patient/event source supporting the
amplification or silencing label.

The existing `examples/validator_gate_input.jsonl` passes only the software
classification pattern. Its publication gate is blocked because provenance is
incomplete and IDH1 delta-delta-G is an estimate.

### 5. Independent all-candidate truth for the shuffled control

Place:

```text
data/external/stage34_gold_outcomes.jsonl
```

Each JSONL row must contain `candidate_id` and an independently adjudicated
`outcome`. It must cover every candidate ID generated in
`reports/paper-final/stage34/records.jsonl`. Allowed outcomes should match the
validator outcome vocabulary, including `destabilizing_driver`,
`functional_driver`, `abstain`, and `data_deficient`.

This truth cannot be copied from the validator being tested. Without complete
coverage, the real-versus-shuffled comparison deliberately reports no result.

### 6. ClinVar evaluation table joined to validator predictions

Place:

```text
data/external/clinvar_validator_eval.csv
```

Minimum columns:

```text
variant_id,gene,mutation,gold_label,model_score,predicted_outcome
```

It needs unique variant identities, independent benign/pathogenic gold labels,
both gold classes, and the validator score/call for the same variant. A raw
ClinVar download without joined model predictions is insufficient. Use a
probability in `[0,1]` for `model_score` if calibration is claimed; arbitrary
raw scores support AUROC but not probability calibration.

### 7. Deep mutational scan evaluation table

Place:

```text
data/external/dms_validator_eval.csv
```

Use the same minimum columns as the ClinVar table. It must include independent
binary functional labels, both classes, and matching validator predictions.
Record assay name, source, version/access date, and the prespecified rule used
to binarize the assay in a companion metadata file.

### 8. Independent abstention evaluation table

Place:

```text
data/external/abstention_validator_eval.csv
```

Minimum columns:

```text
candidate_id,patient_id,gene,mutation,alteration_type,gold_abstain,
predicted_abstain,abstention_probability
```

It must contain independently adjudicated examples from all requested groups:
`amplification`, `silencing`/`deletion`, and `missense`. Both gold outcomes are
needed. `abstention_probability` must be in `[0,1]` for the calibration plot.

### 9. Paper-grade GRN holdout

Place:

```text
data/external/grn_holdout.production.csv
```

Required columns:

```text
source_tf,target_gene,mor,confidence,provenance_db,pubmed_id
```

Supply at least 20 unique positive TF-target edges, frozen before evaluation,
with no direct or transitive leakage from the training prior. The current code
uses unknown gene pairs as deterministic negatives. If the paper claims a
curated-negative benchmark, those negatives must also be supplied and the
evaluation contract must be extended before running it.

### 10. CGGA state labels only if the paper claims four-state transfer

The implemented external endpoint is patient-level IDH mutation status. It can
compute macro-F1, AUROC, and internal-to-external drop once confirmed genes
exist. Current CGGA bulk data have no AC/MES/NPC/OPC truth.

If the paper instead claims external AC/MES/NPC/OPC performance, supply an
authoritative, sample-keyed label file and a prespecified mapping method. Do
not infer those labels after examining performance. Bulk CGGA and single-cell
Neftel are not interchangeable observation units.

### 11. Raw integer counts only if scVI is retained

The sampled values in `layers["counts"]` of the current Neftel H5AD are not
integer counts. This does not block scGPT. It does block a defensible scVI run.
Supply raw integer UMI counts aligned to the same cells and genes if scVI is
part of the final methods; otherwise remove scVI from the claimed run matrix.

## Conditional additions

- If fewer than 15 primary candidates are confirmable, add locked LGG,
  melanoma, and LUAD candidate JSONLs using `--pool-candidates`. Pooled genes
  must be unique and absent from the primary universe.
- CellFM and Geneformer require their own compatible checkpoints/vocabularies
  and implemented runners. They are not required when the prespecified timing
  gate selects the scGPT-only Phase 1 scope.

## Never use for final results

- anything under `examples/` or `data/simulation/`;
- `data/pilot/stage34_verdicts_current.csv` after new evidence is available;
- old `reports/stage34` or `reports/cross_cohort` outputs generated from stale
  verdicts;
- the four-entry protein-evidence note as if it were a validated table;
- the 160-sample TCGA pilot as a “full TCGA” cohort without an audited barcode
  mapping and coverage reconciliation.

## Dataset validation commands

After copying the additions, run:

```bash
cd "/Users/aditrajaram/Desktop/TP-53-Gblastoma-ML-Research"
source .venv-scgpt-cpu/bin/activate
export PYTHONPATH="$PWD/src:$PWD"

python scripts/build_tcga_pilot_mutation_join.py \
  --pilot data/external/tcga_full_expression_clinical.h5ad \
  --mutations "data/import_20260820/TP53 Dataset(preprocessed)/raw/tcga/data_mutations.txt" \
  --cna "data/import_20260820/TP53 Dataset(preprocessed)/raw/tcga/data_cna.txt" \
  --output reports/paper-final/stage34/patient_gene_mutation_join.csv

python scripts/audit_mutation_join_coverage.py \
  --join reports/paper-final/stage34/patient_gene_mutation_join.csv \
  --candidates data/pilot/internal_candidate_universe.jsonl \
  --output reports/paper-final/stage34/mutation_join_coverage.json

python scripts/audit_execution_readiness.py \
  --output reports/readiness/final_execution_readiness.json
```

The full paper commands, including explicit independent-input paths, are in
`docs/separate_terminal_commands.md`.
