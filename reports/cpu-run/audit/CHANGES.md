# PI revision change ledger

Generated 2026-09-20T15:30:01Z from git `001cd24256f4e472230c54b9e236f42b795d9819`.

## 0. Environment and contrast acquisition

**Before:** SKCM/LUAD contrast files and their AlphaMissense coverage were absent; CPU/MPS trust and integrity gates were not current.

**After:** Official cBioPortal archives and AlphaFold AlphaMissense files are locally provenance-tracked; all three cohorts pass barcode, missingness, TSS, and anchor checks.

**What happened:** Official cBioPortal archives and AlphaFold AlphaMissense files are locally provenance-tracked; all three cohorts pass barcode, missingness, TSS, and anchor checks.

**How exactly it changed:** Streamed official archives, hashed every retained source, fetched accession-resolved AlphaMissense files atomically, and recorded every failed/unresolved item.

## 1. Threshold × rule sweep

**Before:** Only the frozen-threshold six-rule result existed.

**After:** A 15-threshold × 6-rule grid (90 cells) now reports counts, spread, Jaccard, and gene-level transitions.

**What happened:** A 15-threshold × 6-rule grid (90 cells) now reports counts, spread, Jaccard, and gene-level transitions.

**How exactly it changed:** Reused one shared integer-coordinate six-rule engine and validated the frozen R1 checkpoint before sweeping.

## 2. Variant Rule Sensitivity metric

**Before:** The unregularised full model reported invalid finite-looking estimates despite complete separation from the definitional straddle feature.

**After:** The 2x2 contingency is [[814, 0], [0, 268]]; unregularised full and straddle-only models are marked degenerate_complete_separation. The primary no-straddle held-out AUROC is 0.998022; the L2 regularised full model is reported separately.

**What happened:** The 2x2 contingency is [[814, 0], [0, 268]]; unregularised full and straddle-only models are marked degenerate_complete_separation. The primary no-straddle held-out AUROC is 0.998022; the L2 regularised full model is reported separately.

**How exactly it changed:** Built gene-level VRS features, fixed seed 1729, used a stratified 60/40 split, selected L2 C on training-only five-fold CV, and stored predictions, ROC and ten-bin calibration. Wald p-values apply only to the unpenalised no-straddle model.

## 3. Cross-disease multiverse

**Before:** The 2.59× GBM result had no disease contrast.

**After:** GBM/SKCM/LUAD fold-spreads are 2.586×, 18.646×, and 8.828×; ordering matches the spread hypothesis.

**What happened:** GBM/SKCM/LUAD fold-spreads are 2.586×, 18.646×, and 8.828×; ordering matches the spread hypothesis.

**How exactly it changed:** Applied the same threshold and rule engine; froze GBM to its pre-acquisition 1,082-gene universe so new contrast files could not rewrite the reference.

## 4. Constant-size classification

**Before:** The previous saturation/null analysis confounded rule with panel size and used a 59-gene screened null pool.

**After:** All rules and the common null use n=120, 200 draws each, from a documented 1171-gene null pool; rule-effect-survives=True.

**What happened:** All rules and the common null use n=120, 200 draws each, from a documented 1171-gene null pool; rule-effect-survives=True.

**How exactly it changed:** Ran exact frozen scGPT forwards per unique panel, deterministic probe, identical split, one thread per worker, checkpointing every panel, Kruskal–Wallis and Holm-adjusted pairwise tests.

## 5. Backbone swap

**Before:** The table mixed a 32-gene all-on scGPT arm with a Geneformer result from a different feature configuration, and CellFM appeared as an unexplained dash.

**After:** Geneformer status is completed; CellFM is failed_mindspore_runtime_error with a reproduced framework-level failure reason.

**What happened:** Geneformer status is completed; CellFM is failed_mindspore_runtime_error with a reproduced framework-level failure reason.

**How exactly it changed:** Used the official V1 rank-value tokenizer/checkpoint and the same frozen 91-gene validator-off panel as scGPT; tested CellFM in an isolated MindSpore environment through a real encoder forward.

## 6. Paper artifacts

**Before:** The manuscript package lacked the new method diagrams, consolidated tables, artifact-wide index, and per-task handoff.

**After:** Four method PDFs, six booktabs tables, a figure index, regenerated ALL_RESULTS, revised paper-ready numbers, numeric diff, CHANGES, and this handoff now exist.

**What happened:** Four method PDFs, six booktabs tables, a figure index, regenerated ALL_RESULTS, revised paper-ready numbers, numeric diff, CHANGES, and this handoff now exist.

**How exactly it changed:** Generated every artifact programmatically with the team palette, serif fonts, 300-dpi PDF output, source paths, and explicit COMPUTED/PENDING/SUPERSEDED states.

## Manuscript statements now wrong

- Any claim that the rule effect was established by the prior unequal-size saturation analysis is superseded.
- The former 59-gene screened-null interpretation, including the panel-32 first-percentile / 0.0 narrative and five-strata Spearman rho -0.20, p=.952 pilot result, is invalid.
- The unregularised VRS full-model coefficients, standard errors and p-values are invalid under complete separation; use the primary no-straddle model and the clearly labelled regularised full model.
- A headline framed only as 2.59x in GBM is incomplete: the cross-disease artifact reports descriptive GBM/LUAD/SKCM fold spreads.
- Any statement that the six-rule multiverse was backbone-dependent is wrong; it is variant-evidence-only.
- Replace any claim that Geneformer or CellFM was only planned: Geneformer V1-10M completed at macro-F1 0.659777 (95% bootstrap CI 0.551828-0.706300) on the same 91-gene validator-off comparison panel; CellFM did not complete inference because its first encoder MatMul fails in MindSpore on this Apple-arm64 CPU.

## Preserved pre-revision audit ledger

# Defects found, with measured consequence

Every entry states whether the defect was **visible in an existing artifact and
unread**, or **not surfaced at all**. That distinction is a point the paper makes:
an audit trail that records a value nobody reads is not an audit trail.

Generated 2026-09-10. Artifacts under `reports/cpu-run/audit/`.

---

## 1. Synthetic TCGA cohort — NOT SURFACED

`tcga_pilot_subsample.h5ad` carried **synthesized patient barcodes** (`TCGA-06-0001…0160`,
contiguous, single tissue-source site) and **synthesized IDH/MGMT annotations**.

Decisive evidence: the real TCGA-06 site has 157 sparse barcodes beginning at 0119,
with 22 NA IDH values and 75 NA MGMT values. The H5AD has 160 contiguous barcodes
from 0001 and **zero NAs in either field**. A subset of records containing missing
values cannot itself have none.

- No mapping exists. `uns` empty, no obs column carrying an original ID, **no script
  in the repo writes the file**.
- **Consequence:** the entire internal-to-external transfer analysis is withdrawn —
  4 arm macro-F1 pairs, all drops, the +0.0797 advantage, all three Holm rows, the
  external IDH AUROCs (0.2061 / 0.2069 / 0.4847 / 0.4928), and the "93 internal
  patients" figure. Not correctable by re-running.
- **Not surfaced:** nothing in any artifact flagged the barcodes. Detected only by
  applying integrity checks that were not part of the pipeline.
- Artifacts: `barcode_recovery.json`, `barcode_blast_radius.json`

## 2. Broken patient join — VISIBLE AND UNREAD

`patient_gene_mutation_join.csv` retained **33 of 812** MAF patients (4.1%), only 21
with any missense row, all from one tissue-source site. TP53 carried **2** missense
rows against 314 in the source. RB1 carried zero.

- **Consequence:** 2,016 of 2,372 abstentions were linkage failures, not biology.
  Coverage was reported as **1.28%**; the corrected figure is **11.27%** — an
  **8.8-fold understatement** of structural-evidence coverage.
- **Visible and unread:** the join's own row count (5,792) and patient count (33)
  were on disk from the start. Nobody compared 33 against the MAF's 812.
- Artifacts: `join_integrity.json`, `coverage_progression.json`

## 3. Shuffled-control null drawn from a variance-screened pool — VISIBLE AND UNREAD

`run_shuffled_control_fast.py:142` built its pool from `candidate_genes_path`, which
resolved to the 91-gene analysis panel. Minus 32 confirmed genes, **`pool_size: 59`** —
the 59 highest-variance genes of the training screen. The null therefore compared
mutation-selected genes against variance-selected genes, which is close to comparing
against genes chosen for classification power directly.

- **Consequence:** every 32-size percentile is discarded — the 1st-percentile result
  for the original 32, top32 and random32 at 0.0, and **all five pathogenicity
  dose-response strata** with their Spearman ρ = −0.20. The same defect at pilot
  scale (128-gene panel, 126-gene pool) invalidates **p = 0.952**, which had been in
  the manuscript since Week 2.
- The one valid percentile is the 160/180-size null, whose pool came from the 2,503-gene
  universe — correct **by accident**, because a 160-gene draw cannot come from a
  59-gene pool.
- **Visible and unread:** `pool_size: 59` was written into the artifact by the same
  code that drew the samples. It was never read, including by its author.
- Artifacts: `pool_provenance.json`, `shuffled_control_180.json`

## 4. Protein-position tie-break sorted as a string — NOT SURFACED

The inline v2 protein-evidence build compared `Protein_position` as text, so `"143"`
sorted before `"63"`. Worked example: ASNS has three singleton variants; string order
selects p.R143I, numeric order selects p.R63Q.

- **Consequence:** 72 genes received a different representative variant than the rule
  intends. Confirmed count moved **298 → 282**. Every downstream v2 figure was
  recomputed, including the pool ratio (4.87× → 5.26×) and model-eligible confirmed
  (267 → 250).
- **Scope contained:** `scripts/build_protein_evidence.py` casts `int(position)` and
  was always correct, so the 32-gene and 180-gene evidence is unaffected.
- **Not surfaced,** and found only because a baseline-reproduction check was demanded
  before building a sensitivity analysis on it. Without that check the sensitivity
  table would have rested on a 298 that no rule reproduces.
- Artifacts: `baseline_reconciliation.json`

## 5. Mitochondrial filter inert — VISIBLE AND UNREAD

`config/qc.yaml` sets `max_pct_mito: 20.0`. There are **zero `MT-` genes at every
stage**, including the rawest available file (`data/raw/neftel/neftel_qc.h5ad`,
7,930 × 22,197). `var['mito']` is all-False; `pct_counts_mito` is 0.0 for every cell.

- **Consequence:** Methods must not claim a mitochondrial threshold was applied. The
  filters that operated were minimum-genes-per-cell and minimum-cells-expressing.
- **Visible and unread:** `pct_counts_mito = 0.0` for all 6,576 cells was in the H5AD.
- Artifact: `qc_filter_audit.json`

## 6. pLDDT floor unreachable — VISIBLE AND UNREAD

`drop_plddt` returned counts identical to `full_evidence`. Not because nothing fell
below the floor — **18 of 85 evidence rows are below 70**, minimum 33.28 — but because
`validator.py` reads pLDDT only inside the destabilizing-driver test, whose first
condition is `record.ddg is not None`. No ΔΔG was supplied, so the test short-circuits
before pLDDT is evaluated.

- **Decisive:** CCNG1 (66.19), GATM (43.44) and ZBTB16 were **confirmed despite**
  pLDDT below the floor.
- **Consequence:** pLDDT must not be described as a component of the decision, and
  the `drop_plddt` ablation row is uninformative as reported.
- Artifact: `plddt_binding.json`

## 7. Feasibility count conflated with outcome count — VISIBLE AND UNREAD

`confirmable_count_primary = 67` versus 32 confirmed. The report records its own
definition: `"missense and pLDDT >= configured floor"` — a feasibility count, not an
outcome. Neither number is wrong; they are not comparable. The definition also
disagrees with the operative rule, so CCNG1, GATM and ZBTB16 sit inside the 32 and
outside the 67.

- Artifact: `discrepancies.json`

## 8. MPS accelerator never tested — NOT SURFACED

The pipeline rejects any device that is not `cpu` or `cuda`
(`scgpt_internal.py:313-315`). MPS **works** after disabling PyTorch's nested-tensor
fast path (`enable_nested_tensor` **and** `use_nested_tensor` both False) and is
**2.05× faster** than 4-thread CPU — 114.24 vs 55.66 cells/s — agreeing with CPU to
9.54e-06, inside a 1e-4 tolerance.

- The machine is also **4 performance + 6 efficiency cores**, not 10 equal cores;
  prior runs used 9 threads and were paced by the E-cores.
- Retained as a documented benchmark, not a production path, by decision.
- Artifact: `env_and_speed.json`

---

## Numbers that changed

| quantity | old | new | source |
|---|---|---|---|
| coverage over all candidates | 1.28% | **11.27%** | `coverage_progression.json` |
| confirmed genes | 32 → 180 → 298 | **282** | `baseline_reconciliation.json` |
| testable candidates | 49 → 744 | **1,177** | `join_v2.json` |
| model-eligible confirmed | 267 | **250** | `coverage_progression.json` |
| pool-to-panel ratio | 4.87× | **5.26×** | `pool_ratio_v2.json` |
| base-rate enrichment | 0.816 | **0.660** | `confirmation_base_rate_v2.json` |
| rule-independent fraction | 39/282 = 14% | **169/282 = 59.9%** | `within_gene_spread_addendum.json` |
| abstentions that are biological | 356 of 2,372 | **1,062 of 1,326** | `abstain_breakdown.json` |

## Two of my own explanations were asserted rather than computed

1. The 282-vs-298 gap: I attributed it to "72 genes lacking AlphaMissense files."
   Wrong — all 44 pipeline-only genes had scores that cleared the cutoff. The cause
   was the string sort (defect 4).
2. The rule-independent fraction: I reported 39/282 = 14%, omitting the 130
   single-variant genes. Correct figure 169/282 = 59.9%.

Both were corrected only because reproduction was demanded. Every number in
`paper_ready_numbers.json` is now marked COMPUTED with a source path, or PENDING.

## Future work, not attempted tonight

ThermoMPNN ΔΔG · v2 panel redesign and classification rerun · seed propagation ·
scVI baseline (needs integer counts) · CellFM and Geneformer · corrected compute
budget · expression/variance-matched null · R2 (437) panel null.
