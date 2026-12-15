# Claude handoff: PI revision run

Each task below has the requested before/after/consequence/exact-change context.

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

## Primary files

- `reports/cpu-run/audit/threshold_rule_sweep.json`
- `reports/cpu-run/audit/vrs_metric.json`
- `reports/cpu-run/audit/cross_disease_multiverse.json`
- `reports/cpu-run/audit/size_controlled_classification.json`
- `reports/cpu-run/audit/backbone_comparison.json`
- `reports/cpu-run/audit/paper_ready_numbers.json`
- `reports/cpu-run/ALL_RESULTS.txt`
