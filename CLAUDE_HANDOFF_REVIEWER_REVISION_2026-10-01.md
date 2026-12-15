# Claude handoff: reviewer revision, 1 October 2026

## Task

Incorporate `REVIEWER_REVISION_RESULTS_2026-09-30.md` into the paper's current
Methods, Results, Discussion, abstract, tables, and rebuttal. Treat that file
and its two result JSONs as the authority for these four reviewer requests.
Replace conflicting wording in older drafts; do not append contradictory
numbers to them. Keep other independently validated results only after checking
their own source artifacts.

## Required corrections

1. **Common candidate universe.** The old 2.59× GBM / 8.83× LUAD / 18.65×
   SKCM comparison mixed a candidate-restricted GBM analysis with genome-wide
   contrasts. The frozen 1,082-GBM-symbol restriction yields 2.59× / 8.72× /
   28.00×, with 1,082 / 982 / 1,049 scored genes. The principal comparison
   uses the identical 961 scored genes in every disease: **2.79× / 9.19× /
   32.79×**. Give rule counts and missing-coverage policy from the manuscript
   section. State that the ordering is descriptive, not a causal disease trend.
2. **Four distinct rules.** Define R1 most recurrent, R2 highest pathogenicity,
   R3 lowest pathogenicity, and R4 lowest integer protein position. State up
   front that R5 any-pass = R2 and R6 all-pass = R3. Six labels were evaluated
   for continuity, but there are four independent decision functions.
3. **Held-out instability diagnostic.** The existing stratified GBM 60/40
   gene split has 649 training and 433 test genes. The primary no-straddle
   model classifies **426/433 (98.38%)** at cutoff 0.5: TP 105, TN 321, FP 5,
   FN 2. Balanced accuracy 98.30%, AUROC 0.9980, AUPRC 0.9939. Say explicitly
   that the target is rule-defined from the same variant scores; this is not
   independent clinical or biological validation.
4. **Geneformer four-gene check.** Gate genes are TP53, IDH1, EGFR, RPRM.
   Six rule labels produce three unique passing panels. Frozen Geneformer
   V1-10M with the existing patient split gives macro-F1 0.3437 for
   EGFR/IDH1/TP53 (R1/R2/R5), 0.1730 for IDH1 (R3/R6), and 0.1730 for
   IDH1/TP53 (R4). RPRM is in the comparison panel but has no saved ranking
   row. Variant verdicts are backbone independent, and these panels differ in
   size. Present this as an internal downstream sensitivity check, **not**
   independent cross-backbone replication or an isolated rule effect.

## Before and after to carry into rebuttal

| Before | After |
|---|---|
| Mixed gene universes | Same frozen candidate list, plus an exact 961-gene common intersection |
| Six rules described as distinct | Four functions; two explicit algebraic aliases |
| Held-out AUROC without accuracy | 433-gene held-out confusion matrix and 98.38% accuracy |
| No four-gene Geneformer rule run | Three unique panels run with frozen Geneformer, with scope limits stated |

## Files in this handoff

- `REVIEWER_REVISION_RESULTS_2026-09-30.md`: manuscript-ready methods, results,
  tables, interpretation, and before/after ledger.
- `reviewer_revision_2026-09-30.json`: exact cohort counts, shared 961-gene
  symbol list, held-out test metrics, gate-gene decisions, and provenance.
- `geneformer_four_gate_rules_2026-09-30.json`: measured Geneformer panel runs.
- `run_reviewer_revision.py` and `run_geneformer_gate_rules.py`: reproduction
  scripts; these require the repository's existing source data and model files.

Do not use `CLAUDE_PAPER_REWRITE_BRIEF_2026-09-22.txt` for the four topics above:
it predates the matched-universe and Geneformer gate-panel runs. The older
`PAPER_RESULTS_AND_DISCUSSION.md` is marked as a historical working draft.
