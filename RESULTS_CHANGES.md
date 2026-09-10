# Results changes — audit and correction of the Week 3/4 analysis

Generated 2026-09-10 20:42 UTC · base commit `8436138aa472`

Every number below is read from an artifact under `reports/cpu-run/audit/`. Anything
not yet computed is marked pending rather than estimated. Full provenance:
`reports/cpu-run/audit/paper_ready_numbers.json`. Defect log: `reports/cpu-run/audit/CHANGES.md`.

**Writing the paper from here?** Start at `PAPER_REWRITE_BRIEF.md` — it carries the claim
blocks, the withdrawn list, and the phrasing rules in one place.

## What changed, in one paragraph

The TCGA cohort used by every transfer result was synthetic — fabricated patient
barcodes and fabricated IDH/MGMT labels. It was replaced with verified cBioPortal
`gbm_tcga_pan_can_atlas_2018` data, the mutation join was rebuilt on real barcodes,
and every downstream stage was re-run under frozen thresholds. Coverage rose 8.8-fold,
the transfer analysis was restored, and a new headline finding emerged: the
validator-confirmed gene set varies 2.6-fold with an unreported implementation choice.

## Headline: variant selection determines the confirmed set

| rule | confirmed |
|---|---|
| R1_most_recurrent | 282 |
| R2_highest_pathogenicity | 437 |
| R3_lowest_pathogenicity | 169 |
| R4_first_by_coordinate | 278 |
| R5_any_variant_passes | 437 |
| R6_all_variants_pass | 169 |

**437 vs 169 — a 2.6-fold spread** on identical data and an identical frozen threshold.

Mechanism: 594 of 1082 genes carry more than one scored variant, spanning a median AlphaMissense range of 0.3423. 268 straddle the cutoff.

Three exact concordances make this verified rather than asserted:

- `268 = 268` — rule difference equals the straddling-gene count
- `169 = 169` — the rule-independent subset of R1 is exactly the R3/R6 confirmed set
- `282 = 282` — the baseline rule reproduces the pipeline with zero disagreement

## Coverage progression

| join | confirmed | denominator | % | cause |
|---|---|---|---|---|
| broken patient join | 32 | 2503 | 1.28% | the patient filter matched 21 of 160 barcodes because the TCGA expression H5AD carried SYN |
| gene-level MAF rebuild | 180 | 2503 | 7.19% | patient identity ignored entirely to bypass the broken join; recovered 744 testable genes  |
| real cBioPortal patient-level join | 282 | 2503 | 11.27% | gbm_tcga_pan_can_atlas_2018, 558 real patients across 20 tissue-source sites, CNV retained |
| real join, model-eligible denominator | 250 | 1566 | 15.96% | restricted to genes present in both the Neftel H5AD and the scGPT vocabulary - the populat |

An undetected patient-linkage defect understated structural-evidence coverage by 8.8-fold: 1.28% of candidates appeared confirmable where the true figure is 11.27%, or 23.96% of candidates that carry a testable missense variant.

## Transfer analysis, restored on verified real data

IDH endpoint, **pre-declared thin**: 9 of 160 internal samples are IDH-mutant (5.6%) against 531 of 966 in CGGA (55.0%). A feasibility demonstration, not a powered test. No correction applied.

Polarity check: **PASS - no arm is materially below chance**

### Primary — mutation-derived IDH label

| panel | genes | internal F1 | external F1 | drop | external AUROC [95% CI] |
|---|---|---|---|---|---|
| confirmed_R1 | 260 | 0.7538 | 0.3547 | +0.3991 | 0.8331 [0.8040, 0.8605] |
| unconfirmed | 15912 | 0.7602 | 0.3393 | +0.4209 | 0.9377 [0.9226, 0.9512] |
| all_genes | 16172 | 0.7705 | 0.3168 | +0.4538 | 0.9153 [0.8977, 0.9320] |
| shuffled_size_matched | 282 | 0.7052 | 0.3105 | +0.3947 | 0.8549 [0.8310, 0.8789] |

### Sensitivity — curated clinical IDH label

| panel | genes | internal F1 | external F1 | drop | external AUROC [95% CI] |
|---|---|---|---|---|---|
| confirmed_R1 | 260 | 0.9389 | 0.4743 | +0.4646 | 0.9442 [0.9297, 0.9569] |
| unconfirmed | 15912 | 0.9466 | 0.3209 | +0.6256 | 0.9602 [0.9488, 0.9708] |
| all_genes | 16172 | 0.9482 | 0.3147 | +0.6335 | 0.9485 [0.9347, 0.9616] |
| shuffled_size_matched | 282 | 0.9054 | 0.3105 | +0.5949 | 0.9405 [0.9266, 0.9536] |

**Read it this way.** The IDH signature transfers strongly on real data. Confirmed genes
show a directionally smaller internal-to-external drop under both labels, but on the
primary label the size-matched shuffled control drops by essentially the same amount, so
the advantage is not separable from panel size; on the clinical label it is. The two
labels differ on 2 of 151 samples. The design cannot resolve the effect.

## Null sensitivity across the variant-selection spread

| rule | effective panel | pool | panel vs null mean | percentile, p | p<0.05 |
|---|---|---|---|---|---|
| R3 conservative (169) | 158 | 1414 | 0.6470 vs 0.5634 | 99.0th, p=0.020 (n=100) | yes |
| R1 shipped (282) | 261 | 1316 | 0.6466 vs 0.6193 | 86.0th, p=0.149 (n=100) | no |
| R2 permissive (437) | 410 | 1171 | 0.6588 vs 0.6659 | 37.0th, p=0.634 (n=100) | no |
| 180-size, earlier valid run | 180 | 1554 | 0.6011 vs 0.5815 | 72.0th, p=0.287 (n=100) | no |

Phrasing rule applied throughout: direction, percentile and p. No comparison is
described as beating the null unless p < 0.05.

## Base rate

Observed 28.57% of 2489 distinct cohort variants clear the frozen cutoff, against 43.30% expected from a size-matched random draw — enrichment ratio 0.66, i.e. **depletion**.

## Validator ablation rebuild (P3)

100-gene panel (60 confirmed subsampled from the 250 model-eligible, 40 training-variance
filler), four arms, three seeds. Runs completed: **12 of 12**.

## Withdrawn

Transfer results computed on the synthetic cohort · all Holm-corrected rows · the pilot
p = 0.952 · every 32-size shuffled-control percentile including the pathogenicity
dose-response · the TCGA cohort row · the 298 confirmed count · the −0.1843 validator
difference. Reasons and sources in `paper_ready_numbers.json`.

## Not in this commit

`data/` is gitignored, so the 133 MB of downloaded cBioPortal files and the rebuilt
`tcga_gbm_real.h5ad` are **not** committed. `PROVENANCE.txt` and the per-file sha256 in
`audit/cbioportal_integrity.json` record what to re-download and how to verify it.

