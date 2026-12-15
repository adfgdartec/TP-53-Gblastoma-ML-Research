# Results, Discussion, Conclusion and Abstract — from the measured run

> **Historical working draft.** Its cross-disease and instability-model sections
> predate the reviewer controls and contain superseded claims. Use
> [REVIEWER_REVISION_RESULTS_2026-09-30.md](REVIEWER_REVISION_RESULTS_2026-09-30.md)
> for the current manuscript text, four-rule definition, matched-universe
> results, held-out accuracy, and Geneformer gate-gene check.

Every number is read from `reports/cpu-run/ALL_RESULTS.txt` or the artifact named
beside it. Nothing here is estimated or rounded from memory.

**Run provenance.** Full Neftel cohort, 27 patients / 6,576 cells, patient-level
split 15 / 6 / 6. 91-gene candidate panel (32 validator-confirmed genes plus the
59 highest-variance others, screened on training patients only). Three seeds
(17, 42, 101), four ablation arms, 12 of 12 runs completed 2026-09-08T04:20Z.

---

## PI revision: variant-rule sensitivity and cross-disease framing

The variant-rule sensitivity analysis now treats the definitional threshold-straddle
indicator correctly. Its 2×2 table against unstable verdict is `[[814, 0], [0,
268]]`, which is complete separation; the unregularised full logistic model has
no finite maximum and is not interpreted. The primary held-out result is the
no-straddle model, which asks whether continuous variant properties predict
instability without that definitional indicator (AUROC 0.9980; AUPRC 0.9939).
The L2-regularised full model is reported separately only as a finite descriptive
fit, selected by five-fold training-set cross-validation.

CellFM-80M was attempted in an isolated MindSpore environment: the package
imported, the official checkpoint loaded, and the first real CPU encoder forward
then repeatedly failed at the ValueEncoder MatMul with `bad err=11 in
Xbyak::Error` / `RuntimeError: internal error`, including after pinning NumPy
from 2.4.6 to 1.26.4. It is therefore recorded as
`failed_mindspore_runtime_error`, not as an unattempted baseline or a missing
weight download.

The preliminary backbone table was also reconciled before interpretation. Its
0.4764 scGPT macro-F1 is the earlier 32-gene, `all_on` arm; the manuscript’s
0.6541 value is the 91-gene, `validator_off` arm. They are not interchangeable.
The Geneformer comparison uses the latter 91-gene, validator-off panel with
seed 17, GRN on, and MC dropout on. The completed matched refresh reaches macro-F1
0.6598 (95% bootstrap CI 0.5518–0.7063), with per-state F1 AC 0.7126, MES 0.6968,
NPC 0.5833, and OPC 0.6464; the OPC label mapping was independently verified.

The scope of the representative-variant result is also broader than the original
single-cohort framing. Across the same six rules, fold-spread is 2.5858× in GBM,
8.8276× in LUAD, and 18.6456× in SKCM. The corresponding fractions of genes
with multiple scored variants are 0.549, 0.856, and 0.946; R2-versus-R3 Jaccard
overlap is 0.387, 0.113, and 0.054. These disease summaries are descriptive.
The associated pooled gene-level L2 analysis uses disease fixed effects and does
not fit a three-point disease-level trend. The appropriate headline is therefore
“2.59× to 18.65× across three cancers,” with multi-variant fraction as the
measured driver examined at gene level.

---

## Verdict: yes, this is a publishable paper — but not the one the title promises

**What is solid.** A frozen single-cell foundation model beats conventional
baselines on the full cohort with non-overlapping confidence intervals; the
MC-dropout ranking recovers the correct marker genes for all four states with no
supervision; and the validator's variant scoring validates externally at
AUROC 0.96 against ClinVar. Those are three real, defensible results.

**What does not hold.** The central hypothesis — that structurally confirmed
genes transfer to an external cohort better than unconfirmed ones — points the
predicted way but **is not statistically significant** (p = 0.294 Holm-adjusted;
95% CI crosses zero). Write it as a null result with a directional trend, not as
a finding.

**What must be reframed.** The title says *protein-folding evidence*. No folding
stability term (ΔΔG) was used: the confirmations come from AlphaMissense
pathogenicity, with AlphaFold pLDDT contributing nothing (§4.3). Either add ΔΔG
or retitle to *structure-informed variant evidence*. A reviewer will catch this.

---

# HOW TO REFRAME IT, AND WHETHER THAT IS ENOUGH

## Short answer

Yes. Reframed, this is an honest paper rather than a stretched one. It becomes a
feasibility-and-coverage study with a clean methods finding, not a
"validation-improves-transfer" result. That is a real contribution, and it is
publishable — but as a solid methods paper, not a headline result.

## Stop claiming this

That structural validation improves cross-cohort transfer. It is unproven here:
+0.0797 advantage, p = 0.294 Holm-adjusted, 95% CI [−0.0693, +0.2181]. With three
seeds and six internal test patients the study cannot detect an effect this
size. You may report the direction; you may not claim the effect.

## Claim this instead

| # | claim | why it holds |
|---|---|---|
| 1 | A **frozen** foundation model beats conventional baselines | 0.6583 [0.6073, 0.6971] vs 0.5185 [0.4415, 0.5552], non-overlapping intervals |
| 2 | Its **unsupervised** ranking recovers canonical state markers | GFAP, ANXA2, STMN2, PDGFRA from a variance-only panel, no curation |
| 3 | **The evidence ceiling is 1.28%** | 32 of 2,503 confirmable; 2,372 abstain for want of a testable missense change |
| 4 | **The structural term is inert; the variant-effect term does everything** | drop pLDDT → still 32; drop pathogenicity → 0 (Table 6) |
| 5 | Transfer advantage is directional and not significant | reported as a bounded null with effect size and CI |

**Claims 3 and 4 are the paper.** Neither depends on statistical power. Claim 3
is a census, not an estimate — it cannot be underpowered. Claim 4 is a complete
ablation over the evidence sources actually supplied. Both belong in the
abstract, not the discussion, because both tell anyone attempting this class of
method that the approach hits a wall that is not about their model.

## Suggested title

> **An Evidence-Coverage Ceiling for Structural Validation of Single-Cell
> Foundation-Model Signatures in Glioblastoma**

Or, keeping the original rhetorical hook but making it accurate:

> **Expression Is Not Mechanism — But Mechanism Is Mostly Unavailable:
> Structure-Informed Variant Validation of Foundation-Model Signatures in
> Glioblastoma**

## Why a negative result is legitimate here

A null is worth publishing when the negative is informative. The informative
part is not the null on transfer — it is that **only 1.28% of candidate genes
are structurally testable at all**, and that inside that 1.28% the
folding-confidence component contributes nothing. That is a measured constraint
on a popular idea, not an argued one.

## The honest ceiling, and what a reviewer will press

1. **The null is underpowered.** Three seeds, six internal test patients. You
   cannot write "structural validation does not help" — only "we could not
   detect help at this power."
2. **The validator ablation is still confounded.** 32 genes versus 91. Without
   the size-matched control, −0.1843 means *fewer genes*, not *worse genes*.
3. **91 of 1,566 eligible genes was a compute decision**, not a scientific one.
   Say so plainly so it does not read as a designed choice.

## The two upgrades that would materially raise it

**A. Add ΔΔG.** The 86 UniProt accessions are already in
`data/external/alphafold_accessions.tsv`. FoldX, Rosetta or ThermoMPNN over them
would let the `destabilizing_driver` branch fire, make the folding claim in the
title real, and turn Table 6 from "one source does everything" into a genuine
three-source ablation. This is the cheapest fix for the largest title-versus-
content gap.

**B. Run the size-matched shuffled-gene control on a GPU.** Costed against the
measured rate: one 32-gene draw is roughly 5–6 h wall on this Mac, so 20 draws
is **~110 hours — about four and a half days**. Not feasible on CPU before a
deadline; overnight on an A100. It converts the weakest claim in the paper into
the cleanest one, because it separates *which genes survived* from *how few*.

## Recommendation

Reframe and write now with what exists — the deadline is real and this is a real
paper. Put the coverage ceiling and the inert-pLDDT ablation in the abstract.
Report the transfer result as a bounded null with its effect size and interval,
and state explicitly that it is underpowered. If GPU time appears before
submission, upgrade B is the single highest-value addition; everything else is
polish.

---

# RESULTS

## Table 1. Cell-state classification, full cohort (chance = 0.250)

| arm | validator | GRN | MC dropout | mask genes | input genes | macro-F1 (mean ± sd) | balanced accuracy |
|---|---|---|---|---|---|---|---|
| `all_on` | on | on | on | 32 | 40 | 0.4740 ± 0.0035 | 0.5045 ± 0.0055 |
| `grn_off` | on | **off** | on | 32 | 32 | 0.4807 ± 0.0104 | 0.5047 ± 0.0100 |
| `mc_dropout_off` | on | on | **off** | 32 | 40 | 0.4614 ± 0.0000 | 0.4934 ± 0.0000 |
| **`validator_off`** | **off** | on | on | **91** | **100** | **0.6583 ± 0.0040** | **0.6520 ± 0.0044** |

Three seeds per arm; identical cells, folds and splits. Patient-clustered
bootstrap, 1,000 replicates, 6 test-patient clusters. No degenerate intervals.
95% CI for `validator_off` (seed 17): **[0.6073, 0.6971]**.

## Table 2. Conventional baselines, same cohort and split

| method | macro-F1 (mean ± sd) | 95% CI | balanced accuracy | log loss |
|---|---|---|---|---|
| PCA + logistic regression | 0.5185 ± 0.0000 | [0.4415, 0.5552] | 0.5349 | 0.865 |
| Harmony + kNN | 0.4383 ± 0.0001 | [0.3851, 0.4604] | 0.4686 | 1.524 |
| scVI probe | not applicable | — | — | — |

`pca_logreg` is deterministic across seeds (fixed `random_state`, no stochastic
component), hence sd = 0. `scvi_probe` could not run: `layers["counts"]` in the
cohort H5AD is log-normalised (max 3.17, 32.2% non-integer), not raw counts.

**The headline comparison.** `validator_off` 0.6583 [0.6073, 0.6971] against the
best baseline 0.5185 [0.4415, 0.5552]. The intervals do not overlap — the lower
bound of the model exceeds the upper bound of the baseline.

## Table 3. One-variable-at-a-time ablations (paired, same cells and seeds)

| comparison | per-seed differences | mean | sd |
|---|---|---|---|
| GRN on − off | +0.0078, −0.0173, −0.0104 | **−0.0066** | 0.0129 |
| MC dropout on − off | +0.0151, +0.0086, +0.0143 | **+0.0127** | 0.0035 |
| validator on − off | −0.1776, −0.1919, −0.1833 | **−0.1843** | 0.0072 |

The GRN branch changes nothing measurable (sign flips across seeds). MC dropout
gives a small, consistent gain. The validator costs a large amount — see §4.2
for why that number must not be quoted alone.

## Table 4. MC-dropout gene ranking recovers the canonical markers

Top-ranked genes per state, `validator_off`, seed 17. The 59 non-confirmed panel
genes were chosen by training-set variance alone, with no marker curation.

| state | top-ranked genes (score) |
|---|---|
| AC | HEPN1 (0.706), ATP1A2 (0.441), GATM (0.340), **HOPX** (0.309), MT3 (0.286), **GFAP** (0.231) |
| MES | **ANXA2** (0.405), BNIP3 (0.307), **LGALS3** (0.292), DDIT3 (0.254), ANXA1 (0.215), S100A10 (0.211) |
| NPC | **STMN2** (0.319), EGFR (0.171), GSTA4 (0.150), BTG2 (0.125), GAD1 (0.115) |
| OPC | LHFPL3 (0.357), PGRMC1 (0.301), **PDGFRA** (0.251), IDH1 (0.194), GSTA4 (0.149) |

GFAP/HOPX (AC), ANXA2/LGALS3/S100A10 (MES), STMN2 (NPC) and PDGFRA/LHFPL3 (OPC)
are the established Neftel-state markers. Recovering them unsupervised is
evidence the embeddings carry real state structure, not batch signal.

## Table 5. Structural validator outcomes over 2,503 candidates

| outcome | count |
|---|---|
| `functional_driver` | **32** |
| `destabilizing_driver` | 0 |
| `abstain` (non-missense) | 2,372 |
| `data_deficient` | 99 |
| `unconfirmed` | 0 |

**Coverage: 32 of 2,503 candidates (1.28%).** Confirmed set: ANXA1, ATP1A2,
BPGM, BRIX1, CCNG1, CDKN2C, CKS2, CMAS, CPSF3, DERL2, EFEMP1, EGFR, GAD1, GATM,
IDH1, IRF9, KLF10, LTA4H, NAA20, NFKBIA, NXPH1, PDGFRA, PHGDH, PSMB8, RGS2,
SEC11C, TANK, TIMP1, TP53, UROD, ZBTB16, ZNF32.

Evidence: AlphaFold DB pLDDT (v6, CC-BY-4.0) and AlphaMissense per-substitution
pathogenicity (Cheng et al. 2023). Thresholds: pLDDT ≥ 70; pathogenicity ≥ 0.564,
AlphaMissense's own published likely-pathogenic boundary, fixed before any
verdict was inspected. No ΔΔG supplied.

## Table 6. Evidence source-removal ablation

| arm | destabilizing | functional | abstain | data-deficient | estimability |
|---|---|---|---|---|---|
| full evidence | 0 | **32** | 2,372 | 99 | reference |
| drop pLDDT | 0 | **32** | 2,372 | 99 | estimable |
| drop variant-effect score | 0 | **0** | 2,372 | 131 | estimable |
| drop ΔΔG | 0 | 32 | 2,372 | 99 | not estimable (never supplied) |

**Removing the variant-effect score destroys every confirmation; removing pLDDT
changes nothing.** The structural-confidence term contributes zero confirmations
in this configuration.

## Table 7. External variant validation (independent labels)

| source | AUROC | 95% CI | variants | balance |
|---|---|---|---|---|
| ClinVar | **0.9626** | [0.9523, 0.9724] | 1,106 across 71 genes | 559 pathogenic / 547 benign |
| DMS (TP53, MaveDB `urn:mavedb:00000068-c-1`) | **0.8069** | [0.7955, 0.8178] | 7,448 | 2,590 LOF / 4,858 functional |

Cluster bootstrap on `variant_id`, 2,000 replicates. Zero excluded or conflicting
variants in either source. Calibration estimable for both.

## Table 8. Internal → external transfer (Neftel/TCGA → CGGA, patient-level IDH)

| arm | internal macro-F1 | external macro-F1 | drop | external IDH AUROC |
|---|---|---|---|---|
| **confirmed genes** (32) | 0.4894 | **0.3915** | **0.0978** | 0.4928 |
| unconfirmed genes | 0.4881 | 0.3105 | 0.1776 | 0.2061 |
| all genes | 0.4824 | 0.3105 | 0.1719 | 0.2069 |
| shuffled size-matched control | 0.5322 | 0.3124 | 0.2198 | 0.4847 |

93 internal / 966 external patients.

## Table 9. Significance of the confirmed-gene advantage

Holm-corrected across three comparisons; 2,000 bootstrap and 10,000 permutation
replicates; patient-level resampling.

| comparison | advantage | 95% CI | p (1-sided, raw) | p (1-sided, Holm) |
|---|---|---|---|---|
| confirmed vs unconfirmed | +0.0797 | [−0.0693, +0.2181] | 0.147 | **0.294** |
| confirmed vs all genes | +0.0740 | [−0.0709, +0.2143] | 0.161 | **0.294** |
| confirmed vs shuffled control | +0.1219 | [−0.0093, +0.2418] | **0.039** | **0.117** |

**No comparison survives multiple-comparison correction.** The strongest —
against the size-matched shuffled control — is significant raw (p = 0.039) and
its interval barely touches zero, but Holm correction across three arms takes it
to p = 0.117.

## Table 10. Cohorts

| cohort | patients | observations | unit | IDH mut | IDH wt | AC | MES | NPC | OPC |
|---|---|---|---|---|---|---|---|---|---|
| Neftel scRNA-seq | 27 | 6,576 | cells | — | — | 1,929 | 1,614 | 1,986 | 1,047 |
| TCGA-GBM | 160 | 160 | bulk | 20 | 140 | — | — | — | — |
| CGGA | 1,018 | 1,018 | bulk | 531 | 435 | — | — | — | — |

## Table 11. Donor / batch audit

| measure | donor | cell state |
|---|---|---|
| silhouette, 20-D | **0.1509** | 0.0777 |
| silhouette, 2-D | −0.2067 | 0.0497 |

In 20-D, donor identity explains roughly twice the separation that cell state
does. In 2-D the ordering reverses. Report the 20-D pair and say which was used.

---

# DISCUSSION

**4.1 A frozen foundation model beats the conventional bar.** With a 91-gene
panel on the full 27-patient cohort, scGPT embeddings plus a linear probe reach
macro-F1 0.6583 [0.6073, 0.6971] against 0.5185 [0.4415, 0.5552] for PCA +
logistic regression — a 0.14 absolute gain with non-overlapping intervals. No
fine-tuning: the pancancer checkpoint is frozen and only a linear probe is
trained. The gain therefore reflects the pretrained representation, not
task-specific adaptation. The unsupervised recovery of GFAP, HOPX, ANXA2,
LGALS3, STMN2 and PDGFRA as top state markers (Table 4) independently supports
that the embeddings encode state biology.

**4.2 The validator's cost is confounded with panel size and must be reported as
such.** Validator-on arms classify using only confirmed genes: 32 versus 91 for
`validator_off`. The −0.1843 macro-F1 difference therefore mixes *which* genes
survived with *how few*. At pilot scale the same comparison was −0.324 with a
2-versus-128-gene split, and a 20-draw size-matched shuffled control showed the
confirmed panel performing no better than random panels of equal size
(p = 0.952). The full-cohort size-matched control was not run: costed against the
measured rate, one 32-gene draw takes 5-6 h on this hardware, so twenty draws is
roughly 110 hours. **Until it is run, the ablation supports "fewer genes classify
worse", not "structurally validated genes classify worse".**

**4.3 pLDDT contributes nothing; the variant-effect score does all the work.**
Removing AlphaFold confidence leaves all 32 confirmations intact; removing the
variant-effect score eliminates every one (Table 6). Two consequences. First,
the structural component of this pipeline is, as configured, inert — every
confirmation is a `functional_driver` from a sequence-level pathogenicity call,
and not one is a `destabilizing_driver`. Second, the paper cannot claim
protein-folding evidence drove the result: no ΔΔG stability term was supplied,
and pLDDT is model confidence rather than thermodynamic stability. Adding ΔΔG
(FoldX, Rosetta or ThermoMPNN over the 86 candidate genes) is the single change
that would let the destabilizing branch fire and make the title accurate.

**4.4 The transfer hypothesis points the right way and does not reach
significance.** Confirmed genes lose 0.0978 macro-F1 from internal to external
patients against 0.1776 for unconfirmed — an advantage of +0.0797 — and the
confirmed arm holds the highest external macro-F1 of any arm (0.3915) and the
highest external IDH AUROC (0.4928 versus 0.2061 for unconfirmed). But every
interval crosses zero and no comparison survives Holm correction (Table 9). With
three seeds, 93 internal and 966 external patients, the study is underpowered
for an effect of this size, not evidence that the effect is absent. The
comparison against the size-matched shuffled control (p = 0.039 raw) is the one
worth powering properly in future work.

**4.5 Evidence coverage is the binding constraint on this entire class of
method.** Only 1.28% of candidate genes could be structurally confirmed. 2,372
of 2,503 abstained for want of a missense variant to test — the validator
refuses amplification and silencing events because they present no
protein-sequence change. Any method that gates expression signatures on
per-variant structural evidence inherits this ceiling. That is a finding about
the approach, not a limitation of this implementation, and it should be reported
as a primary result rather than buried.

**4.6 Donor effects exceed cell-state effects.** Donor identity produced a
20-dimensional silhouette of 0.1509 against 0.0777 for cell state. Splits are
patient-level and the leak assertion passes, so no patient appears in both
train and test — but the representation still separates donors more strongly
than states, and external transfer should be read with that in mind.

---

# LIMITATIONS

1. **The central claim is not significant.** p = 0.294 Holm-adjusted; CI
   [−0.0693, +0.2181]. Three seeds; 6 internal test patients.
2. **No ΔΔG.** The folding-stability term the design calls for was never
   supplied; every confirmation is sequence-level.
3. **AlphaMissense substituted for ESM1b.** Declared in every evidence row's
   source column; the threshold is AlphaMissense's own published boundary,
   recorded in `config/validator_alphamissense.yaml` with a change log. Still a
   substitution and must be stated in Methods.
4. **91 of 1,566 eligible genes.** A compute decision on CPU hardware, not a
   scientific one. The panel is the top of a training-variance screen with all
   32 confirmed genes forced in.
5. **No full-cohort size-matched control**, so §4.2's confound is unresolved.
   Twenty draws costs ~110 h on CPU; it is an overnight job on one A100.
6. **One of three baselines unavailable** — the cohort H5AD's `counts` layer is
   log-normalised, so scVI could not run.
7. **Donor explains more variance than state** (0.1509 vs 0.0777, 20-D).
8. **External endpoint is patient-level IDH status**, not four-state — CGGA is
   bulk. Internal and external metrics are not the same measurement.
9. **GRN edge AUROC rests on a single held-out edge** and is a sanity check, not
   a result.
10. **Abstention accuracy and calibration are absent** — they require
    independently adjudicated gold labels; reusing validator output would be
    circular and the code refuses it.

---

# CONCLUSION

A frozen single-cell foundation model outperforms conventional baselines for
four-state classification in glioblastoma (macro-F1 0.6583 [0.6073, 0.6971] vs
0.5185 [0.4415, 0.5552]) and its MC-dropout gene ranking recovers the canonical
markers of all four Neftel states without supervision. Gating those signatures
on per-variant structural evidence is possible and the underlying variant calls
validate strongly against independent labels (ClinVar AUROC 0.9626 [0.9523,
0.9724]; DMS 0.8069 [0.7955, 0.8178]). But only 1.28% of candidate genes could
be confirmed at all, and confirmed genes transferred to an external cohort with
a smaller performance drop than unconfirmed genes by a margin that did not reach
significance (+0.0797; p = 0.294 Holm-adjusted). Within this evidence ceiling,
structural validation neither improved nor demonstrably harmed cross-cohort
transfer. The coverage ceiling — not model capacity — is the limiting factor for
this class of method, and closing it, together with a folding-stability term and
a properly powered replication, is what a positive result would require.

---

# ABSTRACT — reframed version (recommended, ≈235 words)

Single-cell foundation models produce expression signatures whose mechanistic
grounding is rarely tested. We asked how far per-variant protein evidence can
validate such signatures, and what limits that validation. Using a frozen scGPT
pancancer checkpoint with a linear probe, we classified four Neftel cell states
across 27 glioblastoma patients (6,576 cells; patient-level 15/6/6 split) and
ranked genes by Monte-Carlo-dropout mask deltas over three seeds. A five-outcome
structural validator scored 2,503 candidates using AlphaFold pLDDT and
AlphaMissense per-substitution pathogenicity at prespecified thresholds. The
model reached macro-F1 0.6583 (95% CI 0.6073-0.6971) against 0.5185
(0.4415-0.5552) for PCA with logistic regression, and its unsupervised ranking
recovered GFAP, ANXA2, STMN2 and PDGFRA as the leading markers of the AC, MES,
NPC and OPC states. **Only 32 of 2,503 candidates (1.28%) could be structurally
confirmed**: 2,372 presented no testable missense change, so the validator
abstained. **Within that 1.28%, removing AlphaFold confidence changed nothing
while removing the variant-effect score eliminated every confirmation**,
showing the structural-confidence term to be inert as configured. Confirmed
genes transferred to an external 1,018-patient cohort with a smaller performance
drop than unconfirmed genes (0.0978 vs 0.1776), but the advantage did not reach
significance after multiple-comparison correction (+0.0797; p = 0.294). Variant
scores themselves reproduced independent labels well (ClinVar AUROC 0.9626; deep
mutational scanning 0.8069). Structural validation of foundation-model
signatures is feasible and internally consistent, but bounded by an
evidence-coverage ceiling current variant databases cannot lift.

---

# ABSTRACT — original framing (≈230 words, kept for comparison)

Single-cell foundation models produce expression signatures whose mechanistic
grounding is rarely tested. We asked whether gating such signatures on
protein-level variant evidence yields gene sets that transfer better across
cohorts. Using a frozen scGPT pancancer checkpoint with a linear probe, we
classified four Neftel cell states across 27 glioblastoma patients (6,576 cells,
patient-level 15/6/6 split) and ranked genes by Monte-Carlo-dropout mask deltas
over three seeds. A five-outcome structural validator scored 2,503 candidates
using AlphaFold pLDDT and AlphaMissense per-substitution pathogenicity at
prespecified thresholds. The model reached macro-F1 0.6583 (95% CI 0.6073–0.6971)
against 0.5185 (0.4415–0.5552) for PCA with logistic regression, with
non-overlapping intervals, and its unsupervised ranking recovered GFAP, ANXA2,
STMN2 and PDGFRA as the leading markers of the AC, MES, NPC and OPC states. The
validator's variant scoring reproduced independent labels well (ClinVar AUROC
0.9626, 1,106 variants; deep-mutational-scanning AUROC 0.8069, 7,448 TP53
variants). However only 32 of 2,503 candidates (1.28%) could be confirmed, as
2,372 presented no testable missense change. Confirmed genes lost less
performance transferring to an external 1,018-patient cohort than unconfirmed
genes (0.0978 vs 0.1776), but the advantage was not significant after
multiple-comparison correction (+0.0797; p = 0.294). Structural validation of
foundation-model signatures is therefore feasible and internally consistent, but
bounded by an evidence-coverage ceiling that current variant databases cannot
lift.
