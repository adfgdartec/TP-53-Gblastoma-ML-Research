# Reviewer revision: representative-variant rule sensitivity

This section supersedes the cross-disease and instability-model wording in
`PAPER_RESULTS_AND_DISCUSSION.md`. All numbers below are computed in
`reports/cpu-run/audit/reviewer_revision_2026-09-30.json` by
`python -m scripts.run_reviewer_revision`; the previous inputs remain unchanged.

## Methods

We applied AlphaMissense pathogenicity cutoff 0.564 to scored missense variants.
There are **four distinct gene-level decisions**: R1, the score of the most
recurrent variant; R2, the highest score; R3, the lowest score; and R4, the score
at the lowest integer protein position. The earlier R5 (“any variant passes”)
is algebraically identical to R2, and R6 (“all variants pass”) is identical to
R3 at a fixed cutoff. They are retained as aliases in the reproducibility
artifact, not counted as independent rules. The program asserts both identities
for all three candidate-restricted cohorts.

For a matched cross-cancer universe, we froze the 1,082 GBM genes used in the
original rule analysis before inspecting contrast-cohort outcomes. We applied
that same symbol list to GBM, LUAD, and SKCM. A gene enters a cohort's
candidate-restricted denominator only if that cohort has a scored missense
variant; absence of such a variant is missing evidence, not a negative verdict.
For the primary magnitude comparison we further intersected the scored lists,
leaving **the same 961 genes in all three cohorts**. The GBM source is the
original patient-gene mutation join; LUAD and SKCM use the public PanCancer
Atlas MAF files. All cohorts use the same scoring and rule engine.

The GBM instability diagnostic was trained on 649 genes and evaluated on 433
held-out genes (60/40 stratified split, seed 1729). The primary logistic model
excludes the threshold-straddling indicator, which determines the label in
this rule set. Prediction uses a prespecified 0.5 probability cutoff.

For the four prespecified gate genes—TP53, IDH1, EGFR, and RPRM—we applied all
six named decisions to the frozen GBM variants and checked their membership in
the saved matched Geneformer 91-gene comparison panel and ranking. The rule
engine reads mutation recurrence and AlphaMissense scores. Geneformer does not
score the variants; its role here is panel mapping and ranking.

## Results

| Cohort | Frozen 1,082-list: scored genes | Four-rule counts R1/R2/R3/R4 | Fold spread | Exactly matched 961-gene counts R1/R2/R3/R4 | Fold spread |
|---|---:|---:|---:|---:|---:|
| GBM | 1,082 | 282 / 437 / 169 / 278 | 2.59× | 248 / 394 / 141 / 244 | 2.79× |
| LUAD | 982 | 267 / 680 / 78 / 266 | 8.72× | 260 / 671 / 73 / 259 | 9.19× |
| SKCM | 1,049 | 273 / 840 / 30 / 234 | 28.00× | 249 / 787 / 24 / 209 | 32.79× |

The descriptive ordering GBM < LUAD < SKCM holds in both candidate controls.
These controlled values replace the earlier cross-disease comparison of 2.59×
GBM (candidate restricted), 8.83× LUAD (genome wide), and 18.65× SKCM (genome
wide). The latter three numbers used different universes, so their magnitudes
were not comparable. The matched analysis is descriptive: the cohorts differ in
their observed variant distributions and mutation coverage, and three disease
summaries cannot establish a disease-level causal trend.

On held-out GBM genes, the primary instability model correctly classified
**426/433 (98.38%)**: 105 true positives, 321 true negatives, 5 false positives,
and 2 false negatives. Balanced accuracy was 98.30%; AUROC was 0.9980 and AUPRC
was 0.9939. This validates prediction of the *rule-defined* label on unseen
genes from the same mutation cohort. It does not independently validate a
clinical or biological instability outcome, because both predictors and label
derive from the variant-score data.

| Gate gene | Scored GBM variants | Geneformer panel / ranking | R1 | R2 = R5 | R3 = R6 | R4 |
|---|---:|---|---|---|---|---|
| TP53 | 62 | yes / yes | pass | pass | fail | pass |
| IDH1 | 3 | yes / yes | pass | pass | pass | pass |
| EGFR | 51 | yes / yes | pass | pass | fail | fail |
| RPRM | 1 | yes / no | fail | fail | fail | fail |

TP53 and EGFR change verdict under the rules; IDH1 and RPRM do not. RPRM is
present in the Geneformer comparison panel but has no saved ranking row. The
same variants produce the same rule verdicts under either backbone because
backbone outputs do not enter these four decisions. Therefore this gate check
**does not demonstrate independent backbone replication of rule dependence**.
An actual backbone interaction would require a prespecified model-dependent
candidate nomination or variant-scoring step and matched scGPT/Geneformer runs.

We also ran the resulting gate-gene panels through the frozen Geneformer V1-10M
encoder and the existing patient-split logistic probe. The six names yield only
three unique panels:

| Rules | Gate genes passing | Geneformer test macro-F1 | Balanced accuracy |
|---|---|---:|---:|
| R1, R2, R5 | EGFR, IDH1, TP53 | 0.3437 | 0.4046 |
| R3, R6 | IDH1 | 0.1730 | 0.2858 |
| R4 | IDH1, TP53 | 0.1730 | 0.2858 |

These are measured internal downstream results, recorded in
`reports/cpu-run/audit/geneformer_four_gate_rules_2026-09-30.json`. Panel size
changes with the rule and there are only four possible genes, so the F1 spread
does not isolate a rule effect from gene count or establish cross-backbone
replication. The 91-gene Geneformer result is a separate experiment.

## Before and after

| Reviewer concern | Before | Completed revision |
|---|---|---|
| Universe mismatch | Compared 2.59× candidate-restricted GBM with 8.83× and 18.65× genome-wide contrasts. | Re-ran all three on the frozen 1,082-symbol list and the identical 961 scored-gene intersection; reported counts and coverage. |
| Duplicated rules | Presented six as distinct choices. | Defined four decisions up front; proved R2 = R5 and R3 = R6 in each cohort. |
| Held-out accuracy | Described association and AUROC without accuracy. | Reported the saved 433-gene test split, 98.38% accuracy, full confusion matrix, and derived-label limitation. |
| Geneformer gate | No four-gene rule table linked to Geneformer. | Applied six named decisions to the four genes, ran the three unique resulting panels through frozen Geneformer, and documented the panel-size limitation. |

**Reproduction check:** `python -m scripts.run_reviewer_revision` regenerates the
JSON artifact. Its GBM candidate-restricted R1/R2/R3 counts reproduce the
previous frozen 282/437/169 result, and it asserts the two algebraic rule
identities in all three cohorts. `python -m scripts.run_geneformer_gate_rules`
regenerates the three Geneformer probe results.
