# Week 3 + Week 4 technical tasks: what is finished, what is blocked, and why

Written 2026-09-05. Every number here is read from an artifact on disk; the
artifact path is given so nothing has to be taken on trust.

---

## 1. Kiran's confidence-interval question — answered with measurements

> "the confidence interval of 2.5% should be significantly smaller than the
> confidence interval of 97.5% … A potential factor may be my pilot splits being
> too small, though each pilot split was 5-10 patients"

**The splits are not the cause.** The bootstrap in `src/evaluation/bootstrap.py`
resamples **patients**, not cells:

```python
sampled = rng.choice(patients, size=len(patients), replace=True)
```

With one distinct `patient_id`, every replicate rebuilds the identical table, so
all 1,000 estimates are the same number and the 2.5th and 97.5th percentiles
coincide — while still reporting `valid_replicates: 1000` and
`non_estimable_replicates: 0`. That is exactly the signature in
`eval_results/harmony_knn/metrics.json`.

Measured on real predictions, dropping the same test rows down from six patients
to one (`scripts/diagnose_bootstrap_interval.py`, artifact
`reports/week3-full-baselines/bootstrap_interval_diagnosis.json`):

| test patients | cells | ci 2.5 | ci 97.5 | **width** | valid replicates | degenerate |
|---|---|---|---|---|---|---|
| **1** | 355 | 0.39051 | 0.39051 | **0.00000** | 400 | **yes** |
| 2 | 491 | 0.39051 | 0.45371 | 0.06319 | 306 | no |
| 3 | 705 | 0.36454 | 0.45910 | 0.09456 | 385 | no |
| 4 | 895 | 0.35205 | 0.46021 | 0.10816 | 399 | no |
| 5 | 1,168 | 0.37823 | 0.46621 | 0.08798 | 400 | no |
| 6 | 1,289 | 0.38501 | 0.46080 | 0.07579 | 400 | no |

The interval collapses at **exactly one patient** and is healthy from two
upward. 355 cells is plenty; one patient is not.

**So what happened?** The split *file* has 5–10 patients, but the prediction rows
that reached the evaluator carried one distinct `patient_id`. Check yours with:

```bash
python -c "import json,sys;rows=[json.loads(l) for l in open(sys.argv[1])];\
import collections;print(collections.Counter(r['split'] for r in rows));\
print('distinct patients:',len({r['patient_id'] for r in rows if r.get('split')=='test'}))" \
  baseline_results/harmony_knn/predictions.jsonl
```

Two likely culprits, both worth ruling out: the predictions file was filtered to
one patient before evaluation, or `patient_id` was written as a constant (a run
id, a cohort name) rather than the per-cell patient.

`eval_results/harmony_knn/evaluation_manifest.json` points at
`baseline_results\harmony_knn\predictions.jsonl` — a Windows path not present in
this checkout — so the input file itself has to be checked on the machine that
produced it.

### The harness now says this out loud

A zero-width interval is arithmetic, not precision, and it should never be
published as a confidence interval. `summarize_bootstrap` now carries three
extra fields:

```json
"distinct_patients": 1,
"interval_degenerate": true,
"degenerate_reason": "one distinct patient_id reached the evaluator, so every
                      bootstrap replicate resamples the same rows"
```

Three tests pin the behaviour (`tests/test_evaluation.py`): the one-patient
collapse, a real interval at six patients, and the separate case where many
patients all return the same estimate — also labelled, with its own reason.

Re-running evaluation on the frozen pilot changed **zero** numeric values per
`run_id` (verified field by field); the new fields are additive. All 12 pilot
runs are non-degenerate, on **2** distinct test patients — which is why the
pilot's intervals are wide and coarse, and why the full-cohort numbers below
rest on a firmer footing.

---

## 2. Full-cohort baselines — the bar the system has to clear

`reports/week3-full-baselines/`, 27 Neftel patients, 6,576 cells, patient-level
split 15/6/6 (3,791 / 1,496 / 1,289 cells), 3 seeds, chance = 0.250.

| method | macro-F1 (mean ± sd) | 95% CI (seed 17) | balanced accuracy | CI |
|---|---|---|---|---|
| **pca_logreg** | **0.5185 ± 0.0000** | **[0.4415, 0.5552]** | 0.5349 | [0.4517, 0.5681] |
| harmony_knn | 0.4383 ± 0.0001 | [0.3851, 0.4604] | 0.4686 | [0.4278, 0.4819] |
| scvi_probe | — | — | — | `not_applicable` |

Every interval is non-degenerate on 6 patient clusters. `pca_logreg` is
deterministic across seeds (fixed `random_state`, no stochastic component), so
its sd is exactly 0 — expected, not a bug.

These reproduce the earlier `reports/baselines_combined` run to six decimal
places, independently, and add the bootstrap intervals that run did not carry.

**PCA + logistic regression at 0.519 is the number to beat.** For scale: the
pilot scGPT `validator_off` arm reached 0.530 on 9 patients and 128 genes. The
"boring but strong" baseline is level with it. The paper must say so.

### scvi_probe is blocked by a data defect, not a missing package

`reports/baselines_combined` recorded the reason as *"scvi-tools is not
installed"*, which reads like an environment fix. It is not the binding
constraint. The data check at `src/baselines/scvi_probe.py:48` runs **before**
the import at `:50`, and it fails first:

```
scVI input must be finite, non-negative, integer-like raw counts
```

Measured on `neftel_analysis_cohort.h5ad`: `layers["counts"]` has **max 3.17**
and **32.2% non-integer entries**. It is log-normalized data stored under the
name `counts`. Installing scvi-tools would not make this run.

**Owner: Jeffrey (Data & Cohorts).** Preprocessing must keep the true integer
count matrix in `layers["counts"]` before CP10K + log1p. Until then `scvi_probe`
is correctly `not_applicable` rather than silently mis-modelled — which is the
right behaviour, but it costs the paper one of three baselines.

---

## 3. Week 3 status

| # | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| 3.1 | Scale preprocessing, regenerate splits, leak assertion | Jeffrey | **done** | leak assertion in the suite; 15/6/6, zero patient overlap |
| 3.2 | Full mutation→gene mapping + join-coverage QC | Jeffrey | **done, low coverage** | 422/2,503 through the preprocessed join. A *pipeline* ceiling: the raw MAF has `HGVSp_Short` on 19,756/19,758 missense variants |
| 3.3 | Donor/batch audit at full size + figure | Jeffrey | **done** | 20-D silhouette: donor **0.151** > state **0.078**, so donor explains more — state that as a limitation. In 2-D the sign flips (donor −0.207, state 0.050); quote the 20-D pair and say which you used |
| 3.4 | Full scGPT + MC dropout, save embeddings/rankings/seeds | Adit | **pilot scale; full scale needs the A100** | 12/12 pilot runs, reproduced identically. Full cohort ≈ 317 GPU-h — `docs/A100_WEEK3_WEEK4_RUNBOOK.md` |
| 3.5 | CellFM + Geneformer if timings allow | Adit | **scope decision** | stays scGPT-only, recorded as `phase1_scgpt_only` with the measured compute reason |
| 3.6 | Ablations, one variable at a time | Adit | **pilot scale complete** | 4 arms × 3 seeds, identical cells and folds, **plus** a 20-draw size-matched shuffled-gene control |
| 3.7 | At least three seeds | Adit | **done** | 17, 42, 101 everywhere |
| 3.8 | Evidence ablations: drop pLDDT / ESM1b / ΔΔG | Ishaan | **done** | drop ESM1b → **0 confirmed**; drop pLDDT or ΔΔG → TP53 flips destabilizing → functional (TABLE 12) |
| 3.9 | Shuffled control head-to-head | Ishaan | **done — null** | confirmed pair 0.206 vs 20 random 2-gene panels 0.259; 19/20 matched or beat it; **p = 0.952** |
| 3.10 | Abstention metrics + calibration | Ishaan | **blocked** | `abstention_validator_eval.csv` has 0 rows. Scoring against our own output would be circular |
| 3.11 | Variant AUROC vs ClinVar and a DMS assay | Ishaan | **blocked** | both templates have 0 rows. The MAF's `clinvar_type` is a variant TYPE code (M/D/S/I), not pathogenicity |
| 3.12 | Cohort characteristics table | Alexis | **done** | 27 Neftel / 6,576 cells; 160 TCGA; 1,018 CGGA |
| — | Baselines at full scale | Jeffrey/Alexis | **2 of 3 done** | §2 above; scvi_probe blocked on the counts layer |

## 4. Week 4 status

| # | Task | Owner | Status | Evidence |
|---|---|---|---|---|
| 4.1 | CGGA with frozen thresholds, no retuning | Jeffrey | **done** | same `config/qc.yaml`, untouched |
| 4.2 | Internal-vs-external delta table | Jeffrey | **done** | TABLE 13 / TABLE 14 |
| 4.3 | Internal → CGGA, all five proposal metrics | Adit | **3 of 5** | macro-F1 ✅ · internal→external drop ✅ · GRN edge AUROC ✅ (one holdout edge) · variant AUROC ❌ · abstention accuracy ❌ |
| 4.4 | Headline: drop for confirmed vs unconfirmed | Adit | **done — null** | `confirmed_beats_shuffled: false`; the dual criterion correctly returns `no_result` rather than a number |
| 4.5 | Significance: bootstrap/permutation, CIs, multi-arm correction | Ishaan | **done** | Holm across 3 arms, 2,000 bootstrap + 10,000 permutation replicates (TABLE 15) |
| 4.6 | Re-run the 4-gene gate on the final frozen config | Ishaan | **done — 4/4** | classification gate 4/4; publication gate still blocked on provenance only |

---

## 5. Everything still blocked, and the one thing that unblocks each

Nothing on this list is blocked by compute. All five templates in
`docs/input_templates/` currently have **headers and zero rows**.

| blocked | needs | consequence today |
|---|---|---|
| 9 of 12 validator-ON runs at any scale | `protein_evidence.production.csv` with pLDDT + ESM1b + ΔΔG for **≥20 genes** (`minimum_confirmed_genes: 20`) | `week3_validator_outcomes.jsonl` has **0 confirmed** genes; validator-ON arms raise `validator-on ablation is evidence-blocked` |
| 3.11 variant AUROC | `clinvar_validator_eval.csv` **and** `dms_validator_eval.csv` | `variant_auroc: non_estimable` |
| 3.10 abstention + calibration | `abstention_validator_eval.csv`, independently adjudicated | `abstention_accuracy_and_calibration: non_estimable` |
| a publishable GRN edge AUROC | `grn_holdout.production.csv` | current prior is 13 hand-curated edges with **one** unique holdout edge |
| `scvi_probe` baseline | integer counts in `layers["counts"]` | one of three baselines unavailable |
| 3.4 / 3.6 at full internal-cohort scale | A100 time (~317 GPU-h, or ~61 with the 300-gene screened panel) | `docs/A100_WEEK3_WEEK4_RUNBOOK.md` has the step-by-step |

---

## 6. Verification

```
177 tests pass · ruff clean · mypy clean on 103 source files
TABLE 4  arm means unchanged: 0.205797 / 0.209680 / 0.224391 / 0.530278
TABLE 20 reproduction check: 12 of 12 runs identical to the last decimal place
```

Re-running evaluation after the bootstrap change altered **zero** numeric values
per `run_id`; only the ordering (now deterministic by `run_id`) and the three new
diagnostic fields differ.
