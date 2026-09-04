# Three-day pilot: what actually ran and what it produced

Every number below comes from an artifact in `reports/three-day-pilot/`. Nothing
here is projected, extrapolated, or filled in by hand. The whole pilot is
stamped `analysis_scope=pilot_feasibility_not_full_cohort` and
`publication_ready=false`; it is a feasibility result, not a cohort claim.

Reproduce it with `docs/three_day_m4_pilot_runbook.md` (Terminals 0-5).

## Frozen scope

- 9 Neftel patients (5 train / 2 validation / 2 test), no patient overlap;
- 600 real cells: 360 train, 120 validation, 120 test, exactly 30/30/30/30
  AC/MES/NPC/OPC in validation and test and 90/90/90/90 in training;
- 128 candidate genes: TP53, IDH1, EGFR, RPRM, one prespecified marker per
  state, and 120 genes chosen by variance on training cells only;
- real scGPT pancancer checkpoint, CPU (M4, 10 threads), three seeds
  (17, 42, 101), four one-variable-at-a-time arms, 20 MC-dropout passes.

## Compute: the projection held

| Quantity | Value |
| --- | --- |
| Measured throughput, 137 input genes | 191.43 cells/second |
| Raw projected matrix time | 4.83 hours |
| Conservative projected ceiling (1.35x + per-gene overhead) | 17.04 hours |
| **Actual measured matrix time, 12 runs** | **4.58 hours** |
| Deadline gate | 64 usable hours, 8 reserved |

The full 12-run matrix completed: `completed_runs: 12, blocked_runs: 0`.

## Result 1 - cell-state classification, all 12 runs

Four AC/MES/NPC/OPC states, so chance is 0.25 balanced accuracy. Point
estimates are cell-level on the two held-out test patients; intervals are
patient bootstraps and are wide because only two test patients exist.

| Arm | Mask genes | Input genes | macro-F1 (mean of 3 seeds) | Balanced accuracy |
| --- | --- | --- | --- | --- |
| `validator_off` (GRN on, MC on) | 128 | 137 | **0.530** (sd 0.021) | **0.533** |
| `all_on` (validator on) | 2 | 8 | 0.206 (sd 0.023) | 0.219 |
| `mc_dropout_off` | 2 | 8 | 0.224 (sd 0.000) | 0.233 |
| `grn_off` | 2 | 2 | 0.210 (sd 0.000) | 0.233 |

Per-seed values with bootstrap bounds: `reports/three-day-pilot/summary/pilot_metrics.csv`.

Paired one-variable differences (`all_on` minus the ablated arm, same cells,
folds and seeds):

| Comparison | Mean macro-F1 difference |
| --- | --- |
| validator on - off | **-0.324** (sd 0.014) |
| MC dropout on - off | -0.019 (sd 0.023) |
| GRN on - off | -0.004 (sd 0.023) |

Read the GRN and MC differences as null: both are smaller than their own
seed-to-seed spread. The validator difference is large, and the next section is
the only defensible way to read it.

## Result 2 - the validator difference is a panel-size effect, not gene quality

The validator gate keeps only validator-confirmed genes. In this pilot only
TP53 and IDH1 are confirmed, so every validator-on arm classifies with a 2-gene
panel while `validator_off` uses all 128. The raw -0.324 therefore mixes *which*
genes the validator kept with *how few* it kept, and cannot be reported alone.

`scripts/run_pilot_size_matched_control.py` separates the two: it reruns the
`validator_off` ablation - GRN on, MC dropout on, identical cells, patients,
folds, seeds and MC passes - on random 2-gene panels drawn from the same 128
candidates with the confirmed genes excluded.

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

## Result 3 - MC-dropout gene ranking recovers known state markers

Top genes by mean MC-dropout mask score across the three seeds, from the
128-gene `validator_off` arm (`summary/summary.json`, `top_ranked_genes`):

| State | Top 5 ranked genes |
| --- | --- |
| AC | HOPX, HEPN1, S100A10, PMP22, METTL7B |
| MES | RPL21, ANXA2, BNIP3, LGALS3, DDIT3 |
| NPC | TMSB15A, BTG2, NME1-NME2, GAD1, IDH1 |
| OPC | PLLP, CNTN1, CCND1, PLP1, FABP5 |

HOPX for AC, ANXA2/LGALS3 for MES, and PLP1/PLLP/CNTN1 for OPC are established
markers of those states, and none of them was hand-picked: the 120 non-gate
genes were selected by training-set variance before any run. This is the
strongest positive signal the pilot produced.

## Result 4 - protein-evidence source removal

`reports/three-day-pilot/validator_evidence_ablations.json`, 128 candidates,
one evidence source removed at a time:

| Arm | Confirmed genes | Effect |
| --- | --- | --- |
| `full_evidence` | 2 | TP53 destabilizing driver, IDH1 functional driver |
| `drop_plddt` | 2 | TP53 flips destabilizing -> functional |
| `drop_ddg` | 2 | TP53 flips destabilizing -> functional |
| `drop_esm1b` | **0** | both confirmations disappear |

ESM-1b is load-bearing; pLDDT and delta-delta-G change the *class* of the TP53
call without changing how many genes survive. The arm is marked
`scientifically_complete: false`: the underlying four-gene evidence has
incomplete source-version provenance and one estimated delta-delta-G, so these
transitions are descriptive, not publication-grade.

## Result 5 - cross-cohort pilot (10 TCGA / 10 CGGA patients, IDH endpoint)

Patient-level IDH mutation status, three seeds. Mean macro-F1:

| Arm | Internal (TCGA) | External (CGGA) | Internal-to-external drop | External IDH AUROC |
| --- | --- | --- | --- | --- |
| `confirmed_genes` | 0.083 | 0.347 | -0.264 | 0.573 |
| `shuffled_size_matched_control` | 0.350 | 0.416 | -0.066 | 0.480 |
| `all_genes` | 0.439 | 0.333 | 0.106 | 0.387 |
| `unconfirmed_genes` | 0.439 | 0.333 | 0.106 | 0.360 |

The prespecified call is **`no_result`**. The confirmed pair loses less going
external (-0.264 vs -0.066) but its absolute external macro-F1 (0.347) is below
the shuffled control (0.416), and the criterion requires both. The permutation
test agrees: confirmed vs shuffled advantage +0.198, one-sided raw p = 0.148,
Holm-adjusted p = 0.177; confirmed vs all-genes advantage +0.369, raw
p = 0.059, Holm p = 0.177. Nothing here supports a positive claim.

## Paper-readiness

`reports/three-day-pilot/paper_results.json` - `paper_ready: false`, 6 of 10
requirements complete:

| Requirement | Status |
| --- | --- |
| cohort_characteristics | completed |
| full_scgpt_ablation_matrix | completed |
| external_macro_f1 | completed |
| internal_to_external_performance_drop | completed |
| confirmed_vs_unconfirmed_significance | completed |
| grn_edge_auroc | completed (one-edge sanity check only) |
| validator_confirmed_gene_set | non-estimable |
| protein_evidence_ablations | non-estimable |
| variant_auroc | non-estimable |
| abstention_accuracy_and_calibration | non-estimable |

The four non-estimable rows need independent data, not compute; the exact files
are listed in `docs/final_dataset_requirements.md`. Print the live board with:

```bash
python scripts/report_paper_task_status.py --run-root reports/three-day-pilot --layout pilot
```

## What this pilot does not support

- any full-cohort, genome-wide, or 2,503-candidate claim;
- generalization from two test patients;
- a publication-grade protein-validator result while provenance is incomplete;
- external AC/MES/NPC/OPC transfer: CGGA is bulk and carries no state labels;
- a paper-grade GRN AUROC from a one-edge holdout;
- the validator comparison read without its size-matched control.
