# 300-gene pilot: review response, code changes, and the concurrent run

Everything below is read from artifacts on disk. Paths are repo-relative.

---

## 1. The review, point by point

The reviewer read `reports/reproduction/ALL_RESULTS.txt`. Three of their five
points were correct, two were misreads caused by a real bug in our reporting.

| # | Reviewer's point | Verdict |
|---|---|---|
| 1 | "Still flagged `pilot_feasibility_not_full_cohort`, `publication_ready: no`" | **Correct.** Both are declared in `config/week3_adit_m4_three_day_pilot.yaml` and are deliberate honesty flags. They do not clear by widening the panel — see §4. |
| 2 | "128–137 genes is pilot-sized, not the ~2,000–3,000 HVG panel" | **Correct, and now acted on** — 300 candidates, §3. But the ceiling is not laziness: at 300 the panel already reaches the model's 256-token input window (§5). |
| 3 | "macro-F1 ≈ 0.21–0.23, barely above the 0.25 chance floor" | **Misread, twice over.** 0.206 is *below* 0.25, not above it. And those are the `all_on` rows, which run on a **2-gene** mask, not 128. The 128-gene arm is `validator_off` at **0.530** — 2.1× chance. |
| 4 | "TABLE 19 says `full_scgpt_ablation_matrix: non_estimable`" | **Was a bug, now fixed.** All 12 runs were on disk; three consumers read a manifest that listed only the last `--ablation` invocation. TABLE 19 now reads `completed`. §2. |
| 5 | "`exceeds budget 0.000s` — the run exceeds its compute budget" | **Misread of a bad message.** `backbone_budget_gpu_seconds: 0` is how a CPU-only config says "no GPU here". The message now says so. §2. |

The reviewer's one unambiguous positive — 12/12 runs bit-identical across two
independent executions (TABLE 20) — still holds and is unchanged.

### What the numbers actually say

| arm | mask genes | input genes | macro-F1 (3 seeds) |
|---|---|---|---|
| `all_on` (validator on) | 2 | 8 | 0.206 |
| `grn_off` | 2 | 2 | 0.210 |
| `mc_dropout_off` | 2 | 8 | 0.224 |
| `validator_off` | **128** | **137** | **0.530** |

Chance for four balanced states is 0.250. The expression-only arm is well above
chance; the structurally-validated arm is below it. The gap is −0.324 macro-F1,
and the size-matched shuffled-gene control (`TABLE 7/8`, 20 draws) shows the
confirmed pair is worse than a *random* 2-gene panel: p = 0.952, 19 of 20 draws
matched or beat it. That is the paper's result, and it is not a panel-size
artifact — it is an evidence-coverage result.

---

## 2. Code changed this session

One root-cause bug, its three downstream consumers, one concurrency hazard, and
one misleading message. Full suite: **170 tests pass, Ruff clean, mypy clean on
102 files.**

| File | Change |
|---|---|
| `src/experiments/week3.py` | `run_matrix` now writes a manifest covering the **whole output directory**, not just the current invocation. Each run record carries `config_hash`; only same-design runs are adopted, so a 300-gene rerun can never inherit 128-gene runs. New `runs_this_invocation` / `runs_adopted_from_disk` fields make the merge auditable. |
| `src/experiments/week3.py` | `select_backbones` distinguishes "no GPU budget configured" from a genuine overrun. |
| `src/evaluation/paper_results_manifest.py` | Paper-readiness counts the per-run records, not the manifest — this is what flipped TABLE 19 to `completed`. |
| `scripts/dump_all_results_table.py` | TABLE 0 and TABLE 1 read the per-run records too, and share the one reader instead of a second copy of the same logic. |
| `src/gbm_study/plain_english.py` | Atomic JSON writes now use a **process-unique** temp name. Every writer previously used `manifest.json.tmp`, so concurrent seed lanes could publish a torn file. This was a prerequisite for §6. |
| `tests/test_week3_experiments.py`, `tests/test_paper_results_manifest.py` | 5 regression tests: accumulation across `--ablation` calls, refusal to mix configs, the zero-budget message, paper-readiness from run records, and 4 processes hammering one manifest. |

Nothing was deleted, and no run artifact was touched — every `run.json`,
`embeddings.npz`, `rankings.jsonl` and `predictions.jsonl` is byte-identical.
Four **derived** report files were rewritten in place from those same unchanged
artifacts, because they carried the under-count:
`reports/ALL_RESULTS.txt`, `reports/reproduction/ALL_RESULTS.txt`,
`reports/reproduction/paper_results.json` and its `.txt` companion. Both roots
now agree: 12/12 runs, `full_scgpt_ablation_matrix: completed`.

### Why this bug mattered for what comes next

The manifest bug is triggered by exactly the thing you asked for: running arms
or seeds in separate terminals against one output directory. Unfixed, the
concurrent plan in §6 would have reported a fraction of the runs it completed.

---

## 3. The 300-gene panel is built

```
data/pilot/three_day_300/          # new; data/pilot/three_day/ untouched
config/week3_adit_m4_three_day_pilot_300.yaml
config/week3_adit_m4_three_day_pilot_projection_300.yaml
config/model_m4_cpu_three_day_pilot_300.yaml
```

Measured properties of the new panel:

- **300 candidates, 309 model input genes** (was 128 / 137).
- **The 128-gene panel is a strict subset of the 300-gene panel** — 172 genes
  added, none removed. The comparison is a clean panel-size sweep.
- **Identical cohort**: same 9 patients, same 600 cells, same split file
  (`patient_splits.json` SHA-256 is byte-identical to the 128-gene pilot).

No code change was needed for the panel size — `build_three_day_neftel_pilot.py`
already took `--candidate-count`.

---

## 4. What 300 genes will and will not change

This was measured, not predicted. The 300-gene validator outcomes are built:

| bucket | 128 panel | 300 panel |
|---|---|---|
| `destabilizing_driver` | 1 (TP53) | 1 (TP53) |
| `functional_driver` | 1 (IDH1) | 1 (IDH1) |
| `abstain` | 2 | 2 |
| `data_deficient` | 124 | **296** |
| **confirmed genes** | **2** | **2** |
| **coverage** | 1.6% | **0.67%** |

**The confirmed set does not grow.** Protein evidence exists for exactly four
genes (`four_gene_gate.json`); everything else is `data_deficient` regardless of
panel size. A smoke-tested `all_on` run at 300 candidates confirms it: still 2
mask genes, still 8 input genes, 24.8 s.

So the 300-gene run will:

- leave `all_on`, `grn_off` and `mc_dropout_off` **essentially unchanged** (~0.21);
- **improve `validator_off`**, which now sees 300 genes instead of 128;
- therefore **widen** the validator gap, not close it;
- **strengthen** the coverage finding: 2 of 300 candidates carry protein evidence.

It will **not** clear `publication_ready: no`. That flag is held by four
requirements, none of which is panel size (TABLE 19): `variant_auroc` and
`abstention_accuracy_and_calibration` need a real ClinVar/DMS download,
`validator_confirmed_gene_set` and `protein_evidence_ablations` need protein
evidence for more than four genes.

Run it anyway — a stronger expression-only baseline against an unchanged 2-gene
confirmed panel is a better version of the paper's argument, not a worse one.

---

## 5. Why 300 and not 3,000

Two measured ceilings.

**Token window** (`reports/three-day-pilot-300/panel_capacity.json`). The
checkpoint runs a 256-token input window. At 128 candidates, 0 of 600 cells
exceeded it. At 300 candidates, 3 of 600 do, and lose their lowest-expressed
genes (per-cell, highest-expression-first, matching the checkpoint's
`trunc_by_sample=true` training). Median expressed genes per cell went 69 → 154.
**A 2,000-gene panel would truncate most cells**; carrying it intact needs
`token_length` around 2048, whose attention cost grows with the square of the
window. That is an A100 job, not an M4 job.

**Compute** (`reports/three-day-pilot-300/cpu/runtime_projection.json`, measured
throughput, not an estimate): 300 genes projects to **22.3 h of serial compute**
across the three seeds — 53.5 h with the 1.35 safety factor, inside the 64 h
usable budget, `status: fits`. The 2,503-gene universe would be roughly eight
times that.

---

## 6. Running it — five terminals, concurrently

### The measurement that sets the plan

`reports/three-day-pilot-300/cpu/thread_scaling.json`, 3 replicates per point,
309-gene panel:

| threads | cells/s (median) |
|---|---|
| 1 | 61.5 |
| 2 | 82.2 |
| **3** | **94.7** |
| 4 | 93.6 |
| 10 | 80.4 |

scGPT CPU inference here **saturates at 3 threads and is 15% slower at 10**. A
single worker cannot use this 10-core machine no matter how many threads you
give it. Three 3-thread workers use 9 cores at full per-worker speed:
**3.53× the aggregate throughput of one 10-thread worker.** That turns ~22.3 h
of serial compute into **roughly 7.5 h of wall clock**. The 300-gene configs are
already set to `cpu_threads: 3`.

### The commands

From the repo root. Terminals 2–5 start at the same time.

```bash
# Terminal 1 — static checks, benchmark, runtime projection (~1 min)
bash scripts/run_300_gene_pilot.sh checks

# Terminals 2, 3, 4 — one seed each, all four arms, ~7.5 h
bash scripts/run_300_gene_pilot.sh seed 17
bash scripts/run_300_gene_pilot.sh seed 42
bash scripts/run_300_gene_pilot.sh seed 101

# Terminal 5 — everything that does not depend on the scGPT matrix (15 s, measured)
bash scripts/run_300_gene_pilot.sh side
```

Then, once **all three seed lanes have exited 0**:

```bash
# Terminal 1 — evaluation, summary, size-matched control, tables
bash scripts/run_300_gene_pilot.sh finish
```

To keep a lane alive if the terminal closes:

```bash
nohup bash scripts/run_300_gene_pilot.sh seed 17 > /dev/null 2>&1 &
```

### What each lane writes

Everything lands under `reports/three-day-pilot-300/`. Nothing writes into
`reports/three-day-pilot/` or `reports/reproduction/`, so the frozen 128-gene
results stay intact and the two are directly comparable.

| lane | log | produces |
|---|---|---|
| `checks` | `logs/checks.log` | `cpu/scgpt_benchmark.json`, `cpu/runtime_projection.json` |
| `seed <N>` | `logs/seed_<N>.log` | `week3_experiments/week3-scgpt-seed<N>-*/` |
| `side` | `logs/side.log` | validator ablations, donor audit, cross-cohort, external validator |
| `finish` | `logs/finish.log` | `week3_evaluation/`, `summary/`, `size_matched_control/`, `paper_results.json`, **`ALL_RESULTS.txt`** |

The `side` lane's cross-cohort step **exits 2 by design** — it reports
`completed_with_blockers` because independent ClinVar/DMS labels are absent. The
frozen 128-gene run reports the identical status. A 2 there is the expected
result. The `side` lane has already been run and is complete.

### Resuming

Gene ranking checkpoints after every gene (`ranking_checkpoint.jsonl`,
`checkpoint_status.json`). Re-running a killed lane with the same command
resumes it — the resume fingerprint pins the seed, config, fold, backbone and
ablation, so it will refuse to resume across a config change rather than mix
results.

### Reading the result

`reports/three-day-pilot-300/ALL_RESULTS.txt`, TABLE 20, puts the 300-gene run
against the frozen 128-gene run row by row. TABLE 1 is the per-run matrix,
TABLE 4 the arm means, TABLE 5 the paired differences, TABLE 8 the control
verdict, TABLE 10 the coverage that §4 predicts will read 2 of 300.
