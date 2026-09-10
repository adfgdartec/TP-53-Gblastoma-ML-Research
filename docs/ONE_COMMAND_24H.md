# One command, 24 hours, Week 3 + Week 4 on the A100

```bash
cd /path/to/TP-53-Gblastoma-ML-Research
bash scripts/run_everything_a100.sh --hours 24 --output /mnt/persistent/gbm-24h
```

That is the whole thing. It bootstraps the environment, refuses to start if the
preflight fails, measures the GPU, **sizes the gene panel to fit the budget**,
runs the GPU and CPU work in parallel, then compiles every artifact the paper
needs. Rerun the identical command after any interruption — every phase skips
work whose artifact already exists and the gene ranking resumes per gene.

Options: `--hours N` (default 24) · `--gpu-workers N` (default: auto-detected,
capped at 3) · `--output DIR` · `--skip-bootstrap` (already inside the venv) ·
`--snapshot-minute MM` (default 45) · `--snapshot-large` (include embeddings).

---

## Checkpoints and upload windows

**At :45 of every hour** — fifteen minutes before the hour turns — and again
**fifteen minutes before the budget expires**, the run packages everything
finished so far into one archive:

```
<output>/snapshots/
  LATEST                                     <- name of the newest archive
  snapshot_20260906T014500Z_hourly.tar.gz    <- upload this
  snapshot_20260906T014500Z_hourly.manifest.json
```

Upload whatever `LATEST` names. Each archive is self-contained and readable on
its own — it carries a `SNAPSHOT_MANIFEST.json` at its root saying which runs
finished, which are still ranking and how many genes deep they are, and which
are evidence-blocked.

Snapshots also fire the moment phase 2 starts (so a broken upload path shows up
in seconds, not at :45), when the matrix finishes, and at the very end.

Three properties that make an archive safe to upload while the run continues:

- **Atomic.** Each archive is built under a `.part` name and renamed into place,
  so an uploader watching the directory never sees a half-written file.
- **No partial rows.** `ranking_checkpoint.jsonl` is appended and fsynced per
  gene, so a snapshot can catch a half-written final line. It is dropped and the
  manifest records `torn_trailing_line: true` for that run rather than shipping
  a corrupt row.
- **Small.** Embeddings and other binaries are excluded by default — the frozen
  pilot tree packs to **1.6 MB from 939 files** in a couple of seconds. Pass
  `--snapshot-large` if you want the `.npz` files too.

Scratch (`cache/`, `__pycache__/`), `.tmp`/`.part` files, and earlier snapshots
are never archived.

Measured: armed at 21:02:24Z with a `:03` target, the lane slept 36 s and fired
at 21:03:01Z.

### Resuming, and what happens when the protein evidence lands

Rerun the identical command. Two things make that safe:

- **The panel is not re-decided.** If `runtime_week3.yaml` already exists in the
  output tree, phase 1 reuses it. This matters: the resume fingerprint covers
  the *resolved gene list*, so a resized panel would refuse every existing
  checkpoint and discard the ranking already done. Delete
  `runtime_week3.yaml` only if you deliberately want a different panel.
- **Gene ranking resumes per gene**, and the fingerprint also pins the seed,
  fold, backbone, ablation, checkpoint and vocabulary hashes, MC settings, batch
  size, token length and precision. It refuses to resume across a change to any
  of them rather than mixing results.

If the protein evidence arrives **after** you have already started: set
`PROTEIN_EVIDENCE` and rerun the same command. The `validator_off` runs resume
untouched — evidence does not change their gene list — and the three
validator-ON arms, which were blocked and therefore have no checkpoint, start
fresh with their newly confirmed gene set. Nothing already computed is lost.

---

## Why it sizes the panel instead of taking one

A fixed panel size is a guess. The same 300 genes are twenty minutes on one card
and two days on another, and nobody knows this cluster's throughput until it is
measured. So phase 0 takes the benchmark and phase 1 binary-searches the largest
**training-variance-screened** panel whose projected matrix time fits what is
left of the budget. The panel is a prefix of the same screen at any size, so a
smaller panel is still a defensible one — it is the top-N most variable genes,
with the four gate genes and the four state positive controls always retained.

The cost model is the repo's own `project_week3_runtime.arm_workload`, applied
gene by gene: it counts the training cells each gene actually affects, pads to
batch slots, multiplies by `2 × mc_passes`, and keeps the 1.35 safety factor.
Nothing new was invented to estimate time.

### What 21.5 h of matrix budget buys, by measured throughput

Projected with the real cohort (6,576 cells, 3,791 training cells) at
`batch_size 128`, three seeds, `validator_off` runnable:

| A100 cells/s | 1 GPU | 2 GPUs | 3 GPUs |
|---|---|---|---|
| 500 | 110 | 168 | 381 |
| 1,000 | 231 | 380 | 1,187 |
| 2,000 | 555 | 1,177 | **1,566 (all)** |
| 4,000 | **1,566 (all)** | 1,566 | 1,566 |

The eligible universe is **1,566 genes** (2,503 candidates ∩ H5AD ∩ scGPT
vocabulary). The 2→3 GPU jump is larger than 1→2 because seeds shard whole:
one worker carries 3 seeds, two workers carry 2 and 1, three carry 1 each.

**These are projections, not measurements** — there is no completed A100
benchmark in the repo (`results/compute/current_scgpt_benchmark.json` is
`blocked`). Phase 1 replaces the whole table with the real number and prints
the panel it chose. For calibration, the same machinery on this M4 at 92.7
cells/s sizes the full cohort to **21 genes** in 21.5 h — the full internal
cohort is not a CPU job.

---

## What runs in parallel

Phase 2 is the parallel phase. Three kinds of work overlap because only one of
them needs the GPU:

| lane | uses | work |
|---|---|---|
| `gpu_seed17` / `gpu_seed42` / `gpu_seed101` | GPU | the scGPT matrix, one seed per lane, sharded across the GPUs `nvidia-smi -L` reports |
| `cpu_pipeline` | CPU | `run_remaining_paper_pipeline.py --skip-compute`: Stage 3/4 validator, mutation join + coverage, cohort characteristics, donor/batch audit, cross-cohort, significance, external validator metrics |
| `baselines` | CPU | `pca_logreg`, `harmony_knn`, `scvi_probe` × 3 seeds, each evaluated |

All lanes write into one output tree and are joined before phase 3. Sharing one
`--week3-output` across seed lanes is safe: `run_matrix` accumulates across
invocations keyed on `config_hash`, and JSON writes use process-unique temporary
names. A lane exiting **2** is not a failure — it means "completed with
scientific blockers", which is a result.

### Phases

| phase | serial? | what |
|---|---|---|
| 0 | serial | bootstrap venv · fail-closed preflight · **measured** benchmark · install it at `results/compute/current_scgpt_benchmark.json` |
| 1 | serial | size the panel to `hours − 2.5`; write `runtime_week3.yaml` and `candidate_panel.jsonl`; abort loudly if even the 8-gene floor misses |
| 2 | **parallel** | the three lanes above, plus the snapshot lane |
| 3 | serial | week3 evaluation · summary · 20-draw size-matched control · bootstrap-interval diagnosis · paper results manifest · figures · status board · `ALL_RESULTS.txt` · readiness audit |

---

## What you get, and what you will still not have

**Produced:** `ALL_RESULTS.txt` (21 tables, TABLE 20 compares against the frozen
M4 pilot), `paper_results.json`, `week3_evaluation/`, `summary/`,
`size_matched_control/`, `baselines/`, `paper_figures/`,
`execution_readiness.json`, and one log per lane under `logs/`.

**Still blocked, and no GPU fixes any of it.** With today's inputs the run
completes **3 of 12** arms: `week3_validator_outcomes.jsonl` has zero confirmed
genes and `minimum_confirmed_genes` is 20, so the three validator-ON arms raise
`validator-on ablation is evidence-blocked`. That is designed behaviour. To get
12 of 12, supply protein evidence before launching:

```bash
export PROTEIN_EVIDENCE=data/external/protein_evidence.production.csv
export CLINVAR=data/external/clinvar_validator_eval.csv
export DMS=data/external/dms_validator_eval.csv
export ABSTENTION_GOLD=data/external/abstention_validator_eval.csv
bash scripts/run_everything_a100.sh --hours 24 --output /mnt/persistent/gbm-24h
```

The driver forwards whichever of those are set to the Stage 3/4 rebuild, which
is what turns blocked arms into runnable ones and makes `variant_auroc` and
`abstention_accuracy_and_calibration` estimable. All four templates currently
have headers and zero rows (`docs/input_templates/`).

`scvi_probe` will report `not_applicable`: `layers["counts"]` in the cohort
H5AD is log-normalized (max 3.17, 32.2% non-integer), not raw counts.

---

## If something goes wrong

- **Phase 1 says `misses_deadline`.** Even 8 genes do not fit. Raise `--hours`,
  add GPUs, or check the benchmark — a throughput far below 500 cells/s usually
  means the run landed on CPU. `panel_decision.json` has the arithmetic.
- **A GPU lane dies.** Rerun the same command. Ranking checkpoints after every
  gene with an `fsync`, and the resume fingerprint refuses to resume across a
  config change rather than mixing results.
- **Out of memory with 2–3 lanes on one card.** Pass `--gpu-workers 1`; the
  panel is then sized for a single worker automatically.
- **The whole thing must fit less than 24 h.** `--hours 8` works the same way;
  the panel just comes out smaller, and the run stays honest about its size —
  every table reports the panel it used.
