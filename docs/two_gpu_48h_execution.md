# Two-GPU, 36–48 hour execution sheet

Run every command from the repository root. This sheet assigns disjoint work
to one A100 and one L4. It does not claim that the exhaustive 1,566-gene,
20-pass `validator_off` matrix can finish in 48 hours: the measured A100 rate
is 9.15 genes/hour, or about 171 hours for one seed and 513 hours for three.

## Non-negotiable scientific gate

The current validator file has 2,503 rows but zero confirmed genes (2,454
`abstain`, 49 `data_deficient`). Ishaan's real, provenance-complete protein
evidence is therefore the critical path. No GPU command can repair missing
evidence. Do not lower `minimum_confirmed_genes`, relabel missing evidence, or
call a blocked/partial run a result.

The 48-hour target is realistic for the CPU audits and baselines, all
validator-on arms if the confirmed set is near the 20-gene floor, and the
deterministic `mc_dropout_off` arms. The exhaustive validator-off MC arm is an
ongoing/supplementary computation unless the authors freeze and disclose a
different two-stage screening protocol before inspecting new outcomes.

## Terminal 0 — each machine: clone, assets, and archive safety

At GitHub's password prompt, paste the PAT; never place it in the command or a
chat message. A private-repository PAT needs repository read access (classic:
`repo`; fine-grained: this repository plus Contents read) and any required SSO
authorization. A 403 is an authorization problem, not a Git syntax problem.

```bash
git clone https://github.com/adfgdartec/TP-53-Gblastoma-ML-Research.git
cd TP-53-Gblastoma-ML-Research
git checkout week34-code
git pull --ff-only origin week34-code
```

Prefer the repository asset tar created by `scripts/build_a100_asset_bundle.py`.
If only the ZIPs are available, first check free space and integrity:

```bash
df -h .
ls -lh data/*.zip
unzip -t "data/TP53 Dataset(preprocessed)-20260820T001259Z-1-001.zip"
unzip -t "data/TP53 Dataset(preprocessed)-20260820T001259Z-1-003.zip"
unzip -t data/TP53_combined_old_new_20260820.zip
```

The `-001` and `-003` files are individually valid, complementary ZIP files;
they are not byte fragments to concatenate. Together they expand to about
3.55 GiB. Extract both into the same staging root with no-overwrite mode:

```bash
mkdir -p data/import_20260820
unzip -n "data/TP53 Dataset(preprocessed)-20260820T001259Z-1-001.zip" -d data/import_20260820
unzip -n "data/TP53 Dataset(preprocessed)-20260820T001259Z-1-003.zip" -d data/import_20260820
```

`TP53_combined_old_new_20260820.zip` is a separate 6.39-GiB expanded archive
with `older/` and `combined/` roots. Do not extract it over
`data/import_20260820`; use a separate directory only if those combined files
are actually needed:

```bash
mkdir -p data/import_combined_20260820
unzip -n data/TP53_combined_old_new_20260820.zip -d data/import_combined_20260820
```

Before GPU allocation, verify the exact ignored assets and hashes:

```bash
python scripts/build_a100_asset_bundle.py
python scripts/build_a100_asset_bundle.py \
  --verify-manifest reports/readiness/a100_asset_manifest.json
python scripts/audit_execution_readiness.py \
  --output reports/readiness/execution_readiness_before_gpu.json
```

Do not delete source archives until verification passes. Do not extract large
archives into `/tmp`; use persistent storage for data/results and local SSD
only for caches and the virtual environment.

## Jeffrey — CPU terminal: frozen data, splits, and GRN

```bash
tmux new -s jeffrey-data-grn
cd /path/to/TP-53-Gblastoma-ML-Research
source .venv/bin/activate
export PYTHONPATH="$PWD/src:."

python build_pilot_subsample.py 2>&1 | tee reports/jeffrey_build_pilot.log
python scripts/build_tcga_pilot_mutation_join.py 2>&1 | tee reports/jeffrey_mutation_join.log
python scripts/run_grn_sanity_check.py \
  --config config/week2_adit.yaml \
  --train-prior "data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_train_prior.csv" \
  --held-out "data/import_20260820/TP53 Dataset(preprocessed)/prior/grn_pilot_adit_holdout_check.csv" \
  --output reports/jeffrey_grn_run/grn_sanity_current.json \
  2>&1 | tee reports/jeffrey_grn_run.log
```

The current one-positive-edge GRN holdout is a software check only. Jeffrey
must separately deliver the larger frozen holdout before anyone writes a GRN
performance claim.

## Ishaan — L4 terminal 1: protein evidence and Stage 3/4

The repository consumes but does not compute AlphaFold, ESM1b, or ΔΔG scores.
Run the team's independent scoring pipeline on the L4, then place its audited
output at `data/pilot/protein_evidence.csv`, exactly one preselected variant per
gene, including source/version provenance. Then run:

```bash
tmux new -s ishaan-evidence
cd /path/to/TP-53-Gblastoma-ML-Research
source .venv/bin/activate
export PYTHONPATH="$PWD/src:."

python scripts/build_internal_candidate_universe.py 2>&1 | tee reports/stage34/candidates.log
python scripts/build_stage34_inputs_from_combined_data.py \
  --protein-evidence data/pilot/protein_evidence.csv \
  2>&1 | tee reports/stage34/input_build.log
python run_stage3_4.py \
  --output reports/stage34/combined_full_candidate_run.json \
  2>&1 | tee reports/stage34/stage34.log
python scripts/build_week3_validator_outcomes.py 2>&1 | tee reports/stage34/week3_handoff.log
python scripts/build_cross_cohort_verdicts.py 2>&1 | tee reports/stage34/cross_cohort_verdicts.log
python run_coverage_audit.py 2>&1 | tee reports/stage34/coverage.log

python - <<'PY'
import json
from collections import Counter
from pathlib import Path
rows = [json.loads(line) for line in Path("data/pilot/week3_validator_outcomes.jsonl").read_text().splitlines() if line.strip()]
counts = Counter(row["outcome"] for row in rows)
confirmed = counts["destabilizing_driver"] + counts["functional_driver"]
print({"rows": len(rows), "bucket_counts": dict(counts), "confirmed": confirmed})
assert len(rows) == 2503, "Stage 3/4 did not cover the complete candidate universe"
assert confirmed >= 20, "GPU validator-on arms remain scientifically blocked"
PY

sha256sum data/pilot/protein_evidence.csv \
  data/pilot/stage34_combined_records.jsonl \
  data/pilot/week3_validator_outcomes.jsonl \
  reports/stage34/combined_full_candidate_run.json \
  > reports/stage34/handoff.sha256
```

Transfer those four files plus `handoff.sha256` to both GPU workspaces and run
`sha256sum -c reports/stage34/handoff.sha256` there before starting experiments.

## Alexis — CPU terminal: all runnable baselines, all three seeds

```bash
tmux new -s alexis-baselines
cd /path/to/TP-53-Gblastoma-ML-Research
source .venv/bin/activate
export PYTHONPATH="$PWD/src:."

for seed in 17 42 101; do
  for method in pca_logreg harmony_knn; do
    python baselines.py \
      --method "$method" \
      --adata "data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad" \
      --splits splits/combined_full_cohort_neftel_patient_splits.json \
      --fold 0 --seed "$seed" \
      --config config/baselines_pilot.yaml \
      --output "reports/pilot_baselines_verified/seed${seed}/${method}" \
      2>&1 | tee "reports/pilot_baselines_verified/seed${seed}_${method}.log"

    python eval.py \
      --cell-predictions "reports/pilot_baselines_verified/seed${seed}/${method}/predictions.jsonl" \
      --splits splits/combined_full_cohort_neftel_patient_splits.json \
      --config config/evaluation_pilot.yaml \
      --output "reports/pilot_baselines_verified/seed${seed}/${method}_eval" \
      2>&1 | tee "reports/pilot_baselines_verified/seed${seed}_${method}_eval.log"
  done
done

python scripts/summarize_combined_baselines.py \
  --root reports/pilot_baselines_verified \
  --output reports/pilot_baselines_verified/baseline_bar.json \
  2>&1 | tee reports/pilot_baselines_verified/summary.log
```

scVI remains `not_applicable` until true raw integer Neftel counts arrive. Do
not exponentiate logTPM or rename it as counts.

## Adit — A100 terminal 1: setup, benchmark, then `all_on`

Use a persistent result directory and a scratch directory outside the repo:

```bash
tmux new -s adit-a100
cd /path/to/TP-53-Gblastoma-ML-Research
export GBM_A100_SCRATCH=/mnt/localssd/gbm-a100-scratch
export GBM_PERSISTENT_OUTPUT_DIR="$HOME/gbm-results"
export PYTHON_BIN=python3.11
mkdir -p "$GBM_A100_SCRATCH" "$GBM_PERSISTENT_OUTPUT_DIR"
bash scripts/bootstrap_a100.sh
source "$GBM_A100_SCRATCH/venv-a100/bin/activate"
export PYTHONPATH="$PWD/src:."
export HF_HOME="$GBM_A100_SCRATCH/huggingface"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export TRANSFORMERS_CACHE="$HF_HOME/transformers"
nvidia-smi

python scripts/run_a100_week3.py \
  --config config/model_a100_local.yaml \
  --scratch "$GBM_A100_SCRATCH" \
  --results "$GBM_PERSISTENT_OUTPUT_DIR" \
  --session-id paper-a100
```

After Ishaan's checksum and 20-gene gate pass, run the reference arm on all
seeds. This is disjoint from the L4 assignment:

```bash
python scripts/run_a100_week3.py \
  --config config/model_a100_local.yaml \
  --scratch "$GBM_A100_SCRATCH" \
  --results "$GBM_PERSISTENT_OUTPUT_DIR" \
  --session-id paper-a100 \
  --run-week3 \
  --week3-config config/week3_adit.yaml \
  --week3-output "$GBM_PERSISTENT_OUTPUT_DIR/paper-a100/experiments" \
  --week3-seed 17 --week3-seed 42 --week3-seed 101 \
  --week3-ablation all_on
```

If the L4 benchmark predicts that its assigned `grn_off` work will miss the
deadline, run `grn_off` on the A100 afterward into a new session/output and do
not run it simultaneously on both machines.

Only after paper-critical validator-on work finishes should the A100 resume the
known seed-17 `validator_off` checkpoint. The code has a one-time allowlist for
its exact legacy fingerprint and will correct the stale 20-gene status to the
100 rows/25 genes actually present. The full three-seed arm remains outside the
48-hour promise. If the old session is at the previously documented path, the
resume command is:

```bash
python scripts/run_week3_experiments.py \
  --config "$HOME/gbm-results/adit-week3-a100/week3_runtime_config.yaml" \
  --output "$HOME/gbm-results/adit-week3-a100/experiments" \
  --seed 17 \
  --ablation validator_off \
  2>&1 | tee -a "$HOME/gbm-results/adit-week3-a100/validator_off_resume.log"
```

## Ishaan — L4 terminal 2: benchmark, deterministic arm, then `grn_off`

Use a separate checkout/result root from the evidence process. The same CUDA
environment works on the L4; the benchmark records its actual speed.

```bash
tmux new -s ishaan-l4
cd /path/to/TP-53-Gblastoma-ML-Research
export GBM_A100_SCRATCH=/mnt/localssd/gbm-l4-scratch
export GBM_PERSISTENT_OUTPUT_DIR="$HOME/gbm-results-l4"
export PYTHON_BIN=python3.11
mkdir -p "$GBM_A100_SCRATCH" "$GBM_PERSISTENT_OUTPUT_DIR"
bash scripts/bootstrap_a100.sh
source "$GBM_A100_SCRATCH/venv-a100/bin/activate"
export PYTHONPATH="$PWD/src:."
nvidia-smi

python scripts/run_a100_week3.py \
  --config config/model_a100_local.yaml \
  --scratch "$GBM_A100_SCRATCH" \
  --results "$GBM_PERSISTENT_OUTPUT_DIR" \
  --session-id paper-l4

python scripts/run_a100_week3.py \
  --config config/model_a100_local.yaml \
  --scratch "$GBM_A100_SCRATCH" \
  --results "$GBM_PERSISTENT_OUTPUT_DIR" \
  --session-id paper-l4 \
  --run-week3 \
  --week3-config config/week3_adit.yaml \
  --week3-output "$GBM_PERSISTENT_OUTPUT_DIR/paper-l4/experiments" \
  --week3-seed 17 --week3-seed 42 --week3-seed 101 \
  --week3-ablation mc_dropout_off \
  --week3-ablation grn_off
```

## Monitor terminal on each GPU

Detach tmux with `Ctrl-b d`; reattach with `tmux attach -t NAME`. In a second
terminal, use:

```bash
nvidia-smi
tmux ls
tail -f "$GBM_PERSISTENT_OUTPUT_DIR/paper-a100/week3_experiments.stdout.txt"
```

For per-gene truth, inspect the checkpoint files rather than inferring progress
from GPU utilization:

```bash
find "$GBM_PERSISTENT_OUTPUT_DIR" -name checkpoint_status.json -print -exec \
  python -m json.tool {} \;
find "$GBM_PERSISTENT_OUTPUT_DIR" -name ranking_checkpoint.jsonl -exec wc -l {} +
```

The orchestrator now streams stdout/stderr live, writes a `running` stage to
`run_manifest.json` immediately, checkpoints every completed gene, and does
not create a duplicate compressed archive unless `--archive-session` is given.

## Results terminal — evaluation, merge gate, figures, and paper lock

Copy the A100 and L4 result directories to one persistent workspace without
renaming run directories. Evaluate every completed prediction file:

```bash
mkdir -p reports/week3_adit/evaluation
find "$HOME/gbm-results/paper-a100/experiments" \
     "$HOME/gbm-results-l4/paper-l4/experiments" \
     -name predictions.jsonl -print0 | while IFS= read -r -d '' predictions; do
  run_id=$(basename "$(dirname "$predictions")")
  python eval.py \
    --cell-predictions "$predictions" \
    --splits splits/combined_full_cohort_neftel_patient_splits.json \
    --config config/evaluation_pilot.yaml \
    --output "reports/week3_adit/evaluation/$run_id"
done

python scripts/merge_week3_worker_manifests.py \
  --manifest "$HOME/gbm-results/paper-a100/experiments/manifest.json" \
  --manifest "$HOME/gbm-results-l4/paper-l4/experiments/manifest.json" \
  --output reports/week3_adit/combined_worker_manifest.json
```

The merge command deliberately exits nonzero and writes `paper_ready: false`
if any of the 12 prespecified runs is missing or blocked. Do not hide that exit
code. Finish the other paper artifacts:

```bash
python scripts/audit_execution_readiness.py \
  --output reports/readiness/execution_readiness_final.json
python scripts/run_cross_cohort.py \
  --config config/cross_cohort.yaml \
  --output reports/cross_cohort
python scripts/generate_paper_figures.py \
  --output reports/paper_figures
PYTHONPATH=src:. pytest -q 2>&1 | tee reports/final_test.log
```

## Clock ownership

- Hours 0–3: both GPU environments, archive/asset verification, benchmarks;
  Jeffrey starts GRN/data, Alexis starts baselines, Ishaan starts evidence.
- Hours 3–8: Ishaan must deliver complete evidence and the five-bucket audit.
  This is the go/no-go gate for nine validator-on runs.
- Hours 8–32: A100 runs `all_on`; L4 runs `mc_dropout_off`, then `grn_off`.
- Hours 32–42: finish/move `grn_off` if needed, evaluate predictions, run
  cross-cohort analysis and figures.
- Hours 42–48: freeze hashes/manifests/tables and write Results, Discussion,
  Conclusion, and Abstract only from artifacts marked completed.

If evidence is still below 20 genes at hour 8, the correct paper result is a
documented feasibility failure with bucket counts—not a fabricated complete
ablation. If the combined manifest is not `paper_ready`, remove claims that
depend on missing arms and label the matrix incomplete.
