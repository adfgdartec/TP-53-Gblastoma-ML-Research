# Apple Silicon CPU fallback

For task-by-task commands split across independent Terminal windows, see the
[separate-terminal paper run](separate_terminal_commands.md).

The paper pipeline now selects CUDA when it is available and otherwise runs the
same scGPT estimator on CPU. The CPU path preserves the folds, three seeds,
20-pass MC dropout, common-random-number scoring, checkpoints, and provenance.
It does not silently reduce the scientific workload.

## Clean installation

From the repository root:

```bash
bash scripts/bootstrap_m4_cpu.sh
source .venv-scgpt-cpu/bin/activate
```

This creates an isolated Apple Silicon environment with the compatible
PyTorch/torchtext/scGPT combination. Do not use the system Python: its current
PyTorch and torchtext builds are ABI-incompatible.

## Run or resume the complete pipeline

```bash
python scripts/run_remaining_paper_pipeline.py \
  --compute-device auto \
  --hours 72 \
  --output reports/paper-final
```

`auto` uses CUDA if a CUDA-enabled PyTorch runtime is present and CPU otherwise.
Reusing the same output directory resumes completed stages and per-gene ranking
checkpoints. To force the fallback even if CUDA becomes visible, pass
`--compute-device cpu`.

The CPU runtime projection is intentionally advisory: the launcher records the
deadline miss, continues the resumable run, and never changes the configured
seeds or MC passes. Stop the process normally and rerun the same command to
resume.

## Measured result on this M4

The real scGPT checkpoint passed encoder equivalence and grouped-inference smoke
tests at batch size 16. The measured deterministic throughput was 6.57 cells/s.
For the currently runnable validator-off arm, the exact workload contains
55,854,400 single-pass-equivalent cell slots per seed. Across three seeds the
raw projection is about 7,086 CPU-hours; the conservative deadline projection
is about 9,567 hours (roughly 399 days).

Therefore the M4 CPU path is a valid failover and can produce identical-format
artifacts, but it cannot complete the full-scale experiment in three days. It
is useful for smoke tests, incremental/resumable progress, preprocessing,
statistics, and paper assembly while GPU compute is unavailable.

## Re-run the measured gate

```bash
python scripts/benchmark_scgpt.py \
  --config config/model_m4_cpu.yaml \
  --output reports/m4_cpu_benchmark.json

python scripts/project_week3_runtime.py \
  --config config/week3_adit_m4_cpu.yaml \
  --benchmark reports/m4_cpu_benchmark.json \
  --output reports/m4_cpu_runtime_projection.json
```

The projection command returns exit code 2 when the measured workload cannot
fit the deadline; that is a scheduling result, not a failed benchmark.
