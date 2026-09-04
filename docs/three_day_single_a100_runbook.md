# Three-day single-A100 run

This is the production path for the remaining Week 3/4 work. The current Mac
can now execute the same scGPT estimator through the resumable
[Apple Silicon CPU fallback](m4_cpu_fallback.md), but its measured full-scale
MC-dropout runtime does not fit three days.

Use the 40 GB profile when available. The 20 GB profile reduces the inference
batch from 128 to 64 and the grouped MC passes from four to two. Both profiles
run the same estimator, folds, three seeds, 20 MC passes, and one-factor-at-a-
time ablations.

## Start the run

Keep scratch and final results outside the Git checkout:

```bash
export GBM_A100_SCRATCH=/mnt/local-nvme/gbm-a100
export GBM_PERSISTENT_OUTPUT_DIR=/mnt/persistent/gbm-results
bash scripts/bootstrap_a100.sh
source "$GBM_A100_SCRATCH/venv-a100/bin/activate"
python scripts/run_remaining_paper_pipeline.py \
  --gpu-memory-gb 40 \
  --hours 72 \
  --output "$GBM_PERSISTENT_OUTPUT_DIR/paper-final"
```

For a 20 GB A100 partition, change only `--gpu-memory-gb 40` to
`--gpu-memory-gb 20`.

Rerun the identical command after interruption. Each gene ranking and each
pipeline stage resumes from its persistent checkpoint. Do not reuse the old
pre-optimization Week 3 output directory: its scoring/execution fingerprint is
intentionally incompatible with the corrected estimator.

## Deadline gate

Before any long experiment, the command:

1. verifies CUDA, package pins, model hashes, split assets, and scratch space;
2. checks the optimized encoder output against scGPT's public forward;
3. executes the largest configured grouped-MC tensor shape to catch OOM early;
4. measures optimized throughput on 1,000 real training cells; and
5. counts the actual affected training cells for every mapped candidate gene.

The three-seed matrix starts only if the conservative projection fits within
64 GPU-hours, reserving eight hours for evaluation and report assembly. With
the current 1,566 scGPT-mapped candidates, the launch threshold is about 1,053
effective cells/second. The exact result is written to
`paper-final/gpu/runtime_projection.json`.

## Outputs

The single command produces:

- cohort and donor/batch audit artifacts;
- raw-archive extraction provenance, the full frozen-internal-TCGA mutation/CNA
  join, and candidate call-coverage QC;
- real and shuffled validator results plus pLDDT, ESM1b, and ddG ablations;
- all runnable scGPT seeds/arms, embeddings, rankings, predictions, checkpoints,
  and patient-bootstrap evaluations;
- ClinVar/DMS AUROC, abstention strata, and calibration when independent labeled
  tables are present under `data/`;
- cross-cohort results, patient bootstrap/permutation inference, Holm correction;
  and
- `paper_results.json`, the authoritative paper-readiness ledger.

Missing independent evidence remains explicitly non-estimable. The pipeline
does not convert a missing label, a wrong endpoint, or a blocked arm into a
numeric result.

## Current evidence limitations

The supplied raw TCGA mutation/CNA archives are discovered automatically. In
the frozen 160-patient internal TCGA H5AD, 33 patients have a joined call and
422 of 2,503 candidate genes have at least one missense/CNA call.

No independent pLDDT/ESM1b/ddG table, ClinVar/DMS score-label table, or
adjudicated abstention-gold table is currently discoverable under `data/`.
The supplied CGGA bulk cohort has IDH labels but no AC/MES/NPC/OPC truth. The
paper's specified held-out endpoint is therefore patient-level IDH macro-F1;
an external four-state cell classification will remain explicitly
non-estimable and will not be substituted into the paper.
