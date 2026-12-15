# Suspended matched Geneformer refresh

- Process: PID 58797, PGID 58797
- Resume: `kill -CONT 58797` while the parent session remains alive.
- Command: `PYTHONPATH=src:. .venv-scgpt/bin/python scripts/run_backbone_comparison.py --workers 4 --skip-size-control`
- Durable checkpoint: `reports/cpu-run/audit/geneformer_ranking_91_gene_validator_off_checkpoint.jsonl`
- Snapshot: 56 state-gene rows (14 fully completed genes); the running partial gene is not represented and will be recomputed on resume.
- Rationale: suspended at user request to stop CPU background processes; no computation or checkpoint data was discarded.

If PID 58797 no longer exists, run `./resume_geneformer_refresh.sh` from this directory. It restarts from the JSONL checkpoint and skips the 56 completed rows.
