#!/bin/zsh
# Restart-safe: the runner skips completed state-gene rows in the durable JSONL checkpoint.
set -euo pipefail
repo_dir="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$repo_dir"
exec env PYTHONPATH=src:. .venv-scgpt/bin/python scripts/run_backbone_comparison.py --workers 4 --skip-size-control
