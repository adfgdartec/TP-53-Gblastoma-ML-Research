#!/usr/bin/env bash
# Run from the repository root:  bash run_2026-12-13.sh
# Step 0 refuses to run unless the criteria file is committed. Outputs are never overwritten.
set -euo pipefail
cd "$(dirname "$0")"
git ls-files --error-unmatch reports/mentor_revision_2026-12-13/criteria_2026-12-13.md >/dev/null 2>&1 \
  || { echo "Commit reports/mentor_revision_2026-12-13/criteria_2026-12-13.md first."; exit 1; }
git diff --quiet -- reports/mentor_revision_2026-12-13/criteria_2026-12-13.md \
  || { echo "criteria file has uncommitted changes; commit it first."; exit 1; }
git rev-parse HEAD > /tmp/start_sha_2026-12-13.txt
PY=${PYTHON:-python3}
$PY scripts/mutation_feasibility_2026-12-13.py
$PY scripts/dndscv_set_enrichment_2026-12-13.py
$PY scripts/backbone_overlap_2026-12-13.py
echo "done. start commit: $(cat /tmp/start_sha_2026-12-13.txt)"
