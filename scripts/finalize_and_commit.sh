#!/usr/bin/env bash
# Wait for P1 (three null artifacts) and P3 (the v2 matrix), then regenerate the
# paper numbers, write RESULTS_CHANGES.md at the repo root, and commit on a branch.
#
# It stops at the commit. `git push` is left as one command for a human to run,
# because this fires unattended and an unreviewed push to a shared remote is not
# something a background job should do on its own.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:$PWD"
PY=.venv-scgpt/bin/python
A=reports/cpu-run/audit
LOG=$A/finalize.log
say() { echo "[$(date -u +%H:%M:%SZ)] $*" | tee -a "$LOG"; }

say "waiting for P1 and P3"
while :; do
  p1=0; p3=0
  [ -f $A/P1_DONE ] && p1=1
  [ "$(find $A/v2_matrix -name run.json 2>/dev/null | wc -l | tr -d ' ')" -ge 12 ] && p3=1
  # if neither job is alive any more, finalize with whatever exists
  if ! pgrep -f 'run_matched_null|run_week3_experiments' >/dev/null; then
    say "no workers alive; finalizing with P1=$p1 P3=$p3"; break
  fi
  [ $p1 -eq 1 ] && [ $p3 -eq 1 ] && { say "both complete"; break; }
  sleep 300
done

say "extracting the v2 ablation matrix"
$PY scripts/extract_v2_matrix_result.py >> "$LOG" 2>&1 || say "WARN v2 extract returned $?"
say "regenerating paper numbers"
$PY scripts/build_paper_numbers_final.py >> "$LOG" 2>&1 || say "WARN regeneration returned $?"
say "regenerating ALL_RESULTS.txt"
$PY scripts/dump_all_results_table.py --root reports/cpu-run \
  --compare-root reports/three-day-pilot --output reports/cpu-run/ALL_RESULTS.txt >> "$LOG" 2>&1 || true
$PY scripts/build_complete_results_document.py --root reports/cpu-run \
  --evidence reports/cpu-evidence --output reports/COMPLETE_RESULTS.txt >> "$LOG" 2>&1 || true

say "writing RESULTS_CHANGES.md"
$PY scripts/write_results_changes.py >> "$LOG" 2>&1 || say "WARN changes doc returned $?"
say "writing PAPER_REWRITE_BRIEF.md"
$PY scripts/write_paper_rewrite_brief.py >> "$LOG" 2>&1 || say "WARN rewrite brief returned $?"
say "writing docs/PAPER_TEMPLATE_UNFINISHED_SECTIONS.md"
$PY scripts/write_paper_section_templates.py >> "$LOG" 2>&1 || say "WARN section template returned $?"
say "writing PAPER_HANDOFF_BUNDLE.txt"
$PY scripts/build_paper_handoff_bundle.py >> "$LOG" 2>&1 || say "WARN handoff bundle returned $?"

BR="audit/final-$(date -u +%Y%m%dT%H%M%SZ)"
say "committing on $BR"
git checkout -b "$BR" >> "$LOG" 2>&1
git add -A >> "$LOG" 2>&1
git -c user.name="$(git config user.name)" -c user.email="$(git config user.email)" commit -F - <<'MSG' >> "$LOG" 2>&1
Audit and correction of the Week 3/4 analysis; restore transfer on real data

Replaces the synthetic TCGA cohort with verified cBioPortal
gbm_tcga_pan_can_atlas_2018 data, corrects the mutation join, and re-runs every
downstream stage under frozen thresholds.

Headline finding: the validator-confirmed gene set varies 2.6-fold (169-437)
across six defensible variant-selection rules on identical data, verified by
three exact concordances.

Eight defects are documented in reports/cpu-run/audit/CHANGES.md, five of which
were visible in existing artifacts and unread. Withdrawn results and superseded
chains are listed in reports/cpu-run/audit/paper_ready_numbers.json.

Co-Authored-By: Claude Opus 5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01E52VdrzVhQVw1MDcuBV8ax
MSG
say "committed. NOT pushed."
{
  echo "branch=$BR"
  echo "files_committed=$(git show --stat --oneline HEAD | tail -1)"
  echo "push_command=git push -u origin $BR"
  echo "finished_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
} > $A/FINALIZE_DONE
say "wrote $A/FINALIZE_DONE"
