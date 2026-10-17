"""Preserve the exact existing source dependencies used by the dated scripts."""
import hashlib
import json
import subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_revision_2026-10-16'
FILES=['scripts/run_pi_revision_analyses.py','scripts/run_reviewer_revision.py',
       'scripts/run_backbone_comparison.py','scripts/run_size_controlled_classification.py',
       'scripts/build_internal_candidate_universe.py','scripts/build_internal_candidate_panel.py',
       'src/models/scgpt_internal.py','src/models/candidate_scoring.py',
       'src/baselines/base.py','config/qc.yaml','config/validator_alphamissense.yaml',
       'reports/cpu-run/runtime_week3.yaml']


def main():
    manifest=[]
    for name in FILES:
        source=ROOT/name
        snapshot=OUT/('dependency_'+source.stem+'_2026-10-16'+source.suffix)
        data=source.read_bytes()
        with snapshot.open('xb') as stream:stream.write(data)
        manifest.append({'original_path':name,'snapshot':snapshot.name,'sha256':hashlib.sha256(data).hexdigest(),
          'tracked_before_task':bool(subprocess.check_output(['git','ls-files','--',name],cwd=ROOT,text=True).strip())})
    with (OUT/'dependency_snapshots_2026-10-16.json').open('x') as f:json.dump({'status':'DONE','files':manifest},f,indent=2);f.write('\n')
    with (OUT/'DEPENDENCY_NOTES_2026-10-16.md').open('x') as f:
        f.write('# Dependency snapshots\n\nThe dependency files retain the exact source code and configuration read by this task. Some original scripts were untracked before this task. The dependency snapshot JSON maps their dated snapshot filenames back to the original repository paths. The original files were not overwritten.\n\nRaw-input reproduction requires the repository structure, the input files and checkpoints in source_input_manifest_2026-10-16.json, and the original dependency paths. Restore snapshots only into a fresh checkout with absent destination files. The dated scripts deliberately refuse to overwrite result files. They are not an in-place rerun command for this already populated output directory.\n\nThe flat export is intended for result inspection and Claude handoff. It is not a standalone distribution of the raw expression matrices, pretrained weights, or the entire repository.\n')
    print('Dependency snapshots written')


if __name__=='__main__':main()
