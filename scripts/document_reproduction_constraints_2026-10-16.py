"""Record forbidden fixture dependencies and issue a versioned final ZIP.

The earlier archive and manifest remain unchanged. A final manifest covers
the complete supplemented flat export, and a new ZIP contains that export.
"""
import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_revision_2026-10-16'
EXPORT=ROOT/'export_for_claude_2026-10-16'


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    evidence=[]
    queries={
      'scripts/reproduce_all.sh':['run python -m pytest','run python scripts/verify_pilot_inputs.py'],
      'scripts/verify_pilot_inputs.py':['scripts/build_three_day_neftel_pilot.py'],
      'scripts/build_three_day_neftel_pilot.py':['default=Path("examples/validator_gate_input.jsonl")'],
      'tests/test_week2.py':['examples/grn_edge.synthetic.jsonl'],
      'tests/test_validator.py':['examples/validator_gate_input.jsonl','examples/validator_gold.synthetic.jsonl']}
    for name,tokens in queries.items():
        path=ROOT/name;lines=path.read_text().splitlines()
        for i,line in enumerate(lines):
            if any(token in line for token in tokens):evidence.append({'path':name,'line':i+1,'verbatim':line,'source_sha256':sha(path)})
    assert any(r['path']=='scripts/reproduce_all.sh' for r in evidence)
    assert any(r['path']=='scripts/build_three_day_neftel_pilot.py' for r in evidence)
    result={'status':'NOT_COMPUTED','item':'Unchanged full scripts/reproduce_all.sh execution',
        'exact_reason':'The script invokes tests that read examples/ synthetic fixtures. Its frozen-input rebuild invokes build_three_day_neftel_pilot.py with a default gate input under examples/. Task Rule 5 forbids synthetic data and anything under examples/. The unchanged full reproduction pipeline cannot be executed under that constraint.',
        'evidence':evidence,'prohibited_fixture_execution':'NOT_RUN',
        'completed_scope':'Existing rule threshold sweep, held-out instability-model fit, and reviewer cross-cancer rule pipeline; required numerical checkpoints reproduce. No new full encoder matrix or same-universe backbone nomination was completed.',
        'clarifies':['analysis_status_2026-10-16.json/mandatory_reproduction','CLAUDE_HANDOFF_2026-10-16.md'],
        'archive_policy':'Earlier archive, reports and MANIFEST.txt remain unchanged. MANIFEST_FINAL_2026-10-16.txt covers the supplemented export. Use the FINAL ZIP for handoff.'}
    jsonpath=OUT/'reproduction_constraints_2026-10-16.json'
    with jsonpath.open('x') as f:json.dump(result,f,indent=2,sort_keys=True);f.write('\n')
    mdpath=OUT/'REPRODUCTION_CONSTRAINTS_2026-10-16.md'
    with mdpath.open('x') as f:
        f.write('# Full reproduction constraint\n\nStatus: NOT_COMPUTED.\n\n'+result['exact_reason']+'\n\n')
        for row in evidence:f.write(f"- {row['path']}:{row['line']}: `{row['verbatim'].strip()}`\n")
        f.write('\n'+result['completed_scope']+'\n\nUse CLAUDE_MENTOR_REVISION_FINAL_2026-10-16.zip. The earlier archive and manifest remain unchanged. MANIFEST_FINAL_2026-10-16.txt covers the supplemented flat export.\n')
    # The script is committed after this preparation stage. The separate
    # export stage records that commit in the final manifest.
    print('Full reproduction constraint recorded')


def export():
    sources=[OUT/'reproduction_constraints_2026-10-16.json',OUT/'REPRODUCTION_CONSTRAINTS_2026-10-16.md',Path(__file__).resolve()]
    for source in sources:
        target=EXPORT/source.name
        if target.exists():raise FileExistsError(target)
        shutil.copy2(source,target)
    git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    rows=['original_path\tsize_bytes\tsha256\tmtime_utc\tgit_sha_at_final_export']
    for path in sorted(EXPORT.iterdir()):
        source=OUT/path.name if (OUT/path.name).exists() else ROOT/'scripts'/path.name
        if not source.exists():source=path
        assert sha(source)==sha(path)
        mtime=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat().replace('+00:00','Z')
        rows.append(f'{source.relative_to(ROOT)}\t{path.stat().st_size}\t{sha(path)}\t{mtime}\t{git_sha}')
    rows.append('# This final manifest covers every other export file, including the original MANIFEST.txt. It excludes itself.')
    manifest=EXPORT/'MANIFEST_FINAL_2026-10-16.txt'
    with manifest.open('x') as f:f.write('\n'.join(rows)+'\n')
    archive_path=ROOT/'CLAUDE_MENTOR_REVISION_FINAL_2026-10-16.zip'
    with zipfile.ZipFile(archive_path,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in sorted(EXPORT.iterdir()):archive.write(path,arcname=EXPORT.name+'/'+path.name)
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==len(list(EXPORT.iterdir()))
        for path in EXPORT.iterdir():assert hashlib.sha256(archive.read(EXPORT.name+'/'+path.name)).hexdigest()==sha(path)
    print(json.dumps({'final_zip':str(archive_path),'sha256':sha(archive_path),'files':len(list(EXPORT.iterdir())),
       'CRC_and_SHA256_checks':'PASS','git_sha_at_final_export':git_sha},indent=2))


if __name__=='__main__':
    import sys
    export() if len(sys.argv)>1 and sys.argv[1]=='export' else main()
