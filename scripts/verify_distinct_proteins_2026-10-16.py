"""Count substitutions once per distinct protein accession and version the handoff."""
import csv
import hashlib
import importlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_revision_2026-10-16'
EXPORT=ROOT/'export_for_claude_2026-10-16'


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def write(path,value):
    with path.open('x') as f:
        if isinstance(value,str):f.write(value)
        else:json.dump(value,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def prepare():
    verifier=importlib.import_module('scripts.verify_mentor_numbers_2026-10-16')
    universe=set(read(OUT/'source_variants_2026-10-16.json')['original_candidates'])
    proteins={}
    for path in sorted((ROOT/'data/external/alphamissense').glob('*_aa_substitutions.csv')):
        gene,accession=path.name.removesuffix('_aa_substitutions.csv').rsplit('_',1)
        if gene.upper() in universe:proteins.setdefault(accession,[]).append(path)
    total=passing=0;duplicates=[]
    for accession,paths in sorted(proteins.items()):
        if len(paths)>1:
            hashes=[sha(p) for p in paths]
            if len(set(hashes))!=1:raise ValueError(f'Conflicting substitution tables for {accession}: {paths}')
            duplicates.append({'accession':accession,'files':[str(p.relative_to(ROOT)) for p in paths],'sha256':hashes[0]})
        scores={}
        with paths[0].open() as stream:
            for row in csv.DictReader(stream):
                try:scores[row['protein_variant']]=float(row['am_pathogenicity'])
                except (KeyError,ValueError):continue
        total+=len(scores);passing+=sum(v>=0.564 for v in scores.values())
    old=read(OUT/'provenance_followups_2026-10-16.json')
    current={'numerator':passing,'denominator':total,'fraction':passing/total,'percent':100*passing/total}
    correction={'status':'DONE','threshold':0.564,'distinct_protein_accessions':len(proteins),
      'gene_labeled_tables':sum(map(len,proteins.values())),'duplicate_accession_tables':duplicates,
      'E1_all_substitutions_distinct_proteins':current,
      'E1_observed_distinct_gene_variant_pairs':old['E1']['observed_distinct_gene_variant_pairs'],
      'prior_gene_labeled_table_sum':old['E1']['all_substitutions_current_candidate_proteins'],
      'prior_result_status':'SUPERSEDED_FOR_DISTINCT_PROTEIN_DENOMINATOR',
      'supersedes':'provenance_followups_2026-10-16.json/E1/all_substitutions_current_candidate_proteins and E1/current_scored_proteins',
      'exact_reason':'Two gene-labeled files for one accession have identical bytes. Summing both counts the same protein substitution table twice. The distinct-protein enumeration counts each accession once. No variant verdict, score file, candidate list or patient split was changed.',
      'mapping_limit':'The duplicated filenames are reported as found on disk. This artifact does not independently resolve the gene-to-accession mapping.',
      'quoted_older_percentages':old['E1']['quoted_percentages'],'older_base_rate_artifact':old['E1']['older_artifact'],
      'E2':old['E2']}
    path=OUT/'provenance_followups_distinct_proteins_2026-10-16.json';write(path,correction)
    paper=read(OUT/'paper_ready_numbers_2026-10-16.json')
    paper['mentor_revision_sources']['E1_distinct_proteins']={'source_file':str(path.relative_to(ROOT)),'sha256':sha(path),'status':'DONE'}
    for pointer,value in verifier.leaves(correction):
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            paper['mentor_revision_numeric_registry'].append({'key_path':'E1_distinct_proteins'+pointer,'source_file':str(path.relative_to(ROOT)),'source_key_path':pointer,'value':value})
    paper['mentor_revision_export_notes']['E1_correction']='Use mentor_revision_sources.E1_distinct_proteins for the protein base rate. The original E source is retained as a gene-labeled-table sum; its protein denominator and protein count are superseded.'
    write(OUT/'paper_ready_numbers_verified_2026-10-16.json',paper)
    verification=verifier.verify(paper);write(OUT/'verification_results_final_2026-10-16.json',verification)
    if verification['fail_count']:raise RuntimeError(verification['failures'])
    oldkeys=(OUT/'KEY_NUMBERS_2026-10-16.txt').read_text()
    header='E1 CORRECTION: use provenance_followups_distinct_proteins_2026-10-16.json for the distinct-protein base rate. Earlier E1 protein sums are superseded gene-labeled-table totals.\n'
    corrected=[]
    for pointer,value in verifier.leaves(correction):
        if isinstance(value,(int,float,bool)) or isinstance(value,str) and any(k in pointer for k in ('status','reason','supersedes')):corrected.append('E1_distinct_proteins'+pointer+' = '+json.dumps(value)+' | '+path.name)
    write(OUT/'KEY_NUMBERS_FINAL_2026-10-16.txt',header+'\n'.join(corrected)+'\n\nEARLIER RESULT INDEX (E1 PROTEIN SUM SUPERSEDED):\n'+oldkeys)
    write(OUT/'START_HERE_2026-10-16.md',
      '# Final handoff entrypoint\n\nUse CLAUDE_MENTOR_REVISION_VERIFIED_2026-10-16.zip.\n\nUse paper_ready_numbers_verified_2026-10-16.json, verification_results_final_2026-10-16.json, KEY_NUMBERS_FINAL_2026-10-16.txt, and MANIFEST_VERIFIED_2026-10-16.txt as the final register, verification, index, and inventory. Earlier versions are retained without overwriting.\n\nThe current distinct-protein substitution base rate is in provenance_followups_distinct_proteins_2026-10-16.json. The initial provenance_followups file summed gene-labeled tables. Two filenames share an accession and identical bytes, so that sum counted one protein table twice. Its all-substitution protein denominator and current_scored_proteins field are superseded. The observed-variant base rate and all frozen rule results are unchanged.\n\nThe original requested parts remain partial exactly as analysis_status_2026-10-16.json records. A has missing historical definition commits. C2 has missing full-universe model mappings. F lacks the original named figure sources and a matched seed comparison. C4 is skipped by THIRD_BACKBONE=none. REPRODUCTION_CONSTRAINTS_2026-10-16.md records why the unchanged full reproduction script conflicts with the prohibition on examples/ fixtures. The analytical reproduction and mandatory numerical checkpoints are complete.\n\nThe final verification count is recorded in verification_results_final_2026-10-16.json. Source-pointer and numerical-check success does not turn missing experiments into completed experiments.\n')
    print(json.dumps({'distinct_protein_base_rate':current,'proteins':len(proteins),'verification_pass_count':verification['pass_count'],'verification_fail_count':verification['fail_count']},indent=2))


def export():
    sources=sorted([p for p in OUT.iterdir() if p.is_file()]+list((ROOT/'scripts').glob('*2026-10-16.py')))
    for source in sources:
        target=EXPORT/source.name
        if target.exists():
            if sha(target)!=sha(source):raise FileExistsError('Existing export differs: '+str(target))
            continue
        shutil.copy2(source,target)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    rows=['original_path\tsize_bytes\tsha256\tmtime_utc\tgit_sha_at_verified_export']
    for path in sorted(EXPORT.iterdir()):
        source=OUT/path.name if (OUT/path.name).exists() else ROOT/'scripts'/path.name
        if not source.exists():source=path
        assert sha(source)==sha(path)
        stamp=datetime.fromtimestamp(path.stat().st_mtime,timezone.utc).isoformat().replace('+00:00','Z')
        rows.append(f'{source.relative_to(ROOT)}\t{path.stat().st_size}\t{sha(path)}\t{stamp}\t{commit}')
    rows.append('# This manifest covers every other flat export file and excludes itself.')
    write(EXPORT/'MANIFEST_VERIFIED_2026-10-16.txt','\n'.join(rows)+'\n')
    target=ROOT/'CLAUDE_MENTOR_REVISION_VERIFIED_2026-10-16.zip'
    with zipfile.ZipFile(target,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for path in sorted(EXPORT.iterdir()):z.write(path,arcname=EXPORT.name+'/'+path.name)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for path in EXPORT.iterdir():assert hashlib.sha256(z.read(EXPORT.name+'/'+path.name)).hexdigest()==sha(path)
    result=read(OUT/'verification_results_verified_2026-10-16.json')
    print(json.dumps({'zip':str(target),'sha256':sha(target),'files':len(list(EXPORT.iterdir())),
       'zip_integrity':'PASS','verification_pass_count':result['pass_count'],'verification_fail_count':result['fail_count']},indent=2))


if __name__=='__main__':
    import sys
    export() if len(sys.argv)>1 and sys.argv[1]=='export' else prepare()
