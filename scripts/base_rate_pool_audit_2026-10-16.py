"""Distinguish loader-selected gene tables, selected proteins, and all accessions."""
import csv
import hashlib
import importlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_revision_2026-10-16'


def read(path):return json.loads(path.read_text())
def write(path,payload):
    with path.open('x') as f:
        if isinstance(payload,str):f.write(payload)
        else:json.dump(payload,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')


def main():
    universe=set(read(OUT/'source_variants_2026-10-16.json')['original_candidates'])
    input_manifest=read(OUT/'source_input_manifest_2026-10-16.json')
    hashes={r['path']:r['sha256'] for r in input_manifest['input_files']}
    selected={};all_files={}
    for path in sorted((ROOT/'data/external/alphamissense').glob('*_aa_substitutions.csv')):
        gene,accession=path.name.removesuffix('_aa_substitutions.csv').rsplit('_',1)
        gene=gene.upper()
        if gene not in universe:continue
        scores={}
        with path.open() as f:
            for row in csv.DictReader(f):
                try:scores[row['protein_variant']]=float(row['am_pathogenicity'])
                except (KeyError,ValueError):continue
        if not scores:continue
        relative=str(path.relative_to(ROOT))
        row={'gene':gene,'accession':accession,'source_file':relative,'sha256':hashes[relative],
             'substitutions':len(scores),'passing':sum(v>=0.564 for v in scores.values())}
        selected[gene]=row
        all_files.setdefault(gene,[]).append(row)
    def rates(rows):
        n=sum(r['substitutions'] for r in rows);passing=sum(r['passing'] for r in rows)
        return {'numerator':passing,'denominator':n,'fraction':passing/n,'percent':passing/n*100}
    old=read(OUT/'provenance_followups_2026-10-16.json')
    gene_sum=rates(selected.values())
    assert gene_sum==old['E1']['all_substitutions_current_candidate_proteins']
    proteins={};duplicate=[]
    for gene,row in sorted(selected.items()):
        accession=row['accession']
        if accession in proteins:
            prior=proteins[accession]
            assert prior['sha256']==row['sha256']
            duplicate.append({'accession':accession,'gene_labels':[prior['gene'],gene],
                'source_files':[prior['source_file'],row['source_file']],'sha256':row['sha256']})
        else:proteins[accession]=row
    per_protein=rates(proteins.values())
    all_accessions=read(OUT/'provenance_followups_distinct_proteins_2026-10-16.json')
    result={'status':'DONE','threshold':0.564,
      'primary_pool_policy':'Preserve the existing load_am_by_gene selection: sorted filenames, last nonempty scored table per gene. Count each selected protein accession once for the protein-level base rate.',
      'E1_primary_selected_distinct_proteins':{'protein_accessions':len(proteins),'rate':per_protein},
      'E1_selected_gene_labeled_tables':{'gene_tables':len(selected),'rate':gene_sum,
           'status':'GENE_TABLE_DENOMINATOR; NOT_UNIQUE_PROTEINS'},
      'E1_all_available_distinct_accessions':{'protein_accessions':all_accessions['distinct_protein_accessions'],
           'gene_labeled_files':all_accessions['gene_labeled_tables'],'rate':all_accessions['E1_all_substitutions_distinct_proteins'],
           'status':'ALTERNATIVE_POOL; INCLUDES_ACCESSIONS_NOT_SELECTED_BY_EXISTING_LOADER'},
      'duplicate_selected_accession_tables':duplicate,
      'genes_with_multiple_available_accession_files':{gene:{'files':rows,'selected_file':selected[gene]['source_file']} for gene,rows in all_files.items() if len(rows)>1},
      'selected_table_inventory':selected,
      'E1_observed_distinct_gene_variant_pairs':old['E1']['observed_distinct_gene_variant_pairs'],
      'E1_older_artifact':old['E1']['older_artifact'],'E1_older_all_substitutions':old['E1']['older_all_substitutions'],
      'E1_older_observed':old['E1']['older_observed'],'E1_quoted_percentages':old['E1']['quoted_percentages'],
      'E2':old['E2'],
      'supersedes_for_primary_E1':['provenance_followups_2026-10-16.json/E1/all_substitutions_current_candidate_proteins',
                                 'provenance_followups_distinct_proteins_2026-10-16.json/E1_all_substitutions_distinct_proteins'],
      'exact_reason':'The original E1 sum uses one loader-selected table per gene and can count one accession twice. The first distinct-protein supplement enumerates all available accessions, including alternative files not selected by the rule engine. This artifact separates those two pools and the primary loader-selected distinct-protein pool.',
      'mapping_limit':'This is a file and accession inventory. Gene-to-accession correctness has not been independently validated. No file mapping, variant score, candidate list, threshold, patient split, or existing verdict was changed.'}
    path=OUT/'provenance_followups_verified_2026-10-16.json';write(path,result)
    verifier=importlib.import_module('scripts.verify_mentor_numbers_2026-10-16')
    paper=read(OUT/'paper_ready_numbers_verified_2026-10-16.json')
    paper['mentor_revision_sources']['E1_primary_selected_proteins']={'source_file':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'status':'DONE'}
    for pointer,value in verifier.leaves(result):
        if isinstance(value,(int,float)) and not isinstance(value,bool):paper['mentor_revision_numeric_registry'].append({'key_path':'E1_primary_selected_proteins'+pointer,'source_file':str(path.relative_to(ROOT)),'source_key_path':pointer,'value':value})
    paper['mentor_revision_export_notes']['E1_correction']='Use E1_primary_selected_proteins and provenance_followups_verified_2026-10-16.json. Earlier sums remain separate gene-table and all-available-accession pools; neither is the primary selected-distinct-protein denominator.'
    write(OUT/'paper_ready_numbers_final_2026-10-16.json',paper)
    verification=verifier.verify(paper);write(OUT/'verification_results_verified_2026-10-16.json',verification)
    assert verification['fail_count']==0
    keylines=['FINAL E1: use provenance_followups_verified_2026-10-16.json. Earlier E1 pools are retained with explicit different denominators.']
    for pointer,value in verifier.leaves(result):
        if isinstance(value,(int,float,bool)) or isinstance(value,str) and any(k in pointer for k in ('status','reason','policy','limit')):keylines.append('E1_primary_selected_proteins'+pointer+' = '+json.dumps(value)+' | '+path.name)
    write(OUT/'KEY_NUMBERS_VERIFIED_2026-10-16.txt','\n'.join(keylines)+'\n\nEARLIER INDEX; EARLIER E1 PRIMARY POOLS SUPERSEDED:\n'+(OUT/'KEY_NUMBERS_FINAL_2026-10-16.txt').read_text())
    write(OUT/'READ_FIRST_2026-10-16.md',
      '# Final verified handoff\n\nUse CLAUDE_MENTOR_REVISION_VERIFIED_2026-10-16.zip.\n\nThe final register is paper_ready_numbers_final_2026-10-16.json. The final verification is verification_results_verified_2026-10-16.json. The final index is KEY_NUMBERS_VERIFIED_2026-10-16.txt. MANIFEST_VERIFIED_2026-10-16.txt lists every other file. These replace the earlier entrypoint and index instructions; all earlier artifacts are retained without overwriting.\n\nFor E1 use provenance_followups_verified_2026-10-16.json/E1_primary_selected_distinct_proteins. This keeps the existing loader-selected tables and counts each protein accession once. The same artifact separately records the original per-gene table sum and the sum over all available distinct accessions. Those are different pools. Multiple accession files exist for some genes; the existing loader selects the last nonempty table in sorted filename order. The gene-to-accession mapping was not independently validated. No mapping or frozen verdict was changed.\n\nAll other part statuses and missing work remain as analysis_status_2026-10-16.json records. A lacks historical definition commits for untracked engine code. C2 lacks complete model mapping of the original universe. C4 is skipped by decision. F lacks original named manuscript figures and a matched seed-average comparison. The source fixture restriction on full reproduction is recorded in REPRODUCTION_CONSTRAINTS_2026-10-16.md. The analytical pipeline and mandatory numerical checkpoints reproduce. This is a partial scientific handoff with explicit NOT_COMPUTED items, not a claim that missing experiments were completed.\n\nThe verification count in verification_results_verified_2026-10-16.json applies to source transcription, numerical set/draw checks and PDF properties. It does not validate gene-to-accession correctness or historical prespecification.\n')
    print(json.dumps({'primary_selected_protein_rate':per_protein,'selected_distinct_accessions':len(proteins),'selected_gene_tables':len(selected),
      'verification_pass_count':verification['pass_count'],'verification_fail_count':verification['fail_count']},indent=2))


if __name__=='__main__':main()
