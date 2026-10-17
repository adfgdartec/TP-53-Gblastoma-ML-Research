"""Prepare the checked handoff, then export immutable flat files and a ZIP."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import zipfile
from datetime import datetime,timezone
from pathlib import Path
import importlib
verifier=importlib.import_module('scripts.verify_mentor_numbers_2026-10-16')
leaves=verifier.leaves
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_revision_2026-10-16'
EXPORT=ROOT/'export_for_claude_2026-10-16'
ARCHIVE=ROOT/'CLAUDE_MENTOR_REVISION_2026-10-16.zip'
os.environ['MPLCONFIGDIR']='/private/tmp/mentor_matplotlib_2026-10-16'


def read(path):return json.loads(path.read_text())


def write(path,payload):
    with path.open('x') as stream:
        if isinstance(payload,str):stream.write(payload)
        else:json.dump(payload,stream,indent=2,sort_keys=True,allow_nan=False);stream.write('\n')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def prepare():
    legacy=read(ROOT/'reports/cpu-run/audit/paper_ready_numbers.json')
    write(OUT/'legacy_paper_ready_numbers_2026-10-16.json',legacy)
    names={'A':'prespecification_timeline','B':'rule_envelope','C':'backbone_nomination_replication',
           'D':'rule_dependent_fractions','E':'provenance_followups',
           'reproduction':'reproduction_gate','available_seed_aggregation':'backbone_available_seed_average'}
    paper=dict(legacy)
    paper['mentor_revision_sources']={}
    registry=[]
    for part,name in names.items():
        path=OUT/(name+'_2026-10-16.json');payload=read(path)
        relative=str(path.relative_to(ROOT))
        paper['mentor_revision_sources'][part]={'source_file':relative,'sha256':sha(path),'status':payload['status']}
        for pointer,value in leaves(payload):
            if isinstance(value,(int,float)) and not isinstance(value,bool):
                registry.append({'key_path':part+pointer,'source_file':relative,'source_key_path':pointer,'value':value})
    paper['mentor_revision_numeric_registry']=registry
    timeline=read(OUT/'prespecification_timeline_2026-10-16.json')
    paper['mentor_revision_timeline_table']=[{
        'item':r['item'],'defined_commit':r['definition']['commit'],'defined_date_UTC':r['definition']['author_date_utc'],
        'first_result_artifact':r['first_result']['path'],'first_result_date_UTC':r['first_result']['first_result_date_utc'],
        'order':r['order'],'source_file':str((OUT/'prespecification_timeline_2026-10-16.json').relative_to(ROOT)),
        'source_key_path':'/rows/'+str(i)} for i,r in enumerate(timeline['rows'])]
    paper['mentor_revision_export_notes']={
        'legacy_policy':'Original paper_ready_numbers.json entries are preserved byte-equivalently as JSON values. The retained values are historical claims; source-pointer verification is not a new scientific validation of those claims.',
        'primary_new_results':'Use mentor_revision_sources and mentor_revision_numeric_registry for this task.',
        'status_policy':'DONE means the stated operation completed; NOT_COMPUTED items and their reasons remain in the source artifacts. Verification success does not convert missing experiments into completed experiments.'}
    write(OUT/'paper_ready_numbers_2026-10-16.json',paper)
    results=verifier.verify(paper)
    write(OUT/'verification_results_2026-10-16.json',results)
    if results['fail_count']:raise RuntimeError(json.dumps(results['failures']))

    keylines=['KEY NUMBERS: 2026-10-16','JSON pointers refer to the files in this flat export.','']
    for row in paper['mentor_revision_timeline_table']:
        keylines.append('A'+row['source_key_path']+' = '+json.dumps({k:v for k,v in row.items() if k not in ('source_file','source_key_path')},sort_keys=True)+' | '+Path(row['source_file']).name)
    for part in ('B','C','D','E','available_seed_aggregation'):
        path=ROOT/paper['mentor_revision_sources'][part]['source_file'];payload=read(path)
        for pointer,value in leaves(payload):
            # Gene memberships remain available in the JSON; KEY_NUMBERS is
            # the full numeric/status/result index, not a duplicate gene table.
            if isinstance(value,(int,float,bool)) or (isinstance(value,str) and any(key in pointer.lower() for key in ('status','reason','error','comparison'))):
                keylines.append(part+pointer+' = '+json.dumps(value,allow_nan=False)+' | '+path.name)
    write(OUT/'KEY_NUMBERS_2026-10-16.txt','\n'.join(keylines)+'\n')

    sources=[ROOT/'config/qc.yaml',ROOT/'config/validator_alphamissense.yaml',ROOT/'reports/cpu-run/runtime_week3.yaml',
        ROOT/'data/pilot/internal_candidate_universe.jsonl',ROOT/'splits/patient_splits.json',
        ROOT/'splits/combined_full_cohort_neftel_patient_splits.json',
        ROOT/'data/import_20260820/TP53 Dataset(preprocessed)/processed/neftel_analysis_cohort.h5ad',
        ROOT/'data/external/cbioportal_gbm/patient_gene_mutation_join.csv',
        ROOT/'data/external/cbioportal/luad_tcga_pan_can_atlas_2018/data_mutations.txt',
        ROOT/'data/external/cbioportal/skcm_tcga_pan_can_atlas_2018/data_mutations.txt',
        ROOT/'artifacts/models/scGPT_pancancer/vocab.json',ROOT/'artifacts/models/scGPT_pancancer/best_model.pt',
        ROOT/'artifacts/models/Geneformer/Geneformer-V1-10M/model.safetensors']
    universe=set(read(OUT/'source_variants_2026-10-16.json')['original_candidates'])
    for path in (ROOT/'data/external/alphamissense').glob('*_aa_substitutions.csv'):
        gene=path.name.removesuffix('_aa_substitutions.csv').rsplit('_',1)[0].upper()
        if gene in universe:sources.append(path)
    source_rows=[{'path':str(p.relative_to(ROOT)),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(set(sources))]
    environment={package:importlib.metadata.version(package) for package in ('numpy','scipy','scikit-learn','anndata','scanpy','matplotlib','torch','transformers','PyMuPDF')}
    write(OUT/'source_input_manifest_2026-10-16.json',{'status':'DONE','input_files':source_rows,'package_versions':environment,
       'source_policy':'Public-source input files and model weights are hashed, not redistributed in this handoff. Data and checkpoint paths are needed to rerun the raw-input analyses.'})

    source=read(OUT/'source_variants_2026-10-16.json');c=read(OUT/'backbone_nomination_replication_2026-10-16.json')
    seed=read(OUT/'backbone_available_seed_average_2026-10-16.json')
    e=read(OUT/'provenance_followups_2026-10-16.json');b=read(OUT/'rule_envelope_2026-10-16.json')
    coverage={'original_candidates':len(source['original_candidates']),
        'C3_rankable_expression_genes':len(c['C3']['PCA_logistic']['ranking']),
        'C3_original_genes_absent_from_expression':len(c['C3'].get('expression_unavailable_genes',[])),
        'current_scored_original_candidates':len(source['original_candidate_GBM']),
        'frozen_GBM_genes':len(source['frozen_genes']),
        'newly_scored_original_genes_outside_frozen':sorted(set(source['original_candidate_GBM'])-set(source['frozen_genes'])),
        'prior_scGPT_run_wall_hours':c['existing_scGPT_run_wall_seconds']/3600,
        'C3_scope':'Deterministic controls rank original-candidate genes present in the configured expression file. Missing expression genes are listed in C3.expression_unavailable_genes; no zero expression is fabricated. Full means every available expression-ranked gene, then restricted to scored variants. Random controls include both nominal and actual scored sizes.'}
    status_rows=[
       {'part':'A','status':'NOT_COMPUTED','output':'PRESPECIFICATION_TIMELINE_2026-10-16.md','result':'Git evidence and result metadata exported. Untracked engine definitions have no verifiable definition commit; R2/R3/R4 ordering is NOT_COMPUTED. The first-result search is limited to the explicit candidate artifact paths.'},
       {'part':'B','status':'DONE','output':'rule_envelope_2026-10-16.json','result':'Containment and quantile endpoints pass; quantile and seeded random single-variant results exported.'},
       {'part':'C1','status':'DONE','output':'backbone_nomination_replication_2026-10-16.json','result':'Original candidate universe is H5AD-derived and independent of backbone output. Frozen and current scored universes are distinguished.'},
       {'part':'C2','status':'NOT_COMPUTED','output':'backbone_nomination_replication_2026-10-16.json','result':'Full original-universe rankings lack model token coverage. No vocabulary-intersection proxy or cached ranking is substituted. Encoder inference was not started.'},
       {'part':'C3','status':'DONE','output':'nonfm_nomination_controls_2026-10-16.json','result':'PCA/logistic and Wilcoxon controls use training patients; seeded random lists include matched scored sizes. Expression-unavailable original genes are explicitly excluded and listed.'},
       {'part':'C4','status':'SKIPPED_BY_DECISION','output':'backbone_nomination_replication_2026-10-16.json','result':'THIRD_BACKBONE=none.'},
       {'part':'D','status':'DONE','output':'rule_dependent_fractions_2026-10-16.json','result':'All requested numerator/denominator fractions and gene memberships exported.'},
       {'part':'E','status':'DONE','output':'provenance_followups_2026-10-16.json','result':'Current-input substitution/observed-variant base rates and training-cell state counts recomputed; older aggregate rates retained separately.'},
       {'part':'F','status':'NOT_COMPUTED','output':'FIGURES_FINAL_2026-10-16.txt','result':'Vector trial figures and available-seed summaries exported. Original named manuscript figures are absent; identical-content restoration, C2 figure, and matched all-backbone seed means are NOT_COMPUTED. Saved backbone test-patient memberships differ.'},
       {'part':'G','status':'DONE','output':'verification_results_2026-10-16.json','result':'Numeric source pointers, independent set/draw checks, PDF properties and flat export are verified. Missing experiments remain NOT_COMPUTED.'}]
    status={'status':'NOT_COMPUTED','parts':status_rows,'coverage':coverage,
        'mandatory_reproduction':{'numerical_checkpoints':'DONE','analytical_pipeline':'DONE',
          'full_encoder_classification_and_ranking_rerun':'NOT_COMPUTED',
          'scope':'Existing sweep, held-out instability fit, and reviewer cross-cohort rule pipeline rerun from current inputs. The historical reproduce_all.sh encoder matrix and downstream classification runs were not rerun in this task; the full-reproduction request is not represented as complete.'},
        'author_decisions':{'PREREG_WORDING':'prespecified','THIRD_BACKBONE':'none','RUN_NOMINATION_REPL':'yes','RUN_NONFM_NOMINATORS':'yes','TARGET_TEMPLATE':'neurips'},
        'verification':{'pass_count':results['pass_count'],'fail_count':results['fail_count']},
        'scope_limits':['The history does not provide executable definition commits for the untracked rule engine; no historical dates were invented.',
           'The timeline first-result search is not an exhaustive reconstruction of all deleted historical artifacts.',
           'Backbone full-universe nomination and full encoder reproduction remain NOT_COMPUTED.',
           'C3 deterministic controls use the original-candidate/expression intersection; random scored-pool sizes are explicitly recorded.',
           'Figure trials are reconstructed from available artifacts. Their identity to missing original named manuscript figures cannot be verified.',
           'The saved backbone predictions use different test-patient memberships. Available-seed aggregates are per-model descriptive summaries.']}
    write(OUT/'analysis_status_2026-10-16.json',status)
    lines=['# Claude handoff: mentor revision', '',
      'The requested numerical checkpoints reproduce at the literal task threshold. The configured cutoff is preserved and differs from the task cutoff. Both cutoffs yield the checked aggregate counts recorded in reproduction_gate_2026-10-16.json.', '',
      'This handoff is partial. Missing historical definition commits, full-universe backbone nomination, the full encoder rerun, and unavailable source-figure content are marked NOT_COMPUTED. Verification success applies to the exported computations and source links.', '',
      '| part | status | output | result |','|---|---|---|---|']
    lines += ['| '+r['part']+' | '+r['status']+' | '+r['output']+' | '+r['result']+' |' for r in status_rows]
    lines += ['', 'Use paper_ready_numbers_2026-10-16.json for numeric source pointers. Use KEY_NUMBERS_2026-10-16.txt for the flat result index. Use analysis_status_2026-10-16.json for exact scope and missing items.', '',
      'C3 full lists contain the available expression-ranked genes, then the scored GBM restriction. They do not contain every original candidate gene. The missing expression-gene list is preserved. The main frozen GBM and common cross-cancer universes are unchanged.', '',
      'The initial fig_backbone_care trial uses the saved single-seed artifact. The selected descriptive available-seed trial is fig_backbone_care_seed_average_2026-10-16.pdf. Its two backbones have different saved test-patient memberships; it is not a matched comparison. FIGURES_FINAL_2026-10-16.txt records both trials.', '',
      'EXTERNAL_REGISTRATION: NONE_FOUND. The repository search returned manuscript instructions using registration wording, not an external registration record. Definition and result dates do not establish an external registration.', '',
      'Raw-input re-execution requires the repository data and checkpoints listed in source_input_manifest_2026-10-16.json. The ZIP contains newly produced aggregates, source-variant snapshots, source input hashes, scripts, numerical source pointers, reports, figure PDFs, previews, and run logs. Raw expression matrices and model weights are not redistributed.', '',
      'The legacy paper register is preserved as a historical snapshot. Its entries have not been revalidated as new scientific claims. New results and NOT_COMPUTED statuses take precedence for this task.', '']
    write(OUT/'CLAUDE_HANDOFF_2026-10-16.md','\n'.join(lines))
    print(json.dumps({'registry_entries':len(registry),'pass_count':results['pass_count'],'fail_count':results['fail_count'],'status':'PARTIAL_HANDOFF_PREPARED'},indent=2))


def export():
    if EXPORT.exists() or ARCHIVE.exists():raise FileExistsError('Refusing to overwrite existing export or ZIP')
    verification=read(OUT/'verification_results_2026-10-16.json')
    assert verification['fail_count']==0
    # Do not repeat expensive experiments. Validate the immutable source
    # documents that the already completed verification checked.
    paper=read(OUT/'paper_ready_numbers_2026-10-16.json')
    for row in paper['mentor_revision_sources'].values():assert sha(ROOT/row['source_file'])==row['sha256']
    EXPORT.mkdir()
    paths=sorted([p for p in OUT.iterdir() if p.is_file()]+list((ROOT/'scripts').glob('*2026-10-16.py')))
    assert len({p.name for p in paths})==len(paths)
    git_sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    manifest=['original_path\tsize_bytes\tsha256\tmtime_utc\tgit_sha_at_export']
    for source in paths:
        target=EXPORT/source.name
        shutil.copy2(source,target)
        assert sha(source)==sha(target)
        mtime=datetime.fromtimestamp(source.stat().st_mtime,timezone.utc).isoformat().replace('+00:00','Z')
        manifest.append(f'{source.relative_to(ROOT)}\t{source.stat().st_size}\t{sha(source)}\t{mtime}\t{git_sha}')
    manifest.append('# MANIFEST.txt lists every other flat export file; it does not hash itself.')
    write(EXPORT/'MANIFEST.txt','\n'.join(manifest)+'\n')
    with zipfile.ZipFile(ARCHIVE,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as archive:
        for path in sorted(EXPORT.iterdir()):archive.write(path,arcname=EXPORT.name+'/'+path.name)
    with zipfile.ZipFile(ARCHIVE) as archive:
        assert archive.testzip() is None
        assert len(archive.namelist())==len(paths)+1
        for path in sorted(EXPORT.iterdir()):
            assert hashlib.sha256(archive.read(EXPORT.name+'/'+path.name)).hexdigest()==sha(path)
    print(json.dumps({'zip':str(ARCHIVE),'zip_sha256':sha(ARCHIVE),'zip_bytes':ARCHIVE.stat().st_size,
       'flat_export_files':len(paths)+1,'manifest_entries':len(paths),'zip_CRC_and_SHA256_checks':'PASS',
       'verification_pass_count':verification['pass_count'],'verification_fail_count':verification['fail_count'],
       'git_sha_at_export':git_sha},indent=2))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','export']);args=parser.parse_args()
    prepare() if args.stage=='prepare' else export()


if __name__=='__main__':main()
