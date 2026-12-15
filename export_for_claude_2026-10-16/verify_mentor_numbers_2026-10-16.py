"""Verify every registered value and independently check key set operations."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/mentor_revision_2026-10-16'


def read(path):return json.loads(path.read_text())


def leaves(value,path=''):
    if isinstance(value,dict):
        for key,item in value.items():yield from leaves(item,path+'/'+key.replace('~','~0').replace('/','~1'))
    elif isinstance(value,list):
        for index,item in enumerate(value):yield from leaves(item,path+'/'+str(index))
    else:yield path,value


def resolve(value,pointer):
    for part in pointer.split('/')[1:]:
        part=part.replace('~1','/').replace('~0','~')
        value=value[int(part)] if isinstance(value,list) else value[part]
    return value


def verify(paper):
    import numpy as np
    checks=[]
    def check(name,passed,detail=None):
        checks.append({'name':name,'passed':bool(passed),'detail':detail})
    sources={}
    registry_pass=0
    registry_fail=[]
    for row in paper['mentor_revision_numeric_registry']:
        path=ROOT/row['source_file']
        if row['source_file'] not in sources:sources[row['source_file']]=read(path)
        observed=resolve(sources[row['source_file']],row['source_key_path'])
        if type(observed) is type(row['value']) and observed==row['value']:registry_pass+=1
        else:registry_fail.append({'path':row['source_key_path'],'source':row['source_file'],'expected':row['value'],'observed':observed})
    check('every_registered_numeric_value_matches_source',not registry_fail,{'passed_values':registry_pass,'failed_values':registry_fail})
    legacy=read(OUT/'legacy_paper_ready_numbers_2026-10-16.json')
    legacy_body={k:v for k,v in paper.items() if k not in ('mentor_revision_numeric_registry','mentor_revision_sources','mentor_revision_timeline_table','mentor_revision_export_notes')}
    check('all_legacy_values_match_retained_source',legacy_body==legacy)
    for pointer,value in leaves(legacy):
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            check('legacy'+pointer,resolve(legacy_body,pointer)==value)
    for row in paper['mentor_revision_timeline_table']:
        source=read(ROOT/row['source_file'])
        original=resolve(source,row['source_key_path'])
        check('timeline_row_'+row['item'],row['defined_commit']==original['definition']['commit'] and row['defined_date_UTC']==original['definition']['author_date_utc'] and row['first_result_artifact']==original['first_result']['path'] and row['first_result_date_UTC']==original['first_result']['first_result_date_utc'] and row['order']==original['order'])
    source=read(OUT/'source_variants_2026-10-16.json')
    threshold=source['threshold']
    def sets(data):
        result=[set() for _ in range(4)]
        for gene,rows in data.items():
            recurrent=min(rows,key=lambda r:(-r['patient_count'],r['position'],r['variant']))
            first=min(rows,key=lambda r:(r['position'],r['variant']))
            values=[recurrent['score'],max(r['score'] for r in rows),min(r['score'] for r in rows),first['score']]
            for i,score in enumerate(values):
                if score>=threshold:result[i].add(gene)
        return result
    datasets={'GBM_frozen_1082':source['cohorts']['GBM'],**{d+'_common_961':{g:rows[g] for g in source['common_genes']} for d,rows in source['cohorts'].items()}}
    envelope=read(OUT/'rule_envelope_2026-10-16.json')
    fractions=read(OUT/'rule_dependent_fractions_2026-10-16.json')
    for label,data in datasets.items():
        ss=sets(data);saved=envelope['cohorts'][label]
        check(label+'_B1',ss[2]<=ss[0]<=ss[1] and ss[2]<=ss[3]<=ss[1] and saved['violation_count']==0)
        for qrow in saved['quantile_family']:
            selected={g for g,rows in data.items() if np.quantile([r['score'] for r in rows],qrow['q'],method='linear')>=threshold}
            check(label+'_B2_count_'+str(qrow['q']),len(selected)==qrow['confirmed_count'])
            for i in range(3):
                jac=len(selected&ss[i])/len(selected|ss[i]) if selected|ss[i] else 1.0
                check(label+f'_B2_Jaccard_R{i+1}_'+str(qrow['q']),jac==qrow[f'R{i+1}_jaccard'])
        rng=np.random.default_rng(1729);values=np.zeros(1000,dtype=int)
        for gene in sorted(data):
            scores=np.asarray([r['score'] for r in data[gene]])
            values+=scores[rng.integers(len(scores),size=1000)]>=threshold
        random=saved['random_single_variant']
        check(label+'_B3_all_draws',values.tolist()==random['counts'])
        check(label+'_B3_mean',float(values.mean())==random['mean'])
        for q,key in [(2.5,'p2_5'),(50,'p50'),(97.5,'p97_5')]:check(label+'_B3_'+key,float(np.percentile(values,q))==random[key])
        for i,name in [(0,'R1'),(3,'R4')]:check(label+'_B3_'+name+'_percentile',float(100*np.mean(values<=len(ss[i])))==random[name+'_empirical_percentile'])
        unstable=ss[1]-ss[2]
        for name,row in fractions['cohorts'][label].items():
            numer=set(row['numerator_genes']);denom=set(row['denominator_genes'])
            check(label+'_D_'+name+'_counts',len(numer)==row['numerator'] and len(denom)==row['denominator'])
            check(label+'_D_'+name+'_ratio',row['fraction']==len(numer)/len(denom))
            check(label+'_D_'+name+'_sets',numer==unstable&denom)
    control=read(OUT/'backbone_nomination_replication_2026-10-16.json')['C3']
    full=source['original_candidate_GBM'];rule_names=list(fractions['cohorts']['GBM_frozen_1082'])
    allsets=sets(full)
    def check_summary(name,genes,row):
        ss=[s&set(genes) for s in allsets]
        counts=[len(s) for s in ss]
        savedcounts=list(row['confirmed_counts'].values())
        check(name+'_counts',counts==savedcounts)
        check(name+'_straddle',len(ss[1]-ss[2])==row['straddle_count'])
        dependent=len(ss[0]-ss[2])
        check(name+'_R1_dependence',dependent==row['rule_dependent_count'] and (dependent/len(ss[0]) if ss[0] else None)==row['rule_dependent_fraction_R1'])
        check(name+'_fold',row['fold_spread']==(len(ss[1])/len(ss[2]) if ss[2] else 'NOT_COMPUTED'))
        check(name+'_identity',row['max_minus_min_equals_straddle_count'] and max(counts)-min(counts)==len(ss[1]-ss[2]))
    for name in ('PCA_logistic','Wilcoxon'):
        row=control[name]
        if row['status']!='DONE':continue
        ranking=row['ranking']
        check(name+'_ranking_order',ranking==sorted(ranking,key=lambda r:(-r['score'],r['gene'])))
        for size,result in row['results'].items():
            selected=[r['gene'] for r in ranking] if size=='full' else [r['gene'] for r in ranking[:int(size)]]
            check_summary(name+'_'+size,selected,result)
    random=control['random_lists'];pool=np.asarray(random['pool_genes']);rng=np.random.default_rng(random['seed'])
    for size,entry in sorted(random['results_by_scored_size'].items(),key=lambda p:int(p[0])):
        if entry['status']!='DONE':continue
        for i,row in enumerate(entry['draws']):
            genes=rng.choice(pool,size=int(size),replace=False).tolist()
            check_summary('random_'+size+'_'+str(i),genes,row)
    old_gate=read(OUT/'reproduction_gate_2026-10-16.json')
    for path,expected in old_gate['protected_input_sha256'].items():check('protected_'+path,hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected)
    import fitz
    for path in sorted(OUT.glob('*.pdf')):
        doc=fitz.open(path);page=doc[0]
        spans=[s for b in page.get_text('dict')['blocks'] for l in b.get('lines',[]) for s in l['spans']]
        check(path.name+'_width',abs(page.rect.width/72-5.5)<.001)
        check(path.name+'_metadata',all(not doc.metadata.get(k) for k in ('creator','producer','title')))
        check(path.name+'_vector',not page.get_images())
        check(path.name+'_font_size',all(6.99<=s['size']<=8.01 for s in spans))
        check(path.name+'_text_bounds',all(s['bbox'][0]>=0 and s['bbox'][1]>=0 and s['bbox'][2]<=page.rect.width and s['bbox'][3]<=page.rect.height for s in spans))
        doc.close()
    # Source-pointer checks are counted individually, even though the full
    # success list would make the exported report unnecessarily large.
    return {'status':'DONE' if not registry_fail and all(c['passed'] for c in checks) else 'FAILED',
        'numeric_source_pointer_pass_count':registry_pass,'numeric_source_pointer_fail_count':len(registry_fail),
        'scientific_and_structure_pass_count':sum(c['passed'] for c in checks),
        'scientific_and_structure_fail_count':sum(not c['passed'] for c in checks),
        'pass_count':registry_pass+sum(c['passed'] for c in checks),'fail_count':len(registry_fail)+sum(not c['passed'] for c in checks),
        'failures':registry_fail+[c for c in checks if not c['passed']],
        'check_families':['every registered numeric source pointer','all legacy artifact values','timeline row source pointers','B1 containment','all B2 counts and Jaccards','B3 exact seeded draws and percentiles','D numerator/denominator sets and ratios','C3 ranking order and deterministic list summaries','every C3 seeded random-list count, spread, straddle and R1 dependence','protected input hashes','PDF width, text size, vector content, clipping and metadata'],
        'limits':'Source-pointer equality verifies transcription against artifacts. It does not establish historical prespecification, independently validate input biology, re-fit the PCA/Wilcoxon rankings, or perform missing full-universe encoder experiments.'}


def main():
    result=verify(read(OUT/'paper_ready_numbers_2026-10-16.json'))
    with (OUT/'verification_results_2026-10-16.json').open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result,indent=2))
    return 0 if not result['fail_count'] else 2


if __name__=='__main__':raise SystemExit(main())
