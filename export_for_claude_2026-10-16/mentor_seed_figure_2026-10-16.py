"""Average available saved seed results, with patient-clustered resampling."""
from __future__ import annotations
import json
import os
from pathlib import Path
os.environ['MPLCONFIGDIR'] = '/private/tmp/mentor_matplotlib_2026-10-16'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/mentor_revision_2026-10-16'


def main():
    import numpy as np
    from sklearn.metrics import f1_score
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import fitz
    backbone = json.loads((ROOT/'reports/cpu-run/audit/backbone_comparison.json').read_text())
    groups = {}
    for model in ('scGPT', 'Geneformer'):
        runs = []
        if model == 'scGPT':
            for seed in (17, 42, 101):
                folder = ROOT/f'reports/cpu-run/week3_experiments/week3-scgpt-seed{seed}-validator_off'
                run = json.loads((folder/'run.json').read_text())
                assert run['n_final_mask_genes'] == 91
                rows = [json.loads(line) for line in (folder/'predictions.jsonl').read_text().splitlines() if line.strip()]
                runs.append((seed, rows, str(folder.relative_to(ROOT))))
        else:
            runs.append((17, backbone['geneformer']['classification_and_ranking']['predictions'], 'reports/cpu-run/audit/backbone_comparison.json'))
        normalized = []
        for seed, rows, source in runs:
            records = sorted([{'cell_id': str(r['cell_id']), 'patient_id': str(r['patient_id']),
                  'truth': str(r.get('truth', r.get('true_state', r.get('y_true')))),
                  'predicted': str(r.get('predicted', r.get('predicted_state', r.get('y_pred'))))} for r in rows], key=lambda r:r['cell_id'])
            if any(r['truth']=='None' or r['predicted']=='None' for r in records):
                raise ValueError(f'Prediction label key not recognized in {source}: {list(rows[0])}')
            normalized.append((seed, records, source))
        reference = [(r['cell_id'],r['patient_id'],r['truth']) for r in normalized[0][1]]
        assert all([(r['cell_id'],r['patient_id'],r['truth']) for r in rows] == reference for _,rows,_ in normalized)
        truth = np.asarray([r[2] for r in reference]); patients = np.asarray([r[1] for r in reference])
        predictions = [np.asarray([r['predicted'] for r in rows]) for _,rows,_ in normalized]
        labels = sorted(set(truth))
        per_seed = [float(f1_score(truth,p,labels=labels,average='macro',zero_division=0)) for p in predictions]
        rng = np.random.default_rng(1729)
        clusters = np.unique(patients)
        replicates = []
        for _ in range(1000):
            chosen = rng.choice(clusters,size=len(clusters),replace=True)
            idx = np.concatenate([np.flatnonzero(patients==c) for c in chosen])
            replicates.append(float(np.mean([f1_score(truth[idx],p[idx],labels=labels,average='macro',zero_division=0) for p in predictions])))
        groups[model] = {'seeds': [r[0] for r in normalized], 'seed_count': len(normalized),
                        'macro_f1_per_seed': per_seed, 'mean_macro_f1': float(np.mean(per_seed)),
                        'bootstrap_low': float(np.percentile(replicates,2.5)), 'bootstrap_high':float(np.percentile(replicates,97.5)),
                        'bootstrap_replicates':1000, 'bootstrap_seed':1729, 'bootstrap_values':replicates,
                        'test_patients':clusters.tolist(), 'test_patient_count':len(clusters),
                        'source_files':[r[2] for r in normalized],
                        'prediction_rows': {str(seed): rows for seed,rows,_ in normalized}}
    same_patients = groups['scGPT']['test_patients'] == groups['Geneformer']['test_patients']
    payload = {'status':'DONE','scope':'Available saved seeds only; three scGPT seeds and one Geneformer seed. No new encoder run.',
        'interval_method':'Resample test-patient clusters with replacement, use the same sampled patients for all seeds within each backbone, compute mean macro-F1 across saved seeds. All four state labels fixed in every replicate.',
        'models':groups, 'same_test_patient_membership': same_patients,
        'matched_seed_average_comparison': {'status': 'DONE' if same_patients else 'NOT_COMPUTED',
            'reason': None if same_patients else 'Saved scGPT and Geneformer predictions contain different test-patient memberships. Per-model available-seed averages are descriptive saved-run summaries, not a matched backbone comparison.'},
        'unavailable_equal_seed_replication': {'status':'NOT_COMPUTED','reason':'Geneformer seeds 42 and 101 are not present in the matched saved comparison artifact. C4 is skipped by the author decision THIRD_BACKBONE=none.'},
        'supersedes_for_figure_placement':'fig_backbone_care_2026-10-16.pdf (single-seed trial retained unchanged)'}
    with (OUT/'backbone_available_seed_average_2026-10-16.json').open('x') as f:
        json.dump(payload,f,indent=2,sort_keys=True);f.write('\n')
    plt.rcParams.update({'font.family':'serif','font.size':7.5,'pdf.fonttype':42,'axes.labelsize':7.5,'xtick.labelsize':7.5,'ytick.labelsize':7.5,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(5.5,2.3))
    for i,(name,row) in enumerate(groups.items()):
        ax.errorbar(row['mean_macro_f1'],i,xerr=[[row['mean_macro_f1']-row['bootstrap_low']],[row['bootstrap_high']-row['mean_macro_f1']]],fmt='o',color=['#4b6d60','#88a5a2'][i],capsize=3)
    ax.set_yticks(range(2),[name+'\n'+str(row['seed_count'])+' seed'+('s' if row['seed_count']>1 else '')+', '+str(row['test_patient_count'])+' test patients' for name,row in groups.items()]);ax.set_xlim(0,1)
    ax.set_xlabel('Seed-averaged macro-F1 and patient-bootstrap 95% interval')
    fig.subplots_adjust(left=.25,right=.98,bottom=.27,top=.94)
    path=OUT/'fig_backbone_care_seed_average_2026-10-16.pdf'
    if path.exists():raise FileExistsError(path)
    fig.savefig(path,metadata={'Creator':None,'Producer':None,'Title':None,'CreationDate':None,'ModDate':None});plt.close(fig)
    doc=fitz.open(path);doc[0].get_pixmap(matrix=fitz.Matrix(2,2),alpha=False).save(OUT/'fig_backbone_care_seed_average_preview_2026-10-16.png');doc.close()
    with (OUT/'FIGURES_FINAL_2026-10-16.txt').open('x') as f:
        f.write((OUT/'FIGURES_2026-10-16.txt').read_text())
        f.write('fig_backbone_care_seed_average_2026-10-16.pdf\t5.5 in\tAvailable-seed averages; different saved test-patient memberships. Matched seed-average comparison is NOT_COMPUTED. Replaces the single-seed trial only for descriptive placement.\n')
    print({k:{a:v for a,v in r.items() if a in ('seeds','mean_macro_f1','bootstrap_low','bootstrap_high')} for k,r in groups.items()})


if __name__=='__main__':main()
