"""Artifact-driven NeurIPS-size trial figures and PDF/render checks."""
from __future__ import annotations
import json
import os
from datetime import datetime
from pathlib import Path
os.environ['MPLCONFIGDIR'] = '/private/tmp/mentor_matplotlib_2026-10-16'
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'reports/mentor_revision_2026-10-16'
OLD = ROOT/'reports/cpu-run/audit'
PALETTE = ['#4b6d60', '#88a5a2', '#cfe0e3', '#495362', '#8997a2', '#d1dfe6']


def read(name, old=False):
    return json.loads(((OLD if old else OUT)/name).read_text())


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates
    import numpy as np
    import fitz
    from PIL import Image, ImageOps, ImageDraw
    from scripts.run_pi_revision_analyses import RULES, confirmed_sets
    rules = RULES[:4]
    plt.rcParams.update({'font.family': 'serif', 'font.size': 7.5, 'axes.titlesize': 7.5,
        'axes.labelsize': 7.5, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 7.5,
        'pdf.fonttype': 42, 'text.color': PALETTE[3], 'axes.edgecolor': PALETTE[3],
        'axes.labelcolor': PALETTE[3], 'xtick.color': PALETTE[3], 'ytick.color': PALETTE[3],
        'axes.spines.top': False, 'axes.spines.right': False})
    source = read('source_variants_2026-10-16.json')
    envelope = read('rule_envelope_2026-10-16.json')
    nomination = read('backbone_nomination_replication_2026-10-16.json')
    vrs = read('vrs_metric.json', True)
    size = read('size_controlled_classification.json', True)
    backbone = read('backbone_comparison.json', True)
    timeline = read('prespecification_timeline_2026-10-16.json')
    manifest, validation = [], []
    evidence = {'source_policy': 'Existing numerical artifacts are retained verbatim for unchanged-content panels. New source-variant data are used for the sweep and common-universe panels.',
                'source_snapshots': {'vrs_metric': vrs, 'size_controlled_classification': size, 'backbone_comparison': backbone},
                'figures': {}}

    def save(fig, name, details, width=5.5):
        fig.set_size_inches(width, fig.get_size_inches()[1])
        path = OUT/(name+'_2026-10-16.pdf')
        if path.exists():
            raise FileExistsError(path)
        fig.savefig(path, metadata={'Creator': None, 'Producer': None, 'Title': None, 'CreationDate': None, 'ModDate': None})
        plt.close(fig)
        doc = fitz.open(path)
        page = doc[0]
        fontsizes = [span['size'] for block in page.get_text('dict')['blocks'] if 'lines' in block for line in block['lines'] for span in line['spans']]
        checks = {'file': path.name, 'width_inches': page.rect.width/72,
                  'text_min_pt': min(fontsizes) if fontsizes else None, 'text_max_pt': max(fontsizes) if fontsizes else None,
                  'forbidden_metadata_empty': all(not doc.metadata.get(key) for key in ('creator', 'producer', 'title')),
                  'embedded_image_count': len(page.get_images()),
                  'page_count': len(doc), 'vector_drawing_count': len(page.get_drawings())}
        assert abs(checks['width_inches']-width) < 0.001
        assert checks['forbidden_metadata_empty'] and checks['embedded_image_count'] == 0
        # Matplotlib's sub/superscript math may produce smaller spans. The
        # figures use plain text labels and enforce the actual PDF span size.
        assert min(fontsizes) >= 7 - 0.01 and max(fontsizes) <= 8 + 0.01
        preview = OUT/(name+'_preview_2026-10-16.png')
        page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False).save(preview)
        doc.close()
        manifest.append(f'{path.name}\t{width:.1f} in\tfull width\t{details}')
        validation.append(checks)
        print('FIGURE', path.name, flush=True)

    # The requested original fig_method1/fig_method2 files are not present.
    # These are explicitly identified as new trials reconstructed from code.
    fig, ax = plt.subplots(figsize=(5.5, 2.45)); ax.axis('off')
    labels = ['Expression gene panel\nUnranked candidates', 'Mutation observations\nObserved missense variants', 'AlphaMissense join\nScored variants per gene', 'Representative rule\nR1 / R2 / R3 / R4']
    for i, text in enumerate(labels):
        y = .86-i*.235
        ax.text(.5, y, text, ha='center', va='center', fontsize=7.5,
                bbox={'boxstyle': 'round,pad=.45', 'facecolor': PALETTE[2 if i%2 else 5], 'edgecolor': PALETTE[3]})
        if i < len(labels)-1:
            ax.annotate('', xy=(.5, y-.15), xytext=(.5, y-.075), arrowprops={'arrowstyle': '->', 'color': PALETTE[3]})
    fig.subplots_adjust(left=.06, right=.94, bottom=.08, top=.95)
    save(fig, 'fig_method1', 'New trial reconstructed from build_internal_candidate_universe and candidate_variants; original named source figure absent.')

    fig, ax = plt.subplots(figsize=(5.5, 2.05)); ax.axis('off')
    labels = ['R1: most recurrent scored variant', 'R2: highest scored variant', 'R3: lowest scored variant', 'R4: lowest integer protein position']
    for i, text in enumerate(labels):
        ax.text(.04, .88-i*.22, text, ha='left', va='center', fontsize=7.5,
                bbox={'boxstyle': 'round,pad=.45', 'facecolor': PALETTE[i if i!=3 else 5], 'edgecolor': PALETTE[3]},
                color='white' if i==0 else PALETTE[3])
    ax.text(.99, .53, 'R3 subset of R1, R4\nR1, R4 subset of R2\n\nR5 = R2; R6 = R3', ha='right', va='center', fontsize=7.5)
    fig.subplots_adjust(left=.04, right=.97, bottom=.05, top=.95)
    save(fig, 'fig_method2', 'New rule-definition trial from the rule engine; original named source figure absent.')

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.5))
    controls = nomination['C3']
    for i, name in enumerate(('PCA_logistic', 'Wilcoxon')):
        row = controls.get(name, {})
        if row.get('status') != 'DONE':
            continue
        results = row['results']
        xx = np.arange(4)
        fold = [results[k]['fold_spread'] for k in ('100','250','500','full')]
        fraction = [results[k]['rule_dependent_fraction_R1'] for k in ('100','250','500','full')]
        axes[0].plot(xx, [v if isinstance(v, (int,float)) else np.nan for v in fold], marker='o', color=PALETTE[i], label=name.replace('_', ' + '))
        axes[1].plot(xx, fraction, marker='o', color=PALETTE[i])
    for ax in axes:
        ax.set_xticks(range(4), ['100','250','500','Full'])
        ax.set_xlabel('Candidate list')
    axes[0].set_ylabel('R2 / R3'); axes[1].set_ylabel('Rule-dependent fraction of R1')
    axes[0].legend(frameon=False, loc='best')
    fig.subplots_adjust(left=.1, right=.98, bottom=.24, top=.95, wspace=.48)
    save(fig, 'fig_m_robustness', 'C3 control nomination sensitivity. C2 full-universe backbone nomination is NOT_COMPUTED; no backbone result is substituted.')

    thresholds = np.round(np.arange(.2, .901, .05), 2)
    gbm = source['cohorts']['GBM']
    sweep = []
    for threshold in thresholds:
        ss = confirmed_sets(gbm, float(threshold))
        qcounts = [sum(np.quantile([r['score'] for r in rows], q, method='linear') >= threshold for rows in gbm.values()) for q in np.linspace(0,1,21)]
        sweep.append({'threshold': float(threshold), 'counts': {r: len(ss[r]) for r in rules}, 'quantile_counts': [int(v) for v in qcounts]})
    evidence['figures']['fig_sweep'] = sweep
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.6), gridspec_kw={'width_ratios': [1.5, 1]})
    axes[0].fill_between(thresholds, [r['counts'][rules[2]] for r in sweep], [r['counts'][rules[1]] for r in sweep], color=PALETTE[2], label='Rq envelope')
    for q in range(1,20):
        axes[0].plot(thresholds, [r['quantile_counts'][q] for r in sweep], color=PALETTE[1], lw=.4, alpha=.4)
    for rule, color in [(rules[0],PALETTE[0]), (rules[3],PALETTE[3])]:
        axes[0].plot(thresholds, [r['counts'][rule] for r in sweep], color=color, label=rule.split('_')[0], lw=1.2)
    axes[0].axvline(source['threshold'], color=PALETTE[4], ls='--', lw=.7)
    axes[0].set(xlabel='AlphaMissense threshold', ylabel='Confirmed genes')
    axes[0].legend(frameon=False)
    qfamily = envelope['cohorts']['GBM_frozen_1082']['quantile_family']
    axes[1].plot([r['q'] for r in qfamily], [r['confirmed_count'] for r in qfamily], color=PALETTE[0])
    axes[1].set(xlabel='Quantile q', ylabel='Confirmed genes', title=f"Threshold {source['threshold']}")
    fig.subplots_adjust(left=.1, right=.98, bottom=.23, top=.86, wspace=.5)
    save(fig, 'fig_sweep', 'Threshold sweep with linear-quantile family envelope; fixed-threshold quantile curve.')

    fig, axes = plt.subplots(1, 3, figsize=(5.5, 2.5))
    diseases = ['GBM','LUAD','SKCM']
    common = source['common_genes']
    rows = []
    for i, disease in enumerate(diseases):
        data = {g: source['cohorts'][disease][g] for g in common}
        ss = confirmed_sets(data, source['threshold'])
        fold = len(ss[rules[1]])/len(ss[rules[2]])
        ranges = sorted(max(r['score'] for r in variants)-min(r['score'] for r in variants) for variants in data.values())
        jac = len(ss[rules[1]] & ss[rules[2]])/len(ss[rules[1]] | ss[rules[2]])
        axes[0].bar(i, fold, color=PALETTE[i])
        axes[1].step(ranges, np.arange(1,len(ranges)+1)/len(ranges), color=PALETTE[i], label=disease, where='post')
        axes[2].bar(i, jac, color=PALETTE[i])
        rows.append({'disease': disease, 'fold_spread': fold, 'R2_R3_Jaccard': jac, 'score_ranges': ranges})
    evidence['figures']['fig_cross_disease'] = rows
    for ax in (axes[0],axes[2]):
        ax.set_xticks(range(3), diseases, rotation=45)
    axes[0].set_ylabel('R2 / R3'); axes[1].set(xlabel='Score range',ylabel='ECDF'); axes[2].set_ylabel('R2 / R3 Jaccard')
    axes[1].legend(frameon=False, loc='lower right')
    fig.subplots_adjust(left=.1,right=.98,bottom=.27,top=.95,wspace=.85)
    save(fig, 'fig_cross_disease', 'Identical common scored-gene universe; counts, ranges and overlaps recomputed from frozen variants.')

    coeff = [r for r in vrs['tab_vrs_coefficients'] if r['model']=='no_straddle' and r['feature']!='intercept']
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    yy = np.arange(len(coeff))
    ax.errorbar([r['coefficient'] for r in coeff], yy, xerr=[1.96*r['standard_error'] for r in coeff], fmt='o', color=PALETTE[0], capsize=2)
    ax.set_yticks(yy, [r['feature'].replace('_',' ') for r in coeff]); ax.axvline(0,color=PALETTE[4],lw=.8)
    ax.set_xlabel('Coefficient and Wald 95% interval')
    fig.subplots_adjust(left=.42,right=.97,bottom=.17,top=.96)
    save(fig, 'fig_vrs_coef', 'Saved no-straddle model coefficients and standard errors; intervals use 1.96 times SE.')

    fig, ax = plt.subplots(figsize=(5.5, 2.7))
    labels = [r for r in size['draws'] if r in RULES] + ['common_null']
    values = [[r['macro_f1'] for r in size['draws'][label]] for label in labels]
    ax.boxplot(values, tick_labels=[r.split('_')[0] if r!='common_null' else 'Null' for r in labels], patch_artist=True,
               boxprops={'facecolor': PALETTE[2], 'edgecolor':PALETTE[3]}, medianprops={'color':PALETTE[0]}, flierprops={'markersize':2})
    ax.set_ylabel('Macro-F1'); ax.set_xlabel(f"Candidate panels of {size['common_n']} genes")
    fig.subplots_adjust(left=.13,right=.98,bottom=.23,top=.96)
    save(fig, 'fig_size_controlled', 'All saved rule and common-null draws at the original controlled panel size.')

    # Seed averaging is only reported across available saved matched-panel
    # artifacts. A single saved Geneformer seed is labeled explicitly.
    plotrows = []
    for row in backbone['tab_backbone']:
        if row['macro_f1'] is None:
            continue
        plotrows.append({'backbone': row['backbone'], 'mean': row['macro_f1'], 'low': row['ci_2_5'], 'high': row['ci_97_5'],
                         'available_saved_seeds': [17], 'status': 'single_saved_seed; multi-seed mean NOT_COMPUTED'})
    evidence['figures']['fig_backbone_care'] = plotrows
    fig, ax = plt.subplots(figsize=(5.5, 2.3))
    for i,row in enumerate(plotrows):
        ax.errorbar(row['mean'],i,xerr=[[row['mean']-row['low']],[row['high']-row['mean']]],fmt='o',color=PALETTE[i],capsize=3)
    ax.set_yticks(range(len(plotrows)), [r['backbone']+'\n(saved seed 17)' for r in plotrows]); ax.set_xlabel('Macro-F1 and patient-bootstrap 95% interval')
    ax.set_xlim(0,1)
    fig.subplots_adjust(left=.33,right=.98,bottom=.27,top=.94)
    save(fig, 'fig_backbone_care', 'Saved seed-17 results only. Requested multi-seed average NOT_COMPUTED; no additional matched seed predictions are included in backbone_comparison.json.')

    fig, ax = plt.subplots(figsize=(5.5, 4.6))
    show = [r for r in timeline['rows'] if r['item'] not in ('AlphaMissense threshold','frozen 1082 list','common 961 universe','size-control null pool','held-out instability model')]
    for i,row in enumerate(show):
        dates = []
        for field,marker,col in [('definition','o',PALETTE[0]),('first_result','s',PALETTE[4])]:
            date = row[field].get('author_date_utc' if field=='definition' else 'first_result_date_utc')
            if date and date!='NOT_COMPUTED':
                moment = datetime.fromisoformat(date.replace('Z','+00:00'))
                ax.scatter(moment,i,marker=marker,color=col,s=22,zorder=3)
                dates.append(moment)
        if len(dates)==2:
            ax.plot(dates,[i,i],color=PALETTE[2],lw=1)
    ax.set_yticks(range(len(show)), [r['item'].replace('gate genes and expected outcomes','Gate genes').replace('cross-cancer LUAD/SKCM','Cross cancer').replace('size control 120 genes','Size control').replace('threshold sweep','Sweep') for r in show])
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3,maxticks=4))
    ax.tick_params(axis='x',rotation=25)
    ax.scatter([],[],marker='o',color=PALETTE[0],label='Definition'); ax.scatter([],[],marker='s',color=PALETTE[4],label='First result')
    ax.legend(frameon=False,loc='upper left',bbox_to_anchor=(0,1.14),ncols=2)
    fig.subplots_adjust(left=.28,right=.97,bottom=.18,top=.86)
    save(fig, 'fig_timeline', 'Recorded dates only; missing historical definition dates have no plotted definition marker.')

    evidence['limitations'] = {'named_originals': 'fig_method1, fig_method2, fig_m_robustness, fig_sweep, fig_cross_disease, fig_vrs_coef and fig_backbone_care were not found under those exact names. New trials are mapped to the available code and source artifacts. Identical content to an unavailable manuscript figure is NOT_COMPUTED.',
        'fig_backbone_nomination': 'NOT_COMPUTED: C2 full-universe backbone rankings are unavailable; preflight coverage failure is recorded in backbone_nomination_replication_2026-10-16.json.',
        'seed_averages': 'NOT_COMPUTED for an all-backbone multi-seed figure; available matched comparison artifact has a single seed.'}
    with (OUT/'figure_data_2026-10-16.json').open('x') as stream:
        json.dump(evidence, stream, indent=2, sort_keys=True, allow_nan=False); stream.write('\n')
    with (OUT/'figure_validation_2026-10-16.json').open('x') as stream:
        json.dump({'status':'DONE','figures':validation,'limitations':evidence['limitations']},stream,indent=2); stream.write('\n')
    with (OUT/'FIGURES_2026-10-16.txt').open('x') as stream:
        stream.write('NeurIPS full width: 5.5 in; half width: 2.7 in. All produced figures use full width and 7.5 pt serif type.\n')
        stream.write('\n'.join(manifest)+'\nfig_backbone_nomination_2026-10-16.pdf\t5.5 in\tNOT_COMPUTED: C2 coverage preflight failed.\n')
    previews = sorted(OUT.glob('*_preview_2026-10-16.png'))
    tiles = []
    for path in previews:
        img = Image.open(path).convert('RGB'); img.thumbnail((790,650))
        tile = Image.new('RGB',(820,700),'white'); tile.paste(img,((820-img.width)//2,30))
        ImageDraw.Draw(tile).text((10,8),path.stem,fill='black'); tiles.append(tile)
    sheet = Image.new('RGB',(820*3,700*((len(tiles)+2)//3)), '#eeeeee')
    for i,tile in enumerate(tiles): sheet.paste(tile,((i%3)*820,(i//3)*700))
    sheet.save(OUT/'figure_contact_sheet_2026-10-16.png')
    print('Figures and validations complete',flush=True)


if __name__ == '__main__':
    main()
