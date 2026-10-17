"""Source-data reproduction and mentor analyses; never overwrite an output."""
from __future__ import annotations
import csv
import hashlib
import json
import os
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/mentor_revision_2026-10-16'
OLD = ROOT / 'reports/cpu-run/audit'
os.environ['MPLCONFIGDIR'] = '/private/tmp/mentor_matplotlib_2026-10-16'
os.environ['NUMBA_CACHE_DIR'] = '/private/tmp/mentor_numba_2026-10-16'
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'


def write(name, value):
    path = OUT / (name + '_2026-10-16.json')
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print('WROTE', path.name, flush=True)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    import numpy as np
    import anndata as ad
    import yaml
    from scripts import run_pi_revision_analyses as engine
    from scripts.run_reviewer_revision import PATHS, candidate_variants
    gate = read(OUT / 'reproduction_gate_2026-10-16.json')
    assert gate['fail_count'] == 0
    threshold = 0.564
    rules = engine.RULES[:4]
    frozen_rows = read(OLD / 'vrs_metric.json')['feature_rows']
    frozen = {row['gene'] for row in frozen_rows}
    original = {json.loads(line)['gene'] for line in (ROOT / 'data/pilot/internal_candidate_universe.jsonl').read_text().splitlines() if line.strip()}
    print('Loading source scores', flush=True)
    am, _, _ = engine.load_am_by_gene(original | frozen)
    full_gbm = candidate_variants(PATHS['GBM'], 'GBM', original | frozen, am)
    grouped = {'GBM': {g: v for g, v in full_gbm.items() if g in frozen}}
    for disease in ('LUAD', 'SKCM'):
        grouped[disease] = candidate_variants(PATHS[disease], disease, frozen, am)
    common = set.intersection(*(set(x) for x in grouped.values()))
    assert len(common) == 961 and len(grouped['GBM']) == 1082
    assert common == set(read(OLD / 'reviewer_revision_2026-09-30.json')['common_scored_candidate_intersection']['gene_symbols'])
    write('source_variants', {'threshold': threshold, 'frozen_genes': sorted(frozen),
          'common_genes': sorted(common), 'original_candidates': sorted(original),
          'cohorts': grouped, 'original_candidate_GBM': {g: v for g, v in full_gbm.items() if g in original},
          'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in PATHS.values()}})

    # Re-run both original analytical phases before the new experiments. Plots
    # are rebuilt separately by the dated figure script at the requested size.
    engine.write_json = lambda path, value: write('reproduced_' + path.stem, value)
    engine.save = lambda fig, name: engine.plt.close(fig)
    mutation_count = {}
    with PATHS['GBM'].open() as stream:
        for row in csv.DictReader(stream):
            gene = row.get('gene_symbol', '').upper()
            if row.get('alteration_type') == 'missense' and engine.short_variant(row.get('HGVSp_Short') or ''):
                mutation_count[gene] = mutation_count.get(gene, 0) + 1
    phase1 = engine.phase1(grouped['GBM'], [])
    phase2 = engine.phase2(grouped['GBM'], mutation_count, frozen_rows=frozen_rows)
    write('analytical_pipeline_reproduction', {'status': 'DONE',
          'phases': ['scripts.run_pi_revision_analyses.phase1', 'scripts.run_pi_revision_analyses.phase2', 'scripts.run_reviewer_revision.main'],
          'checkpoint': phase1['checkpoint'], 'model_seed': phase2['seed'],
          'scope': 'Rule sweep, held-out instability fit, and cross-cohort rule pipeline. Encoder classification and mask ranking are not included in this analytical reproduction.',
          'configuration_threshold': engine.frozen_threshold(), 'new_analysis_threshold': threshold})

    def sets(data):
        return engine.confirmed_sets(data, threshold)

    def summary(genes):
        data = {g: full_gbm[g] for g in sorted(set(genes) & full_gbm.keys())}
        ss = sets(data)
        counts = {r: len(ss[r]) for r in rules}
        unstable = ss[rules[1]] - ss[rules[2]]
        dependent = ss[rules[0]] & unstable
        return {'scored_genes': len(data), 'candidate_genes': sorted(data),
                'confirmed_counts': counts, 'confirmed_sets': {r: sorted(ss[r]) for r in rules},
                'fold_spread': counts[rules[1]] / counts[rules[2]] if counts[rules[2]] else 'NOT_COMPUTED',
                'fold_spread_reason': None if counts[rules[2]] else 'R3 confirmed count is zero; R2/R3 is undefined.',
                'straddle_count': len(unstable), 'rule_dependent_count': len(dependent),
                'rule_dependent_fraction_R1': len(dependent) / counts[rules[0]] if counts[rules[0]] else None,
                'max_minus_min_equals_straddle_count': max(counts.values()) - min(counts.values()) == len(unstable)}

    cohorts = {'GBM_frozen_1082': grouped['GBM'], **{d + '_common_961': {g: data[g] for g in sorted(common)} for d, data in grouped.items()}}
    envelope = {'status': 'DONE', 'threshold': threshold, 'seed': 1729, 'draws': 1000,
                'quantile_method': 'numpy.quantile(method=linear)',
                'empirical_percentile_definition': '100 * mean(random_count <= observed_count); upper empirical CDF, including ties',
                'cohorts': {}}
    for label, data in cohorts.items():
        ss = sets(data)
        violations = {'R3_subset_R1': sorted(ss[rules[2]] - ss[rules[0]]),
                      'R1_subset_R2': sorted(ss[rules[0]] - ss[rules[1]]),
                      'R3_subset_R4': sorted(ss[rules[2]] - ss[rules[3]]),
                      'R4_subset_R2': sorted(ss[rules[3]] - ss[rules[1]])}
        quantiles = []
        qsets = []
        for q in np.linspace(0, 1, 21):
            selected = {g for g, rows in data.items() if np.quantile([r['score'] for r in rows], q, method='linear') >= threshold}
            qsets.append(selected)
            jaccard = lambda left, right: len(left & right) / len(left | right) if left | right else 1.0
            quantiles.append({'q': float(q), 'confirmed_count': len(selected), **{r.split('_')[0] + '_jaccard': jaccard(selected, ss[r]) for r in rules[:3]}})
        assert qsets[0] == ss[rules[2]] and qsets[-1] == ss[rules[1]]
        rng = np.random.default_rng(1729)
        random_counts = np.zeros(1000, dtype=int)
        for gene in sorted(data):
            scores = np.asarray([row['score'] for row in data[gene]])
            random_counts += scores[rng.integers(len(scores), size=1000)] >= threshold
        envelope['cohorts'][label] = {'genes': len(data), 'violations': violations,
            'violation_count': sum(map(len, violations.values())),
            'q0_equals_R3': qsets[0] == ss[rules[2]], 'q1_equals_R2': qsets[-1] == ss[rules[1]],
            'quantile_family': quantiles,
            'random_single_variant': {'counts': random_counts.tolist(), 'mean': float(random_counts.mean()),
               'p2_5': float(np.percentile(random_counts, 2.5)), 'p50': float(np.percentile(random_counts, 50)), 'p97_5': float(np.percentile(random_counts, 97.5)),
               'R1_count': len(ss[rules[0]]), 'R4_count': len(ss[rules[3]]),
               'R1_empirical_percentile': float(100 * np.mean(random_counts <= len(ss[rules[0]]))),
               'R4_empirical_percentile': float(100 * np.mean(random_counts <= len(ss[rules[3]])))}}
    previous = [p for p in ROOT.rglob('quantile_rule_family_2026-10-01.json') if 'examples' not in p.parts]
    envelope['B4'] = {'reused': False, 'status': 'NOT_COMPUTED' if previous else 'DONE',
                      'reason': 'Prior file requires schema comparison.' if previous else 'quantile_rule_family_2026-10-01.json does not exist in the repository.',
                      'matches': [str(p.relative_to(ROOT)) for p in previous]}
    write('rule_envelope', envelope)

    cfg = yaml.safe_load((ROOT / 'reports/cpu-run/runtime_week3.yaml').read_text())
    data = ad.read_h5ad(ROOT / cfg['cell_data_path'])
    symbols = [str(g).upper() for g in data.var_names]
    vocabulary = set(read(ROOT / cfg['vocabulary_path']))
    model_eligible = set(symbols) & vocabulary
    fractions = {'status': 'DONE', 'threshold': threshold,
                 'model_eligibility': 'Expression gene symbol intersected with case-sensitive scGPT vocabulary; no change to patient splits.',
                 'cohorts': {}}
    for label, rows in cohorts.items():
        ss = sets(rows)
        unstable = ss[rules[1]] - ss[rules[2]]
        multi = {g for g, variants in rows.items() if len(variants) > 1}
        def fraction(numer, denom):
            return {'numerator': len(numer), 'denominator': len(denom), 'fraction': len(numer)/len(denom) if denom else None,
                    'numerator_genes': sorted(numer), 'denominator_genes': sorted(denom)}
        fractions['cohorts'][label] = {
            'of_R1': fraction(unstable & ss[rules[0]], ss[rules[0]]),
            'of_R2': fraction(unstable, ss[rules[1]]),
            'of_model_eligible_R1': fraction(unstable & ss[rules[0]] & model_eligible, ss[rules[0]] & model_eligible),
            'of_multi_variant': fraction(unstable & multi, multi),
            'of_model_eligible_multi_variant': fraction(unstable & multi & model_eligible, multi & model_eligible)}
    write('rule_dependent_fractions', fractions)

    patients = data.obs[cfg['patient_id_column']].astype(str).to_numpy()
    states = data.obs[cfg['state_key']].astype(str).to_numpy()
    from baselines.base import load_patient_splits
    split = load_patient_splits(ROOT / cfg['split_file'], int(cfg.get('fold', 0)))
    split_counts = {}
    for key in ('train', 'validation', 'test'):
        identifiers = getattr(split, key, None)
        if identifiers is None and key == 'validation':
            identifiers = getattr(split, 'val', [])
        mask = np.isin(patients, list(identifiers))
        split_counts[key] = {'cells': int(mask.sum()), 'patients': sorted(set(patients[mask])),
                             'per_state': {s: int(np.sum(mask & (states == s))) for s in sorted(set(states))}}
    train = np.isin(patients, list(split.train))
    # Every possible scored substitution of every current original-candidate
    # protein is enumerated, rather than a Monte Carlo proxy for the base rate.
    all_scores = [score for g in sorted(original & am.keys()) for score in am[g].values()]
    observed_scores = [r['score'] for g, rows in full_gbm.items() if g in original for r in rows]
    def base_rate(scores):
        n = len(scores)
        passing = sum(x >= threshold for x in scores)
        return {'numerator': passing, 'denominator': n, 'fraction': passing/n if n else None,
                'percent': passing/n*100 if n else None}
    old = read(OLD / 'confirmation_base_rate_v2.json')
    provenance = {'status': 'DONE', 'threshold': threshold,
        'E1': {'current_candidate_genes': len(original), 'current_scored_proteins': len(original & am.keys()),
               'all_substitutions_current_candidate_proteins': base_rate(all_scores),
               'observed_distinct_gene_variant_pairs': base_rate(observed_scores),
               'older_artifact': 'reports/cpu-run/audit/confirmation_base_rate_v2.json',
               'older_threshold': old['threshold'], 'older_all_substitutions': old['base_rate_all_substitutions'],
               'older_observed': old['observed'], 'quoted_percentages': {'all_substitutions': 43.3, 'observed': 28.6},
               'policy': 'Current candidate universe and current available AlphaMissense inputs. Unique gene/variant pairs for observed variants; no recurrence weighting. Older protein membership is not present in the older aggregate artifact.'},
        'E2': {'ranking_split': 'train', 'split_file': cfg['split_file'],
               'split_sha256': sha(ROOT / cfg['split_file']), 'expression_file': cfg['cell_data_path'],
               'split_counts': split_counts, 'OPC_ranking_cells': int(np.sum(train & (states == 'OPC'))),
               'total_ranking_cells': int(train.sum())}}
    write('provenance_followups', provenance)

    # Controls use the original candidate universe and no pretrained vocabulary
    # filter. This preserves the supplied candidate-list provenance.
    nominators = {'status': 'DONE', 'threshold': threshold, 'seed': 1729,
       'third_backbone': {'status': 'SKIPPED_BY_DECISION', 'decision': 'none'},
       'C1': {'original_candidates': len(original), 'scored_frozen_genes': len(frozen),
              'current_scored_original_candidates': len(original & full_gbm.keys()),
              'depends_on_backbone_outputs': False,
              'steps': [
                 {'script': 'scripts/build_internal_candidate_universe.py', 'function': 'main', 'config': '--adata argument',
                  'operation': 'sorted unique upper-case H5AD var_names; rows are marked ranked=false'},
                 {'script': 'scripts/build_internal_candidate_panel.py', 'function': 'build', 'config': 'reports/cpu-run/runtime_week3.yaml',
                  'operation': 'required gate/control genes followed by training-patient variance within expression/candidate/vocabulary intersection'},
                 {'script': 'scripts/run_pi_revision_analyses.py', 'function': 'load_gbm_variants; main', 'config': 'config/validator_alphamissense.yaml',
                  'operation': 'mutation observations joined to available AlphaMissense variants, then restricted to the frozen vrs_metric.feature_rows symbol list'},
                 {'script': 'src/models/scgpt_internal.py', 'function': 'run_internal_cohort', 'config': 'reports/cpu-run/runtime_week3.yaml',
                  'operation': 'scGPT embedding, logistic probe and training-only mask-delta ranking happen downstream of candidate selection'}]},
       'C2': {}, 'C3': {}, 'list_policy': 'Rank all original candidate genes first; take top k before restricting to scored GBM variants. Full means all ranked genes.'}

    def ranked_analysis(ranking):
        return {str(k): summary([row['gene'] for row in ranking[:k]]) for k in (100, 250, 500)} | {'full': summary([row['gene'] for row in ranking])}

    index = {g: i for i, g in enumerate(symbols)}
    available_original = sorted(original & index.keys())
    missing_expression = sorted(original - index.keys())
    if missing_expression:
        nominators['C3']['expression_unavailable_genes'] = missing_expression
    matrix = data.X[train][:, [index[g] for g in available_original]]
    matrix = matrix.toarray() if hasattr(matrix, 'toarray') else np.asarray(matrix)
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    try:
        pca = PCA(n_components=50, svd_solver='full', random_state=1729)
        scores = pca.fit_transform(matrix)
        probe = LogisticRegression(max_iter=2000, class_weight='balanced', random_state=1729)
        probe.fit(scores, states[train])
        importance = np.sum(np.abs(probe.coef_ @ pca.components_), axis=0)
        # Sum absolute contributions, without cancellation between components.
        importance = np.sum(np.abs(probe.coef_) @ np.abs(pca.components_), axis=0)
        ranking = sorted([{'gene': g, 'score': float(v)} for g, v in zip(available_original, importance)], key=lambda r: (-r['score'], r['gene']))
        nominators['C3']['PCA_logistic'] = {'status': 'DONE', 'components': 50, 'ranking': ranking,
            'ranking_definition': 'sum over states and components of abs(logistic coefficient) * abs(PCA loading)',
            'training_only': True, 'results': ranked_analysis(ranking)}
    except Exception:
        nominators['C3']['PCA_logistic'] = {'status': 'NOT_COMPUTED', 'reason': traceback.format_exc()}
    try:
        import scanpy as sc
        train_data = ad.AnnData(matrix.copy())
        train_data.var_names = available_original
        train_data.obs['state'] = states[train]
        sc.tl.rank_genes_groups(train_data, 'state', method='wilcoxon', use_raw=False, n_genes=len(available_original))
        importance = {g: -float('inf') for g in available_original}
        result = train_data.uns['rank_genes_groups']
        for state in result['names'].dtype.names:
            for gene, score in zip(result['names'][state], result['scores'][state]):
                importance[str(gene)] = max(importance[str(gene)], float(score))
        ranking = sorted([{'gene': g, 'score': v} for g, v in importance.items()], key=lambda r: (-r['score'], r['gene']))
        nominators['C3']['Wilcoxon'] = {'status': 'DONE', 'method': 'scanpy.tl.rank_genes_groups(method=wilcoxon), max score across states',
                                      'training_only': True, 'ranking': ranking, 'results': ranked_analysis(ranking)}
    except Exception:
        nominators['C3']['Wilcoxon'] = {'status': 'NOT_COMPUTED', 'reason': traceback.format_exc()}

    rng = np.random.default_rng(1729)
    pool = np.asarray(sorted(original & full_gbm.keys()))
    random_results = {}
    # Match the actual scored sizes of each deterministic nominator, rather
    # than pretending a top-100 list has 100 scored genes.
    sizes = sorted({r['scored_genes'] for name in ('PCA_logistic', 'Wilcoxon')
                    for r in nominators['C3'].get(name, {}).get('results', {}).values()} | {100, 250, 500, len(pool)})
    for size in sizes:
        if size > len(pool):
            random_results[str(size)] = {'status': 'NOT_COMPUTED', 'reason': f'Requested {size} genes exceeds scored pool {len(pool)}.'}
            continue
        draws = []
        for draw in range(1000):
            selected = rng.choice(pool, size=size, replace=False).tolist()
            row = summary(selected)
            row.pop('confirmed_sets')
            row.pop('candidate_genes')
            draws.append(row)
        metrics = {}
        for key in ('fold_spread', 'rule_dependent_fraction_R1', 'straddle_count', 'rule_dependent_count'):
            values = [r[key] for r in draws if isinstance(r[key], (int, float))]
            metrics[key] = {'valid_draws': len(values), 'undefined_draws': len(draws)-len(values),
                            'mean': float(np.mean(values)) if values else None,
                            'p2_5': float(np.percentile(values, 2.5)) if values else None,
                            'p50': float(np.percentile(values, 50)) if values else None,
                            'p97_5': float(np.percentile(values, 97.5)) if values else None}
        random_results[str(size)] = {'status': 'DONE', 'size': size, 'draws': draws, 'summary': metrics}
    nominators['C3']['random_lists'] = {'status': 'DONE', 'draws_per_size': 1000, 'seed': 1729,
        'pool_genes': pool.tolist(), 'pool_size': len(pool), 'results_by_scored_size': random_results}
    write('nonfm_nomination_controls', nominators)
    print('All source-data analyses complete', flush=True)


if __name__ == '__main__':
    main()
