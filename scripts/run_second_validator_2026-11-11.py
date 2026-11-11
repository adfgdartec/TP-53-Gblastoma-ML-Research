"""Part D: ESM1b as a second validator score; rerun the core confirmation-rule analysis.

Every number is computed from files on disk. Nothing is imputed: a variant with no
ESM1b value is unmapped, never called negative. Outputs are opened with mode 'x'.
Run from the repo root:  .venv-scgpt/bin/python scripts/run_second_validator_2026-11-11.py
Pass --dry-run to write into a scratch directory instead of reports/.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sys
import traceback
import zipfile
from collections import defaultdict
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/second_validator_matplotlib_2026-11-11')

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import cohen_kappa_score, roc_auc_score  # noqa: E402

from scripts import run_pi_revision_analyses as engine  # noqa: E402
from scripts.run_reviewer_revision import PATHS, candidate_variants  # noqa: E402

CONFIG = ROOT / 'config/validator_esm1b_2026-11-11.yaml'
DRY = '--dry-run' in sys.argv
OUT_DIR = Path('/private/tmp/claude-501/second_validator_dry') if DRY else ROOT / 'reports/mentor_revision_2026-11-11'
OUT_JSON = OUT_DIR / 'second_validator_2026-11-11.json'
OUT_LOG = OUT_DIR / 'second_validator_2026-11-11.log'
AM_T = 0.564
ESM_T = 7.5
RULES = engine.RULES[:4]
NOT_COMPUTED = 'NOT_COMPUTED'
SEED = 1729
LOG = None


def log(*args):
    text = ' '.join(str(a) for a in args)
    print(text, flush=True)
    if LOG is not None:
        LOG.write(text + '\n')
        LOG.flush()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def num(x):
    """JSON-safe float: NaN/inf become an explicit NOT_COMPUTED, never a silent value."""
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else NOT_COMPUTED
    if isinstance(x, np.integer):
        return int(x)
    return x


# ---------------------------------------------------------------- ESM1b access
class Esm1b:
    """Lazy, read-only access to per-isoform LLR tables inside the zip (data only)."""

    def __init__(self, zip_path: Path):
        self.zip = zipfile.ZipFile(zip_path)
        self.members = {}
        for name in self.zip.namelist():
            if name.endswith('_LLR.csv'):
                self.members[Path(name).name[:-len('_LLR.csv')]] = name
        self.cache = {}

    def other_isoforms(self, accession: str) -> list[str]:
        return sorted(k for k in self.members if k.startswith(accession + '-'))

    def table(self, accession: str):
        if accession in self.cache:
            return self.cache[accession]
        text = self.zip.read(self.members[accession]).decode('utf-8')
        reader = csv.reader(text.splitlines())
        header = next(reader)[1:]
        refs, positions = [], {}
        for index, cell in enumerate(header):
            ref, pos = cell.split(' ')
            refs.append(ref)
            positions[int(pos)] = index
        alts, rows = [], []
        for row in reader:
            alts.append(row[0])
            rows.append([float(v) if v.strip() not in ('', 'nan', 'NaN') else float('nan') for v in row[1:]])
        table = (refs, positions, {a: i for i, a in enumerate(alts)}, np.asarray(rows, dtype=float))
        self.cache[accession] = table
        return table

    def classify(self, accession, variant: str):
        """Return (status, llr). status is 'ok' or one documented unmapped reason."""
        if accession is None:
            return 'no_accession', None
        if accession not in self.members:
            return ('isoform_missing_other_isoform_exists' if self.other_isoforms(accession) else 'isoform_missing'), None
        refs, positions, alt_index, matrix = self.table(accession)
        ref, position, alt = variant[0], int(variant[1:-1]), variant[-1]
        if position not in positions or refs[positions[position]] != ref:
            return 'reference_residue_mismatch', None
        if alt not in alt_index:
            return 'alt_missing', None
        value = matrix[alt_index[alt], positions[position]]
        if not math.isfinite(value):
            return 'alt_missing', None
        return 'ok', float(value)


# ------------------------------------------------------------- cohort universe
def read_universe(path: Path, disease: str, genes: set[str]) -> set[tuple[str, str]]:
    """Distinct (gene, variant) pairs; same row filters as run_reviewer_revision.candidate_variants."""
    pairs = set()
    with path.open(newline='', encoding='utf-8', errors='replace') as stream:
        rows = csv.DictReader(stream) if disease == 'GBM' else csv.DictReader((l for l in stream if not l.startswith('#')), delimiter='\t')
        for row in rows:
            if disease == 'GBM':
                if row.get('alteration_type') != 'missense':
                    continue
                gene = (row.get('gene_symbol') or '').upper()
            else:
                if row.get('Variant_Classification') != 'Missense_Mutation':
                    continue
                gene = (row.get('Hugo_Symbol') or '').upper()
            if gene not in genes:
                continue
            variant = engine.short_variant(row.get('HGVSp_Short') or '')
            if variant:
                pairs.add((gene, variant))
    return pairs


# ------------------------------------------------------------------ rule engine
def confirmed(data: dict, threshold: float) -> dict:
    return engine.confirmed_sets(data, threshold)


def rule_block(data: dict, threshold: float, label: str) -> dict:
    """Replicates summary()/violations/random_single_variant of mentor_analyses_2026-10-16."""
    ss = confirmed(data, threshold)
    assert ss[engine.RULES[1]] == ss[engine.RULES[4]], label + ': R5 != R2'
    assert ss[engine.RULES[2]] == ss[engine.RULES[5]], label + ': R6 != R3'
    counts = {r: len(ss[r]) for r in RULES}
    unstable = ss[RULES[1]] - ss[RULES[2]]
    dependent = ss[RULES[0]] & unstable
    violations = {'R3_minus_R1': sorted(ss[RULES[2]] - ss[RULES[0]]),
                  'R1_minus_R2': sorted(ss[RULES[0]] - ss[RULES[1]]),
                  'R3_minus_R4': sorted(ss[RULES[2]] - ss[RULES[3]]),
                  'R4_minus_R2': sorted(ss[RULES[3]] - ss[RULES[1]])}
    rng = np.random.default_rng(SEED)
    random_counts = np.zeros(1000, dtype=int)
    for gene in sorted(data):
        scores = np.asarray([row['score'] for row in data[gene]])
        random_counts += scores[rng.integers(len(scores), size=1000)] >= threshold
    r1 = counts[RULES[0]]
    return {
        'genes': len(data), 'threshold': threshold,
        'confirmed_counts': counts,
        'fold_R2_over_R3': counts[RULES[1]] / counts[RULES[2]] if counts[RULES[2]] else NOT_COMPUTED,
        'fold_reason': None if counts[RULES[2]] else 'R3 confirmed count is zero; R2/R3 is undefined.',
        'straddle_count': len(unstable),
        'R2_minus_R3_equals_straddle_count': len(ss[RULES[1]] - ss[RULES[2]]) == len(unstable),
        'rule_dependent_count': len(dependent),
        'rule_dependent_share_of_R1': len(dependent) / r1 if r1 else NOT_COMPUTED,
        'envelope_violations': {k: {'count': len(v), 'genes': v} for k, v in violations.items()},
        'envelope_violation_total': sum(len(v) for v in violations.values()),
        'random_single_variant': {
            'seed': SEED, 'draws': 1000, 'mean': float(random_counts.mean()),
            'p2_5': float(np.percentile(random_counts, 2.5)), 'p50': float(np.percentile(random_counts, 50)),
            'p97_5': float(np.percentile(random_counts, 97.5)),
            'R1_count': r1, 'R1_percentile': float(100 * np.mean(random_counts <= r1))},
        '_sets': ss, '_unstable': unstable, '_dependent': dependent,
    }


def public(block: dict) -> dict:
    return {k: v for k, v in block.items() if not k.startswith('_')}


def remap(data: dict, fn) -> dict:
    return {g: [{**r, 'score': fn(r['score'])} for r in rows] for g, rows in data.items()}


def restrict(data: dict, genes) -> dict:
    return {g: data[g] for g in sorted(set(genes) & data.keys())}


SCORINGS = {
    'AlphaMissense': (lambda s: s[0], AM_T),
    'ESM1b': (lambda s: s[1], ESM_T),
    'AND': (lambda s: 1.0 if (s[0] >= AM_T and s[1] >= ESM_T) else 0.0, 0.5),
    'OR': (lambda s: 1.0 if (s[0] >= AM_T or s[1] >= ESM_T) else 0.0, 0.5),
}


def jaccard(a: set, b: set):
    return len(a & b) / len(a | b) if a | b else NOT_COMPUTED


def analyse(data_tuple: dict, label: str) -> dict:
    """D4 + D5 + D6 for one (gene set, cohort): data_tuple rows carry score=(am, nllr)."""
    blocks = {name: rule_block(remap(data_tuple, fn), thr, f'{label}/{name}') for name, (fn, thr) in SCORINGS.items()}
    out = {'genes': len(data_tuple), 'scorings': {n: public(b) for n, b in blocks.items()}}
    am, esm = blocks['AlphaMissense'], blocks['ESM1b']
    out['D5_gene_level_agreement'] = {
        'jaccard_AM_vs_ESM1b_by_rule': {r: jaccard(am['_sets'][r], esm['_sets'][r]) for r in RULES},
        'rule_dependent_definition': 'gene in R1 and in (R2 - R3) under the given score',
        'rule_dependent_under_both': len(am['_dependent'] & esm['_dependent']),
        'rule_dependent_under_exactly_one': len(am['_dependent'] ^ esm['_dependent']),
        'rule_dependent_under_neither': len(set(data_tuple) - am['_dependent'] - esm['_dependent']),
        'rule_dependent_AM_only': len(am['_dependent'] - esm['_dependent']),
        'rule_dependent_ESM1b_only': len(esm['_dependent'] - am['_dependent']),
        'straddle_under_both': len(am['_unstable'] & esm['_unstable']),
        'straddle_under_exactly_one': len(am['_unstable'] ^ esm['_unstable']),
        'straddle_under_neither': len(set(data_tuple) - am['_unstable'] - esm['_unstable']),
    }
    def lt(a, b):
        return NOT_COMPUTED if NOT_COMPUTED in (a, b) else a < b

    f = {n: blocks[n]['fold_R2_over_R3'] for n in blocks}
    s = {n: blocks[n]['straddle_count'] for n in blocks}
    out['D6_AND_narrowing'] = {
        'definition': 'a both-scored variant is damaging under AND if AM>=0.564 and LLR<=-7.5, under OR if either; encoded as binary 1.0/0.0 with threshold 0.5 so R1 and R4 pick variants as before, R2 = any damaging (R5), R3 = all damaging (R6)',
        'fold_AND_lt_fold_AM': lt(f['AND'], f['AlphaMissense']),
        'fold_AND_lt_fold_ESM1b': lt(f['AND'], f['ESM1b']),
        'straddle_AND_lt_straddle_AM': s['AND'] < s['AlphaMissense'],
        'straddle_AND_lt_straddle_ESM1b': s['AND'] < s['ESM1b'],
        'fold_by_scoring': f, 'straddle_by_scoring': s,
    }
    return out


# ------------------------------------------------------------------- AUROC / D7
def boot_auc(y, score):
    y, score = np.asarray(y), np.asarray(score)
    if len(set(y.tolist())) < 2:
        return {'auroc': NOT_COMPUTED, 'reason': 'only one class present', 'n': int(len(y))}
    rng = np.random.default_rng(SEED)
    aucs, degenerate = [], 0
    for _ in range(2000):
        idx = rng.integers(len(y), size=len(y))
        if len(set(y[idx].tolist())) < 2:
            degenerate += 1
            continue
        aucs.append(roc_auc_score(y[idx], score[idx]))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    return {'n': int(len(y)), 'n_positive': int(y.sum()), 'auroc': float(roc_auc_score(y, score)),
            'ci95_percentile_low': float(lo), 'ci95_percentile_high': float(hi),
            'resamples': 2000, 'degenerate_resamples_skipped': degenerate, 'seed': SEED}


def eval_labels(path: Path, esm: Esm1b, accessions: dict, expected: float, name: str) -> dict:
    rows = list(csv.DictReader(path.open(newline='', encoding='utf-8')))
    y = np.array([int(r['gold_label']) for r in rows])
    am_all = np.array([float(r['model_score']) for r in rows])
    reproduced = round(float(roc_auc_score(y, am_all)), 3)
    keep, nllr, reasons = [], [], defaultdict(int)
    for i, r in enumerate(rows):
        gene = r['gene'].upper()
        variant = engine.short_variant(r['mutation'])
        if variant is None:
            reasons['unparseable_variant'] += 1
            continue
        status, value = esm.classify(accessions.get(gene), variant)
        if status != 'ok':
            reasons[status] += 1
            continue
        keep.append(i)
        nllr.append(-value)
    keep = np.array(keep, dtype=int)
    return {
        'file': str(path.relative_to(ROOT)), 'sha256': sha256(path), 'rows': len(rows),
        'AM_auroc_reproduction': {'reproduced_3dp': reproduced, 'expected_3dp': expected, 'matches': reproduced == expected},
        'n_mapped_to_ESM1b': int(len(keep)), 'n_unmapped': int(len(rows) - len(keep)),
        'unmapped_by_reason': dict(sorted(reasons.items())),
        'AM_all_rows': boot_auc(y, am_all),
        'AM_on_ESM1b_mapped_subset': boot_auc(y[keep], am_all[keep]) if len(keep) else {'auroc': NOT_COMPUTED, 'reason': 'no mapped variants'},
        'ESM1b_negLLR_on_mapped_subset': boot_auc(y[keep], np.array(nllr)) if len(keep) else {'auroc': NOT_COMPUTED, 'reason': 'no mapped variants'},
        'score_orientation': 'ESM1b score used for AUROC is -LLR (higher = more damaging); gold_label 1 = positive class',
    }


# ------------------------------------------------------------------------ main
def main() -> int:
    global LOG
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG = OUT_LOG.open('x')
    log('second_validator start; dry_run =', DRY, '; out =', OUT_JSON)
    config = yaml.safe_load(CONFIG.read_text())
    assert config['threshold']['damaging_score_threshold'] == ESM_T and config['threshold']['llr_damaging_at_or_below'] == -ESM_T
    zip_path = ROOT / config['local_path']
    size, digest = zip_path.stat().st_size, sha256(zip_path)
    assert size == config['size_bytes'], f'size {size} != config {config["size_bytes"]}'
    assert digest == config['sha256'], f'sha256 {digest} != config {config["sha256"]}'
    log('ESM1b zip verified:', size, digest)
    esm = Esm1b(zip_path)
    log('ESM1b members:', len(esm.members))

    frozen_rows = json.loads((ROOT / 'reports/cpu-run/audit/vrs_metric.json').read_text())['feature_rows']
    frozen = {r['gene'] for r in frozen_rows}
    assert len(frozen) == 1082
    clinvar_path = ROOT / 'data/external/clinvar_validator_eval.csv'
    dms_path = ROOT / 'data/external/dms_validator_eval.csv'
    label_genes = set()
    for p in (clinvar_path, dms_path):
        label_genes |= {r['gene'].upper() for r in csv.DictReader(p.open(newline='', encoding='utf-8'))}
    am, _, accessions = engine.load_am_by_gene(frozen | label_genes)
    log('AM genes loaded:', len(am), 'accessions:', len(accessions))

    # ---- universe per cohort
    universe = {d: read_universe(p, d, frozen) for d, p in PATHS.items()}
    status, llr = {}, {}
    for d in universe:
        for pair in sorted(universe[d]):
            if pair not in status:
                status[pair], llr[pair] = esm.classify(accessions.get(pair[0]), pair[1])
    log('classified', len(status), 'distinct (gene, variant) pairs')

    nllr_all = defaultdict(dict)
    for (g, v), s in status.items():
        if s == 'ok':
            nllr_all[g][v] = -llr[(g, v)]
    both = defaultdict(dict)
    for g, vs in nllr_all.items():
        for v, x in vs.items():
            if g in am and v in am[g]:
                both[g][v] = (am[g][v], x)
    both = dict(both)

    # ---- D1/D2 coverage
    coverage, common_genes_am = {}, None
    grouped_am = {d: candidate_variants(p, d, frozen, am) for d, p in PATHS.items()}
    common = set.intersection(*(set(g) for g in grouped_am.values()))
    assert len(common) == 961 and len(grouped_am['GBM']) == 1082, (len(common), len(grouped_am['GBM']))
    for d, pairs in universe.items():
        reasons = defaultdict(int)
        for pair in pairs:
            if status[pair] != 'ok':
                reasons[status[pair]] += 1
        genes_esm = {g for g, v in pairs if status[(g, v)] == 'ok'}
        genes_am = {g for g, v in pairs if g in am and v in am[g]}
        genes_both = {g for g, v in pairs if status[(g, v)] == 'ok' and g in am and v in am[g]}
        n_am = sum(1 for g, v in pairs if g in am and v in am[g])
        n_both = sum(1 for g, v in pairs if status[(g, v)] == 'ok' and g in am and v in am[g])
        iso_mismatch = reasons.get('isoform_missing_other_isoform_exists', 0)
        coverage[d] = {
            'distinct_missense_variants_in_frozen_genes': len(pairs),
            'esm1b_mapped': sum(1 for p in pairs if status[p] == 'ok'),
            'esm1b_unmapped_total': sum(reasons.values()),
            'unmapped_by_reason': {
                'no_accession': reasons.get('no_accession', 0),
                'isoform_missing': reasons.get('isoform_missing', 0) + iso_mismatch,
                'isoform_missing_of_which_other_isoform_of_same_accession_exists_isoform_mismatch': iso_mismatch,
                'reference_residue_mismatch': reasons.get('reference_residue_mismatch', 0),
                'alt_missing': reasons.get('alt_missing', 0)},
            'alphamissense_scored_variants': n_am,
            'both_scored_variants': n_both,
            'frozen_1082_genes_with_variants_observed': len({g for g, _ in pairs}),
            'frozen_1082_genes_with_ge1_esm1b_scored_variant': len(genes_esm),
            'frozen_1082_genes_with_ge1_am_scored_variant': len(genes_am),
            'frozen_1082_genes_with_ge1_both_scored_variant': len(genes_both),
            'common_961_genes_with_ge1_esm1b_scored_variant': len(genes_esm & common),
            'common_961_genes_with_ge1_am_scored_variant': len(genes_am & common),
            'common_961_genes_with_ge1_both_scored_variant': len(genes_both & common),
            '_genes_both': genes_both,
        }
        log(d, {k: v for k, v in coverage[d].items() if not k.startswith('_')})
    genes_no_acc = sorted(frozen - set(accessions))

    # ---- sanity gate (full AM, no both-restriction)
    gate_sets = confirmed(grouped_am['GBM'], AM_T)
    gate_counts = [len(gate_sets[r]) for r in RULES]
    gate_folds = {}
    for d, g in grouped_am.items():
        s = confirmed({x: g[x] for x in sorted(common)}, AM_T)
        gate_folds[d] = {'R2': len(s[RULES[1]]), 'R3': len(s[RULES[2]]), 'fold_R2_over_R3_2dp': round(len(s[RULES[1]]) / len(s[RULES[2]]), 2)}
    gate = {'GBM_frozen_1082_R1_R2_R3_R4': gate_counts, 'expected_R1_R2_R3_R4': [282, 437, 169, 278],
            'common_961_folds_2dp': {d: gate_folds[d]['fold_R2_over_R3_2dp'] for d in gate_folds},
            'expected_common_961_folds_2dp': {'GBM': 2.79, 'LUAD': 9.19, 'SKCM': 32.79}, 'detail': gate_folds}
    gate['passed'] = gate_counts == [282, 437, 169, 278] and gate['common_961_folds_2dp'] == gate['expected_common_961_folds_2dp']
    log('SANITY GATE', json.dumps(gate, sort_keys=True))
    if not gate['passed']:
        raise RuntimeError('SANITY GATE FAILED: ' + json.dumps(gate, sort_keys=True))

    # ---- both-scored rule data per cohort (score = (am, -llr))
    tup = {d: candidate_variants(p, d, frozen, both) for d, p in PATHS.items()}
    gbm_both_genes = set(tup['GBM'])
    paired = set.intersection(*(set(t) for t in tup.values()))
    for d in tup:
        assert set(tup[d]) == coverage[d]['_genes_both']
    sets_def = {
        'set_i_GBM_frozen_with_ge1_both_scored_variant': (gbm_both_genes, ['GBM']),
        'set_ii_paired_universe_ge1_both_scored_variant_in_all_three_cohorts': (paired, ['GBM', 'LUAD', 'SKCM']),
    }
    log('set sizes: GBM-both', len(gbm_both_genes), 'paired', len(paired))

    # ---- D3 agreement
    d3 = {}
    for d in PATHS:
        pairs = sorted(p for p in universe[d] if status[p] == 'ok' and p[0] in am and p[1] in am[p[0]])
        a = np.array([am[g][v] for g, v in pairs])
        e = np.array([-llr[(g, v)] for g, v in pairs])
        rho, p = spearmanr(a, e)
        ca, ce = a >= AM_T, e >= ESM_T
        kappa = cohen_kappa_score(ca, ce)
        d3[d] = {'distinct_variants_scored_by_both': len(pairs),
                 'spearman_rho_AM_vs_negLLR': num(rho), 'spearman_p': num(p),
                 'damaging_2x2': {'both_damaging': int((ca & ce).sum()), 'AM_only': int((ca & ~ce).sum()),
                                  'ESM1b_only': int((~ca & ce).sum()), 'neither': int((~ca & ~ce).sum())},
                 'cohen_kappa': num(kappa), 'AM_damaging_rule': 'AM >= 0.564', 'ESM1b_damaging_rule': 'LLR <= -7.5'}
        log('D3', d, d3[d])

    # ---- D4/D5/D6
    d4 = {}
    for name, (genes, cohorts) in sets_def.items():
        d4[name] = {'gene_count': len(genes), 'cohorts': {}}
        for d in cohorts:
            d4[name]['cohorts'][d] = analyse(restrict(tup[d], genes), f'{name}/{d}')
            log('D4', name, d, {k: v['confirmed_counts'] for k, v in d4[name]['cohorts'][d]['scorings'].items()})

    # ---- D7
    d7 = {'clinvar': eval_labels(clinvar_path, esm, accessions, 0.963, 'clinvar'),
          'tp53_assay_dms': eval_labels(dms_path, esm, accessions, 0.807, 'dms')}
    log('D7', json.dumps({k: {'AM_repro': v['AM_auroc_reproduction'], 'n_mapped': v['n_mapped_to_ESM1b'], 'ESM1b_auroc': v['ESM1b_negLLR_on_mapped_subset'].get('auroc')} for k, v in d7.items()}))

    # ---- D8 gate genes (GBM, frozen list)
    gbm_esm_full = candidate_variants(PATHS['GBM'], 'GBM', frozen, dict(nllr_all))
    gbm_esm_both = remap(tup['GBM'], SCORINGS['ESM1b'][0])
    d8 = {}
    for gene in ('TP53', 'IDH1', 'EGFR', 'RPRM'):
        entry = {'in_frozen_1082': gene in frozen, 'am_selected_accession': accessions.get(gene)}
        for label, data in (('ESM1b_both_scored_restricted', gbm_esm_both), ('ESM1b_unrestricted', gbm_esm_full)):
            if gene not in data:
                reasons = defaultdict(int)
                for (g, v), s in status.items():
                    if g == gene and (g, v) in universe['GBM']:
                        reasons[s] += 1
                entry[label] = {'status': NOT_COMPUTED, 'reason': 'no ESM1b-scored variant for this gene in the GBM missense set' + (' (also AM-scored required)' if 'restricted' in label else ''),
                                'esm1b_status_counts_of_observed_variants': dict(sorted(reasons.items()))}
                continue
            rows = data[gene]
            ss = confirmed({gene: rows}, ESM_T)
            nl = [r['score'] for r in rows]
            entry[label] = {'n_scored_variants': len(rows), 'min_LLR': -max(nl), 'max_LLR': -min(nl),
                            'confirmed': {r: gene in ss[r] for r in RULES}}
        d8[gene] = entry
        log('D8', gene, json.dumps(entry, sort_keys=True))

    # ---- D9 sweep on set (i)
    data_i = restrict(tup['GBM'], gbm_both_genes)
    pair_vals = sorted({(g, r['variant']): r['score'] for g, rows in data_i.items() for r in rows}.items())
    am_vals = np.array([v[0] for _, v in pair_vals])
    nl_vals = np.array([v[1] for _, v in pair_vals])
    am_data, esm_data = remap(data_i, SCORINGS['AlphaMissense'][0]), remap(data_i, SCORINGS['ESM1b'][0])
    sweep = []
    for t in [round(v, 2) for v in np.arange(0.20, 0.901, 0.05)]:
        q = float(np.mean(am_vals < t))
        s = float(np.quantile(nl_vals, q, method='linear'))
        ea = confirmed(esm_data, s)
        aa = confirmed(am_data, t)
        ec = {r: len(ea[r]) for r in RULES}
        ac = {r: len(aa[r]) for r in RULES}
        sweep.append({'am_threshold_t': t, 'q_fraction_AM_below_t': q, 'esm1b_damaging_score_threshold_s': s, 'esm1b_LLR_threshold': -s,
                      'ESM1b_counts_at_s': ec, 'ESM1b_fold_R2_over_R3': ec[RULES[1]] / ec[RULES[2]] if ec[RULES[2]] else NOT_COMPUTED,
                      'AM_counts_at_t': ac, 'AM_fold_R2_over_R3': ac[RULES[1]] / ac[RULES[2]] if ac[RULES[2]] else NOT_COMPUTED})
    d9 = {'gene_set': 'set_i_GBM_frozen_with_ge1_both_scored_variant', 'genes': len(data_i),
          'distinct_both_scored_variants_in_distribution': len(pair_vals),
          'mapping': 'q(t) = mean(AM < t) over distinct both-scored (gene, variant) pairs; s(t) = numpy.quantile(-LLR values, q, method="linear"); LLR threshold = -s(t)',
          'rows': sweep}

    # ---- provenance
    am_files = sorted({p for g in (frozen | label_genes) if g in accessions for p in [engine.AM_DIR / f'{g}_{accessions[g]}_aa_substitutions.csv']})
    manifest = hashlib.sha256(''.join(f'{p.name}\t{sha256(p)}\n' for p in am_files).encode()).hexdigest()
    sources = {str(p.relative_to(ROOT)): sha256(p) for p in [*PATHS.values(), ROOT / 'reports/cpu-run/audit/vrs_metric.json',
               clinvar_path, dms_path, CONFIG, zip_path, ROOT / 'data/external/esm1b_2026-11-11/isoform_list.csv',
               ROOT / 'data/external/esm1b_2026-11-11/README.md']}
    result = {
        'provenance': {
            'generated_utc': engine.now(), 'git_sha': engine.git_sha(), 'script': 'scripts/run_second_validator_2026-11-11.py',
            'config': str(CONFIG.relative_to(ROOT)), 'dry_run': DRY,
            'source_files_sha256': sources,
            'alphamissense_used_files': {'count': len(am_files), 'manifest_sha256_of_name_tab_sha256_lines': manifest},
            'esm1b': {'url': config['download_url'], 'size_bytes': size, 'sha256': digest, 'license_data': config['license']['data'],
                      'license_code': config['license']['code'], 'huggingface_commit_sha': config['version']['huggingface_commit_sha'],
                      'download_date_utc': config['download_date_utc'], 'zip_members': len(esm.members)},
            'thresholds': {'AlphaMissense_damaging_score': AM_T, 'ESM1b_damaging_score_negLLR': ESM_T, 'binary_AND_OR': 0.5},
            'unmodified_inputs_note': 'config/qc.yaml, config/validator_alphamissense.yaml and the AlphaMissense pipeline were read, not modified; 0.564 is used as a literal.',
        },
        'D1_source': {'config': {k: config[k] for k in ('score_name', 'source_file', 'download_url', 'download_date_utc', 'sha256', 'size_bytes', 'license', 'version', 'orientation', 'threshold')},
                      'verified_size_bytes': size, 'verified_sha256': digest, 'archive_members': len(esm.members),
                      'member_layout': 'content/ALL_hum_isoforms_ESM1b_LLR/<accession>_LLR.csv; header row ",<ref> <pos>,..."; 20 rows keyed by alt amino acid',
                      'esm1b_loaded_members': len(esm.cache)},
        'D2_mapping_and_coverage': {
            'accession_rule': 'AM-selected canonical UniProt accession (engine.load_am_by_gene); ESM1b member <accession>_LLR.csv; ref residue and position from HGVSp_Short checked against the member header',
            'frozen_genes_without_am_accession': {'count': len(genes_no_acc), 'genes': genes_no_acc},
            'frozen_1082': len(frozen), 'common_961': len(common),
            'cohorts': {d: {k: v for k, v in c.items() if not k.startswith('_')} for d, c in coverage.items()}},
        'sanity_gate': gate,
        'paired_universe': {'size': len(paired), 'definition': 'genes with >=1 variant scored by both AM and ESM1b in each of GBM, LUAD and SKCM', 'subset_of_common_961': paired <= common},
        'D3_score_agreement': d3,
        'D4_D5_D6_rule_analysis': {'note': 'Scorings: AlphaMissense (AM>=0.564), ESM1b (-LLR>=7.5), AND, OR. All use the variant-level intersection scored by both. R5==R2 and R6==R3 asserted for every scoring.', 'gene_sets': d4},
        'D7_independent_labels': d7,
        'D8_gate_genes': d8,
        'D9_threshold_sweep': d9,
    }
    with OUT_JSON.open('x') as stream:
        json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    log('WROTE', OUT_JSON)
    LOG.close()
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        if LOG is not None and not LOG.closed:
            LOG.write(tb)
            LOG.close()
        raise SystemExit(1)
