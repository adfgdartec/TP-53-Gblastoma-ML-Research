"""Check whether the original nomination universe can be ranked by both models.

Missing model coverage is reported explicitly. No smaller universe, cached
ranking, or zero-valued proxy is substituted for a requested full ranking.
"""
from __future__ import annotations
import hashlib
import json
import pickle
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/mentor_revision_2026-10-16'


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    universe_path = ROOT/'data/pilot/internal_candidate_universe.jsonl'
    universe = {json.loads(line)['gene'] for line in universe_path.read_text().splitlines() if line.strip()}
    vocab_path = ROOT/'artifacts/models/scGPT_pancancer/vocab.json'
    vocab = set(json.loads(vocab_path.read_text()))
    dictionaries = ROOT/'artifacts/models/Geneformer/geneformer/gene_dictionaries_30m'
    with (dictionaries/'gene_name_id_dict_gc30M.pkl').open('rb') as f:
        names = {str(k).upper(): str(v) for k, v in pickle.load(f).items()}
    with (dictionaries/'token_dictionary_gc30M.pkl').open('rb') as f:
        tokens = pickle.load(f)
    with (dictionaries/'gene_median_dictionary_gc30M.pkl').open('rb') as f:
        medians = pickle.load(f)
    gf_covered = {g for g in universe if names.get(g) in tokens and names.get(g) in medians}
    models = {}
    for model, covered, checkpoint in [
        ('scGPT', universe & vocab, ROOT/'artifacts/models/scGPT_pancancer/best_model.pt'),
        ('Geneformer', gf_covered, ROOT/'artifacts/models/Geneformer/Geneformer-V1-10M/model.safetensors')]:
        missing = sorted(universe - covered)
        models[model] = {'status': 'NOT_COMPUTED' if missing else 'PREFLIGHT_PASSED',
            'checkpoint': str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256': digest(checkpoint),
            'requested_gene_count': len(universe), 'covered_gene_count': len(covered),
            'unmapped_gene_count': len(missing), 'unmapped_genes': missing,
            'error': f'NominationUniverseCoverageError: {model} lacks usable vocabulary/token/median entries for {len(missing)} of {len(universe)} original candidate genes.' if missing else None,
            'ranking': 'NOT_COMPUTED', 'list_results': 'NOT_COMPUTED',
            'reason': 'The original unranked candidate universe contains genes absent from the pretrained model vocabulary. A same-universe full ranking cannot be formed without adding a mapping policy or changing the universe. No mapping policy or replacement checkpoint was supplied.' if missing else 'Coverage preflight passed; encoder experiment still required.'}
    sc_split = ROOT/'splits/combined_full_cohort_neftel_patient_splits.json'
    gf_split = ROOT/'splits/patient_splits.json'
    controls = OUT/'nonfm_nomination_controls_2026-10-16.json'
    source_run = json.loads((ROOT/'reports/cpu-run/week3_experiments/week3-scgpt-seed17-validator_off/run.json').read_text())
    payload = {'status': 'NOT_COMPUTED', 'C2': models,
       'requested_original_universe': str(universe_path.relative_to(ROOT)), 'original_universe_sha256': digest(universe_path),
       'universe_policy': 'Original candidate nomination in C1 is the unranked H5AD-derived symbol universe. Its size and membership are preserved; a vocabulary intersection is not silently substituted.',
       'backbone_pairwise_rule_Jaccard': {'status': 'NOT_COMPUTED', 'reason': 'No completed same-universe fresh backbone rankings or confirmed sets.'},
       'environment': {'python': sys.version, 'platform': platform.platform()},
       'requested_seed': 1729, 'requested_MC_paired_passes': 20,
       'existing_scGPT_run_wall_seconds': source_run['timing']['wall_seconds'],
       'existing_scGPT_mask_genes': source_run['n_final_mask_genes'],
       'existing_split_files': {'scGPT': {'path': str(sc_split.relative_to(ROOT)), 'sha256': digest(sc_split)},
                                'Geneformer': {'path': str(gf_split.relative_to(ROOT)), 'sha256': digest(gf_split)}},
       'split_matching': 'The saved pipelines reference different split files. Fresh matched runs must explicitly use a single frozen split; existing saved ranking outputs are not substituted.',
       'C4': {'status': 'SKIPPED_BY_DECISION', 'THIRD_BACKBONE': 'none'},
       'C3': json.loads(controls.read_text())['C3'] if controls.exists() else {'status': 'NOT_COMPUTED', 'reason': f'Missing {controls.name}; run mentor_analyses_2026-10-16.py first.'},
       'C1': json.loads(controls.read_text())['C1'] if controls.exists() else {'status': 'NOT_COMPUTED', 'reason': 'C1 source inventory has not yet been written.'}}
    if not controls.exists():
        raise FileNotFoundError(controls)
    with (OUT/'backbone_nomination_replication_2026-10-16.json').open('x') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps({m: {k:v for k,v in r.items() if k in ('status', 'error', 'covered_gene_count', 'unmapped_gene_count')} for m,r in models.items()}, indent=2))


if __name__ == '__main__':
    main()
