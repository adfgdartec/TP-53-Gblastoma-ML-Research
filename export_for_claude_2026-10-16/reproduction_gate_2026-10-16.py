"""Recompute the requested paper checkpoints without changing existing files.

Runs the existing reviewer pipeline from mutation tables and AlphaMissense
tables, then evaluates the identical variant records at the task's literal
cutoff. A discrepancy stops authorization for subsequent experiments.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/mentor_revision_2026-10-16'
os.environ['MPLCONFIGDIR'] = '/private/tmp/mentor_matplotlib_2026-10-16'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    OUT.mkdir(exist_ok=True)
    target = OUT / 'reproduction_gate_2026-10-16.json'
    if target.exists():
        raise FileExistsError(target)
    from scripts import run_reviewer_revision as revision
    from scripts import run_pi_revision_analyses as engine
    protected = [ROOT / 'config/qc.yaml', engine.FROZEN_CONFIG,
                 revision.GBM_CANDIDATES, ROOT / 'splits/patient_splits.json',
                 ROOT / 'splits/combined_full_cohort_neftel_patient_splits.json']
    before = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    generated = []
    grouped = {}
    original_loader = revision.candidate_variants

    def capture_variants(path, disease, candidates, am):
        value = original_loader(path, disease, candidates, am)
        grouped[disease] = value
        return value

    def safe_write(path, payload):
        destination = OUT / (path.stem + '_2026-10-16' + path.suffix)
        with destination.open('x') as stream:
            json.dump(payload, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write('\n')
        generated.append(str(destination.relative_to(ROOT)))

    revision.candidate_variants = capture_variants
    revision.write_json = safe_write
    revision.main()
    existing = json.loads((ROOT / generated[0]).read_text())
    frozen = set(grouped['GBM'])
    common = set.intersection(*(set(v) for v in grouped.values()))
    results = {}
    for threshold in (0.564, engine.frozen_threshold()):
        cohorts = {}
        for label, data in [('GBM_frozen', grouped['GBM']), *[
                (disease + '_common', {g: rows[g] for g in sorted(common)})
                for disease, rows in grouped.items()]]:
            sets = engine.confirmed_sets(data, threshold)
            counts = [len(sets[r]) for r in engine.RULES[:4]]
            cohorts[label] = {'scored_genes': len(data), 'counts_R1_R2_R3_R4': counts,
                             'fold_spread': counts[1] / counts[2],
                             'rule_dependent_R1': len(sets[engine.RULES[0]] - sets[engine.RULES[2]])}
        results[str(threshold)] = cohorts
    wanted = results['0.564']
    checks = []

    def check(name, observed, expected):
        checks.append({'name': name, 'observed': observed, 'expected': expected,
                       'passed': observed == expected})

    check('frozen_GBM_genes', len(frozen), 1082)
    check('frozen_GBM_counts_at_0.564', wanted['GBM_frozen']['counts_R1_R2_R3_R4'], [282, 437, 169, 278])
    check('common_universe_genes', len(common), 961)
    for disease, expected in [('GBM', '2.79'), ('LUAD', '9.19'), ('SKCM', '32.79')]:
        check(disease + '_common_fold_spread_at_0.564',
              format(wanted[disease + '_common']['fold_spread'], '.2f'), expected)
    check('GBM_rule_dependent_R1_at_0.564', wanted['GBM_frozen']['rule_dependent_R1'], 113)
    check('GBM_rule_dependent_R1_percent_at_0.564',
          format(100 * wanted['GBM_frozen']['rule_dependent_R1'] / wanted['GBM_frozen']['counts_R1_R2_R3_R4'][0], '.1f'), '40.1')
    after = {str(p.relative_to(ROOT)): digest(p) for p in protected}
    check('protected_inputs_unchanged', after, before)
    payload = {'generated_utc': datetime.now(timezone.utc).isoformat(),
               'git_sha': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
               'requested_threshold': 0.564, 'configured_threshold': engine.frozen_threshold(),
               'pipeline': 'scripts.run_reviewer_revision.main (existing code; output writer redirected only)',
               'pipeline_output': generated, 'results': results, 'checks': checks,
               'pass_count': sum(c['passed'] for c in checks),
               'fail_count': sum(not c['passed'] for c in checks),
               'protected_input_sha256': before,
               'status': 'DONE' if all(c['passed'] for c in checks) else 'STOP_REPRODUCTION_MISMATCH',
               'scope': 'Reviewer-revision rule pipeline from source tables; not a rerun of encoder training/classification.'}
    with target.open('x') as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.write('\n')
    print(json.dumps(payload, indent=2))
    return 0 if payload['fail_count'] == 0 else 2


if __name__ == '__main__':
    raise SystemExit(main())
