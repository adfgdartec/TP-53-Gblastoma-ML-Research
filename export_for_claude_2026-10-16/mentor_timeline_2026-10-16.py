"""Extract dated git evidence; never invent dates for uncommitted code."""
from __future__ import annotations
import hashlib
import json
import re
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/mentor_revision_2026-10-16'


def git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def utc(value):
    return datetime.fromisoformat(value.replace('Z', '+00:00')).astimezone(timezone.utc).isoformat().replace('+00:00', 'Z')


def first_definition(path, pattern, token):
    commands = [ ['git', 'log', '--reverse', '--format=%H', '-G', pattern, '--', path],
                 ['git', 'log', '--diff-filter=A', '--follow', '--format=%H %aI', '--', path],
                 ['git', 'log', '--reverse', '--format=%H %aI', '-S', token, '--', path]]
    commits = git(*commands[0][1:]).splitlines()
    for commit in commits:
        blob = git('show', f'{commit}:{path}')
        lines = blob.splitlines()
        hits = [i for i, line in enumerate(lines) if re.search(pattern, line)]
        if hits:
            indices = sorted({j for i in hits for j in range(max(0, i-2), min(len(lines), i+5))})
            return {'commit': commit, 'author_date_utc': utc(git('show', '-s', '--format=%aI', commit).strip()),
                    'path': path, 'verbatim_lines': [{'line': i+1, 'text': lines[i]} for i in indices],
                    'commands': [shlex.join(c) for c in commands],
                    'supporting_command_outputs': [git(*c[1:]) for c in commands]}
    current = ROOT / path
    lines = current.read_text().splitlines() if current.is_file() else []
    hits = [i for i, line in enumerate(lines) if re.search(pattern, line)]
    indices = sorted({j for i in hits for j in range(max(0, i-2), min(len(lines), i+5))})
    return {'commit': 'NOT_COMPUTED', 'author_date_utc': 'NOT_COMPUTED', 'path': path,
            'reason': f'No matching definition in reachable git history for {path}; current file is ' + ('untracked.' if not git('ls-files', '--', path).strip() else 'tracked but historical match was not found.'),
            'verbatim_lines': [{'line': i+1, 'text': lines[i]} for i in indices],
            'working_tree_sha256': hashlib.sha256(current.read_bytes()).hexdigest() if current.is_file() else None,
            'commands': [shlex.join(c) for c in commands],
            'supporting_command_outputs': [git(*c[1:]) for c in commands]}


def timestamps(payload, prefix=''):
    result = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = prefix + '.' + key if prefix else key
            if key in ('generated_utc', 'generated_at_utc', 'created_at_utc', 'completed_at_utc') and isinstance(value, str):
                try:
                    result[name] = utc(value)
                except (ValueError, TypeError):
                    pass
            elif key in ('provenance', 'metadata'):
                result.update(timestamps(value, name))
    return result


def artifact(path):
    absolute = ROOT / path
    if not absolute.is_file():
        return None
    payload = json.loads(absolute.read_text())
    commands = [ ['git', 'log', '--reverse', '--diff-filter=A', '--format=%H', '--', path],
                 ['git', 'log', '--diff-filter=A', '--follow', '--format=%H %aI', '--', path]]
    commits = git(*commands[0][1:]).splitlines()
    added = commits[0] if commits else None
    generated = timestamps(payload)
    added_date = utc(git('show', '-s', '--format=%aI', added).strip()) if added else None
    mtime = datetime.fromtimestamp(absolute.stat().st_mtime, timezone.utc).isoformat().replace('+00:00', 'Z')
    # Prefer an actual output-generation field for result timing. Commit time
    # only establishes that the artifact had entered the local repository.
    date = min(generated.values()) if generated else added_date or mtime
    return {'path': path, 'mtime_utc': mtime, 'generated_utc_fields': generated,
            'first_added_commit': added or 'NOT_COMPUTED', 'first_added_author_date_utc': added_date or 'NOT_COMPUTED',
            'first_result_date_utc': date,
            'date_basis': 'generated_utc field' if generated else 'first-add commit author date' if added_date else 'filesystem mtime only; no verifiable historical date',
            'sha256': hashlib.sha256(absolute.read_bytes()).hexdigest(),
            'commands': [shlex.join(c) for c in commands]}


def main():
    engine = 'scripts/run_pi_revision_analyses.py'
    reviewer = 'scripts/run_reviewer_revision.py'
    audit = 'reports/cpu-run/audit/'
    specs = [
       ('R1 default', 'scripts/build_protein_evidence.py', 'Most recurrent|most recurrent', 'most recurrent', [audit+'variant_selection_sensitivity.json', audit+'panel_v2_rebuild.json']),
       ('AlphaMissense threshold', 'config/validator_alphamissense.yaml', r'0\.564', '0.564', [audit+'confirmation_base_rate.json', audit+'confirmation_base_rate_v2.json', audit+'variant_selection_sensitivity.json']),
       ('gate genes and expected outcomes', 'gate.py', r'"TP53": Outcome|"IDH1": Outcome|"EGFR": Outcome|"RPRM": Outcome', 'EXPECTED', ['reports/stage34/combined_full_candidate_run.json']),
       *[(f'R{i}', engine, token, token, [audit+'variant_selection_sensitivity.json', audit+'threshold_rule_sweep.json']) for i, token in [(2, 'R2_highest_pathogenicity'), (3, 'R3_lowest_pathogenicity'), (4, 'R4_lowest_integer_position'), (5, 'R5_any_variant_passes'), (6, 'R6_all_variants_pass')]],
       ('threshold sweep', engine, r'np.arange\(0.20, 0.901, 0.05\)', '0.901', [audit+'threshold_rule_sweep.json']),
       ('cross-cancer LUAD/SKCM', engine, 'luad_tcga|skcm_tcga', 'luad_tcga', [audit+'cross_disease_multiverse.json', audit+'cross_disease_controlled.json', audit+'reviewer_revision_2026-09-30.json']),
       ('frozen 1082 list', reviewer, r'len\(candidates\) == 1082', '1082', [audit+'reviewer_revision_2026-09-30.json']),
       ('common 961 universe', reviewer, r'common = set.intersection', 'common = set.intersection', [audit+'reviewer_revision_2026-09-30.json', audit+'part_a_key_numbers_2026-10-01.json']),
       ('size control 120 genes', 'scripts/run_size_controlled_classification.py', r'COMMON_N = 120', '120', [audit+'size_controlled_classification.json']),
       ('size-control null pool', 'scripts/run_size_controlled_classification.py', r'common_null|eligible_universe|common_null_pool', 'common_null', [audit+'size_controlled_classification.json']),
       ('held-out instability model', engine, r'train_test_split|SEED = 1729', '1729', [audit+'vrs_metric.json'])]
    rows = []
    for item, path, pattern, token, outputs in specs:
        definition = first_definition(path, pattern, token)
        candidates = [v for p in outputs if (v := artifact(p)) is not None]
        first = min(candidates, key=lambda x: x['first_result_date_utc']) if candidates else {'path': 'NOT_COMPUTED', 'first_result_date_utc': 'NOT_COMPUTED', 'reason': 'No result artifact in listed search paths.'}
        if definition['commit'] == 'NOT_COMPUTED':
            order = 'NOT_COMPUTED'
        elif definition['commit'] == first.get('first_added_commit'):
            order = 'SAME_COMMIT'
        elif first['first_result_date_utc'] == 'NOT_COMPUTED':
            order = 'NOT_COMPUTED'
        else:
            order = 'BEFORE' if definition['author_date_utc'] < first['first_result_date_utc'] else 'AFTER'
        # Keep a separate earliest textual mention: this cannot be substituted
        # for the date when executable rule-engine code was defined.
        token_command = ['git', 'log', '--reverse', '--format=%H %aI', '-S', token, '--', '.', ':!examples', ':!checkpoint_backups']
        mention = {'command': shlex.join(token_command), 'output': git(*token_command[1:])}
        rows.append({'item': item, 'definition': definition, 'first_result': first,
                     'result_candidates_examined': candidates, 'order': order, 'earliest_textual_mention_search': mention})
    r1 = rows[0]['first_result']
    comparisons = {}
    for name in ('R2', 'R3', 'R4'):
        row = next(r for r in rows if r['item'] == name)
        comparisons[name] = {}
        for label, result in [('first_R1_confirmed_set', r1), ('own_first_count_artifact', row['first_result'])]:
            if row['definition']['commit'] == 'NOT_COMPUTED':
                comparisons[name][label] = {'comparison': 'NOT_COMPUTED', 'reason': row['definition']['reason']}
            else:
                comparisons[name][label] = {'comparison': 'SAME_COMMIT' if row['definition']['commit'] == result['first_added_commit'] else 'BEFORE' if row['definition']['author_date_utc'] < result['first_result_date_utc'] else 'AFTER'}
    registration_matches = []
    files = set(ROOT.glob('README*')) | set((ROOT/'docs').rglob('*'))
    files |= {p for p in ROOT.rglob('*') if p.is_file() and any(word in p.name.lower() for word in ('protocol', 'prereg', 'plan', 'readme')) and not any(s in p.parts for s in ('examples', 'checkpoint_backups', '.git', '.venv-cellfm', '.venv-scgpt', 'mentor_revision_2026-10-16'))}
    for path in sorted(files):
        if not path.is_file() or path.suffix.lower() not in ('.md', '.txt', '.yaml', '.json', '.eml', '.msg') or path.stat().st_size > 2_000_000:
            continue
        for i, line in enumerate(path.read_text(errors='replace').splitlines()):
            if re.search(r'osf\.io|aspredicted|external.registration|pre.?regist|registration ID', line, re.I):
                registration_matches.append({'path': str(path.relative_to(ROOT)), 'line': i+1, 'text': line})
    payload = {'status': 'NOT_COMPUTED' if any(r['order'] == 'NOT_COMPUTED' for r in rows) else 'DONE',
       'wording_decision': 'prespecified', 'history_scope': 'all commits reachable from HEAD; no remotes fetched',
       'rows': rows, 'R2_R3_R4_timestamp_comparisons': comparisons,
       'external_registration': 'NONE_FOUND', 'registration_search_matches': registration_matches,
       'registration_search_scope': 'Repository README, docs, and files named protocol/prereg/plan/README. No external account or private email searched.',
       'date_limits': 'Author dates and filesystem mtimes are not independent registration records. UNTRACKED definitions have no definition commit or author date. Working-tree code has been hashed, not backdated.',
       'first_result_search_limit': 'First among the explicit result_candidates_examined for each item. Deleted historical result artifacts are not exhaustively reconstructed. First textual-mention git searches are retained separately.'}
    with (OUT/'prespecification_timeline_2026-10-16.json').open('x') as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write('\n')
    lines = ['# Prespecification timeline', '', 'EXTERNAL_REGISTRATION: NONE_FOUND', '',
       'The author-selected wording is prespecified. Missing definition commits are reported as NOT_COMPUTED. The result dates use the basis recorded in the JSON. No historical date is assigned to untracked code.', '',
       '| item | defined in commit | defined date UTC | first result artifact | first result date UTC | order |',
       '|---|---|---|---|---|---|']
    for row in rows:
        definition, result = row['definition'], row['first_result']
        lines.append(f"| {row['item']} | {definition['commit']} | {definition['author_date_utc']} | {result['path']} | {result['first_result_date_utc']} | {row['order']} |")
    lines += ['', 'R2, R3, and R4 timestamp comparisons are NOT_COMPUTED where the executable definition is absent from committed history. Earlier artifact and prose mentions are recorded separately in the JSON. They do not establish when the rule engine was specified.', '',
              'The earliest result search is limited to the explicit candidate paths in the JSON. A full proof of first appearance across deleted historical result files is NOT_COMPUTED.', '']
    with (OUT/'PRESPECIFICATION_TIMELINE_2026-10-16.md').open('x') as f:
        f.write('\n'.join(lines))
    print('timeline written', flush=True)


if __name__ == '__main__':
    main()
