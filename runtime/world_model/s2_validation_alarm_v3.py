"""Validation-only panel identities, unchanged S2 scoring, and regression warnings."""
from collections import Counter, defaultdict
import hashlib
import json
import math
import os
from pathlib import Path

from scripts.evaluate_world_model_s2 import score_s2_record, _summary, stable_sha256, sha256_file
from scripts.run_world_model_s2_exact_generation import _validate_fixture, _validate_prediction
from .s2_production_adapter import tools_sha256, SCHEMA_VERSION

ROOT = Path(__file__).resolve().parents[2]
PANEL_SCHEMA = 'mentor-rl-s2-validation-alarm-panel-v1'
SETTINGS = dict(max_new_tokens=4096, max_total_tokens=8192, max_tool_call_tokens=1024,
    max_final_prompt_tokens=8191, maximum_tool_calls=4, do_sample=False,
    enable_thinking=True, reasoning_effort='low', history_policy='retain_current_turn',
    seed=900913, local_files_only=True)
FAILURE_KINDS = ('missing_call', 'extra_call', 'wrong_call_or_arguments', 'tool_call_length_limit',
    'invalid_assistant_json_or_format', 'generation_or_context_limit', 'wrong_status', 'wrong_result',
    'wrong_continuation', 'wrong_provenance', 'wrong_blocker')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_path(path):
    path = Path(path).absolute()
    sealed = ROOT / 'data/world_model_v4/eval'
    require(not any(p.is_relative_to(sealed) or p.name == 'test.jsonl'
                    for p in (path, path.resolve())), 'alarm cannot access test or sealed evaluator data')
    return path.resolve()


def wire(value):
    return (json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def read_json(path):
    return json.loads(safe_path(path).read_bytes())


def atomic_json(path, value):
    path = safe_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    temporary.write_bytes(wire(value))
    temporary.chmod(0o600)
    temporary.replace(path)


def write_rows(path, rows):
    path = safe_path(path)
    temporary = path.with_name(path.name + f'.tmp-{os.getpid()}')
    temporary.write_bytes(b''.join(wire(row) for row in rows))
    temporary.chmod(0o600)
    temporary.replace(path)


def panel_file(root, manifest, name):
    path = safe_path(root / name)
    require(path.parent == root and sha256_file(path) == manifest['files'][name]['sha256'],
            'panel file identity changed: ' + name)
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    require(len(rows) == manifest['rows'], 'panel row count differs')
    return rows


def load_panel(root):
    """Workers read prompts and isolated tool fixtures, never target answers."""
    root = safe_path(root)
    manifest = read_json(root / 'manifest.json')
    require(manifest['schema_version'] == PANEL_SCHEMA and manifest['split'] == 'validation'
            and manifest['generation_settings'] == SETTINGS
            and set(manifest['files']) == {'questions.jsonl', 'tool_fixtures.jsonl', 'answers.jsonl'}
            and manifest['panel_id'] == stable_sha256({k: v for k, v in manifest.items() if k != 'panel_id'}),
            'validation panel contract changed')
    questions = panel_file(root, manifest, 'questions.jsonl')
    fixtures = panel_file(root, manifest, 'tool_fixtures.jsonl')
    ids = [row['row_id'] for row in questions]
    require(len(set(ids)) == len(ids) and ids == [f['row_id'] for f in fixtures]
            and stable_sha256(ids) == manifest['row_ids_sha256'], 'panel identities differ')
    for row, fixture in zip(questions, fixtures, strict=True):
        require(set(row) == {'row_id', 'messages', 'tools', 'metadata'}
                and [m['role'] for m in row['messages']] == ['system', 'harness', 'user']
                and all(set(m) == {'role', 'content'} and isinstance(m['content'], str) for m in row['messages'])
                and set(row['metadata']) == {'schema_version', 'tool_contract_version', 'question_family', 'split'}
                and row['metadata']['split'] == 'validation'
                and row['metadata']['schema_version'] == SCHEMA_VERSION, 'unsafe public validation prompt')
        route = manifest['contract_routes'][row['metadata']['question_family']]
        require(row['metadata']['tool_contract_version'] == route['contract_version']
                and hashlib.sha256(row['messages'][0]['content'].encode()).hexdigest() == route['system_prompt_sha256']
                and tools_sha256(row['tools']) == route['tools_sha256'], 'validation prompt/tool route differs')
        _validate_fixture(fixture)
        require(len(fixture['steps']) <= SETTINGS['maximum_tool_calls'], 'inadmissible validation target')
    return manifest, questions, {row['row_id']: row for row in fixtures}


def load_answers(root, manifest):
    rows = panel_file(safe_path(root), manifest, 'answers.jsonl')
    require(stable_sha256([r['row_id'] for r in rows]) == manifest['row_ids_sha256'], 'answer order differs')
    return {r['row_id']: r for r in rows}


def summarize(rows):
    result = _summary(rows)
    p, n = result['structured_accuracy_rate'], len(rows)
    result['structured_accuracy_se'] = math.sqrt(p * (1 - p) / n) if n else None
    failures = Counter(reason for row in rows for reason in row['failure_kinds'])
    result['failure_counts'] = {kind: failures[kind] for kind in FAILURE_KINDS}
    return result


def score_panel(questions, answers, predictions):
    """Use the gate's unchanged row scorer; aggregate only validation records."""
    require([p['row_id'] for p in predictions] == [q['row_id'] for q in questions],
            'scoring requires complete ordered panel coverage')
    records, groups = [], defaultdict(list)
    for question, prediction in zip(questions, predictions, strict=True):
        _validate_prediction(prediction)
        answer = answers[question['row_id']]
        row = score_s2_record(question['metadata'], answer, prediction)
        row['cohort'] = answer['scoring_metadata']['original_cohort']
        calls = [m['tool_call'] for m in prediction['generated_messages'] if 'tool_call' in m]
        expected = answer['target']['expected_tool_calls']
        failures = []
        if len(calls) < len(expected): failures.append('missing_call')
        if len(calls) > len(expected): failures.append('extra_call')
        if any(a != b for a, b in zip(calls, expected)): failures.append('wrong_call_or_arguments')
        if prediction['stop_reason'] == 'tool_call_token_limit': failures.append('tool_call_length_limit')
        if prediction['stop_reason'] == 'parse_error': failures.append('invalid_assistant_json_or_format')
        if prediction['stop_reason'] in ('prompt_limit', 'generation_limit'): failures.append('generation_or_context_limit')
        for field, label in (('status_accuracy', 'wrong_status'), ('result_accuracy', 'wrong_result'),
                ('continuation_decision_accuracy', 'wrong_continuation'), ('provenance_accuracy', 'wrong_provenance'),
                ('blocked_reason_presence_accuracy', 'wrong_blocker')):
            if row['valid_trajectory'] and not row[field]: failures.append(label)
        row['failure_kinds'] = failures
        records.append(row)
        for key in ('overall', 'cohort/' + row['cohort'], 'family/' + row['question_family'], 'case/' + row['catalog_case_id']):
            groups[key].append(row)
    return {'records': records, 'groups': {key: summarize(value) for key, value in sorted(groups.items())}}


def regression_alerts(current, previous, *, minimum_drop=0.05):
    """Heuristic early warnings on paired validation rows, never a test gate."""
    require(0 < minimum_drop <= 1, 'invalid alarm drop threshold')
    alerts = []
    for group in ('overall', 'cohort/protected', 'cohort/editable'):
        if not previous:
            continue
        best = max(previous, key=lambda report: report['groups'][group]['structured_accuracy_rate'])
        old = {r['row_id']: r for r in best['records']}
        rows = [r for r in current['records'] if group == 'overall' or group == 'cohort/' + r['cohort']]
        require(rows and set(old) == {r['row_id'] for r in current['records']}, 'alarm comparison panel differs')
        differences = [int(old[r['row_id']]['structured_accuracy']) - int(r['structured_accuracy']) for r in rows]
        n = len(differences)
        drop = sum(differences) / n
        se = math.sqrt(sum((d - drop) ** 2 for d in differences) / (n * (n - 1))) if n > 1 else 1.0
        if drop >= minimum_drop and drop > 2 * se:
            alerts.append({'kind': 'structured_accuracy_regression', 'group': group,
                'reference_step': best['step'], 'drop': drop, 'paired_se': se})
    counts = current['groups']['overall']['failure_counts']
    for key in ('tool_call_length_limit', 'generation_or_context_limit'):
        if counts.get(key): alerts.append({'kind': key, 'rows': counts[key]})
    if counts.get('invalid_assistant_json_or_format', 0) >= max(3, math.ceil(len(current['records']) * .01)):
        alerts.append({'kind': 'invalid_assistant_json_or_format', 'rows': counts['invalid_assistant_json_or_format']})
    return alerts
