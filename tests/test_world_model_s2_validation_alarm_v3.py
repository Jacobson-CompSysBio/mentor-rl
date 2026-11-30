"""Validation-only alarm selection, unchanged scoring, and paired warnings."""
from copy import deepcopy
import hashlib
import json

import pytest

from runtime.world_model import s2_validation_alarm_v3 as alarm
from runtime.world_model.s2_case_specs_v2 import fingerprint
from runtime.world_model.s2_production_adapter import evaluation_target, tools_sha256
from scripts import build_world_model_s2_validation_alarm as builder
from scripts.build_world_model_s2_generation_bundle import _tool_fixture
from scripts.evaluate_world_model_s2 import score_s2_record
from scripts.freeze_world_model_s2_baseline import artifact


@pytest.fixture(scope='module')
def validation_row():
    # Only the authorized validation source is opened; no test/evaluator files.
    with (builder.CORPUS / 'validation.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if sum('tool_call' in m for m in row['messages']) == 1:
                assert row['metadata']['split'] == 'validation'
                return row
    raise AssertionError('validation source has no one-call fixture')


def _example(source, row_id=None, cohort='protected'):
    row = deepcopy(source)
    if row_id is not None:
        row['row_id'] = row_id
    question = {'row_id': row['row_id'], 'messages': row['messages'][:3], 'tools': row['tools'],
                'metadata': {k: row['metadata'][k] for k in
                             ('schema_version', 'tool_contract_version', 'question_family', 'split')}}
    answer = {'row_id': row['row_id'], 'scoring_metadata': {
        'catalog_case_id': row['metadata']['catalog_case_id'], 'original_cohort': cohort},
              'target': evaluation_target(row)}
    prediction = {'row_id': row['row_id'], 'generated_messages': row['messages'][3:],
                  'generations': [], 'stop_reason': 'final', 'trajectory_error': None,
                  'tool_call_count': 1, 'executed_tool_call_count': 1, 'network_used_false': True}
    return question, answer, prediction


def _route(question):
    return {'contract_version': question['metadata']['tool_contract_version'],
            'system_prompt_sha256': hashlib.sha256(question['messages'][0]['content'].encode()).hexdigest(),
            'tools_sha256': tools_sha256(question['tools'])}


def _panel(root, source):
    root.mkdir()
    question, answer, _ = _example(source)
    fixture = _tool_fixture(answer, question)
    for name, row in (('questions.jsonl', question), ('answers.jsonl', answer), ('tool_fixtures.jsonl', fixture)):
        (root / name).write_bytes(alarm.wire(row))
    manifest = {'schema_version': alarm.PANEL_SCHEMA, 'split': 'validation', 'rows': 1,
                'generation_settings': alarm.SETTINGS, 'row_ids_sha256': alarm.stable_sha256([question['row_id']]),
                'contract_routes': {question['metadata']['question_family']: _route(question)},
                'files': {p.name: artifact(p) for p in sorted(root.iterdir())}}
    _seal(root, manifest)
    return root


def _seal(root, manifest):
    manifest['files'] = {name: artifact(root / name) for name in manifest['files']}
    manifest['panel_id'] = alarm.stable_sha256({k: v for k, v in manifest.items() if k != 'panel_id'})
    (root / 'manifest.json').write_bytes(alarm.wire(manifest))


def test_score_matches_unchanged_gate_and_ignores_reasoning_and_summary(validation_row):
    question, answer, prediction = _example(validation_row)
    for message in prediction['generated_messages']:
        if message['role'] == 'assistant':
            message['thinking'] = 'Independent generated reasoning, never the reference.'
    prediction['generated_messages'][-1]['content']['summary'] = 'A different free-text summary.'
    score = alarm.score_panel([question], {question['row_id']: answer}, [prediction])
    original = score_s2_record(question['metadata'], answer, prediction)
    assert original['structured_accuracy'] is True
    assert all(score['records'][0][key] == value for key, value in original.items())
    assert score['groups']['cohort/protected']['structured_accuracy_rate'] == 1
    assert not any(score['groups']['overall']['failure_counts'].values())


@pytest.mark.parametrize('kind', ['missing_call', 'extra_call', 'wrong_call_or_arguments',
    'invalid_assistant_json_or_format', 'tool_call_length_limit', 'generation_or_context_limit',
    'wrong_result', 'wrong_status', 'wrong_provenance', 'wrong_continuation', 'wrong_blocker'])
def test_failure_categories_preserve_gate_failure(validation_row, kind):
    question, answer, prediction = _example(validation_row)
    messages = prediction['generated_messages']
    if kind == 'missing_call':
        prediction['generated_messages'] = messages[-1:]
        prediction['tool_call_count'] = prediction['executed_tool_call_count'] = 0
    elif kind == 'extra_call':
        prediction['generated_messages'] = messages[:-1] + deepcopy(messages[:2]) + messages[-1:]
        prediction['tool_call_count'] = prediction['executed_tool_call_count'] = 2
    elif kind == 'wrong_call_or_arguments':
        messages[0]['tool_call']['arguments']['unexpected_argument'] = True
    elif kind in ('invalid_assistant_json_or_format', 'generation_or_context_limit'):
        prediction['generated_messages'] = messages[:-1]
        prediction['stop_reason'] = 'parse_error' if kind == 'invalid_assistant_json_or_format' else 'generation_limit'
        prediction['trajectory_error'] = 'invalid_json' if kind == 'invalid_assistant_json_or_format' else 'terminal_answer_not_generated'
        prediction['generations'] = [{'raw_generation': '{"status":'}]
    elif kind == 'tool_call_length_limit':
        prediction['generated_messages'] = messages[:1]
        prediction.update(stop_reason='tool_call_token_limit', trajectory_error='max_tool_call_tokens_exceeded',
                          executed_tool_call_count=0)
    else:
        final = messages[-1]['content']
        if kind == 'wrong_result': final['result']['unexpected_result'] = True
        elif kind == 'wrong_status': final['status'] = 'wrong-status'
        elif kind == 'wrong_provenance': final['provenance'] = {'registry': [], 'graph': []}
        elif kind == 'wrong_continuation': final['continuation_decision'] = 'defer'
        else: final['blocked_reason'] = 'Unwarranted blocker.'
    score = alarm.score_panel([question], {question['row_id']: answer}, [prediction])
    assert score['records'][0]['structured_accuracy'] is False
    assert kind in score['records'][0]['failure_kinds']
    assert score['groups']['overall']['failure_counts'][kind] == 1


def test_paired_regression_uses_each_cohorts_best_checkpoint(validation_row):
    examples = [_example(validation_row, f'row-{i}', 'protected' if i < 4 else 'editable') for i in range(8)]
    questions, answers = [q for q, _, _ in examples], {a['row_id']: a for _, a, _ in examples}

    def report(step, correct):
        predictions = [deepcopy(p) for _, _, p in examples]
        for index, prediction in enumerate(predictions):
            if index not in correct:
                prediction['generated_messages'][-1]['content']['result']['wrong'] = True
        return {'step': step, **alarm.score_panel(questions, answers, predictions)}

    first, second, current = report(200, range(4)), report(400, range(4, 8)), report(600, [])
    alerts = alarm.regression_alerts(current, [first, second])
    cohorts = {a['group']: a for a in alerts if a.get('group', '').startswith('cohort/')}
    assert cohorts['cohort/protected']['reference_step'] == 200
    assert cohorts['cohort/editable']['reference_step'] == 400
    assert all(a['drop'] == 1 and a['paired_se'] == 0 for a in cohorts.values())
    assert alarm.regression_alerts(report(800, range(8)), [first, second]) == []
    wrong_panel = deepcopy(current)
    wrong_panel['records'][0]['row_id'] = 'foreign-row'
    with pytest.raises(ValueError, match='panel differs'):
        alarm.regression_alerts(wrong_panel, [first])


def test_public_loading_never_reads_answers(validation_row, tmp_path):
    root = _panel(tmp_path / 'panel', validation_row)
    (root / 'answers.jsonl').unlink()
    _, questions, fixtures = alarm.load_panel(root)
    assert len(questions) == len(fixtures) == 1
    assert all('thinking' not in message for message in questions[0]['messages'])
    assert set(fixtures[questions[0]['row_id']]) == {'schema_version', 'row_id', 'steps'}


@pytest.mark.parametrize('mutation', ['metadata', 'split', 'schema', 'tools', 'system', 'assistant', 'fixture_id', 'call_limit'])
def test_resealed_unsafe_public_panel_is_rejected(validation_row, tmp_path, mutation):
    root = _panel(tmp_path / 'panel', validation_row)
    name = 'tool_fixtures.jsonl' if mutation in ('fixture_id', 'call_limit') else 'questions.jsonl'
    row = json.loads((root / name).read_bytes())
    if mutation == 'metadata': row['metadata']['reference_thinking'] = 'PRIVATE'
    elif mutation == 'split': row['metadata']['split'] = 'test'
    elif mutation == 'schema': row['metadata']['schema_version'] = 'wrong'
    elif mutation == 'tools': row['tools'][0]['function']['description'] += ' changed'
    elif mutation == 'system': row['messages'][0]['content'] += ' changed'
    elif mutation == 'assistant': row['messages'].append({'role': 'assistant', 'thinking': 'PRIVATE', 'content': {}})
    elif mutation == 'fixture_id': row['row_id'] = 'foreign-row'
    else: row['steps'] *= 5
    (root / name).write_bytes(alarm.wire(row))
    _seal(root, json.loads((root / 'manifest.json').read_bytes()))
    with pytest.raises(ValueError):
        alarm.load_panel(root)


def test_panel_hash_and_order_are_strict(validation_row, tmp_path):
    root = _panel(tmp_path / 'panel', validation_row)
    with (root / 'questions.jsonl').open('ab') as stream:
        stream.write(b' ')
    with pytest.raises(ValueError, match='identity changed'):
        alarm.load_panel(root)
    question, answer, prediction = _example(validation_row)
    with pytest.raises(ValueError, match='complete ordered panel'):
        alarm.score_panel([question], {question['row_id']: answer}, [])


def test_test_and_sealed_paths_are_rejected_without_opening_them(tmp_path):
    paths = [tmp_path / 'test.jsonl', alarm.ROOT / 'data/world_model_v4/eval/never-open.json']
    link = tmp_path / 'validation.jsonl'
    link.symlink_to(tmp_path / 'test.jsonl')
    for path in [*paths, link]:
        with pytest.raises(ValueError, match='test or sealed'):
            alarm.safe_path(path)


def test_builder_selects_deterministically_and_never_copies_reference_thinking(validation_row, tmp_path, monkeypatch):
    corpus = tmp_path / 'corpus'
    corpus.mkdir()
    family = validation_row['metadata']['question_family']
    case_ids = [family + '.1', family + '.2']
    baseline = {'cases': [{'case_id': c, 'disposition': d} for c, d in zip(case_ids, ('protected', 'editable'))]}
    (tmp_path / 'baseline.json').write_bytes(alarm.wire(baseline))
    rows = []
    for case in case_ids:
        for index in range(64):
            row = deepcopy(validation_row)
            row['row_id'] = f'{case}-validation-{index}'
            row['metadata']['catalog_case_id'] = case
            for message in row['messages'][3:]:
                if message['role'] == 'assistant': message['thinking'] = 'PRIVATE_REFERENCE_THINKING_SENTINEL'
            if case == case_ids[0] and index == 0:
                row['messages'] = row['messages'][:3] + row['messages'][3:5] * 6 + row['messages'][-1:]
            rows.append(row)
    (corpus / 'validation.jsonl').write_bytes(b''.join(alarm.wire(row) for row in rows))
    question, _, _ = _example(validation_row)
    manifest = {'baseline': {'path': 'baseline.json', 'sha256': alarm.sha256_file(tmp_path / 'baseline.json')},
                'files': {'validation.jsonl': artifact(corpus / 'validation.jsonl'), 'train.jsonl': {'sha256': 'a' * 64}},
                'contract_routes': {family: _route(question)}, 'tokenizer': {'path': 'synthetic-tokenizer'}}
    manifest['build_id'] = fingerprint(manifest)
    (corpus / 'manifest.json').write_bytes(alarm.wire(manifest))
    reference = {'generation': alarm.SETTINGS, 'model': {'model_identity_sha256': 'b' * 64},
                 'methods': [{'method_id': 'method', 'tokenizer_manifest_sha256': 'c' * 64,
                              'tokenizer_artifacts_sha256': 'd' * 64}]}
    (tmp_path / 'reference.json').write_bytes(alarm.wire(reference))
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    monkeypatch.setattr(builder, 'CORPUS', corpus)
    monkeypatch.setattr(builder, 'CORPUS_BUILD_ID', manifest['build_id'])
    monkeypatch.setattr(builder, 'REFERENCE', tmp_path / 'reference.json')

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert 'PRIVATE_REFERENCE_THINKING_SENTINEL' not in json.dumps(messages)
            return '<|start|>assistant'

        def __call__(self, prompt, **kwargs):
            return {'input_ids': [1, 2]}

    monkeypatch.setattr(builder, 'load_tokenizer', lambda _: Tokenizer())
    first, second = tmp_path / 'first-panel', tmp_path / 'second-panel'
    one, two = builder.build(first), builder.build(second)
    assert one == two
    assert one['rows'] == one['types'] == 2
    assert one['cohort_counts'] == {'protected': 1, 'editable': 1}
    assert one['excluded_inadmissible_rows'] == [{'case_id': case_ids[0], 'reason': 'tool_count_limit', 'rows': 1}]
    expected = []
    for case in case_ids:
        eligible = [row for row in rows if row['metadata']['catalog_case_id'] == case
                    and sum('tool_call' in m for m in row['messages']) <= 4]
        expected.append(min(eligible, key=lambda row: alarm.stable_sha256([alarm.SETTINGS['seed'], row['row_id']])))
    expected.sort(key=lambda row: alarm.stable_sha256([alarm.SETTINGS['seed'], row['row_id']]))
    loaded, questions, fixtures = alarm.load_panel(first)
    assert [q['row_id'] for q in questions] == [row['row_id'] for row in expected]
    for name in ('questions.jsonl', 'answers.jsonl', 'tool_fixtures.jsonl', 'manifest.json'):
        assert (first / name).read_bytes() == (second / name).read_bytes()
        assert b'PRIVATE_REFERENCE_THINKING_SENTINEL' not in (first / name).read_bytes()
    for question, row in zip(questions, expected):
        assert question['messages'] == row['messages'][:3]
    changed = deepcopy(manifest)
    changed['files']['validation.jsonl']['sha256'] = 'f' * 64
    (corpus / 'manifest.json').write_bytes(alarm.wire(changed))
    with pytest.raises(ValueError, match='v3 corpus changed'):
        builder.build(tmp_path / 'invalid-panel')
    (corpus / 'validation.jsonl').write_bytes(b''.join(alarm.wire(row) for row in rows[:-1]))
    changed['files']['validation.jsonl'] = artifact(corpus / 'validation.jsonl')
    changed['build_id'] = fingerprint({k: v for k, v in changed.items() if k != 'build_id'})
    (corpus / 'manifest.json').write_bytes(alarm.wire(changed))
    monkeypatch.setattr(builder, 'CORPUS_BUILD_ID', changed['build_id'])
    with pytest.raises(ValueError, match='validation coverage/source changed'):
        builder.build(tmp_path / 'incomplete-source-panel')
