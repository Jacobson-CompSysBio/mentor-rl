"""Regress S4's training route, family gate and private band scoring."""

import json
from pathlib import Path
import subprocess

import pytest

from runtime.world_model.s4.evaluation import tiered_gate
from scripts.world_model_s0_zero3 import load_matrix, select_arm
from scripts.world_model_comparison_eval import load_panel

ROOT = Path(__file__).resolve().parents[1]


def settings():
    return json.loads((ROOT / 'config/world_model_s4_generation.json').read_text())['gate']


def scored_panel():
    rows, answers = [], {}
    for family in settings()['family_floors']:
        for index in range(100):
            key = f'{family}-{index}'
            rows.append({'row_id': key, 'question_family': family, 'valid_trajectory': True,
                         'exact_tool_calls': True, 'structured_accuracy': True})
            case = f'{family}.2'
            answers[key] = {'scoring_metadata': {'catalog_case_id': case,
                                                'stratum': 'just_beyond' if case in settings()['banded_types'] else 'all'}}
    return rows, answers


def test_s4_retains_the_s3_full_training_recipe():
    matrix, baseline = load_matrix(ROOT / 'config/world_model_s4_model_comparison.json')
    parent, _ = load_matrix(ROOT / matrix['previous_training_recipe']['path'])
    arm = select_arm(matrix, 'oss120b-s4-full')
    settings = dict(matrix['shared_settings'])
    assert settings.pop('activation_checkpointing_overrides') == {
        'gpt_oss_120b': 'reentrant_with_consistent_routing_v3'}
    assert settings == {k: v for k, v in parent['shared_settings'].items()
                        if k != 'activation_checkpointing_overrides'}
    assert matrix['parent_stage'] == 's3'
    assert arm['mode'] == 'full' and arm['lora'] is None
    assert arm['parent_method_id'] == 'oss120b-s3-full'
    assert baseline['corpus']['train_rows'] > 0


def test_s4_batch_experiment_preserves_the_corpus_and_reference_recipe():
    matrix, baseline = load_matrix(ROOT / 'config/world_model_s4_b1882_model_comparison.json')
    reference, expected = load_matrix(ROOT / matrix['batch_size_experiment']['path'])
    assert baseline == expected
    assert matrix['shared_settings']['global_batch_size'] == 1882
    assert select_arm(matrix, 'oss120b-s4-full')['proposed_topology']['dp'] == 1882


@pytest.mark.parametrize('change', ['learning_rate', 'epochs', 'tp', 'accumulation', 'unmarked', 'reference_hash'])
def test_s4_batch_experiment_rejects_unrelated_or_unpinned_changes(tmp_path, change):
    matrix = json.loads((ROOT / 'config/world_model_s4_b1882_model_comparison.json').read_text())
    arm = matrix['arms'][0]
    if change == 'learning_rate':
        arm['learning_rate'] *= 2
    elif change == 'epochs':
        matrix['shared_settings']['num_train_epochs'] = 2
    elif change == 'tp':
        arm['proposed_topology']['tp'] = 4
    elif change == 'accumulation':
        arm['proposed_topology'].update(dp=941, gradient_accumulation_steps=2)
    elif change == 'unmarked':
        matrix.pop('batch_size_experiment')
    else:
        matrix['batch_size_experiment']['sha256'] = '0' * 64
    path = tmp_path / 'experiment.json'
    path.write_text(json.dumps(matrix))
    with pytest.raises(ValueError):
        load_matrix(path)


def test_shared_evaluation_launcher_accepts_s4_and_retention_panels():
    launcher = (ROOT / 'world_model_comparison_validation_eval.slurm').read_text()
    guard = launcher.split('case "${stage}:${evaluated_stage}:${split}" in\n', 1)[1].split('\nesac', 1)[0]
    script = 'stage="$1"; evaluated_stage="$2"; split="$3"\ncase "${stage}:${evaluated_stage}:${split}" in\n' + guard + '\nesac\n'
    for stage, evaluated, split, expected in (
        ('s4', 's4', 'validation', 0), ('s4', 's4', 'test', 0),
        ('s4', 's0', 'test', 0), ('s4', 's3', 'test', 0),
        ('s5', 's4', 'validation', 2), ('s4', 's5', 'test', 2),
        ('s4', 's4', 'train', 2),
    ):
        result = subprocess.run(['bash', '-c', script, 'evaluation-stage-guard', stage, evaluated, split],
                                text=True, capture_output=True)
        assert result.returncode == expected, result.stderr


def test_s4_validation_has_private_strata_and_no_test_access(monkeypatch):
    matrix, _ = load_matrix(ROOT / 'config/world_model_s4_model_comparison.json')
    original = Path.open

    def train_validation_only(path, *args, **kwargs):
        if 's4_v1/evaluation' in str(path):
            raise AssertionError('Validation attempted to read sealed test bodies')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', train_validation_only)
    panel = load_panel(matrix, 's4', 'validation')
    assert set(panel.questions) == set(panel.answers) == set(panel.fixtures)
    assert all('stratum' in answer['scoring_metadata'] for answer in panel.answers.values())
    assert all('stratum' not in question['metadata'] for question in panel.questions.values())


def test_s4_gate_checks_each_family_at_its_inclusive_floor():
    rows, answers = scored_panel()
    policy = settings()
    for family, floor in policy['family_floors'].items():
        sample = [row for row in rows if row['question_family'] == family]
        for row in sample[int(floor * 100):]:
            row['structured_accuracy'] = False
    assert tiered_gate(rows, answers, policy)['passed']
    rows[0]['structured_accuracy'] = False
    gate = tiered_gate(rows, answers, policy)
    assert not gate['passed'] and not gate['checks']['S4.1']


def test_s4_gate_detects_near_cutoff_failure_despite_passing_family_average():
    rows, answers = scored_panel()
    near = [row for row in rows if row['question_family'] in {'S4.3', 'S4.4', 'S4.5'}]
    for row in near:
        answers[row['row_id']]['scoring_metadata']['stratum'] = 'far_beyond'
    for row in near[:5]:
        answers[row['row_id']]['scoring_metadata']['stratum'] = 'just_beyond'
        row['structured_accuracy'] = False
    gate = tiered_gate(rows, answers, settings())
    assert gate['checks']['S4.3']
    assert not gate['checks']['just_beyond'] and not gate['passed']


def test_s4_gate_requires_all_families():
    rows, answers = scored_panel()
    assert not tiered_gate([row for row in rows if row['question_family'] != 'S4.7'], answers, settings())['passed']


def test_s4_gold_validation_runs_through_the_shared_scorer(monkeypatch):
    from scripts import world_model_comparison_eval as evaluation
    matrix, _ = load_matrix(ROOT / 'config/world_model_s4_model_comparison.json')
    panel = load_panel(matrix, 's4', 'validation')
    predictions = {}
    for key, answer in panel.answers.items():
        target = answer['target']
        messages = []
        for call, response in zip(target['expected_tool_calls'], target['expected_tool_responses'], strict=True):
            messages.extend([{'role': 'assistant', 'thinking': 'Follow the requested query.', 'tool_call': call},
                             {'role': 'tool', 'name': response['name'], 'content': response['content']}])
        final = {field: target[field] for field in ('status', 'provenance', 'result', 'continuation_decision')}
        final['blocked_reason'] = 'The requested rank is unavailable.' if target['blocked_reason_required'] else None
        final['summary'] = 'An alternative summary of the same supported answer.'
        messages.append({'role': 'assistant', 'thinking': 'Use the observed result.', 'content': final})
        calls = len(target['expected_tool_calls'])
        predictions[key] = {'row_id': key, 'generated_messages': messages, 'generations': [],
                            'stop_reason': 'final', 'trajectory_error': None, 'tool_call_count': calls,
                            'executed_tool_call_count': calls, 'network_used_false': True}
    export = {'stage': 's4', 'method_id': 'oss120b-s4-full', 'run_id': 'synthetic-gate-control',
              'tokenizer_hashes': {'tokenizer.json': 'a' * 64},
              'model_identity': {'config_sha256': 'b' * 64, 'index_sha256': 'c' * 64}}
    monkeypatch.setattr(evaluation, '_export_identity', lambda path: (export, 'd' * 64, True))
    report, metrics = evaluation.score_panel(panel, predictions, export_dir=Path('unused-control'))
    assert len(report['records']) == len(panel.questions)
    assert metrics['gate']['passed'] and metrics['gate']['profile'] == 's4_tiered_v1'
    assert metrics['gate']['just_beyond_rows'] > 0
    assert metrics['overall']['structured_accuracy_rate'] == 1
