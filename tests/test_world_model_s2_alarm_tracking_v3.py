"""The network uploader sends ten scalar aggregates into the training run, never validation text."""
import pytest
import json
import sys
from types import SimpleNamespace
from scripts.publish_world_model_s2_validation_alarm import STEP, tracking_values, publish

FAILURES = {'missing_call': 3, 'wrong_result': 2, 'invalid_assistant_json_or_format': 1,
            'tool_call_length_limit': 1, 'generation_or_context_limit': 0}


def report(**extra):
    summary = {'structured_accuracy_rate': .75, 'structured_accuracy_se': .05, 'exact_tool_calls_rate': .9,
               'row_count': 4, 'failure_counts': FAILURES, 'unexpected_text': 'not for upload'}
    return {'step': 200, 'alerts': [{'kind': 'regression'}], 'lag_steps': 200, 'run_id': 'training-run',
            'records': [{'prompt': 'private validation text'}],
            'groups': {'overall': summary, 'cohort/protected': summary, 'cohort/editable': summary,
                       'family/S2.1': summary, 'case/S2.1.1': summary}, **extra}


def test_tracking_sends_only_the_ten_headline_metrics():
    values = tracking_values(report())
    assert values.pop(STEP) == 200
    assert len(values) == 10 and all(key.startswith('generation/') for key in values)
    assert values['generation/missing_call_rows'] == 3
    assert values['generation/length_limit_rows'] == 1
    assert values['generation/alert_count'] == 1
    assert all(type(value) in (int, float) for value in values.values())


def test_tracking_rejects_non_checkpoint_step():
    with pytest.raises(ValueError, match='metric step'):
        tracking_values({'step': -1, 'alerts': [], 'groups': {}})


def test_publish_joins_the_training_run_as_a_secondary_writer(tmp_path, monkeypatch):
    starts, logged, finished = [], [], []
    def initialize(**kwargs):
        starts.append(kwargs)
        return SimpleNamespace(define_metric=lambda *a, **k: None, log=logged.append,
                               finish=lambda: finished.append(True))
    monkeypatch.setitem(sys.modules, 'wandb', SimpleNamespace(init=initialize, Settings=lambda **k: k))
    monkeypatch.setitem(sys.modules, 'dotenv', SimpleNamespace(load_dotenv=lambda *a, **k: None))
    path = tmp_path / 'metrics.json'
    path.write_text(json.dumps(report()))
    publish(path)
    (start,) = starts
    assert start['id'] == 'training-run' and start['mode'] == 'shared'
    assert start['settings'] == {'x_primary': False, 'x_label': 'validation-alarm', 'x_update_finish_state': False}
    assert len(logged) == len(finished) == 1 and STEP in logged[0]
