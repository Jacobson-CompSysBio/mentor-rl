"""Reuse a pinned historical alarm exactly, without opening corpus bodies."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model.s2_validation_alarm_v3 import load_panel, load_answers
from scripts import world_model_comparison_alarm_panel as alarm
from scripts.world_model_comparison_alarm_metrics import s2_cohort_mapping


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def matrix():
    value = json.loads((ROOT / 'config/world_model_s2_model_comparison_v5.json').read_text())
    reference = value['generation_evaluation_config']
    # The common matrix is sealed only after parallel handoff work finishes.
    reference['sha256'] = alarm.file_sha256(ROOT / reference['path'])
    return value


def test_explicit_alarm_preserves_frozen_panel_id_rows_order_targets_fixtures_and_settings(matrix, monkeypatch):
    original_open = Path.open
    opened = []
    def guard(path, *args, **kwargs):
        assert path.name not in {'train.jsonl', 'validation.jsonl', 'test.jsonl'}
        assert not path.resolve().is_relative_to(ROOT / 'data/world_model_v4/eval')
        opened.append(path.resolve())
        return original_open(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'open', guard)
    monkeypatch.setattr(alarm, 'load_panel', lambda *args, **kwargs: pytest.fail('must not reselect from full validation'))
    panel = alarm.load_alarm_panel(matrix)
    config = json.loads((ROOT / matrix['generation_evaluation_config']['path']).read_text())
    pin = config['validation_alarm']['panel_manifest']
    source = ROOT / pin['path']
    manifest, questions, fixtures = load_panel(source.parent)
    answers = load_answers(source.parent, manifest)
    assert panel.panel_id == manifest['panel_id'] == config['validation_alarm']['panel_id']
    assert len(panel.questions) == manifest['rows'] == 394
    assert list(panel.questions) == [row['row_id'] for row in questions] == list(panel.answers) == list(panel.fixtures)
    assert list(panel.questions.values()) == questions
    assert panel.answers == answers and panel.fixtures == fixtures
    assert panel.source_questions == panel.questions
    assert panel.settings == manifest['generation_settings']
    assert panel.gates == config['gate']
    assert panel.selection['selection_applied'] is False
    assert panel.selection['diagnostic_only'] is True and panel.identity['promotion_eligible'] is False
    assert panel.selection['unavailable_types'] == []
    assert 'S2.7.14' in panel.selection['type_counts']
    assert set(panel.selection['type_counts'].values()) == {1}
    assert panel.identity['evaluator_manifest_sha256'] == pin['sha256']
    assert panel.identity['row_ids_sha256'] == manifest['row_ids_sha256']
    for name, details in manifest['files'].items():
        assert panel.identity['files'][name] == {'path': str((source.parent / name).relative_to(ROOT)), **details}
        assert source.parent / name in opened
    cohorts, _ = s2_cohort_mapping()
    assert all(cohorts[row['scoring_metadata']['catalog_case_id']] == row['scoring_metadata']['original_cohort']
               for row in panel.answers.values())
    assert alarm.load_alarm_panel(matrix, expected_panel_sha256=panel.panel_id).panel_id == panel.panel_id
    with pytest.raises(ValueError, match='fixed generation alarm panel changed'):
        alarm.load_alarm_panel(matrix, expected_panel_sha256='0' * 64)


@pytest.mark.parametrize('mutation', ['manifest_hash', 'panel_id', 'rows', 'warnings_stop_training', 'path_escape'])
def test_explicit_alarm_fails_closed_for_wrong_pins_or_diagnostic_identity(matrix, monkeypatch, mutation):
    path, config, frozen = alarm.generation_config(matrix, 's2')
    config = deepcopy(config)
    declared = config['validation_alarm']
    if mutation == 'manifest_hash':
        declared['panel_manifest']['sha256'] = '0' * 64
    elif mutation == 'panel_id':
        declared['panel_id'] = '0' * 64
    elif mutation == 'rows':
        declared['rows'] -= 1
    elif mutation == 'path_escape':
        declared['panel_manifest']['path'] = '../manifest.json'
    else:
        declared['warnings_stop_training'] = True
    monkeypatch.setattr(alarm, 'generation_config', lambda *args: (path, config, frozen))
    with pytest.raises(ValueError, match='frozen.*alarm|frozen diagnostic alarm'):
        alarm.load_alarm_panel(matrix)


def test_unpinned_generation_config_cannot_enable_frozen_alarm_override(matrix, monkeypatch):
    path, config, _ = alarm.generation_config(matrix, 's2')
    monkeypatch.setattr(alarm, 'generation_config', lambda *args: (path, config, None))
    with pytest.raises(ValueError, match='requires a pinned generation configuration'):
        alarm.load_alarm_panel(matrix)
