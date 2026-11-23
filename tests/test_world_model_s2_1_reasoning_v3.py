"""Reasoning boundaries against all retained frozen S2.1 training types."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_1_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_family_rollout import select_inventory, read_training_row
from scripts.build_world_model_s2_reasoning_v3 import without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_text())
    bundle = load_case_specs()
    context = reasoning.prepare_context(baseline, bundle)
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.1', include_protected=True)
    examples, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in examples:
                old = read_training_row(source, record, 'S2.1')
                revised, plan = reasoning.adapt_row(old, context, bundle, cache)
                examples[record['case_id']] = old, revised, plan
    return examples


def test_all_retained_types_change_only_reasoning(examples):
    assert set(examples) == set(reasoning.CASE_IDS)
    for old, revised, plan in examples.values():
        assert without_thinking(old) == without_thinking(revised)
        assert all(a['thinking'] != b['thinking'] for a, b in zip(
            [m for m in old['messages'] if m['role'] == 'assistant'],
            [m for m in revised['messages'] if m['role'] == 'assistant']))


def test_omission_requires_completeness_and_membership(examples):
    assert 'unseen neighbors remain possible' in examples['S2.1.9'][1]['messages'][3]['thinking']
    assert 'without establishing its layer membership' in examples['S2.1.20'][1]['messages'][3]['thinking']
    assert 'making the complete-list omission decisive' in examples['S2.1.11'][1]['messages'][-1]['thinking']
    assert not any('tool_call' in m for m in examples['S2.1.11'][1]['messages'])


def test_directional_and_existential_checks_are_distinct(examples):
    assert 'does not determine the reverse orientation' in examples['S2.1.23'][1]['messages'][3]['thinking']
    assert 'forward_only' in examples['S2.1.31'][1]['messages'][-1]['thinking']
    assert 'One positive orientation proves any_edge_exists=true' in examples['S2.1.38'][1]['messages'][-1]['thinking']
    assert 'One absent orientation proves both_directions_exist=false' in examples['S2.1.39'][1]['messages'][-1]['thinking']


def test_protected_retry_schedules_remain_native(examples):
    recovered = [m for m in examples['S2.1.17'][1]['messages'] if m['role'] == 'assistant']
    exhausted = [m for m in examples['S2.1.18'][1]['messages'] if m['role'] == 'assistant']
    assert 'grants one retry' in recovered[1]['thinking']
    assert 'stop without another call' in recovered[-1]['thinking']
    assert 'no remaining retry allowance' in exhausted[-1]['thinking']


def test_future_evidence_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.1.16'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 0) == expected


def test_incorrect_direction_aggregation_is_rejected(examples):
    plan = deepcopy(examples['S2.1.31'][2])
    plan['turns'][-1]['result']['directionality'] = 'both'
    with pytest.raises(ValueError, match='aggregation'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_protected_guard_is_unchanged(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.1.17'][0])
