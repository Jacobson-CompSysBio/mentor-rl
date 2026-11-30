"""Check native direction, pagination and count reasoning on frozen training rows."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_3_reasoning_v3 as reasoning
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
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.3', include_protected=True)
    examples, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in examples:
                old = read_training_row(source, record, 'S2.3')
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


def test_bounded_evidence_sufficiency_depends_on_request(examples):
    assert 'cannot answer this complete request' in examples['S2.3.7'][1]['messages'][3]['thinking']
    assert 'tool_call' in examples['S2.3.7'][1]['messages'][3]
    assert not any('tool_call' in m for m in examples['S2.3.21'][1]['messages'])
    assert 'displayed prefix is incomplete' in examples['S2.3.21'][1]['messages'][-1]['thinking']


def test_pages_and_unknown_total_are_counted_from_visible_members(examples):
    messages = [m for m in examples['S2.3.25'][1]['messages'] if m['role'] == 'assistant']
    assert 'Follow that exact cursor' in messages[1]['thinking']
    assert 'retaining each neighbor once' in messages[-1]['thinking']
    assert 'No page disclosed a total' in messages[-1]['thinking']
    assert 'total_count remains null' in examples['S2.3.17'][1]['messages'][-1]['thinking']


def test_native_directions_and_self_loop_are_preserved(examples):
    assert 'does not establish the requested out neighbors' in examples['S2.3.11'][1]['messages'][3]['thinking']
    assert 'keep their native lists and counts separate' in examples['S2.3.12'][1]['messages'][-1]['thinking']
    assert 'self-loop contributes' in examples['S2.3.19'][1]['messages'][-1]['thinking']


def test_protected_retry_exhaustion_retains_partial_page(examples):
    messages = [m for m in examples['S2.3.16'][1]['messages'] if m['role'] == 'assistant']
    assert 'same cursor' in messages[1]['thinking']
    assert 'no remaining retry allowance' in messages[-1]['thinking']
    assert 'failed page adds no members' in messages[-1]['thinking']


def test_future_pages_cannot_change_current_call_reasoning(examples):
    plan = deepcopy(examples['S2.3.13'][2])
    expected = reasoning.render_turn(plan, 1)
    for record in plan['records']:
        if record['available_at'] > 1:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 1) == expected


def test_inconsistent_complete_count_is_rejected(examples):
    plan = deepcopy(examples['S2.3.1'][2])
    plan['turns'][-1]['result']['collection']['total_count'] += 1
    with pytest.raises(ValueError, match='complete total'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_protected_guard_is_unchanged(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.3.19'][0])
