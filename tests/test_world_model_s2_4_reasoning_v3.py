"""Critical S2.4 reasoning branches, using frozen training sources only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_4_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_4_reasoning_v3 import ROOT, BASELINE, without_thinking
from scripts.build_world_model_s2_family_rollout import select_inventory, read_training_row
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    records = select_inventory(Inputs(ROOT), baseline, 'S2.4', include_protected=True)
    context = reasoning.execution.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in records:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.4')
                revised, plan = reasoning.adapt_row(old, context, bundle, cache)
                results[record['case_id']] = old, revised, plan
    return results


def test_all_retained_types_rewrite_only_thinking(examples):
    assert set(examples) == set(reasoning.CASE_IDS)
    for old, revised, plan in examples.values():
        assert without_thinking(old) == without_thinking(revised)
        assert all(a['thinking'] != b['thinking'] for a, b in zip(
            [m for m in old['messages'] if m['role'] == 'assistant'],
            [m for m in revised['messages'] if m['role'] == 'assistant']))


def test_bounded_context_does_not_teach_premature_no_call(examples):
    _, incomplete, _ = examples['S2.4.12']
    _, sufficient, _ = examples['S2.4.13']
    assert 'does not cover every requested neighbor' in incomplete['messages'][3]['thinking']
    assert 'tool_call' in incomplete['messages'][3]
    assert 'without another call' in sufficient['messages'][-1]['thinking']
    assert not any('tool_call' in m for m in sufficient['messages'])


def test_unknown_total_and_retry_exhaustion_remain_distinct(examples):
    text = examples['S2.4.17'][1]['messages'][-1]['thinking']
    assert 'keep unique_neighbor_count and total_count null' in text
    messages = [m for m in examples['S2.4.16'][1]['messages'] if m['role'] == 'assistant']
    assert 'permits one retry' in messages[1]['thinking']
    assert 'no remaining retry allowance' in messages[-1]['thinking']


def test_future_tool_values_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.4.18'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 0) == expected


def test_inconsistent_complete_count_is_rejected(examples):
    plan = deepcopy(examples['S2.4.8'][2])
    plan['turns'][-1]['result']['unique_neighbor_count'] += 1
    with pytest.raises(ValueError, match='complete total'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_editability_guard_is_unchanged(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.4.8'][0])
