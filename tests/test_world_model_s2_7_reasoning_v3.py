"""Critical shared-neighbor reasoning branches, from frozen training rows only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_7_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, select_inventory, read_training_row, without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline, bundle = json.loads(BASELINE.read_text()), load_case_specs()
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.7')
    context = reasoning.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.7')
                revised, plan = reasoning.adapt_row(old, context, bundle, cache)
                results[record['case_id']] = old, revised, plan
    return results


def test_all_retained_types_rewrite_only_reasoning(examples):
    assert set(examples) == set(reasoning.CASE_IDS)
    for old, revised, _ in examples.values():
        assert without_thinking(old) == without_thinking(revised)
        assert all(a['thinking'] != b['thinking'] for a, b in zip(
            [m for m in old['messages'] if m['role'] == 'assistant'],
            [m for m in revised['messages'] if m['role'] == 'assistant']))


def test_bounded_positive_overlap_does_not_stop_acquisition(examples):
    messages = examples['S2.7.27'][1]['messages']
    assert 'unseen entries could change the intersection' in messages[3]['thinking']
    assert 'tool_call' in messages[3]
    exact = examples['S2.7.28'][1]['messages']
    assert 'complete role set is contained' in exact[-1]['thinking']
    assert not any('tool_call' in m for m in exact)


def test_empty_set_requires_global_membership(examples):
    empty = examples['S2.7.19'][1]['messages'][-1]['thinking']
    missing = examples['S2.7.26'][1]['messages'][-1]['thinking']
    assert 'other list need not be acquired' in empty
    assert 'multiplex membership' in empty
    assert 'empty opposite list cannot meet that prerequisite' in missing
    assert 'unavailable and defer' in missing


def test_identical_roles_reuse_one_call_but_distinct_directions_do_not(examples):
    same = examples['S2.7.23'][1]['messages']
    different = examples['S2.7.29'][1]['messages']
    assert sum('tool_call' in m for m in same) == 1
    assert sum('tool_call' in m for m in different) == 2
    assert 'Intersect [' in same[-1]['thinking']


def test_retry_and_exhaustion_are_distinct(examples):
    messages = [m for m in examples['S2.7.11'][1]['messages'] if m['role'] == 'assistant']
    assert 'permits one retry' in messages[1]['thinking']
    assert 'no remaining retry allowance' in messages[-1]['thinking']


def test_future_observations_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.7.18'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 0) == expected


def test_inconsistent_shared_count_is_rejected(examples):
    plan = deepcopy(examples['S2.7.8'][2])
    plan['turns'][-1]['result']['shared_neighbor_count'] += 1
    with pytest.raises(ValueError, match='counts disagree'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_editability_guard_remains(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.7.23'][0])
