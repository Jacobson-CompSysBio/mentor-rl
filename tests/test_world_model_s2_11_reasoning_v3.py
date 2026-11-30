"""Path reasoning and protected native routes, using frozen training rows."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_11_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, select_inventory, read_training_row, without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline, bundle = json.loads(BASELINE.read_text()), load_case_specs()
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.11')
    context = reasoning.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.11')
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


def test_visible_route_is_not_the_canonical_shortest_result(examples):
    for case in ('S2.11.13', 'S2.11.29'):
        text = examples[case][1]['messages'][3]['thinking']
        assert 'globally shortest canonical witness' in text
        assert 'tool_call' in examples[case][1]['messages'][3]


def test_zero_hops_does_not_assess_a_self_loop(examples):
    text = examples['S2.11.17'][1]['messages'][-1]['thinking']
    assert '1 - 1 = 0' in text
    assert 'does not assess whether a self-loop is recorded' in text


def test_closed_incidence_proves_scoped_absence(examples):
    for case in ('S2.11.34', 'S2.11.35'):
        text = examples[case][1]['messages'][-1]['thinking']
        assert 'complete ' in text and 'reachable set [' in text
        assert 'excluding ' in text
        assert not any('tool_call' in m for m in examples[case][1]['messages'])


def test_protected_scope_and_failure_routes_preserve_calls(examples):
    scope = examples['S2.11.23'][1]['messages']
    assert 'catalogue is withheld' in scope[3]['thinking']
    assert 'scope resolver rejected' in scope[-1]['thinking']
    retry = [m for m in examples['S2.11.27'][1]['messages'] if m['role'] == 'assistant']
    assert 'permits one retry' in retry[1]['thinking']
    assert 'no remaining retry allowance' in examples['S2.11.26'][1]['messages'][-1]['thinking']
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.11.27'][0])


def test_scope_and_biological_claims_are_distinct(examples):
    assert 'does not establish biological noninteraction' in examples['S2.11.2'][1]['messages'][-1]['thinking']
    assert 'refutes absence in every layer' in examples['S2.11.20'][1]['messages'][-1]['thinking']
    assert 'universal statement remains unresolved' in examples['S2.11.36'][1]['messages'][-1]['thinking']


def test_future_observations_do_not_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.11.13'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 0) == expected


def test_inconsistent_hop_count_is_rejected(examples):
    plan = deepcopy(examples['S2.11.9'][2])
    plan['turns'][-1]['result']['hop_count'] += 1
    with pytest.raises(ValueError, match='hop count disagrees'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)
