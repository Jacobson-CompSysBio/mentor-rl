"""Component witnesses and protected branches from frozen training rows."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_10_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, select_inventory, read_training_row, without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.10')
    context = reasoning.prepare_context(baseline, bundle)
    examples, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in examples:
                old = read_training_row(source, record, 'S2.10')
                revised, plan = reasoning.adapt_row(old, context, bundle, cache)
                examples[record['case_id']] = old, revised, plan
    return examples


def test_all_retained_types_change_only_reasoning(examples):
    assert set(examples) == set(reasoning.CASE_IDS)
    for old, revised, _ in examples.values():
        assert without_thinking(old) == without_thinking(revised)
        assert all(a['thinking'] != b['thinking'] for a, b in zip(
            [m for m in old['messages'] if m['role'] == 'assistant'],
            [m for m in revised['messages'] if m['role'] == 'assistant']))


def test_connected_prefix_can_finish_but_disconnected_preview_calls(examples):
    complete = examples['S2.10.18'][1]['messages'][-1]
    partial = examples['S2.10.19'][1]['messages'][3]
    assert 'additional edges cannot split' in complete['thinking'] and 'content' in complete
    assert 'does not settle' in partial['thinking'] and 'tool_call' in partial


def test_excluded_inputs_do_not_become_one_component_of_all_inputs(examples):
    message = examples['S2.10.3'][1]['messages'][-1]
    assert message['content']['result']['component_count'] == 1
    assert message['content']['result']['single_component'] is False
    assert 'single_component=false' in message['thinking']
    assert 'Exclude ' in message['thinking']


def test_native_edges_and_component_members_are_explicit(examples):
    for case in ('S2.10.7', 'S2.10.13', 'S2.10.14', 'S2.10.15', 'S2.10.22'):
        text = examples[case][1]['messages'][-1]['thinking']
        assert 'native edge pairs are [' in text and 'components [' in text
        assert text.index('components [') < text.index('component_count=')


def test_empty_input_and_missing_input_remain_distinct(examples):
    assert 'explicit input is []' in examples['S2.10.9'][1]['messages'][-1]['thinking']
    assert 'gene list is missing' in examples['S2.10.30'][1]['messages'][-1]['thinking']


def test_protected_scope_and_transport_routes_preserve_visibility(examples):
    messages = examples['S2.10.29'][1]['messages']
    assert 'UNKNOWN_LAYER' not in messages[3]['thinking']
    assert 'UNKNOWN_LAYER' in messages[-1]['thinking']
    terminal = examples['S2.10.34'][1]['messages'][-1]
    assert 'no remaining retry allowance' in terminal['thinking']
    assert terminal['content']['provenance']['registry']


def test_future_observations_cannot_change_precall_reasoning(examples):
    for case in ('S2.10.19', 'S2.10.29', 'S2.10.34'):
        plan = deepcopy(examples[case][2])
        text = reasoning.render_turn(plan, 0)
        for record in plan['records']:
            if record['available_at'] > 0:
                record['observation']['result'] = {'hidden': 'future'}
        assert reasoning.render_turn(plan, 0) == text


def test_changed_partition_count_is_rejected(examples):
    plan = deepcopy(examples['S2.10.7'][2])
    plan['turns'][-1]['result']['component_count'] += 1
    with pytest.raises(ValueError, match='component counts changed'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_protected_guard_remains(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.10.7'][0])
