"""Critical S2.5 reasoning branches, using frozen training sources only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_5_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, without_thinking
from scripts.build_world_model_s2_reasoning_v3 import select_inventory, read_training_row
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    records = select_inventory(Inputs(ROOT), baseline, 'S2.5')
    context = reasoning.execution.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in records:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.5')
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


def test_absence_completes_membership_classification(examples):
    for case in ('S2.5.6', 'S2.5.20', 'S2.5.24'):
        message = examples[case][1]['messages'][-1]
        assert message['content']['status'] == 'resolved'
        assert message['content']['result']['present'] is False
        assert 'resolves the membership classification' in message['thinking']
        assert 'defer' not in message['thinking']


def test_future_response_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.5.18'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'unseen': True}
    assert reasoning.render_turn(plan, 0) == expected


def test_complete_total_must_match_members(examples):
    plan = deepcopy(examples['S2.5.8'][2])
    plan['turns'][-1]['result']['layer_count'] += 1
    with pytest.raises(ValueError, match='complete total'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_bounded_unknown_total_is_not_an_empty_set(examples):
    text = examples['S2.5.17'][1]['messages'][-1]['thinking']
    assert 'keep layer_count and total_count null' in text
