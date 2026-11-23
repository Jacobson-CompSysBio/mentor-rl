"""Membership, claim calibration and protected routes from training rows only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_12_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, select_inventory, read_training_row, without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.12')
    context = reasoning.prepare_context(baseline, bundle)
    examples, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in examples:
                old = read_training_row(source, record, 'S2.12')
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


def test_graph_absence_does_not_become_expression_absence(examples):
    for case in ('S2.12.1', 'S2.12.2', 'S2.12.20'):
        text = examples[case][1]['messages'][-1]['thinking']
        assert 'does not measure biological expression' in text and 'claim_supported=false' in text


def test_bounded_omission_and_explicit_positive_have_different_actions(examples):
    unknown = examples['S2.12.15'][1]['messages'][3]
    positive = examples['S2.12.16'][1]['messages'][-1]
    assert 'omission from that bounded list does not classify' in unknown['thinking'] and 'tool_call' in unknown
    assert 'explicitly includes' in positive['thinking'] and 'content' in positive


def test_empty_edges_preserve_positive_node_membership(examples):
    assert 'empty neighbor list still records' in examples['S2.12.10'][1]['messages'][-1]['thinking']
    assert 'no edges, but its node membership is explicit' in examples['S2.12.11'][1]['messages'][-1]['thinking']


def test_support_only_and_classification_requests_remain_distinct(examples):
    support = examples['S2.12.21'][1]['messages']
    membership = examples['S2.12.22'][1]['messages']
    assert not any('tool_call' in m for m in support)
    assert 'support-only question' in support[-1]['thinking']
    assert any('tool_call' in m for m in membership)


def test_protected_failure_keeps_identity_and_unchecked_coverage(examples):
    for case in ('S2.12.29', 'S2.12.31'):
        message = examples[case][1]['messages'][-1]
        assert message['content']['provenance']['registry']
        assert message['content']['result']['coverage']['unchecked_gene_ids']
        assert 'no remaining retry allowance' in message['thinking']
    turns = [m for m in examples['S2.12.31'][1]['messages'] if m['role'] == 'assistant']
    assert 'permits one retry' in turns[1]['thinking']


def test_future_evidence_cannot_change_precall_reasoning(examples):
    for case in ('S2.12.15', 'S2.12.26', 'S2.12.31'):
        plan = deepcopy(examples[case][2])
        expected = reasoning.render_turn(plan, 0)
        for record in plan['records']:
            if record['available_at'] > 0:
                record['observation']['result'] = {'hidden': 'future'}
        assert reasoning.render_turn(plan, 0) == expected


def test_changed_membership_count_is_rejected(examples):
    plan = deepcopy(examples['S2.12.10'][2])
    plan['turns'][-1]['result']['layer_gene_count'] += 1
    with pytest.raises(ValueError, match='membership list and counts disagree'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_protected_guard_remains(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.12.10'][0])
