"""Critical S2.6 reasoning branches, using frozen training sources only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_6_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, without_thinking
from scripts.build_world_model_s2_reasoning_v3 import select_inventory, read_training_row
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    records = select_inventory(Inputs(ROOT), baseline, 'S2.6')
    context = reasoning.execution.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in records:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.6')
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


def test_null_list_is_not_empty(examples):
    assert examples['S2.6.19'][1]['messages'][-1]['content']['status'] == 'resolved'
    assert examples['S2.6.24'][1]['messages'][-1]['content']['result']['issue_code'] == 'MISSING_GENES'
    assert 'empty' in examples['S2.6.19'][1]['messages'][-1]['thinking']
    assert 'null' in examples['S2.6.24'][1]['messages'][-1]['thinking']


def test_future_response_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.6.1'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'unseen': True}
    assert reasoning.render_turn(plan, 0) == expected


def test_partition_count_must_match_members(examples):
    plan = deepcopy(examples['S2.6.9'][2])
    plan['turns'][-1]['result']['layer_gene_count'] += 1
    with pytest.raises(ValueError, match='partition count'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_retry_is_distinct_from_exhaustion(examples):
    messages = [m for m in examples['S2.6.14'][1]['messages'] if m['role'] == 'assistant']
    assert any('permits one retry' in m['thinking'] for m in messages)
    assert 'no retry remaining' in messages[-1]['thinking']
