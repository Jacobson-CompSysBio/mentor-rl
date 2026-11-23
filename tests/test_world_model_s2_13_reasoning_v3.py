"""Critical S2.13 reasoning branches, using frozen training sources only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_13_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, without_thinking
from scripts.build_world_model_s2_reasoning_v3 import select_inventory, read_training_row
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    records = select_inventory(Inputs(ROOT), baseline, 'S2.13')
    context = reasoning.execution.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in records:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.13')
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


def test_family_capability_does_not_invent_pair_evidence(examples):
    text = examples['S2.13.4'][1]['messages'][-1]['thinking']
    assert 'family capability establishes no particular pair observation' in text


def test_graph_and_biological_truth_remain_distinct(examples):
    assert 'no_edge_recorded_in_scope is false' in examples['S2.13.30'][1]['messages'][-1]['thinking']
    assert 'cannot decide the requested biological truth' in examples['S2.13.31'][1]['messages'][-1]['thinking']


def test_unresolved_identity_stops_graph_acquisition(examples):
    _, row, plan = examples['S2.13.39']
    assert [e['call']['name'] for e in plan['tool_events']] == ['lookup_human_gene_symbol']
    assert 'Defer before querying an edge' in row['messages'][-1]['thinking']


def test_future_response_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.13.9'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'unseen': True}
    assert reasoning.render_turn(plan, 0) == expected


def test_error_retains_registry_partials(examples):
    answer = examples['S2.13.32'][1]['messages'][-1]['content']
    assert answer['status'] == 'error'
    assert len(answer['provenance']['registry']) == 2
    assert answer['provenance']['graph'] == []
