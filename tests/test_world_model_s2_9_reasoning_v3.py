"""Projection reasoning checks over frozen training examples only."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_9_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import ROOT, BASELINE, select_inventory, read_training_row, without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline, bundle = json.loads(BASELINE.read_text()), load_case_specs()
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.9')
    context = reasoning.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in results:
                old = read_training_row(source, record, 'S2.9')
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


def test_empty_input_and_missing_input_are_distinct(examples):
    assert 'explicit empty input set' in examples['S2.9.12'][1]['messages'][-1]['thinking']
    assert 'missing list does not mean' in examples['S2.9.24'][1]['messages'][-1]['thinking']


def test_registry_failure_is_not_graph_absence(examples):
    old, revised, plan = examples['S2.9.19']
    assert plan['tool_events'][0]['call']['name'] == 'lookup_human_gene_symbol'
    assert 'does not establish graph absence' in revised['messages'][-1]['thinking']
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(old)


def test_bounded_preview_and_complete_projection_differ(examples):
    assert 'bounded edge list does not establish' in examples['S2.9.15'][1]['messages'][3]['thinking']
    assert 'total_count stays null' in examples['S2.9.16'][1]['messages'][-1]['thinking']
    assert 'edges crossing those subsets remain unmeasured' in examples['S2.9.29'][1]['messages'][3]['thinking']


def test_complete_outgoing_context_and_positive_singleton_proof(examples):
    assert 'complete outgoing lists' in examples['S2.9.23'][1]['messages'][-1]['thinking']
    assert 'only possible internal edge' in examples['S2.9.27'][1]['messages'][-1]['thinking']


def test_native_directed_order_and_weights_remain(examples):
    row = examples['S2.9.8'][1]
    text = row['messages'][-1]['thinking']
    for edge in row['messages'][-1]['content']['result']['edges']:
        assert ' -> '.join(edge['gene_ids']) in text
        assert f"weight {edge['weight']}" in text


def test_future_observations_do_not_change_precall_text(examples):
    plan = deepcopy(examples['S2.9.17'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 0) == expected


def test_inconsistent_edge_count_is_rejected(examples):
    plan = deepcopy(examples['S2.9.5'][2])
    plan['turns'][-1]['result']['edge_count'] += 1
    with pytest.raises(ValueError, match='edge count disagrees'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)
