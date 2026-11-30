"""Check S2.2 scope, count and retry boundaries on frozen training rows."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_2_reasoning_v3 as reasoning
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
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.2', include_protected=True)
    examples, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['case_id'] not in examples:
                old = read_training_row(source, record, 'S2.2')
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


def test_bounded_context_needs_remaining_scope_but_exists_witness_does_not(examples):
    incomplete = examples['S2.2.10'][1]
    witness = examples['S2.2.8'][1]
    assert 'bounded output does not finish' in incomplete['messages'][3]['thinking']
    assert 'tool_call' in incomplete['messages'][3]
    assert 'without scanning the remaining layers' in witness['messages'][-1]['thinking']
    assert not any('tool_call' in m for m in witness['messages'])


def test_counts_distinguish_checked_negatives_from_unknown_full_total(examples):
    assert 'exact supporting-layer count is 0' in examples['S2.2.3'][1]['messages'][-1]['thinking']
    assert 'full supporting-layer count stays null' in examples['S2.2.9'][1]['messages'][-1]['thinking']
    assert 'count as one supporting layer' in examples['S2.2.21'][1]['messages'][-1]['thinking']


def test_protected_failure_retains_original_partial_coverage(examples):
    for case in ('S2.2.15', 'S2.2.17'):
        old, revised, plan = examples[case]
        assert plan['terminal']['result']['coverage'] == old['messages'][-1]['content']['result']['coverage']
        assert 'failed batch adds no negative observations' in revised['messages'][-1]['thinking']


def test_future_evidence_cannot_change_precall_reasoning(examples):
    plan = deepcopy(examples['S2.2.6'][2])
    expected = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_value': 'not visible yet'}
    assert reasoning.render_turn(plan, 0) == expected


def test_unsupported_count_is_rejected(examples):
    plan = deepcopy(examples['S2.2.1'][2])
    plan['turns'][-1]['result']['supporting_layer_count'] += 1
    with pytest.raises(ValueError, match='supporting-layer count'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_historical_protected_guard_remains(examples):
    with pytest.raises(ValueError, match='only editable'):
        reasoning.execution.literal_task(examples['S2.2.15'][0])
