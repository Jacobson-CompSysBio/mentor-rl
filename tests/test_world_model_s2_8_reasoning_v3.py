"""S2.8 arithmetic, acquisition and protected branches from frozen training rows."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_8_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_4_reasoning_v3 import without_thinking
from scripts.build_world_model_s2_8_trace_rollout import ROOT, BASELINE, select_inventory, read_training_row
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def examples():
    baseline = json.loads(BASELINE.read_text())
    bundle = load_case_specs()
    records = select_inventory(Inputs(ROOT), baseline, include_protected=True)
    context = reasoning.prepare_context(baseline, bundle)
    results, cache = {}, {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in records:
            if record['case_id'] not in results:
                old = read_training_row(source, record)
                if record['case_id'] == 'S2.8.10':
                    observations = json.loads(old['messages'][1]['content'])['observations']
                    if len({reasoning.fingerprint(o) for o in observations}) == len(observations):
                        continue
                revised, plan = reasoning.adapt_row(old, context, bundle, cache)
                results[record['case_id']] = old, revised, plan
    return results


def test_all_retained_types_change_only_reasoning(examples):
    assert set(examples) == set(reasoning.CASE_IDS)
    for old, revised, _ in examples.values():
        assert without_thinking(old) == without_thinking(revised)
        assert all(a['thinking'] != b['thinking'] for a, b in zip(
            [m for m in old['messages'] if m['role'] == 'assistant'],
            [m for m in revised['messages'] if m['role'] == 'assistant']))


def test_authoritative_total_and_unknown_prefix_have_different_actions(examples):
    known = examples['S2.8.12'][1]['messages'][-1]
    unknown = examples['S2.8.13'][1]['messages'][3]
    assert 'exact total as the degree' in known['thinking'] and 'content' in known
    assert 'unknown full total' in unknown['thinking'] and 'tool_call' in unknown


def test_exact_threshold_and_deduplicated_union_are_explicit(examples):
    assert 'Compare exactly:' in examples['S2.8.3'][1]['messages'][-1]['thinking']
    assert 'distinct union [' in examples['S2.8.16'][1]['messages'][-1]['thinking']
    assert 'lower-degree frequency pairs' in examples['S2.8.21'][1]['messages'][-1]['thinking']


def test_failure_retry_and_scope_diagnostic_remain_distinct(examples):
    assert 'no remaining retry allowance' in examples['S2.8.24'][1]['messages'][-1]['thinking']
    retry = [m for m in examples['S2.8.25'][1]['messages'] if m['role'] == 'assistant']
    assert 'permits one retry' in retry[1]['thinking']
    assert retry[-1]['content']['continuation_decision'] == 'continue'
    diagnostic = examples['S2.8.28'][1]['messages']
    assert 'no layer catalogue' in diagnostic[3]['thinking']
    assert 'UNKNOWN_LAYER' not in diagnostic[3]['thinking']
    assert 'UNKNOWN_LAYER' in diagnostic[-1]['thinking']


def test_future_values_do_not_change_precall_reasoning(examples):
    for case in ('S2.8.9', 'S2.8.25', 'S2.8.28'):
        plan = deepcopy(examples[case][2])
        expected = reasoning.render_turn(plan, 0)
        for record in plan['records']:
            if record['available_at'] > 0:
                record['observation']['result'] = {'future_value': 'hidden'}
        assert reasoning.render_turn(plan, 0) == expected


def test_changed_union_degree_is_rejected(examples):
    plan = deepcopy(examples['S2.8.16'][2])
    plan['turns'][-1]['result']['degree'] += 1
    with pytest.raises(ValueError, match='union members disagree'):
        reasoning.render_turn(plan, len(plan['turns']) - 1)


def test_authoritative_total_cannot_be_substituted_by_prefix_size(examples):
    plan = deepcopy(examples['S2.8.12'][2])
    collection = plan['records'][0]['observation']['result']['collection']
    assert collection['total_count'] > collection['returned_count']
    collection['total_count'] = collection['returned_count']
    with pytest.raises(ValueError, match='does not prove'):
        reasoning._bounded_total_proof(plan, plan['turns'][0])


def test_repeated_acquisition_stays_in_context_without_double_counting(examples):
    old, revised, plan = examples['S2.8.10']
    assert old['messages'][1] == revised['messages'][1]
    assert len(plan['supplied_record_ids']) > len(set(plan['supplied_record_ids']))
    assert len(plan['records']) == len(set(plan['supplied_record_ids']))
    assert revised['messages'][-1]['content'] == old['messages'][-1]['content']


def test_historical_protected_guard_remains(examples):
    with pytest.raises(ValueError, match='not an editable'):
        reasoning.execution.literal_task(examples['S2.8.8'][0])
