"""Exercise every frozen S2.13 execution group and adversarial claim changes."""

import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_13_trace_rollout_v2 as adapter
from runtime.world_model.s2_13_trace_validation_v2 import validate_rollout_plan
from runtime.world_model.s2_13_trace_render_v2 import render_plan, validate_render_plan
from runtime.world_model.s2_case_specs_v2 import load_case_specs, fingerprint, encoded
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import tokenize_row
from scripts.freeze_world_model_s2_baseline import Inputs
from scripts.build_world_model_s2_family_rollout import select_inventory, read_training_row


ROOT = Path(__file__).resolve().parents[1]


def _semantic_key(task, observations, public_inventory, labels):
    # The full builder checks each UUID; retain every distinct native fact,
    # literal request, scope, evidence relation, and policy branch here.
    identities = []
    def collect(value):
        if isinstance(value, dict):
            if 'evidence_id' in value and value['evidence_id'] not in identities:
                identities.append(value['evidence_id'])
            for child in value.values():
                collect(child)
        elif isinstance(value, list):
            for child in value:
                collect(child)
    collect(observations)
    for label in labels:
        if label is not None and label not in identities:
            identities.append(label)
    mapped = {value: 'acquisition_' + str(i) for i, value in enumerate(identities)}
    def replace(value):
        if isinstance(value, str):
            return mapped.get(value, value)
        if isinstance(value, dict):
            return {key: replace(child) for key, child in value.items()}
        if isinstance(value, list):
            return [replace(child) for child in value]
        return value
    return fingerprint(replace([asdict(task), observations, public_inventory, labels]))


@pytest.fixture(scope='module')
def data():
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())
    bundle = load_case_specs()
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.13')
    groups, by_case = {}, {}
    with (ROOT / Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl').open('rb') as source:
        for record in selected:
            row = read_training_row(source, record, 'S2.13')
            task, observations, public_inventory = adapter.literal_task(row)
            key = _semantic_key(task, observations, public_inventory, adapter._acquisition_labels(row))
            groups.setdefault(key, row)
            by_case.setdefault(record['case_id'], row)
    context = adapter.prepare_context(baseline, bundle)
    results = {key: adapter.adapt_row(row, context, bundle) for key, row in groups.items()}
    return {'baseline': baseline, 'bundle': bundle, 'context': context,
            'groups': groups, 'by_case': by_case, 'results': results}


def _result(data, case):
    return next(result for result in data['results'].values() if result['plan']['case_id'] == case)


def _seal(plan):
    plan['plan_id'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_id'})
    return plan


def _without_thinking(row):
    result = deepcopy(row)
    for message in result['messages']:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return result


@pytest.mark.parametrize('case', adapter.CASE_IDS)
def test_each_editable_type_preserves_the_complete_original_trajectory(data, case):
    assert set(data['by_case']) == set(adapter.CASE_IDS)
    for key, original in data['groups'].items():
        if original['metadata']['catalog_case_id'] != case:
            continue
        result = data['results'][key]
        assert result['validation']['valid'] and result['validation']['independent']
        assert encoded(_without_thinking(original)) == encoded(_without_thinking(result['row']))
        before = [m['thinking'] for m in original['messages'] if m['role'] == 'assistant']
        after = [m['thinking'] for m in result['row']['messages'] if m['role'] == 'assistant']
        assert len(before) == len(after) == len(result['plan']['turns'])
        assert all(left != right for left, right in zip(before, after))


def test_every_distinct_execution_group_fits_full_wire_with_supervision(data):
    tokenizer = load_tokenizer(data['baseline']['tokenizer'])
    assert len(data['groups']) >= len(adapter.CASE_IDS)
    for key, result in data['results'].items():
        wire = tokenize_row(result['row'], tokenizer, expected_split='train',
                            contract_routes=data['baseline']['contract_routes'])
        assert 0 < len(wire['input_ids']) <= 8192, data['groups'][key]['row_id']
        assert len(wire['completion_mask']) == len(wire['input_ids']) and sum(wire['completion_mask']) > 0


@pytest.mark.parametrize('case', ('S2.13.19', 'S2.13.20'))
def test_native_pen_conventions_and_requested_subject_order_are_preserved(data, case):
    result = _result(data, case)
    original = data['by_case'][case]
    cards = result['plan']['terminal']['result']['claim_cards']
    assert [card['subject']['layer_id'] for card in cards] == [s['layer_id'] for s in original['metadata']['subjects']]
    assert cards[0]['claim_supported'] is True and cards[1]['claim_supported'] is False
    assert result['row']['messages'][-1]['content'] == original['messages'][-1]['content']


def test_old_view_is_real_source_evidence_but_cannot_replace_current_acquisition(data):
    plan = _result(data, 'S2.13.24')['plan']
    assert len(plan['tool_events']) == 1
    original = plan['turns'][0]['evidence_inventory'][0]
    assert original['graph_version_relation'] == 'different' and not original['used_by_policy']
    assert plan['execution_source']['graphs'][0]['graph_version'] != plan['execution_source']['graphs'][1]['graph_version']


def test_public_inventory_absence_requires_the_original_scope_resolver_probe(data):
    plan = _result(data, 'S2.13.35')['plan']
    assert not plan['public_layer_inventory_available'] and len(plan['tool_events']) == 1
    assert plan['turns'][0]['decision']['kind'] == 'call'
    assert plan['terminal']['result']['rejected_arguments'] == plan['tool_events'][0]['call']['arguments']
    assert plan['terminal']['provenance'] == {'registry': [], 'graph': []}


@pytest.mark.parametrize('case', ('S2.13.13', 'S2.13.16', 'S2.13.17', 'S2.13.22', 'S2.13.37', 'S2.13.38'))
def test_forged_positive_biological_support_is_rejected(data, case):
    plan = deepcopy(_result(data, case)['plan'])
    plan['turns'][-1]['result']['claim_cards'][0]['claim_supported'] = True
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_source_weight_forgery_is_rejected_even_after_rehashing_record_and_plan(data):
    plan = deepcopy(_result(data, 'S2.13.16')['plan'])
    record = plan['records'][0]
    record['observation']['result']['weight'] += 0.01
    record['record_id'] = fingerprint(record['observation'])
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_future_tool_response_cannot_become_supplied_evidence(data):
    plan = deepcopy(_result(data, 'S2.13.7')['plan'])
    plan['records'][0]['available_at'] = 0
    plan['records'][0]['origin'] = 'supplied'
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_changed_call_or_retry_allowance_is_rejected(data):
    plan = deepcopy(_result(data, 'S2.13.33')['plan'])
    plan['tool_events'][1]['call']['arguments']['gene_ids'].reverse()
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])
    plan = deepcopy(_result(data, 'S2.13.34')['plan'])
    plan['faults']['get_edge'] = [1, 1]
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_rendered_facts_reject_changed_values_and_extra_prose(data):
    plan = _result(data, 'S2.13.27')['plan']
    slots = render_plan(plan)
    validate_render_plan(plan, slots)
    slots[-1]['derivation'] += ' The record proves causality.'
    with pytest.raises(ValueError, match='unvalidated prose'):
        validate_render_plan(plan, slots)
    slots = render_plan(plan)
    slots[-1]['decision'] = slots[-1]['decision'].replace('stop', 'continue')
    with pytest.raises(ValueError):
        validate_render_plan(plan, slots)


@pytest.mark.parametrize('case', ('S2.13.1', 'S2.13.18', 'S2.13.21', 'S2.8.16'))
def test_protected_excluded_or_other_family_cannot_enter_authoring(data, case):
    row = deepcopy(data['by_case']['S2.13.7'])
    row['metadata']['catalog_case_id'] = case
    with pytest.raises(ValueError):
        adapter.literal_task(row)


def test_nontraining_rows_cannot_enter_authoring(data):
    row = deepcopy(data['by_case']['S2.13.7'])
    row['metadata']['split'] = 'test'
    with pytest.raises(ValueError):
        adapter.literal_task(row)


def test_independent_checker_does_not_import_producer_or_renderer():
    path = ROOT / 'runtime/world_model/s2_13_trace_validation_v2.py'
    tree = ast.parse(path.read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name and ('rollout' in name or 'render' in name or name == 's2_trace_policy_v2') for name in imported)
