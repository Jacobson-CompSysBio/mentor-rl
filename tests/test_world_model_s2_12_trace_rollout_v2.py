"""Exercise every frozen S2.12 execution group and adversarial claim changes."""

import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_12_trace_rollout_v2 as adapter
from runtime.world_model.s2_12_trace_validation_v2 import validate_rollout_plan
from runtime.world_model.s2_12_trace_render_v2 import render_plan, validate_render_plan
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
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.12')
    groups, by_case = {}, {}
    with (ROOT / Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl').open('rb') as source:
        for record in selected:
            row = read_training_row(source, record, 'S2.12')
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


@pytest.mark.parametrize('case', ('S2.12.9', 'S2.12.17', 'S2.12.23'))
def test_checked_global_absence_completes_membership_without_biological_expression(data, case):
    result = _result(data, case)
    final = result['plan']['terminal']
    assert final['status'] == 'resolved' and final['continuation_decision'] == 'stop'
    assert len(final['result']['missing_gene_ids']) == 1
    assert final['result']['layer_gene_count'] == 0
    assert not final['result']['coverage']['unchecked_gene_ids']


def test_superset_classification_is_restricted_to_the_requested_singleton(data):
    plan = _result(data, 'S2.12.13')['plan']
    assert len(plan['records'][0]['observation']['arguments']['gene_ids']) > 1
    result = plan['terminal']['result']
    assert result['coverage']['requested_gene_ids'] == plan['task']['request']['genes']
    assert result['coverage']['checked_gene_ids'] == plan['task']['request']['genes']
    assert result['layer_gene_count'] == len(result['layer_gene_ids']) == 0


def test_bounded_positive_and_omission_have_different_support_meanings(data):
    positive = _result(data, 'S2.12.16')['plan']
    omitted = _result(data, 'S2.12.21')['plan']
    assert positive['records'][0]['observation']['result']['collection']['complete'] is False
    assert omitted['records'][0]['observation']['result']['collection']['complete'] is False
    assert not positive['tool_events'] and not omitted['tool_events']
    assert positive['terminal']['result']['layer_gene_count'] == 1
    assert positive['terminal']['result']['claim_cards'][0]['claim_supported'] is False
    assert omitted['terminal']['result']['claim_cards'][0]['claim_supported'] is False


def test_symbol_acquisition_and_null_symbol_registry_context_are_preserved(data):
    symbol = _result(data, 'S2.12.32')['plan']
    assert [event['call']['name'] for event in symbol['tool_events']] == ['lookup_human_gene_symbol', 'get_nodes_by_layer']
    assert 'result' not in symbol['tool_events'][0]['response']
    assert symbol['tool_events'][0]['response']['gene_symbol'] == symbol['task']['request']['genes'][0]
    assert symbol['turns'][0]['identities'][0]['state'] == 'unresolved'
    assert symbol['turns'][1]['identities'][0]['state'] == 'resolved'
    null = _result(data, 'S2.12.34')['plan']
    record = null['records'][0]['observation']
    assert record['operation'] == 'lookup_human_ensembl_gene_id'
    assert record['result']['gene_symbol'] is None
    assert null['task']['request']['genes'][0] == record['arguments']['gene_id']
    assert null['turns'][0]['identities'][0]['gene_id'] == record['result']['gene_id']


def test_exact_visible_retry_and_external_scope_rejection(data):
    recovered = _result(data, 'S2.12.30')['plan']
    assert recovered['tool_events'][0]['call'] == recovered['tool_events'][1]['call']
    assert recovered['turns'][1]['decision']['kind'] == 'retry'
    assert recovered['terminal']['continuation_decision'] == 'continue'
    rejected = _result(data, 'S2.12.35')['plan']
    assert rejected['native_scope_resolver_required'] and len(rejected['tool_events']) == 1
    assert rejected['terminal']['result']['rejected_arguments'] == rejected['tool_events'][0]['call']['arguments']
    assert rejected['terminal']['provenance'] == {'registry': [], 'graph': []}


@pytest.mark.parametrize('case', ('S2.12.25', 'S2.12.33', 'S2.12.36'))
def test_actual_membership_gate_and_unavailable_truth_scope_remain_blocked(data, case):
    plan = _result(data, case)['plan']
    assert plan['terminal']['continuation_decision'] == 'defer'
    assert plan['terminal']['blocked_reason_required']
    assert plan['terminal']['result']['partial_results']
    assert 'claim_cards' not in plan['terminal']['result']


@pytest.mark.parametrize('case', ('S2.12.3', 'S2.12.4', 'S2.12.7', 'S2.12.9', 'S2.12.21'))
def test_forged_biological_or_unobserved_scope_support_is_rejected(data, case):
    plan = deepcopy(_result(data, case)['plan'])
    plan['turns'][-1]['result']['claim_cards'][0]['claim_supported'] = True
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_forged_membership_count_is_rejected(data):
    plan = deepcopy(_result(data, 'S2.12.13')['plan'])
    plan['turns'][-1]['result']['layer_gene_count'] += 1
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_source_completeness_or_future_registry_evidence_cannot_be_forged(data):
    plan = deepcopy(_result(data, 'S2.12.21')['plan'])
    record = plan['records'][0]
    record['observation']['result']['collection']['complete'] = True
    record['record_id'] = fingerprint(record['observation'])
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])
    plan = deepcopy(_result(data, 'S2.12.32')['plan'])
    plan['records'][0]['origin'] = 'supplied'
    plan['records'][0]['available_at'] = 0
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_rendering_rejects_unchecked_prose_or_changed_members(data):
    plan = _result(data, 'S2.12.16')['plan']
    slots = render_plan(plan)
    validate_render_plan(plan, slots)
    slots[0]['derivation'] += ' This proves nonexpression.'
    with pytest.raises(ValueError):
        validate_render_plan(plan, slots)


@pytest.mark.parametrize('case', ('S2.12.1', 'S2.13.18', 'S2.13.21', 'S2.8.16'))
def test_passing_excluded_or_other_family_cannot_enter_authoring(data, case):
    row = deepcopy(data['by_case']['S2.12.3'])
    row['metadata']['catalog_case_id'] = case
    with pytest.raises(ValueError):
        adapter.literal_task(row)


def test_independent_checker_does_not_import_producer_or_renderer():
    tree = ast.parse((ROOT / 'runtime/world_model/s2_12_trace_validation_v2.py').read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name and ('rollout' in name or 'render' in name or name == 's2_trace_policy_v2') for name in imported)


