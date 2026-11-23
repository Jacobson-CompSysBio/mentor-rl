"""Exercise every frozen S2.2 execution group and adversarial claim changes."""

import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_2_trace_rollout_v2 as adapter
from runtime.world_model.s2_2_trace_validation_v2 import validate_rollout_plan
from runtime.world_model.s2_2_trace_render_v2 import render_plan, validate_render_plan
from runtime.world_model.s2_case_specs_v2 import load_case_specs, fingerprint, encoded
from runtime.world_model.s2_3_tokens import load_tokenizer, tokenize_trace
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
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.2')
    groups, by_case = {}, {}
    with (ROOT / Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl').open('rb') as source:
        for record in selected:
            row = read_training_row(source, record, 'S2.2')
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
        measured = tokenize_trace(result['row'], tokenizer)
        assert len(measured['input_ids']) <= 8192, (result['row']['metadata']['catalog_case_id'],
                                                    result['row']['row_id'], len(measured['input_ids']))
        wire = tokenize_row(result['row'], tokenizer, expected_split='train',
                            contract_routes=data['baseline']['contract_routes'])
        assert 0 < len(wire['input_ids']) <= 8192, data['groups'][key]['row_id']
        assert len(wire['completion_mask']) == len(wire['input_ids']) and sum(wire['completion_mask']) > 0


@pytest.mark.parametrize('case', ('S2.2.6', 'S2.2.16'))
def test_original_all_scope_remains_separate_from_remaining_acquisition_scope(data, case):
    from runtime.world_model.s2_conventions_v2 import validate_row_conventions
    for result in data['results'].values():
        if result['plan']['case_id'] != case:
            continue
        plan = result['plan']
        validate_row_conventions(result['row'], data['context']['view'])
        target = plan['terminal']['result']
        assert target['layer_scope'] == plan['task']['request']['layer_scope'] == {'kind': 'all', 'layer_ids': [], 'layer_family': None}
        assert target['gene_ids'] == plan['task']['request']['gene_ids']
        assert target['coverage']['requested_layer_ids'] == list(data['context']['view'].layer_order)
        prefix = plan['records'][0]['observation']['arguments']['layer_scope']['layer_ids']
        acquisition = plan['tool_events'][-1]['call']['arguments']['layer_scope']
        assert acquisition['kind'] == 'layers' and not set(prefix) & set(acquisition['layer_ids'])
        assert prefix + acquisition['layer_ids'] == target['coverage']['requested_layer_ids']
        assert [row['layer_id'] for row in target['layer_results']] == target['coverage']['requested_layer_ids']


def test_visible_registry_identities_bind_raw_symbol_order_before_graph_scan(data):
    plan = _result(data, 'S2.2.4')['plan']
    assert len(plan['records'][:2]) == 2
    assert all(record['observation']['operation'] == 'lookup_human_gene_symbol' for record in plan['records'][:2])
    assert [identity['literal'] for identity in plan['turns'][0]['identities']] == plan['task']['request']['gene_ids']
    assert all(identity['state'] == 'resolved' for identity in plan['turns'][0]['identities'])
    assert plan['tool_events'][0]['call']['arguments']['gene_ids'] == [identity['gene_id'] for identity in plan['turns'][0]['identities']]
    assert len(plan['terminal']['provenance']['registry']) == 2


def test_reversed_saved_symmetric_pair_preserves_requested_reference_order(data):
    plan = _result(data, 'S2.2.7')['plan']
    assert not plan['tool_events']
    assert plan['records'][0]['observation']['arguments']['gene_ids'] == plan['task']['request']['gene_ids'][::-1]
    assert plan['terminal']['result']['gene_ids'] == plan['task']['request']['gene_ids']


@pytest.mark.parametrize('case', ('S2.2.3', 'S2.2.7'))
def test_complete_known_count_in_exists_mode_retains_null_collection(data, case):
    plan = _result(data, case)['plan']
    result = plan['terminal']['result']
    assert result['collection'] is None and result['supporting_layer_count'] is not None
    assert not result['coverage']['unchecked_layer_ids']
    assert any(node['output_path'] == '/supporting_layer_count' and node['operation'] == 'list_length'
               for node in plan['turns'][-1]['derivations'])
    assert not any((node['output_path'] or '').startswith('/collection/') for node in plan['turns'][-1]['derivations'])


@pytest.mark.parametrize('case', ('S2.2.8', 'S2.2.22'))
def test_existence_witness_completes_boolean_while_global_support_count_stays_unknown(data, case):
    plan = _result(data, case)['plan']
    result = plan['terminal']['result']
    assert not plan['tool_events'] and result['edge_exists_any_layer'] is True
    assert result['coverage']['unchecked_layer_ids'] and result['supporting_layer_count'] is None
    assert result['collection'] is None


def test_top_k_and_bounded_saved_scan_preserve_unknown_and_exact_totals(data):
    bounded = _result(data, 'S2.2.9')['plan']['terminal']['result']
    assert bounded['mode'] == 'top_k' and len(bounded['supporting_layer_ids']) == 1
    assert bounded['supporting_layer_count'] is None and bounded['collection']['complete'] is False
    complete = _result(data, 'S2.2.10')['plan']
    assert complete['records'][0]['observation']['result']['collection']['complete'] is False
    assert complete['tool_events'] and complete['terminal']['result']['collection']['complete'] is True
    assert complete['terminal']['result']['supporting_layer_count'] == len(complete['terminal']['result']['supporting_layer_ids'])


def test_reciprocal_native_edges_count_once_per_layer(data):
    result = _result(data, 'S2.2.14')['plan']['terminal']['result']
    assert result['supporting_layer_count'] == 1
    assert any(row['directed'] and len(row['edges']) == 2 and row['edge_exists'] is True for row in result['layer_results'])


def test_source_to_target_and_layer_absence_keep_native_meanings(data):
    reversed_only = _result(data, 'S2.2.13')['plan']['terminal']['result']
    assert reversed_only['edge_query'] == 'source_to_target' and reversed_only['supporting_layer_count'] == 0
    layer_absent = _result(data, 'S2.2.20')['plan']['terminal']
    assert layer_absent['status'] == 'resolved' and layer_absent['continuation_decision'] == 'stop'
    assert layer_absent['result']['edge_exists_any_layer'] is False and not layer_absent['result']['missing_gene_ids']
    assert layer_absent['result']['layer_results'][0]['not_in_layer_gene_ids']


def test_native_retry_retains_prefix_and_exact_remaining_scope(data):
    plan = _result(data, 'S2.2.16')['plan']
    assert plan['tool_events'][0]['call'] == plan['tool_events'][1]['call']
    assert plan['tool_events'][0]['response']['status'] == 'error'
    assert plan['tool_events'][0]['response']['provenance'] == {'registry': [], 'graph': []}
    assert plan['turns'][1]['decision']['kind'] == 'retry'
    assert plan['terminal']['continuation_decision'] == 'continue'


def test_directed_predicate_on_mixed_scope_is_rejected_before_acquisition(data):
    plan = _result(data, 'S2.2.19')['plan']
    assert not plan['records'] and not plan['tool_events']
    assert plan['terminal']['status'] == 'invalid_input' and plan['terminal']['continuation_decision'] == 'defer'
    assert plan['terminal']['result']['issue_code'] == 'DIRECTION_UNAVAILABLE'
    assert set(plan['terminal']['result']) == {'issue_code', 'request', 'partial_results'}


@pytest.mark.parametrize('field', ('supporting_layer_count', 'supporting_layer_ids', 'edge_exists_any_layer'))
def test_forged_layer_count_or_boolean_is_rejected(data, field):
    plan = deepcopy(_result(data, 'S2.2.6')['plan'])
    result = plan['turns'][-1]['result']
    if field == 'supporting_layer_count':
        result[field] += 1
    elif field == 'supporting_layer_ids':
        result[field].reverse()
    else:
        result[field] = not result[field]
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_bounded_support_count_cannot_be_invented(data):
    plan = deepcopy(_result(data, 'S2.2.22')['plan'])
    plan['turns'][-1]['result']['supporting_layer_count'] = len(plan['turns'][-1]['result']['supporting_layer_ids'])
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_future_acquisition_or_changed_retry_scope_is_rejected(data):
    plan = deepcopy(_result(data, 'S2.2.6')['plan'])
    plan['records'][-1]['origin'] = 'supplied'
    plan['records'][-1]['available_at'] = 0
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])
    plan = deepcopy(_result(data, 'S2.2.16')['plan'])
    plan['tool_events'][1]['call']['arguments']['layer_scope'] = deepcopy(plan['task']['request']['layer_scope'])
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_rendered_claims_reject_extra_prose(data):
    plan = _result(data, 'S2.2.6')['plan']
    slots = render_plan(plan)
    validate_render_plan(plan, slots)
    slots[0]['derivation'] += ' Every layer has now been checked.'
    with pytest.raises(ValueError):
        validate_render_plan(plan, slots)


@pytest.mark.parametrize('case', ('S2.2.1', 'S2.13.18', 'S2.13.21', 'S2.8.16'))
def test_passing_excluded_or_other_family_cannot_enter_authoring(data, case):
    row = deepcopy(data['by_case']['S2.2.3'])
    row['metadata']['catalog_case_id'] = case
    with pytest.raises(ValueError):
        adapter.literal_task(row)


def test_independent_checker_does_not_import_producer_or_renderer():
    tree = ast.parse((ROOT / 'runtime/world_model/s2_2_trace_validation_v2.py').read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name and ('rollout' in name or 'render' in name or name == 's2_trace_policy_v2') for name in imported)


