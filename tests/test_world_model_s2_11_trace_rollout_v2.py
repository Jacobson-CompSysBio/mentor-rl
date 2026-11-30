"""Exercise every frozen S2.11 execution group and adversarial claim changes."""

import ast
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_11_trace_rollout_v2 as adapter
from runtime.world_model.s2_11_trace_validation_v2 import validate_rollout_plan
from runtime.world_model.s2_11_trace_render_v2 import render_plan, validate_render_plan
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
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.11')
    groups, by_case = {}, {}
    with (ROOT / Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl').open('rb') as source:
        for record in selected:
            row = read_training_row(source, record, 'S2.11')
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


@pytest.mark.parametrize('case', ('S2.11.8', 'S2.11.13', 'S2.11.14'))
def test_edge_negatives_and_incomplete_selected_routes_require_full_layer_path(data, case):
    plan = _result(data, case)['plan']
    assert len(plan['tool_events']) == 1 and plan['tool_events'][0]['call']['name'] == 'shortest_path'
    assert plan['turns'][0]['result'] is None
    assert plan['terminal']['result']['path_found'] is True and plan['terminal']['result']['hop_count'] == 2
    assert len(plan['terminal']['result']['path_gene_ids']) == 3


def test_noncanonical_tied_witness_is_replaced_by_exact_source_witness(data):
    plan = _result(data, 'S2.11.29')['plan']
    result = plan['terminal']['result']
    context = data['context']
    expected = context['_path_index'].path(result['layer_id'], *result['gene_ids'])
    assert result['path_gene_ids'] == expected and result['hop_count'] == 2
    assert len(plan['tool_events']) == 1
    supplied = plan['records'][0]['observation']['result']['layer_gene_ids']
    assert set(expected) - set(supplied)


def test_repeated_member_is_zero_hops_without_claiming_direct_edge_absence(data):
    plan = _result(data, 'S2.11.17')['plan']
    result = plan['terminal']['result']
    assert not plan['tool_events']
    assert result['gene_ids'][0] == result['gene_ids'][1]
    assert result['path_gene_ids'] == result['gene_ids'][:1]
    assert result['hop_count'] == 0 and result['path_found'] is True
    assert result['claim_cards'][0]['claim_supported'] is False


@pytest.mark.parametrize('case', ('S2.11.4', 'S2.11.5'))
def test_exact_scoped_graph_truth_has_a_separate_supported_verdict(data, case):
    result = _result(data, case)['plan']['terminal']['result']
    card = result['claim_cards'][0]
    assert card['claim'] == 'no_path_recorded_in_scope'
    assert card['statement_true'] is (not result['path_found'])


def test_positive_path_refutes_universal_absence_but_local_negative_cannot_establish_it(data):
    positive = _result(data, 'S2.11.20')['plan']
    assert positive['terminal']['result']['claim_cards'][0]['statement_true'] is False
    assert positive['terminal']['continuation_decision'] == 'stop'
    negative = _result(data, 'S2.11.36')['plan']
    assert negative['terminal']['result']['issue_code'] == 'UNSUPPORTED_TRUTH_SCOPE'
    assert negative['terminal']['continuation_decision'] == 'defer'
    assert negative['terminal']['result']['partial_results']


def test_stale_native_path_is_retained_but_does_not_replace_current_source(data):
    plan = _result(data, 'S2.11.22')['plan']
    assert len(plan['tool_events']) == 1
    assert plan['records'][0]['observation']['provenance']['graph'][0]['graph_version'] == '0' * 64
    assert plan['turns'][0]['evidence_inventory'][0]['graph_version_relation'] == 'different'
    assert not plan['turns'][0]['evidence_inventory'][0]['used_by_policy']


@pytest.mark.parametrize('case', ('S2.11.28', 'S2.11.32'))
def test_backend_exhaustion_and_incomplete_search_preserve_negative_edge_without_no_path_claim(data, case):
    plan = _result(data, case)['plan']
    final = plan['terminal']
    assert final['status'] == 'error' and final['continuation_decision'] == 'defer'
    assert final['result']['coverage'] is None
    assert final['result']['partial_results'][0]['result']['edge_exists'] is False
    assert 'path_found' not in final['result']
    if case.endswith('.28'):
        assert plan['tool_events'][0]['call'] == plan['tool_events'][1]['call']
        assert plan['turns'][1]['decision']['kind'] == 'retry'
    else:
        assert len(plan['tool_events']) == 1 and final['result']['error_code'] == 'SEARCH_INCOMPLETE'


def test_layer_absence_resolves_path_and_retains_endpoint_membership_cards(data):
    result = _result(data, 'S2.11.6')['plan']['terminal']['result']
    assert result['path_found'] is False and result['not_in_layer_gene_ids']
    assert not result['missing_gene_ids'] and len(result['claim_cards']) > 1


@pytest.mark.parametrize('case', ('S2.11.2', 'S2.11.3', 'S2.11.17', 'S2.11.19'))
def test_forged_support_is_rejected(data, case):
    plan = deepcopy(_result(data, case)['plan'])
    plan['turns'][-1]['result']['claim_cards'][0]['claim_supported'] = True
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


@pytest.mark.parametrize('field', ('path_gene_ids', 'hop_count', 'direction'))
def test_wrong_path_arithmetic_or_direction_is_rejected(data, field):
    plan = deepcopy(_result(data, 'S2.11.29')['plan'])
    result = plan['turns'][-1]['result']
    if field == 'path_gene_ids':
        result[field].reverse()
    elif field == 'hop_count':
        result[field] += 1
    else:
        result[field] = 'undirected'
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_future_evidence_or_renewed_retry_is_rejected(data):
    plan = deepcopy(_result(data, 'S2.11.8')['plan'])
    plan['records'][-1]['available_at'] = 0
    plan['records'][-1]['origin'] = 'supplied'
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])
    plan = deepcopy(_result(data, 'S2.11.28')['plan'])
    plan['faults']['shortest_path'] = [1, 1]
    with pytest.raises(ValueError):
        validate_rollout_plan(_seal(plan), data['context'], data['bundle'])


def test_rendering_rejects_extra_prose_and_invented_hop_count(data):
    plan = _result(data, 'S2.11.17')['plan']
    slots = render_plan(plan)
    validate_render_plan(plan, slots)
    slots[0]['derivation'] += ' This proves biological noninteraction.'
    with pytest.raises(ValueError):
        validate_render_plan(plan, slots)


@pytest.mark.parametrize('case', ('S2.11.7', 'S2.13.18', 'S2.13.21', 'S2.8.16'))
def test_passing_excluded_or_other_family_cannot_enter_authoring(data, case):
    row = deepcopy(data['by_case']['S2.11.1'])
    row['metadata']['catalog_case_id'] = case
    with pytest.raises(ValueError):
        adapter.literal_task(row)


def test_independent_checker_does_not_import_producer_or_renderer():
    tree = ast.parse((ROOT / 'runtime/world_model/s2_11_trace_validation_v2.py').read_text())
    imported = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name and ('rollout' in name or 'render' in name or name == 's2_trace_policy_v2') for name in imported)


