"""Every frozen editable S2.1 execution group and independent adversarial checks."""

from copy import deepcopy
from dataclasses import asdict
import ast
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_1_trace_rollout_v2 as adapter
from runtime.world_model import s2_1_trace_validation_v2 as validator
from runtime.world_model import s2_1_trace_render_v2 as renderer
from runtime.world_model.s2_case_specs_v2 import load_case_specs, fingerprint
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import tokenize_row
from scripts.freeze_world_model_s2_baseline import Inputs
from scripts.build_world_model_s2_family_rollout import select_inventory, read_training_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def state():
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())
    bundle = load_case_specs()
    inventory = select_inventory(Inputs(ROOT), baseline, 'S2.1')
    rows = {}
    train = (ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with train.open('rb') as stream:
        for record in inventory:
            row = read_training_row(stream, record, 'S2.1')
            task, observations = adapter.literal_task(row)
            key = fingerprint([asdict(task), observations, adapter.acquisition_labels(row)])
            rows.setdefault(key, row)
    context = adapter.prepare_context(baseline, bundle)
    return baseline, bundle, inventory, rows, context


@pytest.fixture(scope='module')
def adapted(state):
    _, bundle, _, rows, context = state
    return {key: adapter.adapt_row(row, context, bundle) for key, row in rows.items()}


def example(adapted, case):
    return next(item for item in adapted.values() if item['plan']['case_id'] == case)


def reseal(plan):
    plan['plan_id'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_id'})
    return plan


def without_thinking(row):
    row = deepcopy(row)
    for message in row['messages'][3:]:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return row


def test_frozen_editability_and_512_row_floor(state):
    baseline, _, records, rows, _ = state
    assert len(records) == 24 * 512
    assert {record['case_id'] for record in records} == set(adapter.CASE_IDS)
    assert sum(c['family'] == 'S2.1' and c['disposition'] == 'protected' for c in baseline['cases']) == 17
    assert len(rows) == 11792
    for case in adapter.CASE_IDS:
        chosen = [r for r in records if r['case_id'] == case]
        expected = next(c for c in baseline['cases'] if c['case_id'] == case)
        assert len(chosen) == expected['training_rows'] == 512
        assert hashlib.sha256(b''.join(bytes.fromhex(r['raw_row_sha256']) for r in chosen)).hexdigest() == expected['raw_rows_sha256']


@pytest.mark.parametrize('case', adapter.CASE_IDS)
def test_all_literal_source_acquisition_groups_preserve_targets_and_calls(case, state, adapted):
    _, _, _, rows, _ = state
    for key, old in rows.items():
        if old['metadata']['catalog_case_id'] != case:
            continue
        result = adapted[key]
        assert without_thinking(result['row']) == without_thinking(old)
        assert result['validation']['valid'] and result['validation']['source_verified'] and result['validation']['independent']
        assert all(m.get('thinking') for m in result['row']['messages'][3:] if m['role'] == 'assistant')
        assert any(a.get('thinking') != b.get('thinking') for a, b in zip(old['messages'], result['row']['messages']) if a['role'] == 'assistant')


def test_all_distinct_groups_have_complete_8192_token_wires(state, adapted):
    baseline, _, _, _, _ = state
    tokenizer = load_tokenizer(baseline['tokenizer'])
    for item in adapted.values():
        tokenized = tokenize_row(item['row'], tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
        assert 0 < len(tokenized['input_ids']) <= 8192
        assert 0 < sum(tokenized['completion_mask']) < len(tokenized['input_ids'])


def test_symbols_are_read_from_the_literal_request_and_resolved_at_visible_prefixes(state, adapted):
    _, _, _, rows, _ = state
    row = next(row for row in rows.values() if row['metadata']['catalog_case_id'] == 'S2.1.16')
    task, observations = adapter.literal_task(row)
    assert not observations
    assert not any(gene.startswith('ENSG') for gene in task.request['gene_ids'])
    plan = example(adapted, 'S2.1.16')['plan']
    assert [event['call']['name'] for event in plan['tool_events']] == ['lookup_human_gene_symbol', 'lookup_human_gene_symbol', 'get_edge']
    assert all(binding['gene_id'] is None for binding in plan['turns'][0]['identities'])
    assert all(binding['gene_id'] for binding in plan['turns'][2]['identities'])


def test_convention_37_keeps_descending_reference_and_canonical_native_endpoints(adapted):
    plan = next(item['plan'] for item in adapted.values() if item['plan']['case_id'] == 'S2.1.37'
                and item['plan']['task']['request']['gene_ids'] != sorted(item['plan']['task']['request']['gene_ids']))
    literal = plan['task']['request']['gene_ids']
    answer = plan['terminal']['result']
    assert answer['gene_ids'] == literal
    assert answer['coverage']['requested_pairs'] == [literal]
    assert answer['edge_results'][0]['gene_ids'] == sorted(literal)
    assert plan['tool_events'][0]['call']['arguments']['gene_ids'] == literal


@pytest.mark.parametrize('case,field,value', (('S2.1.38', 'any_edge_exists', True), ('S2.1.39', 'both_directions_exist', False)))
def test_one_witness_settles_its_quantifier_and_keeps_other_orientation_unknown(case, field, value, adapted):
    answer = example(adapted, case)['plan']['terminal']['result']
    assert answer[field] is value
    assert len(answer['edge_results']) == 1
    assert len(answer['coverage']['unchecked_pairs']) == 1
    assert answer['directionality'] is None


def test_missing_endpoint_defers_after_one_acquisition_without_invented_reverse_answer(adapted):
    plan = example(adapted, 'S2.1.40')['plan']
    assert len(plan['tool_events']) == 1
    assert plan['terminal']['status'] == 'not_found'
    assert plan['terminal']['continuation_decision'] == 'defer'
    answer = plan['terminal']['result']
    assert len(answer['edge_results']) == 1 and answer['edge_results'][0]['missing_gene_ids']
    assert answer['any_edge_exists'] is None and answer['both_directions_exist'] is None


def test_bounded_omission_failure_preserves_all_partial_context(adapted):
    plan = example(adapted, 'S2.1.19')['plan']
    answer = plan['terminal']['result']
    assert plan['terminal']['status'] == 'error'
    assert answer['partial_results'][0]['result']['collection']['complete'] is False
    assert answer['coverage'] is None


def test_representation_conflict_makes_no_graph_call(adapted):
    plan = example(adapted, 'S2.1.28')['plan']
    assert not plan['tool_events']
    assert plan['terminal']['result']['issue_code'] == 'DIRECTION_UNAVAILABLE'
    assert plan['terminal']['result']['request']['direction'] == 'source_to_target'


@pytest.mark.parametrize('mutation', ('future', 'result', 'source_weight', 'call', 'label', 'retry', 'terminal', 'reference', 'binding'))
def test_independent_checker_rejects_forged_resealed_plans(mutation, state, adapted):
    _, bundle, _, _, context = state
    case = 'S2.1.41' if mutation == 'retry' else 'S2.1.37' if mutation == 'reference' else 'S2.1.31'
    plan = deepcopy(example(adapted, case)['plan'])
    if mutation == 'future':
        plan['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    elif mutation == 'result':
        plan['turns'][-1]['result']['any_edge_exists'] = False
    elif mutation == 'source_weight':
        plan['tool_events'][0]['response']['result']['weight'] += 0.1
    elif mutation == 'call':
        plan['tool_events'][0]['call']['arguments']['gene_ids'].reverse()
    elif mutation == 'label':
        plan['acquisition_labels'][0] = 'ev_forged'
    elif mutation == 'retry':
        plan['faults']['get_edge'][0] = 0
    elif mutation == 'terminal':
        plan['terminal']['result']['edge_results'] = []
    elif mutation == 'reference':
        plan['terminal']['result']['coverage']['requested_pairs'][0].reverse()
    else:
        node = plan['turns'][-1]['derivations'][0]
        node['inputs'][0]['value']['request']['gene_ids'].reverse()
        node['derivation_id'] = fingerprint({k: v for k, v in node.items() if k != 'derivation_id'})
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(plan), context, bundle)


@pytest.mark.parametrize('mutation', ('append', 'replace', 'future'))
def test_renderer_rejects_added_prose_changed_weight_or_future_prefix(mutation, adapted):
    item = example(adapted, 'S2.1.31')
    slots = deepcopy(item['slots'])
    if mutation == 'append':
        slots[0]['decision'] += ' The reverse edge is absent.'
    elif mutation == 'replace':
        slots[-1]['derivation'] = slots[-1]['derivation'].replace('"any_edge_exists":true', '"any_edge_exists":false')
    else:
        slots[0]['evidence_inventory'] = slots[-1]['evidence_inventory']
    with pytest.raises(ValueError):
        renderer.validate_render_plan(item['plan'], slots)


def test_checker_independence_from_family_producer_and_renderer(state, adapted, monkeypatch):
    _, bundle, _, _, context = state
    tree = ast.parse(Path(validator.__file__).read_text())
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name and any(word in name for word in ('trace_rollout', 'trace_policy', 'trace_derivations', 'trace_render', 's2_1_production')) for name in imports)
    monkeypatch.setattr(adapter, '_policy', lambda *args: (_ for _ in ()).throw(AssertionError('producer called')))
    assert validator.validate_rollout_plan(example(adapted, 'S2.1.31')['plan'], context, bundle)['valid']


def test_protected_and_heldout_authoring_rejected(state):
    _, _, _, rows, _ = state
    row = deepcopy(next(iter(rows.values())))
    row['metadata']['catalog_case_id'] = 'S2.1.1'
    with pytest.raises(ValueError):
        adapter.literal_task(row)
    row = deepcopy(next(iter(rows.values())))
    row['metadata']['split'] = 'test'
    with pytest.raises(ValueError):
        adapter.literal_task(row)


def test_supplied_plan_cannot_mutate_the_validated_cache_after_acceptance(state):
    _, bundle, _, rows, context = state
    row = next(iter(rows.values()))
    task, observations = adapter.literal_task(row)
    labels = adapter.acquisition_labels(row)
    key = fingerprint({'task': asdict(task), 'observations': observations, 'labels': labels})
    original = adapter.adapt_row(row, context, bundle)
    context['_rollout_cache'].pop(key)
    incoming = deepcopy(original['plan'])
    adapter.adapt_row(row, context, bundle, plan=incoming)
    incoming['terminal']['status'] = 'error'
    incoming['turns'][-1]['result']['any_edge_exists'] = False
    cached = adapter.adapt_row(row, context, bundle)
    assert cached['plan'] == original['plan']
