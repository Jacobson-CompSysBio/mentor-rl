"""Native S2.8 training rollout, visible evidence, and exact row preservation."""

from copy import deepcopy
import ast
from fractions import Fraction
import hashlib
import importlib
import io
import json
from pathlib import Path
import re

import pytest

from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_production_adapter import evaluation_target, flatten_row, tokenize_row
from runtime.world_model.s2_3_tokens import load_tokenizer, tokenize_trace
from scripts.freeze_world_model_s2_baseline import Inputs


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
CASES = tuple(f'S2.8.{number}' for number in (2, 6, 7, 9, 11, 16, 19, 20, 21, 22, 26, 27, 31))
INCIDENT_REGRESSION_ROW = 's2prod_0f65f59442c83d50bc01ed6e9b25156c'


@pytest.fixture(scope='module')
def adapter():
    return importlib.import_module('runtime.world_model.s2_8_trace_rollout_v2')


@pytest.fixture(scope='module')
def builder():
    return importlib.import_module('scripts.build_world_model_s2_8_trace_rollout')


@pytest.fixture(scope='module')
def renderer():
    return importlib.import_module('runtime.world_model.s2_8_trace_render_v2')


@pytest.fixture(scope='module')
def validator():
    return importlib.import_module('runtime.world_model.s2_8_trace_validation_v2')


@pytest.fixture(scope='module')
def baseline():
    return json.loads(BASELINE.read_bytes())


@pytest.fixture(scope='module')
def bundle():
    return load_case_specs()


@pytest.fixture(scope='module')
def inventory(baseline):
    # Test data is authenticated independently of the new builder under test.
    inputs = Inputs(ROOT)
    path = BASELINE.parent / 'train_inventory.jsonl'
    inputs.verify({'path': str(path), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    with path.open() as stream:
        records = [record for line in stream if (record := json.loads(line))['case_id'] in CASES]
    for case in baseline['cases']:
        if case['case_id'] not in CASES:
            continue
        selected = [record for record in records if record['case_id'] == case['case_id']]
        assert len(selected) == case['training_rows']
        assert hashlib.sha256(b''.join(bytes.fromhex(record['raw_row_sha256']) for record in selected)).hexdigest() == case['raw_rows_sha256']
    return records


@pytest.fixture(scope='module')
def originals(baseline, inventory):
    """Exercise every exact literal/source/acquisition group, not just framing."""
    rows = {}
    train = (ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with train.open('rb') as stream:
        for record in inventory:
            stream.seek(record['byte_offset'])
            raw = stream.read(record['byte_length'])
            assert hashlib.sha256(raw).hexdigest() == record['raw_row_sha256']
            row = json.loads(raw)
            assert row['row_id'] == record['row_id'] and row['metadata']['split'] == 'train'
            labels = []
            for message in row['messages']:
                if message['role'] != 'tool':
                    continue
                response = message['content']
                identities = [item['evidence_id'] for channel in ('registry', 'graph') for item in response['provenance'][channel]]
                labels.append(None if response['status'] == 'error' else identities[0])
            identity = json.dumps({'request': row['metadata']['request'], 'observations': observations(row),
                                   'acquisition_labels': labels}, sort_keys=True, ensure_ascii=False, separators=(',', ':'))
            key = row['metadata']['catalog_case_id'], row['metadata']['framing'], identity
            if key not in rows or row['row_id'] == INCIDENT_REGRESSION_ROW:
                rows[key] = row
    return rows


@pytest.fixture(scope='module')
def context(adapter, baseline, bundle):
    return adapter.prepare_context(baseline, bundle)


@pytest.fixture(scope='module')
def adapted(adapter, originals, context, bundle):
    return {key: adapter.adapt_row(deepcopy(row), context, bundle) for key, row in originals.items()}


@pytest.fixture(scope='module')
def tokenizer(baseline):
    return load_tokenizer(baseline['tokenizer'])


def representative(rows, case):
    return next(value for key, value in rows.items() if key[0] == case)


def preserve_bytes(row):
    row = deepcopy(row)
    current = max(index for index, message in enumerate(row['messages']) if message['role'] == 'user')
    for message in row['messages'][current + 1:]:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return json.dumps(row, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def observations(row):
    return json.loads(next(message['content'] for message in row['messages'] if message['role'] == 'harness'))['observations']


def evidence_ids(records):
    return {item['evidence_id'] for record in records for channel in ('registry', 'graph')
            for item in record['provenance'][channel] if 'evidence_id' in item}


def reseal(plan):
    value = {key: item for key, item in plan.items() if key != 'plan_id'}
    data = (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
    plan['plan_id'] = hashlib.sha256(data).hexdigest()
    return plan


def rebind_derivation_identities(proof):
    aliases = {}
    for node in proof['derivations']:
        previous = node['derivation_id']
        for operand in node['inputs']:
            operand['source'] = aliases.get(operand['source'], operand['source'])
        value = {key: item for key, item in node.items() if key != 'derivation_id'}
        data = (json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()
        node['derivation_id'] = hashlib.sha256(data).hexdigest()
        aliases[previous] = node['derivation_id']
    for key in ('direction_equivalence_proof', 'partial_degree_proof'):
        if proof.get(key) is not None:
            rebind_derivation_identities(proof[key])


def equivalence_packets(plan):
    for index, turn in enumerate(plan['turns']):
        if turn.get('direction_equivalence_proof') is not None:
            yield index, turn, turn['direction_equivalence_proof']
        partial = turn.get('partial_degree_proof')
        if partial is not None and partial.get('direction_equivalence_proof') is not None:
            yield index, partial, partial['direction_equivalence_proof']


def test_scope_is_exactly_thirteen_editable_cases_with_512_frozen_rows_each(inventory, bundle):
    counts = {case: sum(record['case_id'] == case for record in inventory) for case in CASES}
    assert counts == {case: 512 for case in CASES}
    assert len(inventory) == sum(counts.values()) == len({record['row_id'] for record in inventory})
    eligible = {case['case_id'] for case in bundle['cases'] if case['family'] == 'S2.8' and case['disposition'] == 'editable'}
    protected = {case['case_id'] for case in bundle['cases'] if case['family'] == 'S2.8' and case['disposition'] == 'protected'}
    assert eligible == set(CASES) and len(protected) == 16
    assert all(record['split'] == 'train' and record['disposition'] == 'editable' for record in inventory)


def test_builder_inventory_matches_the_independent_frozen_inventory(builder, baseline, inventory):
    assert builder.select_inventory(Inputs(ROOT), baseline) == inventory


def test_builder_reads_the_original_training_row_through_its_verified_range(builder, baseline, inventory, originals):
    train = (ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with train.open('rb') as stream:
        row = builder.read_training_row(stream, inventory[0])
        stream.seek(inventory[0]['byte_offset'])
        raw = stream.read(inventory[0]['byte_length'])
    assert hashlib.sha256(raw).hexdigest() == inventory[0]['raw_row_sha256']
    assert row == json.loads(raw)


def test_representatives_cover_all_cases_and_both_blocked_framings(originals):
    assert {key[0] for key in originals} == set(CASES)
    for case in ('S2.8.7', 'S2.8.19', 'S2.8.27'):
        assert {key[1] for key in originals if key[0] == case} == {'direct', 'step'}


def test_every_exact_literal_source_and_acquisition_group_is_exercised(originals):
    assert len(originals) == 139
    assert any(row['row_id'] == INCIDENT_REGRESSION_ROW for row in originals.values())


@pytest.mark.parametrize('case', CASES)
def test_each_case_changes_only_current_turn_thinking_and_preserves_target(case, originals, adapted):
    pairs = [(key, row) for key, row in originals.items() if key[0] == case]
    for key, old in pairs:
        result, new = adapted[key], adapted[key]['row']
        assert list(new) == list(old)
        assert preserve_bytes(new) == preserve_bytes(old)
        assert evaluation_target(new) == evaluation_target(old)
        current = max(index for index, message in enumerate(old['messages']) if message['role'] == 'user')
        old_thoughts = [message['thinking'] for message in old['messages'][current + 1:] if message['role'] == 'assistant']
        new_thoughts = [message['thinking'] for message in new['messages'][current + 1:] if message['role'] == 'assistant']
        assert len(old_thoughts) == len(new_thoughts) and all(new_thoughts)
        assert all(first != second for first, second in zip(old_thoughts, new_thoughts))
        assert result['validation']['valid'] is True
        assert result['validation']['independent'] is True
        assert result['validation']['source_verified'] is True


def test_literal_tasks_do_not_depend_on_private_sampling_or_target_labels(adapter, originals):
    for row in originals.values():
        before_task, before_observations = adapter.literal_task(row)
        changed = deepcopy(row)
        for name in ('degree', 'membership', 'rank_support', 'category'):
            if name in changed['metadata']:
                changed['metadata'][name] = {'invented_private_label': True}
        changed['messages'][-1]['content']['result'] = {'invented_target': True}
        after_task, after_observations = adapter.literal_task(changed)
        assert before_task == after_task and before_observations == after_observations
        assert not ({'degree', 'membership', 'rank_support', 'result', 'answer'} & set(before_task.request))


def test_each_current_turn_cites_only_real_already_visible_evidence(adapted):
    for result in adapted.values():
        row = result['row']
        visible = list(observations(row))
        current = max(index for index, message in enumerate(row['messages']) if message['role'] == 'user')
        for message in row['messages'][current + 1:]:
            if message['role'] == 'assistant':
                cited = set(re.findall(r'\bev_[A-Za-z0-9_]+\b', message['thinking']))
                assert cited <= evidence_ids(visible)
                assert 'The supplied observations are sufficient; no call is needed' not in message['thinking']
                assert 'The requested mode is complete' not in message['thinking']
            elif message['role'] == 'tool' and message['content']['status'] != 'error':
                visible.append(message['content'])


def test_workflow_success_retains_the_requested_continuation_without_inventing_an_operation(originals, adapted):
    for key, old in originals.items():
        if old['messages'][-1]['content']['continuation_decision'] != 'continue':
            continue
        plan = adapted[key]['plan']
        assert plan['task']['workflow_target']
        assert plan['task']['workflow_target'] in adapted[key]['row']['messages'][-1]['thinking']


def test_every_current_assistant_segment_uses_all_factual_slots_in_order(adapted):
    for result in adapted.values():
        thoughts = [message['thinking'] for message in result['row']['messages'] if message['role'] == 'assistant']
        assert len(thoughts) == len(result['slots'])
        for thought, slots in zip(thoughts, result['slots']):
            order = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
            assert set(slots) == set(order)
            positions = [thought.index(slots[key]) for key in order if slots[key]]
            assert positions == sorted(positions)


def test_supplied_symbol_mapping_is_retained_and_graph_call_uses_the_resolved_identifier(originals, adapted):
    old = representative(originals, 'S2.8.6')
    new = representative(adapted, 'S2.8.6')['row']
    registry = next(item for item in observations(old) if item['operation'] == 'lookup_human_gene_symbol')
    calls = [message['tool_call'] for message in new['messages'] if 'tool_call' in message]
    assert calls and all(call['name'] == 'get_degree' for call in calls)
    assert calls[0]['arguments']['gene_id'] == registry['result']['gene_id']
    assert evidence_ids([registry]) <= evidence_ids([new['messages'][-1]['content']])
    assert old['metadata']['request']['gene'] == registry['arguments']['gene_symbol']


def test_complete_histogram_supplies_exact_rank_without_an_additional_call(originals, adapted):
    old = representative(originals, 'S2.8.21')
    new = representative(adapted, 'S2.8.21')['row']
    histogram = next(item['result'] for item in observations(old) if item['operation'] == 'degree_distribution')
    result = new['messages'][-1]['content']['result']
    bins, degree = histogram['degree_histogram'], result['degree']
    lower = sum(row['node_count'] for row in bins if row['degree'] < degree)
    equal = sum(row['node_count'] for row in bins if row['degree'] == degree)
    total = sum(row['node_count'] for row in bins)
    assert result['rank_support'] == {'population_policy_id': histogram['population_policy_id'],
                                    'lower_degree_count': lower, 'equal_degree_count': equal, 'population_count': total}
    exact = Fraction(50) if total == 1 else Fraction(100 * (2 * lower + equal - 1), 2 * (total - 1))
    rounded, remainder = divmod(exact.numerator * 1_000_000, exact.denominator)
    assert result['degree_percentile'] == float(Fraction(rounded + (2 * remainder >= exact.denominator), 1_000_000))
    assert result['hub_like'] == (exact >= result['hub_policy']['threshold_percentile'])
    assert not any('tool_call' in message for message in new['messages'])


def test_missing_layer_and_empty_population_preserve_supported_zero_and_unavailable_rank(originals, adapted):
    for case in ('S2.8.7', 'S2.8.19'):
        for key, old in originals.items():
            if key[0] != case:
                continue
            final = adapted[key]['row']['messages'][-1]['content']
            assert final['status'] == 'not_found' and final['continuation_decision'] == 'defer'
            assert final['blocked_reason']
            assert final == old['messages'][-1]['content']
            assert final['result']['partial_results']
    complete = representative(adapted, 'S2.8.20')['row']['messages'][-1]['content']
    assert complete['status'] == 'resolved' and complete['continuation_decision'] == 'continue'
    assert complete['result']['degree'] == 0
    assert all(complete['result'][key] is None for key in ('rank_support', 'degree_percentile', 'hub_like', 'hub_policy'))


def test_incompatible_saved_evidence_does_not_replace_the_current_scope_acquisition(originals, adapted):
    old = representative(originals, 'S2.8.22')
    new = representative(adapted, 'S2.8.22')['row']
    saved = observations(old)[0]
    assert saved['provenance']['graph'][0]['graph_version'] != old['metadata']['graph_version']
    calls = [message['tool_call'] for message in new['messages'] if 'tool_call' in message]
    assert len(calls) == 1 and calls[0]['name'] == 'get_degree'
    assert calls[0]['arguments']['direction'] == old['metadata']['request']['direction']
    assert calls[0]['arguments']['layer_scope'] == old['metadata']['request']['layer_scope']
    assert evidence_ids([saved]).isdisjoint(evidence_ids([new['messages'][-1]['content']]))
    plan = representative(adapted, 'S2.8.22')['plan']
    stale = [item for item in plan['turns'][0]['evidence_inventory'] if item['graph_version_relation'] == 'different']
    assert stale and all(item['used_by_policy'] is False for item in stale)


def test_exhausted_rank_retry_retains_its_original_complete_native_count_evidence(originals, adapted):
    old = representative(originals, 'S2.8.26')
    new = representative(adapted, 'S2.8.26')['row']
    calls = [message['tool_call'] for message in new['messages'] if 'tool_call' in message]
    errors = [message['content'] for message in new['messages'] if message['role'] == 'tool']
    assert len(calls) == 2 and calls[0] == calls[1]
    assert all(error['status'] == 'error' and not error['provenance']['graph'] for error in errors)
    assert 'retries_remaining=1' in errors[0]['message'] and 'retries_remaining=0' in errors[1]['message']
    final = new['messages'][-1]['content']
    assert final['status'] == 'error' and final['continuation_decision'] == 'defer'
    assert final['result']['partial_results'] == observations(old)
    assert evidence_ids(observations(old)) == evidence_ids([final])


def test_invalid_direction_is_rejected_before_any_native_acquisition(originals, adapted):
    for key, old in originals.items():
        if key[0] != 'S2.8.27':
            continue
        new = adapted[key]['row']
        assert not any('tool_call' in message for message in new['messages'])
        final = new['messages'][-1]['content']
        assert final['status'] == 'invalid_input' and final['continuation_decision'] == 'defer'
        assert final['result']['issue_code'] == 'DIRECTION_UNAVAILABLE'
        assert final == old['messages'][-1]['content']


def test_directional_totals_do_not_substitute_for_the_incident_union(originals, adapted):
    old = representative(originals, 'S2.8.31')
    new = representative(adapted, 'S2.8.31')['row']
    saved = observations(old)
    assert {item['arguments']['direction'] for item in saved} == {'in', 'out'}
    calls = [message['tool_call'] for message in new['messages'] if 'tool_call' in message]
    assert len(calls) == 1 and calls[0]['arguments']['direction'] == 'incident'
    assert new['messages'][-1]['content'] == old['messages'][-1]['content']


def test_original_source_validator_and_predicates_accept_every_revised_representative(context, adapted):
    from runtime.world_model.s2_audit_cases_7_10 import matches
    from runtime.world_model.s2_production_context_7_10 import validate_row
    for key, result in adapted.items():
        row = result['row']
        validate_row(row, context)
        classified = dict(row)
        classified['_audit_source'] = context['_features'].for_row(row)
        assert matches(key[0], classified)


def test_every_representative_keeps_the_seven_column_wire_and_complete_token_mask(originals, adapted, baseline, tokenizer):
    failures = []
    for key, old in originals.items():
        new = adapted[key]['row']
        columns = flatten_row(new, expected_split='train', contract_routes=baseline['contract_routes'])
        before = flatten_row(old, expected_split='train', contract_routes=baseline['contract_routes'])
        assert set(columns) == {'trace_json', 'metadata_json', 'question_family', 'record_id', 'fact_id', 'prompt_form_id', 'split'}
        assert all(isinstance(value, str) for value in columns.values())
        assert {field: value for field, value in columns.items() if field != 'trace_json'} == {
            field: value for field, value in before.items() if field != 'trace_json'}
        try:
            tokens = tokenize_row(new, tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
        except ValueError as error:
            failures.append({'case': key[0], 'row_id': new['row_id'],
                             'tokens': len(tokenize_trace(new, tokenizer)['input_ids']), 'error': str(error)})
            continue
        assert 0 < len(tokens['input_ids']) <= 8192
        assert len(tokens['input_ids']) == len(tokens['labels']) == len(tokens['completion_mask'])
        assert any(tokens['completion_mask']) and not all(tokens['completion_mask'])
        assert all(label == token if flag else label == -100 for token, label, flag in
                   zip(tokens['input_ids'], tokens['labels'], tokens['completion_mask']))
    assert not failures, failures


@pytest.mark.parametrize('mutation', ['case', 'split', 'source_weight', 'structured_degree', 'call'])
def test_changed_scope_source_or_target_cannot_become_a_rollout_row(adapter, originals, context, bundle, mutation):
    changed = deepcopy(representative(originals, 'S2.8.16'))
    if mutation == 'case':
        changed['metadata']['catalog_case_id'] = 'S2.8.1'
    elif mutation == 'split':
        changed['metadata']['split'] = 'test'
    elif mutation == 'source_weight':
        context_data = json.loads(changed['messages'][1]['content'])
        context_data['observations'][0]['result']['neighbors'][0]['weight'] += 1
        changed['messages'][1]['content'] = json.dumps(context_data)
    elif mutation == 'structured_degree':
        changed['messages'][-1]['content']['result']['degree'] += 1
    else:
        changed['messages'][-1]['tool_call'] = {'name': 'get_degree', 'arguments': {}}
    with pytest.raises(ValueError):
        adapter.adapt_row(changed, context, bundle)


def test_returned_objects_cannot_poison_reused_execution_proofs(adapter, originals, context, bundle):
    old = representative(originals, 'S2.8.16')
    first = adapter.adapt_row(deepcopy(old), context, bundle)
    expected = deepcopy(first)
    first['row']['messages'][-1]['content']['result']['degree'] += 1
    first['slots'][0]['decision'] = 'Invented completion ev_future'
    first['plan']['task']['request']['gene_id'] = 'ENSG00000000000'
    second = adapter.adapt_row(deepcopy(old), context, bundle)
    assert second == expected


def test_compact_renderer_reproduces_the_checked_factual_slots(renderer, adapted):
    for result in adapted.values():
        assert renderer.render_plan(result['plan']) == result['slots']
        renderer.validate_render_plan(result['plan'], result['slots'])


@pytest.mark.parametrize('slot', ['request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision'])
def test_compact_factual_rendering_rejects_unvalidated_claims(renderer, adapted, slot):
    result = representative(adapted, 'S2.8.21')
    changed = deepcopy(result['slots'])
    changed[-1][slot] += ' Invented degree 987654321 from evidence ev_future.'
    with pytest.raises(ValueError):
        renderer.validate_render_plan(result['plan'], changed)


@pytest.mark.parametrize('mutation', ['derived_degree', 'missing_degree_proof', 'future_evidence', 'retry_call', 'terminal_status', 'missing_retained_count'])
def test_rehashed_family_plan_corruption_is_rejected_independently(validator, adapted, context, bundle, mutation):
    case = {'future_evidence': 'S2.8.2', 'retry_call': 'S2.8.26', 'terminal_status': 'S2.8.27',
            'missing_retained_count': 'S2.8.26'}.get(mutation, 'S2.8.16')
    changed = deepcopy(representative(adapted, case)['plan'])
    if mutation == 'derived_degree':
        changed['turns'][-1]['result']['degree'] += 1
    elif mutation == 'missing_degree_proof':
        arithmetic = changed['turns'][-1].get('direction_equivalence_proof') or changed['turns'][-1]
        arithmetic['derivations'] = [node for node in arithmetic['derivations'] if node['output_path'] != '/degree']
    elif mutation == 'future_evidence':
        changed['turns'][0]['visible_record_ids'].append(changed['tool_events'][0]['record_id'])
    elif mutation == 'retry_call':
        changed['tool_events'][1]['call']['arguments']['direction'] = 'out'
    elif mutation == 'missing_retained_count':
        changed['turns'][-1]['partial_degree_proof'] = None
    else:
        changed['terminal']['status'] = 'resolved'
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(changed), context, bundle)


def test_a_coherently_rehashed_plan_cannot_invent_the_unspecified_later_operation(validator, adapted, context, bundle):
    plan = deepcopy(representative(adapted, 'S2.8.2')['plan'])
    original = plan['task']['workflow_target']
    invented = 'perform a new clinical diagnosis'

    def replace(value):
        if isinstance(value, dict):
            return {key: replace(item) for key, item in value.items()}
        if isinstance(value, list):
            return [replace(item) for item in value]
        return invented if value == original else value

    changed = replace(plan)
    for turn in changed['turns']:
        rebind_derivation_identities(turn)
    assert changed['task']['workflow_target'] == invented
    assert changed['turns'][-1]['decision']['workflow_target'] == invented
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(changed), context, bundle)


def test_actual_incident_on_undirected_symbol_case_keeps_the_request_and_explicit_proof(originals, adapted):
    key = next(key for key, row in originals.items() if row['row_id'] == INCIDENT_REGRESSION_ROW)
    original, result = originals[key], adapted[key]
    assert key[0] == 'S2.8.6'
    assert original['metadata']['request']['direction'] == 'incident'
    assert preserve_bytes(result['row']) == preserve_bytes(original)
    assert result['row']['messages'][-1]['content'] == original['messages'][-1]['content']
    plan = result['plan']
    assert plan['task']['request']['direction'] == plan['terminal']['result']['direction'] == 'incident'
    turn = plan['turns'][-1]
    packet = turn['direction_equivalence_proof']
    assert turn['derivations'] == [] and packet is not None
    assert packet['task']['request']['direction'] == packet['result']['direction'] == 'undirected'
    assert {name: value for name, value in packet['result'].items() if name != 'direction'} == {
        name: value for name, value in turn['result'].items() if name != 'direction'}
    assert packet['provenance'] == turn['provenance']
    assert packet['used_record_ids'] == turn['used_record_ids']
    assert all(item['directed'] is False for item in packet['basis']['layer_directed'])


@pytest.mark.parametrize('case', ['S2.8.19', 'S2.8.20'])
def test_empty_family_incident_direction_has_an_explicit_vacuous_scope_proof(case, adapted):
    choices = [result for key, result in adapted.items() if key[0] == case
               and result['plan']['task']['request']['direction'] == 'incident']
    assert choices
    packets = [packet for result in choices for _, raw, packet in equivalence_packets(result['plan'])
               if packet['result']['resolved_layer_ids'] == []]
    assert packets
    for packet in packets:
        assert packet['result']['degree'] == 0
        assert packet['basis']['resolved_layer_ids'] == []
        assert packet['basis']['layer_directed'] == []


@pytest.mark.parametrize('mutation', ['missing_packet', 'basis_layer', 'directed_basis', 'canonical_task',
                                      'canonical_degree', 'raw_derivations'])
def test_incident_direction_equivalence_cannot_omit_or_change_its_basis(validator, originals, adapted, context, bundle, mutation):
    key = next(key for key, row in originals.items() if row['row_id'] == INCIDENT_REGRESSION_ROW)
    plan = deepcopy(adapted[key]['plan'])
    turn = plan['turns'][-1]
    packet = turn['direction_equivalence_proof']
    assert packet is not None
    if mutation == 'missing_packet':
        turn['direction_equivalence_proof'] = None
    elif mutation == 'basis_layer':
        packet['basis']['resolved_layer_ids'] = ['unregistered:layer']
    elif mutation == 'directed_basis':
        packet['basis']['layer_directed'][0]['directed'] = True
    elif mutation == 'canonical_task':
        packet['task']['request']['direction'] = 'out'
    elif mutation == 'canonical_degree':
        packet['result']['degree'] += 1
    else:
        turn['derivations'] = deepcopy(packet['derivations'])
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(plan), context, bundle)


def test_directed_layers_cannot_use_the_undirected_equivalence_packet(validator, originals, adapted, context, bundle):
    source_key = next(key for key, row in originals.items() if row['row_id'] == INCIDENT_REGRESSION_ROW)
    packet = adapted[source_key]['plan']['turns'][-1]['direction_equivalence_proof']
    plan = deepcopy(representative(adapted, 'S2.8.31')['plan'])
    directed = {row['layer_id'] for row in plan['public_graph']['layers'] if row['directed']}
    assert directed & set(plan['turns'][-1]['result']['resolved_layer_ids'])
    assert plan['turns'][-1]['direction_equivalence_proof'] is None
    plan['turns'][-1]['direction_equivalence_proof'] = deepcopy(packet)
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(plan), context, bundle)


def test_partial_empty_population_count_cannot_drop_its_direction_equivalence(validator, adapted, context, bundle):
    plan = deepcopy(next(result['plan'] for key, result in adapted.items() if key[0] == 'S2.8.19'
                         and result['plan']['task']['request']['direction'] == 'incident'))
    partial = plan['turns'][-1]['partial_degree_proof']
    assert partial is not None and partial['direction_equivalence_proof'] is not None
    partial['direction_equivalence_proof'] = None
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(plan), context, bundle)


def test_family_validation_does_not_call_the_rollout_producer(validator, adapter, adapted, context, bundle, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('independent family validation called the producer')

    for name in ('compile_plan', 'decide', 'derivations', '_terminal', '_partial_degree'):
        monkeypatch.setattr(adapter, name, forbidden)
    for result in adapted.values():
        assert validator.validate_rollout_plan(result['plan'], context, bundle)['valid'] is True


def test_family_checker_does_not_capture_producer_function_aliases(validator):
    forbidden = {'s2_8_trace_rollout_v2', 's2_trace_policy_v2', 's2_trace_derivations_v2', 's2_trace_plan_v2'}
    tree = ast.parse(Path(validator.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert (node.module or '').rsplit('.', 1)[-1] not in forbidden
        elif isinstance(node, ast.Import):
            assert not {alias.name.rsplit('.', 1)[-1] for alias in node.names} & forbidden


@pytest.mark.parametrize('case', ['S2.8.1', 'S2.8.29', 'S2.8.30', 'S2.7.1'])
def test_protected_excluded_or_other_family_selection_fails_before_inventory_reads(builder, baseline, monkeypatch, case):
    inputs = Inputs(ROOT)

    def forbidden(*args, **kwargs):
        raise AssertionError('unapproved case attempted an input read')

    monkeypatch.setattr(inputs, 'verify', forbidden)
    with pytest.raises(ValueError):
        builder.select_inventory(inputs, baseline, case_ids=[case])


@pytest.mark.parametrize('change,value', [('case_id', 'S2.7.1'), ('split', 'test'), ('disposition', 'protected'),
                                       ('byte_offset', -1), ('byte_length', 0)])
def test_training_range_reader_rejects_invalid_scope_before_read(builder, inventory, change, value):
    record = deepcopy(inventory[0])
    record[change] = value
    with pytest.raises(ValueError):
        builder.read_training_row(io.BytesIO(), record)


@pytest.mark.parametrize('name', ['data/world_model_v4/eval', 'data/world_model_v4/eval_runs',
                                 'data/world_model_v4/corpora', 'site_data',
                                 'data/world_model_v4/diagnostics/s2_v2_baseline',
                                 'data/world_model_v4/diagnostics/s2_v2_trace_validation',
                                 'data/world_model_v4/diagnostics/s2_v2_s2_8_16_pilot'])
def test_rollout_output_aliases_cannot_overlap_protected_or_pinned_artifacts(builder, tmp_path, name):
    alias = tmp_path / 'unsafe-output'
    alias.symlink_to(ROOT / name, target_is_directory=True)
    with pytest.raises(ValueError):
        builder.output_path(Inputs(ROOT), alias / 'child')
