"""Source replay, causal prefixes, and attributed arithmetic for trace plans."""

from copy import deepcopy
from dataclasses import replace
from fractions import Fraction
import json

import pytest

from runtime.world_model.s2_case_specs_v2 import fingerprint, load_case_specs, RENDERER_SLOTS
from runtime.world_model.s2_trace_fixtures_v2 import fixture_scenarios, source_fixture, PPI, TF
from runtime.world_model.s2_trace_plan_v2 import build_trace_plan, render_turn, validate_trace_plan, TracePlanError
from runtime.world_model.s2_trace_policy_v2 import HiddenGraphAccess, PublicGraph, TracePolicyError
from runtime.world_model.s2_trace_tools_v2 import FixtureExecutor


@pytest.fixture(scope='module')
def bundle():
    return load_case_specs(verify_inputs=False)


@pytest.fixture(scope='module')
def examples(bundle):
    return {example['name']: example for example in fixture_scenarios(bundle)}


@pytest.fixture(scope='module')
def plans(bundle, examples):
    return {name: build_trace_plan(example['task'], example['executor'].fresh(),
            observations=example['observations'], bundle=bundle) for name, example in examples.items()}


def seal(plan):
    plan['plan_id'] = fingerprint({key: value for key, value in plan.items() if key != 'plan_id'})
    return plan


@pytest.mark.parametrize('number', range(1, 14))
def test_all_family_adapters_execute_without_private_graph_access(number, plans, bundle):
    plan = plans[f'family_{number}_acquire']
    assert plan['task']['family'] == f'S2.{number}'
    assert plan['turns'][-1]['decision']['kind'] == 'stop'
    assert plan['turns'][-1]['result'] is not None
    assert plan['tool_events']
    assert validate_trace_plan(plan, bundle=bundle) is plan
    for index in range(len(plan['turns'])):
        assert list(render_turn(plan, index)) == RENDERER_SLOTS


def test_examples_replay_exact_original_source_tools_with_identical_bytes(examples, plans, bundle):
    for name, example in examples.items():
        before = deepcopy(example['observations'])
        repeated = build_trace_plan(example['task'], example['executor'].fresh(), observations=before, bundle=bundle)
        assert repeated == plans[name]
        assert before == example['observations']
        replay = example['executor'].fresh()
        for observation in example['observations']:
            replay.verify_observation(observation)
        for event in repeated['tool_events']:
            response = event['response']
            provenance = response['provenance']['graph'] or response['provenance']['registry']
            evidence_id = provenance[0]['evidence_id'] if provenance else 'unused_failed_acquisition'
            assert replay.execute(event['call'], evidence_id) == response


def test_policy_view_has_no_memberships_adjacency_or_tool_methods():
    view, _, _ = source_fixture()
    public = PublicGraph.from_view(view)
    for name in ('multiplex_nodes', 'get_edge', 'source_pins', 'index'):
        with pytest.raises(HiddenGraphAccess):
            getattr(public, name)
    for name in ('edges', 'nodes'):
        with pytest.raises(HiddenGraphAccess):
            getattr(public.layers[PPI], name)
    assert 'edges' not in json.dumps(public.to_dict())
    assert public.layers[TF].directed is True


def test_symbol_resolution_cannot_appear_before_the_registry_response(plans):
    plan = plans['symbol_lookup']
    first, second = plan['turns'][:2]
    assert first['identities'][0]['state'] == 'unresolved'
    assert first['identities'][0]['gene_id'] is None
    assert second['identities'][0]['state'] == 'resolved'
    gene = second['identities'][0]['gene_id']
    assert gene not in json.dumps(render_turn(plan, 0))
    assert gene in json.dumps(render_turn(plan, 1))
    assert second['identities'][0]['registry_evidence_ids']


def test_reuse_and_failure_retry_decisions_follow_visible_observations(plans):
    assert not plans['reuse_supplied_edge']['tool_events']
    recovered = plans['recovered_retry']
    assert [turn['decision']['kind'] for turn in recovered['turns']] == ['call', 'retry', 'stop']
    assert recovered['tool_events'][0]['call'] == recovered['tool_events'][1]['call']
    assert recovered['turns'][0]['evidence_inventory'] == []
    assert recovered['turns'][1]['evidence_inventory'][0]['collection_state'] == 'failed'
    assert not recovered['turns'][1]['used_record_ids']
    for name in ('terminal_failure', 'exhausted_retry'):
        terminal = plans[name]['turns'][-1]
        assert terminal['result'] is None
        assert terminal['decision']['kind'] == 'defer'
        assert terminal['decision']['status'] == 'error'


def test_pages_keep_opaque_cursors_and_accumulate_visible_members(plans):
    plan = plans['family_3_acquire']
    assert len(plan['tool_events']) > 1
    for first, second in zip(plan['tool_events'], plan['tool_events'][1:]):
        assert second['call']['arguments']['cursor'] == first['response']['result']['collection']['next_cursor']
    result = plan['turns'][-1]['result']
    pages = [event['response']['result']['neighbors'] for event in plan['tool_events']]
    assert {row['gene_id'] for page in pages for row in page} == {row['gene_id'] for row in result['neighbors']}
    assert result['collection']['returned_count'] == len(result['neighbors'])
    assert result['collection']['total_count'] == len(result['neighbors'])
    bounded = plans['bounded_selection']['turns'][-1]['result']
    assert bounded['collection']['mode'] == 'top_k'
    assert bounded['collection']['complete'] is False
    assert len(bounded['neighbors']) < len(result['neighbors'])


def test_existence_stops_on_a_witness_without_inventing_the_reverse_answer(plans):
    existence, directionality = plans['existence_witness'], plans['directionality']
    assert len(existence['tool_events']) == 1
    assert len(directionality['tool_events']) == 2
    result = existence['turns'][-1]['result']
    assert result['any_edge_exists'] is True
    assert result['both_directions_exist'] is None
    assert result['edge_results'][-1]['edge_exists'] is None
    assert directionality['turns'][-1]['result']['both_directions_exist'] is True


def test_derived_count_lists_native_union_operands_and_exact_rank_support(plans):
    plan = plans['native_degree_derivation']
    final = plan['turns'][-1]
    operations = [node['operation'] for node in final['derivations']]
    assert 'set_union' in operations
    count = next(node for node in final['derivations'] if node['output_path'] == '/degree')
    assert count['operation'] == 'list_length'
    assert count['output'] == len(count['inputs'][0]['value'])
    native = plan['records'][0]['observation']['result']['neighbors']
    assert count['inputs'][0]['value'] == sorted({row['gene_id'] for row in native})
    ranked = plans['histogram_rank_derivation']['turns'][-1]
    assert 'rank_from_histogram' in {node['operation'] for node in ranked['derivations']}
    rank = ranked['result']['rank_support']
    lower, equal, total = (rank[key] for key in ('lower_degree_count', 'equal_degree_count', 'population_count'))
    exact = Fraction(50) if total == 1 else Fraction(100 * (2 * lower + equal - 1), 2 * (total - 1))
    threshold = ranked['result']['hub_policy']['threshold_percentile']
    assert ranked['result']['hub_like'] == (exact >= threshold)


def test_component_and_intersection_nodes_retain_their_member_operands(plans):
    component = plans['family_10_acquire']['turns'][-1]
    partition = next(node for node in component['derivations'] if node['operation'] == 'component_partition')
    assert partition['inputs'][0]['value'] == component['result']['layer_gene_ids']
    assert partition['inputs'][1]['value']
    assert partition['output'] == component['result']['components']
    intersection = next(node for node in plans['family_7_acquire']['turns'][-1]['derivations']
                        if node['operation'] == 'set_intersection')
    operands = [set(item['value']) for item in intersection['inputs']]
    assert intersection['output'] == sorted(operands[0].intersection(*operands[1:]))


def test_stop_continue_defer_and_empty_results_remain_distinct(plans):
    assert plans['workflow_continue']['turns'][-1]['decision']['workflow_target'] == 'fixture evidence comparison'
    empty = plans['empty_neighbors']['turns'][-1]
    assert empty['decision']['kind'] == 'stop'
    assert empty['result']['neighbors'] == []
    blocked = plans['missing_membership']['turns'][-1]
    assert blocked['decision']['kind'] == 'defer' and blocked['result'] is None
    assert blocked['missing_work']['issue_code']
    assert plans['ambiguous_identity']['turns'][-1]['decision']['status'] == 'ambiguous'
    assert not plans['invalid_literal_scope']['tool_events']


@pytest.mark.parametrize('mutation,message', [
    ('future', 'future evidence'), ('operand', 'operand differs'), ('value', 'output differs'),
    ('decision', 'decision differs'), ('provenance', 'provenance differs'),
    ('event', 'event differs'), ('completion', 'completion rule'), ('classification', 'binding differs'),
])
def test_corruption_is_rejected_after_rehashing_the_envelope(plans, bundle, mutation, message):
    plan = deepcopy(plans['family_8_acquire'])
    if mutation == 'future':
        plan['turns'][0]['visible_record_ids'].append(plan['records'][0]['record_id'])
    elif mutation in ('operand', 'value'):
        node = next(n for n in plan['turns'][-1]['derivations'] if n['operation'] == 'exact_percentile')
        if mutation == 'operand':
            node['inputs'][0]['value']['population_count'] += 1
        else:
            node['output'] += 1
        node['derivation_id'] = fingerprint({k: v for k, v in node.items() if k != 'derivation_id'})
    elif mutation == 'decision':
        plan['turns'][0]['decision']['reason_code'] = 'MADE_UP'
    elif mutation == 'provenance':
        plan['turns'][-1]['provenance']['graph'][0]['evidence_id'] = 'future'
    elif mutation == 'event':
        plan['tool_events'][0]['call']['arguments']['direction'] = 'out'
    elif mutation == 'completion':
        plan['turns'][-1]['decision']['kind'] = 'continue'
    else:
        plan['disposition'] = 'editable' if plan['disposition'] == 'protected' else 'protected'
    with pytest.raises(TracePlanError, match=message):
        validate_trace_plan(seal(plan), bundle=bundle)


def test_renderer_refuses_changed_inventory_or_nonexistent_evidence(plans):
    plan = deepcopy(plans['family_8_acquire'])
    plan['turns'][-1]['evidence_inventory'][0]['evidence_ids'] = ['nonexistent']
    with pytest.raises(TracePlanError, match='inventory differs'):
        render_turn(seal(plan), len(plan['turns']) - 1)


def test_source_context_cannot_be_forged(examples, bundle):
    example = examples['reuse_supplied_edge']
    observations = deepcopy(example['observations'])
    observations[0]['result']['weight'] += 1
    with pytest.raises(TracePolicyError, match='differs from fixture'):
        build_trace_plan(example['task'], example['executor'].fresh(), observations=observations, bundle=bundle)


def test_stale_graph_evidence_is_attributed_but_does_not_replace_current_acquisition(examples, bundle):
    from runtime.world_model.s2_sources import GraphView
    view, registry, _ = source_fixture()
    old = GraphView(view.multiplex_id, fingerprint(['old', view.graph_version]), view.layers)
    executor = FixtureExecutor(view, registry=registry, other_views=[old])
    task = examples['family_1_acquire']['task']
    saved = executor.observation('get_edge', task.request, 'ev_old_fixture', graph_version=old.graph_version)
    plan = build_trace_plan(task, executor, observations=[saved], bundle=bundle)
    assert len(plan['tool_events']) == 1
    first = plan['turns'][0]['evidence_inventory'][0]
    assert first['graph_version_relation'] == 'different' and first['used_by_policy'] is False
    assert first['evidence_ids'] == ['ev_old_fixture']


@pytest.mark.parametrize('change,message', [
    ('split', 'training fixtures'), ('workflow', 'named later step'), ('budget', 'max_calls'),
    ('private_request', 'literal request interface'), ('private_option', 'non-request policy options'),
])
def test_authoring_rejects_invalid_scope_and_hidden_answer_labels(examples, bundle, change, message):
    example = examples['family_8_acquire']
    task = example['task']
    kwargs = {}
    if change == 'split':
        task = replace(task, split='test')
    elif change == 'workflow':
        task = replace(task, framing='step')
    elif change == 'budget':
        kwargs['max_calls'] = 0
    elif change == 'private_request':
        task = replace(task, request={**task.request, 'degree': 999})
    else:
        task = replace(task, options={'neighbor_counts': [999]})
    with pytest.raises((TracePolicyError, TracePlanError), match=message):
        build_trace_plan(task, example['executor'].fresh(), bundle=bundle, **kwargs)


def test_a_family_without_a_lookup_tool_requires_supplied_identity_evidence(examples, bundle):
    example = examples['symbol_context']
    with pytest.raises(TracePlanError, match='undeclared tool'):
        build_trace_plan(example['task'], example['executor'].fresh(), bundle=bundle)


def test_excluded_designs_are_not_compiled(examples, bundle):
    task = replace(examples['family_8_acquire']['task'], case_id='S2.8.29')
    with pytest.raises(ValueError, match='excluded'):
        build_trace_plan(task, examples['family_8_acquire']['executor'].fresh(), bundle=bundle)


@pytest.mark.parametrize('case_id', ('S2.1.37', 'S2.2.6', 'S2.2.16', 'S2.13.19', 'S2.13.20'))
def test_the_five_frozen_conventions_survive_reference_execution(case_id, plans, examples):
    from runtime.world_model.s2_conventions_v2 import validate_row_conventions
    plan = plans['convention_' + case_id]
    task = plan['task']
    source = task['request']
    metadata = {'catalog_case_id': case_id, 'graph_version': plan['public_graph']['graph_version'],
                'gene_ids': source.get('gene_ids', source.get('genes')), **task['options']}
    if 'layer_id' in source:
        metadata['layer_id'] = source['layer_id']
    if 'layer_scope' in source:
        metadata['layer_scope'] = source['layer_scope']
    if case_id.startswith('S2.13.'):
        metadata['request'] = source
    messages = [{'role': 'harness', 'content': json.dumps({'observations': examples['convention_' + case_id]['observations']})},
                {'role': 'user', 'content': json.dumps({'request': source, 'options': task['options']})}]
    for event in plan['tool_events']:
        messages.extend([{'role': 'assistant', 'tool_call': event['call']},
                         {'role': 'tool', 'name': event['call']['name'], 'content': event['response']}])
    final = plan['turns'][-1]
    messages.append({'role': 'assistant', 'content': {'status': final['decision']['status'],
                     'result': final['result'], 'provenance': final['provenance'],
                     'continuation_decision': final['decision']['kind'], 'blocked_reason': None}})
    row = {'row_id': plan['plan_id'], 'metadata': metadata, 'messages': messages}
    assert validate_row_conventions(row, examples['convention_' + case_id]['executor']._view)
