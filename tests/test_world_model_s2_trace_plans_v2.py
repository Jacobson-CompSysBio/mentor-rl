"""Source-executed trace plans, visible-prefix boundaries, and immutable receipts."""

from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path

import pytest

from runtime.world_model.s2_case_specs_v2 import SPEC_PATH, RENDERER_SLOTS, encoded, fingerprint
from runtime.world_model.s2_trace_fixtures_v2 import fixture_scenarios, source_fixture
from runtime.world_model.s2_trace_plan_v2 import (
    TracePlanError, build_trace_plan, render_turn, validate_trace_plan,
)
from runtime.world_model.s2_trace_policy_v2 import HiddenGraphAccess, TracePolicyError, decide


@pytest.fixture(scope='module')
def bundle():
    # Structural tests need the declared metadata, never training/evaluator rows.
    return json.loads(SPEC_PATH.read_text())


@pytest.fixture(scope='module')
def plans(bundle):
    return {example['name']: build_trace_plan(example['task'], example['executor'],
                observations=example['observations'], bundle=bundle)
            for example in fixture_scenarios(bundle)}


def scenario(bundle, name):
    return next(example for example in fixture_scenarios(bundle) if example['name'] == name)


def seal(document):
    document['plan_id'] = fingerprint({key: value for key, value in document.items() if key != 'plan_id'})
    return document


@pytest.mark.parametrize('number', range(1, 14))
def test_original_family_policies_execute_without_receiving_hidden_graph_data(plans, bundle, number):
    plan = plans[f'family_{number}_acquire']
    assert validate_trace_plan(plan, bundle=bundle) is plan
    assert plan['task']['family'] == f'S2.{number}'
    assert plan['turns'][-1]['decision']['kind'] == 'stop'
    assert plan['turns'][-1]['result'] is not None
    assert plan['tool_events']
    assert set(plan['public_graph']) == {'multiplex_id', 'graph_version', 'layers'}
    assert all(set(layer) == {'layer_id', 'directed'} for layer in plan['public_graph']['layers'])
    assert all(turn['policy_entrypoint'] for turn in plan['turns'])
    for index, turn in enumerate(plan['turns']):
        visible = [record['record_id'] for record in plan['records'] if record['available_at'] <= index]
        assert turn['visible_record_ids'] == visible
        assert set(turn['used_record_ids']) <= set(visible)
        assert list(render_turn(plan, index)) == list(RENDERER_SLOTS)


@pytest.mark.parametrize('attribute', ['multiplex_nodes', 'get_edge', 'source_pins', 'manifest_sha256'])
def test_public_policy_interface_denies_native_graph_access(bundle, attribute):
    public = scenario(bundle, 'family_1_acquire')['executor'].public
    with pytest.raises(HiddenGraphAccess, match='cannot read graph data'):
        getattr(public, attribute)
    layer = next(iter(public.layers.values()))
    with pytest.raises(HiddenGraphAccess, match='cannot read layer data'):
        getattr(layer, 'edges')
    with pytest.raises(TypeError):
        public.layers['invented'] = layer


def test_complete_page_chain_reuses_exact_returned_cursor_and_derives_unique_total(plans):
    plan = plans['family_3_acquire']
    assert len(plan['tool_events']) > 1
    previous_cursor = None
    members = set()
    for event in plan['tool_events']:
        assert event['call']['arguments']['cursor'] == previous_cursor
        collection = event['response']['result']['collection']
        assert collection['total_count'] is None
        members.update(item['gene_id'] for item in event['response']['result']['neighbors'])
        previous_cursor = collection['next_cursor']
    assert previous_cursor is None
    result = plan['turns'][-1]['result']
    assert result['collection']['complete'] is True
    assert result['collection']['total_count'] == len(members)
    assert {item['gene_id'] for item in result['neighbors']} == members
    assert any(node['operation'] == 'unique_gene_ids' for node in plan['turns'][-1]['derivations'])


def test_supplied_truncated_page_is_inventoried_before_its_continuation_call(plans):
    plan = plans['resume_supplied_prefix']
    supplied, = [record for record in plan['records'] if record['origin'] == 'supplied']
    inventory, = plan['turns'][0]['evidence_inventory']
    assert inventory['record_id'] == supplied['record_id']
    assert inventory['collection_state'] == 'truncated'
    assert inventory['total_count_known'] is False
    assert inventory['used_by_policy'] is True
    assert inventory['arguments'] == supplied['observation']['arguments']
    assert inventory['visible_result'] == supplied['observation']['result']
    rendered = render_turn(plan, 0)['evidence_inventory']
    assert encoded(inventory['arguments']).decode().strip() in rendered
    assert encoded(inventory['visible_result']).decode().strip() in rendered
    assert plan['tool_events'][0]['call']['arguments']['cursor'] == supplied['observation']['result']['collection']['next_cursor']


@pytest.mark.parametrize('name', ['family_2_bounded', 'family_4_bounded', 'family_5_bounded'])
def test_bounded_total_is_not_recomputed_from_the_displayed_subset(plans, name):
    result = plans[name]['turns'][-1]['result']
    assert result['collection']['mode'] == 'top_k'
    if name == 'family_2_bounded':
        # Existence-oriented layer scans stop at a witness, without an exact total.
        assert result['collection']['total_count'] is None
        assert result['supporting_layer_count'] is None
    else:
        assert result['collection']['total_count'] > result['collection']['returned_count']
    assert result['collection']['complete'] is False


def test_complete_supplied_evidence_avoids_redundant_acquisition(plans):
    plan = plans['reuse_supplied_edge']
    assert plan['tool_events'] == []
    assert len(plan['turns']) == 1
    assert plan['turns'][0]['used_record_ids'] == [plan['records'][0]['record_id']]
    assert plan['turns'][0]['decision']['kind'] == 'stop'


def test_bounded_empty_and_unknown_states_are_preserved(plans):
    bounded = plans['bounded_selection']['turns'][-1]['result']
    assert bounded['collection']['mode'] == 'top_k'
    empty = plans['empty_neighbors']['turns'][-1]['result']
    assert empty['neighbors'] == []
    assert empty['collection']['returned_count'] == empty['collection']['total_count'] == 0
    assert empty['collection']['complete'] is True
    missing = plans['missing_membership']['turns'][-1]
    assert missing['decision']['kind'] == 'defer'
    assert missing['decision']['status'] == 'not_found'
    assert missing['result'] is None


def test_retry_repeats_exact_call_once_and_keeps_failed_evidence_visible(plans):
    plan = plans['recovered_retry']
    first, retry = plan['tool_events']
    assert first['response']['status'] == 'error'
    assert first['call'] == retry['call']
    assert plan['turns'][1]['decision']['kind'] == 'retry'
    assert plan['turns'][1]['evidence_inventory'][0]['collection_state'] == 'failed'
    assert first['record_id'] not in plan['turns'][-1]['used_record_ids']
    assert plan['turns'][-1]['decision']['kind'] == 'stop'
    for name, calls in [('terminal_failure', 1), ('exhausted_retry', 2)]:
        terminal = plans[name]
        assert len(terminal['tool_events']) == calls
        assert terminal['turns'][-1]['decision']['kind'] == 'defer'
        assert terminal['turns'][-1]['decision']['status'] == 'error'
        assert terminal['turns'][-1]['result'] is None


def test_supplied_failure_controls_only_its_required_acquisition(plans):
    retried = plans['supplied_retry']
    assert retried['turns'][0]['decision']['kind'] == 'retry'
    assert len(retried['tool_events']) == 1
    assert retried['turns'][-1]['decision']['kind'] == 'stop'
    for name in ('supplied_terminal_failure', 'supplied_exhausted_failure'):
        plan = plans[name]
        assert plan['tool_events'] == []
        assert plan['turns'][0]['decision']['kind'] == 'defer'
        assert plan['turns'][0]['evidence_inventory'][0]['collection_state'] == 'failed'
    unrelated = plans['unrelated_supplied_failure']
    assert unrelated['tool_events'] == []
    assert unrelated['turns'][0]['decision']['kind'] == 'stop'
    failed = next(record for record in unrelated['records'] if record['observation']['status'] == 'error')
    assert failed['record_id'] not in unrelated['turns'][0]['used_record_ids']


def test_workflow_decision_names_its_later_step(plans):
    plan = plans['workflow_continue']
    decision = plan['turns'][-1]['decision']
    assert decision['kind'] == 'continue'
    assert decision['workflow_target'] == plan['task']['workflow_target']
    assert decision['workflow_target'] in render_turn(plan, len(plan['turns']) - 1)['decision']


@pytest.mark.parametrize('name', ['symbol_lookup', 'symbol_context', 'symbol_acquisition'])
def test_identity_records_carry_actual_registry_evidence_alongside_graph_evidence(plans, name):
    plan = plans[name]
    terminal = plan['turns'][-1]
    identity, = [item for item in terminal['identities'] if item['literal'].startswith('FIXTURE_')]
    assert identity['state'] == 'resolved'
    assert identity['gene_id'].startswith('ENSG')
    assert identity['registry_evidence_ids']
    provenance = terminal['provenance']
    assert provenance['registry'] and provenance['graph']
    assert set(identity['registry_evidence_ids']) <= {item['evidence_id'] for item in provenance['registry']}
    if name == 'symbol_acquisition':
        assert plan['tool_events'][0]['call']['name'] == 'lookup_human_gene_symbol'
        assert plan['turns'][0]['identities'][0]['state'] == 'unresolved'


@pytest.mark.parametrize('name,status', [('ambiguous_identity', 'ambiguous'), ('unknown_identity', 'not_found')])
def test_unresolved_identity_defers_without_graph_lookup(plans, name, status):
    plan = plans[name]
    assert [event['call']['name'] for event in plan['tool_events']] == ['lookup_human_gene_symbol']
    assert plan['turns'][-1]['decision']['kind'] == 'defer'
    assert plan['turns'][-1]['decision']['status'] == status
    assert plan['turns'][-1]['result'] is None


def test_visible_operands_support_union_intersection_rank_and_component_derivations(plans):
    expected = {'native_degree_derivation': {'set_union', 'list_length'},
                'family_7_acquire': {'set_intersection'},
                'histogram_rank_derivation': {'rank_from_histogram', 'exact_percentile', 'inclusive_hub_threshold'},
                'family_10_acquire': {'visible_component_edges', 'component_partition'}}
    for name, operations in expected.items():
        turn = plans[name]['turns'][-1]
        assert operations <= {node['operation'] for node in turn['derivations']}
        available = {'task', 'public_graph', *turn['visible_record_ids']}
        for node in turn['derivations']:
            assert {operand['source'] for operand in node['inputs']} <= available
            available.add(node['derivation_id'])


@pytest.mark.parametrize('mutation,match', [
    ('future_record', 'future evidence'), ('used_record', 'attribution'),
    ('interpretation', 'interpretation'),
    ('identity', 'identity mappings'), ('result', 'policy result'),
    ('decision', 'decision differs'), ('call', 'event differs'),
    ('operand', 'operand differs'), ('derived_value', 'derivation output'),
    ('missing_derivation', 'required derivation'),
])
def test_producer_rejects_changed_facts_even_after_rehashing_the_document(plans, mutation, match):
    plan = deepcopy(plans['native_degree_derivation'] if mutation in ('operand', 'derived_value', 'missing_derivation')
                    else plans['family_3_acquire'])
    terminal = plan['turns'][-1]
    if mutation == 'future_record':
        plan['turns'][0]['visible_record_ids'].append(plan['records'][0]['record_id'])
    elif mutation == 'used_record':
        terminal['used_record_ids'] = []
    elif mutation == 'interpretation':
        terminal['request_interpretation']['scope']['layer_id'] = 'invented-layer'
    elif mutation == 'identity':
        terminal['identities'][0]['gene_id'] = 'ENSG00000000000'
    elif mutation == 'result':
        terminal['result']['neighbors'] = []
    elif mutation == 'decision':
        terminal['decision']['kind'] = 'continue'
    elif mutation == 'call':
        plan['tool_events'][0]['call']['arguments']['cursor'] = 'invented-cursor'
    elif mutation == 'missing_derivation':
        terminal['derivations'].pop()
    else:
        node = terminal['derivations'][-1]
        if mutation == 'operand':
            node['inputs'][0]['value'] = []
        else:
            node['output'] += 1
        node['derivation_id'] = fingerprint({key: value for key, value in node.items() if key != 'derivation_id'})
    with pytest.raises(TracePlanError, match=match):
        validate_trace_plan(seal(plan))


def test_renderer_refuses_future_observations_and_never_prints_future_evidence_ids(plans):
    plan = plans['family_3_acquire']
    first_render = encoded(render_turn(plan, 0)).decode()
    for record in plan['records']:
        for channel in ('registry', 'graph'):
            for provenance in record['observation']['provenance'][channel]:
                assert provenance['evidence_id'] not in first_render
    corrupted = deepcopy(plan)
    corrupted['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    with pytest.raises(TracePlanError, match='future evidence'):
        render_turn(seal(corrupted), 0)


@pytest.mark.parametrize('split', ['validation', 'test', 'outer'])
def test_authoring_refuses_nontraining_fixtures_before_execution(bundle, split):
    example = scenario(bundle, 'family_1_acquire')
    with pytest.raises(TracePlanError, match='training fixtures only'):
        build_trace_plan(replace(example['task'], split=split), example['executor'], bundle=bundle)
    assert not example['executor']._attempts


def test_workflow_requires_a_named_next_step_and_call_budget_cannot_fabricate_completion(bundle):
    example = scenario(bundle, 'family_1_acquire')
    with pytest.raises(TracePlanError, match='named later step'):
        build_trace_plan(replace(example['task'], framing='step'), example['executor'], bundle=bundle)
    with pytest.raises(TracePlanError, match='exceeded max_calls'):
        build_trace_plan(example['task'], example['executor'], bundle=bundle, max_calls=0)


@pytest.mark.parametrize('field', ['answer', 'result', 'hidden_adjacency'])
def test_policy_rejects_nonliteral_task_fields(bundle, field):
    example = scenario(bundle, 'family_8_acquire')
    with pytest.raises(TracePolicyError, match='outside its literal request'):
        decide('S2.8', example['executor'].public, {**example['task'].request, field: {}}, {}, [])


def test_source_fixture_covers_training_groups_only():
    from runtime.world_model.s2_3_corpus import gene_group
    from runtime.world_model.s2_trace_fixtures_v2 import SEED
    view, registry, genes = source_fixture()
    assert all(gene_group(gene, SEED)[1] == 'train' for gene in genes)
    assert view.multiplex_nodes <= set(genes)
    assert set(registry.symbols_by_id) == set(genes)


def test_fixture_compilation_does_not_open_corpus_or_evaluator_bodies(bundle, monkeypatch):
    original = Path.open

    def guarded(path, *args, **kwargs):
        name = str(path.resolve())
        assert '/data/world_model_v4/eval/' not in name
        assert '/data/world_model_v4/corpora/' not in name
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', guarded)
    example = scenario(bundle, 'family_8_acquire')
    build_trace_plan(example['task'], example['executor'], bundle=bundle)


def test_fresh_source_execution_is_byte_deterministic(bundle):
    example = scenario(bundle, 'recovered_retry')
    first = build_trace_plan(example['task'], example['executor'], bundle=bundle)
    second = build_trace_plan(example['task'], example['executor'].fresh(), bundle=bundle)
    assert encoded(first) == encoded(second)
    assert [render_turn(first, index) for index in range(len(first['turns']))] == [
        render_turn(second, index) for index in range(len(second['turns']))]


def test_example_publication_and_fresh_check_are_deterministic_and_immutable(tmp_path):
    from scripts.build_world_model_s2_trace_plans import build, check
    first, second = tmp_path / 'first', tmp_path / 'second'
    report = build(first)
    assert build(second) == report
    assert check(first) == report
    assert report['production_qualified'] is False
    assert report['independent_trace_validation'] == 'pending_step_5'
    assert report['corpus_rows_modified'] == 0
    for name in ('manifest.json', 'plans.jsonl', 'rendered_turns.jsonl'):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    assert build(first) == report
    manifest = first / 'manifest.json'
    forged = deepcopy(report)
    forged['corpus_rows_modified'] += 1
    forged['build_id'] = fingerprint({key: value for key, value in forged.items() if key != 'build_id'})
    manifest.write_bytes(encoded(forged))
    with pytest.raises(ValueError):
        check(first)
    manifest.write_bytes(encoded(report))
    path = first / 'rendered_turns.jsonl'
    path.write_bytes(path.read_bytes() + b'{}\n')
    corrupted = path.read_bytes()
    with pytest.raises(ValueError):
        check(first)
    with pytest.raises(ValueError):
        build(first)
    assert path.read_bytes() == corrupted


@pytest.mark.parametrize('relative', ['data/world_model_v4/eval/trace_plans_forbidden',
                                     'data/world_model_v4/corpora/trace_plans_forbidden',
                                     'data/world_model_v4/diagnostics/s2_v2_baseline/trace_plans_forbidden'])
def test_publication_rejects_protected_destinations_before_writing(relative):
    from scripts.build_world_model_s2_trace_plans import ROOT, build
    path = ROOT / relative
    with pytest.raises(ValueError, match='protected|overlap|immutable'):
        build(path)


def test_publication_rejects_a_symlink_alias_for_the_protected_evaluator_tree(tmp_path):
    from scripts.build_world_model_s2_trace_plans import ROOT, build, check
    alias = tmp_path / 'evaluator-alias'
    alias.symlink_to(ROOT / 'data/world_model_v4/eval', target_is_directory=True)
    with pytest.raises(ValueError, match='protected evaluator'):
        build(alias / 'trace_plans_forbidden')
    with pytest.raises(ValueError, match='protected evaluator'):
        check(alias / 'trace_plans_forbidden')
