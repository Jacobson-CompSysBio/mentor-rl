"""Regression cases for reference order, all-scope reporting, and layer case."""

from copy import deepcopy
import json

import pytest

from runtime.world_model.s2_conventions_v2 import (
    CASE_IDS, DECISIONS, ConventionError, native_pair, validate_row_conventions,
)
from runtime.world_model.s2_sources import GraphView, LayerGraph
from runtime.world_model.s2_multiplex import MultiplexRuntime
from runtime.world_model.s2_1_production import _direction_result
from runtime.world_model.s2_2_corpus import _proofs, _remaining
from runtime.world_model.s2_13_corpus import _plan
from runtime.world_model.s2_corpus import _failure
from scripts.audit_world_model_s2_conventions import catalog_examples, projected_views, replay_row
from scripts.freeze_world_model_s2_baseline import Inputs, digest


@pytest.fixture
def view():
    a, b, c, d = (f'ENSG{number:011d}' for number in range(1, 5))
    specifications = [('HumanNetV3:string_ppi', False, {(a, b): .5}),
                      ('TFs:brain', True, {(b, a): .75}),
                      ('bulkPEN:test:tissue', False, {(a, b): .6, (c, d): .4}),
                      ('scPEN:test:region:cell', False, {(a, c): .8, (b, d): .3})]
    return GraphView('convention_fixture', 'a' * 64, {
        layer: LayerGraph(layer, directed, edges, frozenset(g for pair in edges for g in pair))
        for layer, directed, edges in specifications})


def make_row(view, case):
    a, b, c = (f'ENSG{number:011d}' for number in range(1, 4))
    reference = [b, a] if case != 'S2.13.20' else [c, a]
    meta = {'catalog_case_id': case, 'gene_ids': reference, 'graph_version': view.graph_version}
    observations, steps = [], []
    runtime = MultiplexRuntime(view)

    def observation(operation, arguments, response):
        return {'operation': operation, 'arguments': arguments, **response}

    def call(operation, arguments, response):
        steps.extend([{'role': 'assistant', 'thinking': 'Acquire the explicitly missing evidence.',
                       'tool_call': {'name': operation, 'arguments': deepcopy(arguments)}},
                      {'role': 'tool', 'name': operation, 'content': response}])
        if response['status'] != 'error':
            observations.append(observation(operation, arguments, response))

    if case == 'S2.1.37':
        meta['layer_id'] = view.layer_order[0]
        args = {'multiplex_id': view.multiplex_id, 'layer_id': meta['layer_id'], 'gene_ids': reference}
        supplied = []
        response = view.get_edge(**args, evidence_id='fixture_edge')
        call('get_edge', args, response)
        result = _direction_result(view, args, [response['result']], 'directionality')
        provenance = response['provenance']
    elif case.startswith('S2.2.'):
        args = {'multiplex_id': view.multiplex_id, 'gene_ids': reference,
                'layer_scope': {'kind': 'all', 'layer_ids': [], 'layer_family': None},
                'edge_query': 'any_direction', 'mode': 'complete', 'top_k': None}
        meta.update({key: value for key, value in args.items() if key != 'multiplex_id'})
        saved = {**args, 'layer_scope': {'kind': 'layers', 'layer_ids': [view.layer_order[0]], 'layer_family': None}}
        observations.append(observation('get_edge_layers', saved,
                                       runtime.get_edge_layers(**saved, evidence_id='fixture_saved')))
        supplied = deepcopy(observations)
        pending = _remaining(runtime, args, observations)
        if case == 'S2.2.16':
            call('get_edge_layers', pending, _failure(1))
        call('get_edge_layers', pending, runtime.get_edge_layers(**pending, evidence_id='fixture_remaining'))
        result = runtime.get_edge_layers(**args, evidence_id='fixture_atomic')['result']
        _, _, _, provenance = _proofs(runtime, args, observations)
    else:
        bulk, single = view.layer_order[-2:]
        primary, other = (single, bulk) if case == 'S2.13.19' else (bulk, single)
        args = {'multiplex_id': view.multiplex_id, 'layer_id': primary, 'gene_ids': reference}
        source = {**args, 'layer_id': other}
        task = {'question_kind': 'edge_support', 'claim': 'context_predictive_expression',
                'subjects': [source, args], 'statement': None, 'graph_claim': None, 'graph_truth_scope': None}
        request = {'genes': reference, 'multiplex_id': view.multiplex_id, 'layer_id': primary, 'direction': None}
        meta.update(layer_id=primary, request=request, **task)
        observations.append(observation('get_edge', source, view.get_edge(**source, evidence_id='fixture_supplied')))
        supplied = deepcopy(observations)
        call('get_edge', args, view.get_edge(**args, evidence_id='fixture_primary'))
        proof, _ = _plan(view, request, observations, task)
        result, provenance = proof.result, proof.provenance
    final = {'status': 'resolved', 'result': result, 'provenance': provenance,
             'continuation_decision': DECISIONS[case], 'blocked_reason': None, 'summary': 'Fixture evidence.'}
    user = f"Use reference {reference} in {meta.get('layer_id', 'all registered layers')}."
    return {'row_id': 'fixture_' + case, 'metadata': meta, 'tools': [], 'messages': [
        {'role': 'system', 'content': 'Fixture convention instructions.'},
        {'role': 'harness', 'content': json.dumps({'observations': supplied})},
        {'role': 'user', 'content': user}, *steps,
        {'role': 'assistant', 'thinking': 'Keep request and acquisition scopes distinct.', 'content': final}]}


@pytest.mark.parametrize('case', CASE_IDS)
def test_approved_field_conventions_pass_source_replay_without_mutation(view, case):
    row = make_row(view, case)
    before = deepcopy(row)
    facts = replay_row(row, view)
    assert facts['descending_reference'] is True
    assert row == before
    assert facts['failed_calls_checked'] == (1 if case == 'S2.2.16' else 0)


@pytest.mark.parametrize('field', ['outer', 'coverage', 'native'])
def test_undirected_reference_and_native_order_are_not_interchangeable(view, field):
    row = make_row(view, 'S2.1.37')
    result = row['messages'][-1]['content']['result']
    if field == 'outer':
        result['gene_ids'].sort()
    elif field == 'coverage':
        result['coverage']['requested_pairs'][0].sort()
    else:
        result['edge_results'][0]['gene_ids'].reverse()
    with pytest.raises(ConventionError):
        validate_row_conventions(row, view)


@pytest.mark.parametrize('case', ['S2.2.6', 'S2.2.16'])
@pytest.mark.parametrize('scope', ['expanded_all', 'remaining_call'])
def test_final_all_selector_cannot_be_replaced_by_an_explicit_scope(view, case, scope):
    row = make_row(view, case)
    layers = list(view.layer_order) if scope == 'expanded_all' else list(view.layer_order[1:])
    row['messages'][-1]['content']['result']['layer_scope'] = {'kind': 'layers', 'layer_ids': layers, 'layer_family': None}
    with pytest.raises(ConventionError, match='original all selector'):
        validate_row_conventions(row, view)


def test_acquisition_scope_cannot_be_promoted_to_final_request_scope(view):
    row = make_row(view, 'S2.2.6')
    row['messages'][-1]['content']['provenance']['graph'][-1]['layer_scope'] = {
        'kind': 'all', 'layer_ids': [], 'layer_family': None}
    with pytest.raises(ConventionError, match='actual acquisition scope'):
        validate_row_conventions(row, view)


def test_all_coverage_requires_manifest_order(view):
    row = make_row(view, 'S2.2.6')
    row['messages'][-1]['content']['result']['coverage']['checked_layer_ids'].reverse()
    with pytest.raises(ConventionError, match='manifest order'):
        validate_row_conventions(row, view)


@pytest.mark.parametrize('field', ['metadata', 'user', 'call', 'result', 'card', 'observation'])
def test_layer_id_case_is_exact_in_every_location(view, field):
    row = make_row(view, 'S2.13.19')
    layer = row['metadata']['layer_id']
    if field == 'metadata':
        row['metadata']['layer_id'] = layer.lower()
    elif field == 'user':
        row['messages'][2]['content'] = row['messages'][2]['content'].replace(layer, layer.lower())
    elif field == 'call':
        row['messages'][3]['tool_call']['arguments']['layer_id'] = layer.lower()
    elif field == 'result':
        row['messages'][-1]['content']['result']['layer_id'] = layer.lower()
    elif field == 'card':
        row['messages'][-1]['content']['result']['claim_cards'][-1]['subject']['layer_id'] = layer.lower()
    else:
        context = json.loads(row['messages'][1]['content'])
        context['observations'][0]['arguments']['layer_id'] = view.layer_order[-2].lower()
        row['messages'][1]['content'] = json.dumps(context)
    with pytest.raises(ConventionError, match='layer-ID|layer IDs|layer spelling'):
        validate_row_conventions(row, view)


def test_layer_family_labels_keep_their_separate_lowercase_vocabulary(view):
    row = make_row(view, 'S2.13.19')
    validate_row_conventions(row, view)
    assert [c['subject']['layer_family'] for c in row['messages'][-1]['content']['result']['claim_cards']] == ['bulk_pen', 'scpen']


def test_native_runtime_does_not_resolve_case_folded_layer_aliases(view):
    layer = view.layer_order[-1]
    response = view.get_edge(view.multiplex_id, layer.lower(),
                             [f'ENSG{number:011d}' for number in (1, 2)], evidence_id='fixture_case')
    assert response['status'] == 'not_found'
    assert response['result']['issue_code'] == 'UNKNOWN_LAYER'
    assert response['result']['arguments']['layer_id'] == layer.lower()


def test_claim_subject_order_cannot_be_swapped(view):
    row = make_row(view, 'S2.13.19')
    row['messages'][-1]['content']['result']['claim_cards'].reverse()
    with pytest.raises(ConventionError, match='declared subject order'):
        validate_row_conventions(row, view)


def test_directed_endpoint_order_is_not_sorted(view):
    reference = [f'ENSG{number:011d}' for number in (2, 1)]
    assert native_pair(view, 'TFs:brain', reference) == reference
    assert native_pair(view, view.layer_order[0], reference) == sorted(reference)


def test_native_replay_rejects_a_wrong_directed_orientation(view):
    row = make_row(view, 'S2.2.6')
    layer = next(item for item in row['messages'][-1]['content']['result']['layer_results'] if item['directed'])
    layer['edges'][0]['gene_ids'].sort()
    with pytest.raises(ValueError, match='final result differs'):
        replay_row(row, view)


def test_native_replay_rejects_an_invented_weight(view):
    row = make_row(view, 'S2.1.37')
    row['messages'][-1]['content']['result']['edge_results'][0]['weight'] += 1
    with pytest.raises(ValueError, match='final result differs'):
        replay_row(row, view)


def test_retry_arguments_cannot_change(view):
    row = make_row(view, 'S2.2.16')
    row['messages'][5]['tool_call']['arguments']['gene_ids'].reverse()
    with pytest.raises(ValueError, match='retry changed'):
        replay_row(row, view)


def test_profile_does_not_silently_normalize_other_cases(view):
    row = make_row(view, 'S2.1.37')
    row['metadata']['catalog_case_id'] = 'S2.1.1'
    with pytest.raises(ConventionError, match='outside this convention profile'):
        validate_row_conventions(row, view)


def test_projected_native_views_preserve_only_audited_pairs_and_full_membership(view, tmp_path):
    layers = []
    for index, (name, layer) in enumerate(view.layers.items()):
        path = tmp_path / f'layer_{index}.tsv'
        path.write_text('from\tto\tweight\n' + ''.join(f'{a}\t{b}\t{json.dumps(w)}\n' for (a, b), w in layer.edges.items()))
        layers.append({'layer_id': name, 'directed': layer.directed, 'source_path': str(path), 'source_sha256': digest(path.read_bytes())})
    spec = {'descriptor': {'multiplex_id': view.multiplex_id, 'layers': layers}}
    row = make_row(view, 'S2.1.37')
    views, reports = projected_views({view.graph_version: spec}, [row], Inputs(tmp_path), lambda message: None)
    projected = views[view.graph_version]
    query = row['metadata']['gene_ids']
    for layer in view.layer_order:
        args = {'multiplex_id': view.multiplex_id, 'layer_id': layer, 'gene_ids': query, 'evidence_id': 'same_evidence'}
        assert projected.get_edge(**args) == view.get_edge(**args)
    assert len(reports) == len(view.layers)


def test_catalog_parser_preserves_the_five_approved_requests():
    from scripts.audit_world_model_s2_conventions import ROOT
    specs = {spec['graph_version']: spec for spec in (
        json.loads((ROOT / name).read_text()) for name in ('runtime/world_model/s2_v1_sources.json',
                                                         'runtime/world_model/s2_12_v1_sources.json'))}
    rows = catalog_examples(ROOT / 'agents/world_model_v3_curriculum/S2-question-classes.md', specs)
    assert [row['metadata']['catalog_case_id'] for row, _ in rows] == list(CASE_IDS)
    for row, identity in rows:
        assert identity['line_start'] > 0 and len(identity['section_sha256']) == 64
        assert row['metadata']['gene_ids'] == row['messages'][-1]['content']['result']['gene_ids']


def test_projection_verifies_unqueried_source_bytes_too(view, tmp_path):
    a, b, c, d = (f'ENSG{number:011d}' for number in range(1, 5))
    path = tmp_path / 'native.tsv'
    path.write_text(f'from\tto\tweight\n{a}\t{b}\t0.5\n{c}\t{d}\t0.1\n')
    expected = digest(path.read_bytes())
    path.write_text(path.read_text().replace('0.1', '0.2'))
    spec = {'descriptor': {'multiplex_id': view.multiplex_id, 'layers': [{
        'layer_id': view.layer_order[0], 'directed': False,
        'source_path': str(path), 'source_sha256': expected}]}}
    with pytest.raises(ValueError, match='pinned input changed'):
        projected_views({view.graph_version: spec}, [make_row(view, 'S2.1.37')],
                        Inputs(tmp_path), lambda message: None)
