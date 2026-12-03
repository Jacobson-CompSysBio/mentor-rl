"""Independent edge-state, reference-order and saved-wire checks."""
from copy import deepcopy
import json

import pytest

from test_world_model_s2_1_production import fixture as native_fixture, gene
from test_world_model_source_foundation import built, source_config, ROOT
from runtime.world_model.full_source_views import task_view
from runtime.world_model.s2_1_production import build_case_rows, CASE_BINDINGS
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_corpus import _pair_group
from runtime.world_model.s2_edge_corpus import author, validate_candidate_row, SCOPE_RULE
from runtime.world_model.s2_full_source import stored_view
from runtime.world_model.s2_full_source_corpus import row_bytes
from runtime.world_model.s2_neighbors import NeighborIndex
from runtime.world_model.s2_production_adapter import flatten_row, tools_sha256
from runtime.world_model.s2_sources import GraphView, LayerGraph
from runtime.world_model.source_foundation import SourceFoundation, fingerprint


@pytest.fixture(scope='module')
def fixture():
    view, registry, contract = native_fixture()
    native_rows = {s: {r['metadata']['catalog_case_id']: r for r in build_case_rows(view, contract, split=s)}
                   for s in ('train', 'validation')}
    contract = dict(contract); contract['system_prompt'] += SCOPE_RULE
    parent = {'domain': 'native', 'view': view, 'native_index': NeighborIndex(view),
        'registry': registry, 'contract': contract, 'seed': 20261028,
        'representation': 'complete_fixture', 'receipt': {'fixture': True}, 'task_contexts': {}}
    config = {'family': 'S2.1', 'sampling': {'seed': 19}}
    # Exercise the reviewed case semantics independently of historical S1 builders.
    return parent, config, native_rows, load_case_specs(verify_inputs=False)


def make(fixture, case, split='train', pair=None):
    parent, config, native, bundle = fixture
    old = native[split][case]['metadata']
    pair = pair or old['gene_ids']
    unit, actual = _pair_group(pair, parent['seed'])
    assert actual == split
    coordinate = {'case': case, 'split': split, 'layer_id': old['layer_id'], 'gene_ids': pair,
                  'split_unit': unit, 'unit': fingerprint([old['layer_id'], pair]), 'sampling': {}}
    row, plan = author(coordinate, parent, bundle, config)
    saved = json.loads(row_bytes(row))
    validate_candidate_row(saved, {'native': parent}, config)
    meta = saved['metadata']
    routes = {'S2.1': {'contract_version': meta['tool_contract_version'],
        'system_prompt_sha256': meta['system_prompt_sha256'], 'tools_sha256': tools_sha256(saved['tools'])}}
    flat = flatten_row(saved, expected_split=split, contract_routes=routes)
    assert json.loads(flat['trace_json']) == row
    return row, plan


@pytest.mark.parametrize('split', ['train', 'validation'])
@pytest.mark.parametrize('number', range(1, 42))
def test_all_reviewed_source_and_execution_branches(fixture, number, split):
    row, plan = make(fixture, f'S2.1.{number}', split)
    assert row['metadata']['variant'] == CASE_BINDINGS[f'S2.1.{number}']['behavior']
    assert all(turn['visible_record_ids'] == [r['record_id'] for r in plan['records'] if r['available_at'] <= i]
               for i, turn in enumerate(plan['turns']))


def test_reverse_lookup_is_required_only_for_the_requested_predicate(fixture):
    ordinary, _ = make(fixture, 'S2.1.31')
    existence, _ = make(fixture, 'S2.1.38', pair=ordinary['metadata']['gene_ids'])
    calls = lambda r: [m['tool_call'] for m in r['messages'] if 'tool_call' in m]
    assert len(calls(ordinary)) == 2
    assert len(calls(existence)) == 1
    result = existence['messages'][-1]['content']['result']
    assert result['any_edge_exists'] is True and result['directionality'] is None
    assert len(result['coverage']['unchecked_pairs']) == 1


def test_new_source_adapter_supports_ascending_one_way_arrows(fixture):
    base, config, native, bundle = fixture
    parent = dict(base); view = base['view']; layer = 'TFs:brain'
    a, b = next((gene(i), gene(i + 1)) for i in range(610, 790)
                if _pair_group((gene(i), gene(i + 1)), base['seed'])[1] == 'train')
    edges = {**view.layers[layer].edges, (a, b): .12345}
    layers = {**view.layers, layer: LayerGraph(layer, True, edges, view.layers[layer].nodes | {a, b})}
    parent.update(view=GraphView(view.multiplex_id, 'b' * 64, layers), task_contexts={})
    parent['native_index'] = NeighborIndex(parent['view'])
    row, _ = make((parent, config, native, bundle), 'S2.1.31', pair=[a, b])
    assert row['messages'][-1]['content']['result']['directionality'] == 'forward_only'
    reverse, _ = make((parent, config, native, bundle), 'S2.1.32', pair=[b, a])
    assert reverse['messages'][-1]['content']['result']['directionality'] == 'reverse_only'
    assert reverse['metadata']['split_unit'] == row['metadata']['split_unit']


def test_csr_edge_adapter_keeps_membership_and_float32_truth(built):
    _, output, _ = built
    foundation = SourceFoundation(output, ROOT)
    view, index = stored_view(foundation, 'fixture_stored')
    parent = {'view': view, 'native_index': index, 'domain': 'stored'}
    layer = view.layer_order[0]
    scoped = task_view(parent, [layer])
    assert scoped.multiplex_nodes == view.multiplex_nodes
    for a in sorted(view.layers[layer].nodes):
        for b, weight in index.neighbors(layer, a, 'undirected'):
            response = scoped.get_edge(scoped.multiplex_id, layer, [b, a], evidence_id='ev_csr_check')
            assert response['result']['edge_exists'] is True
            assert response['result']['weight'] == weight
    assert list(scoped.layers[layer].edges) == sorted(scoped.layers[layer].edges)
    absent = next(g for g in view.multiplex_nodes if g not in view.layers[layer].nodes)
    member = next(iter(view.layers[layer].nodes))
    response = scoped.get_edge(scoped.multiplex_id, layer, [member, absent], evidence_id='ev_csr_absent')
    assert response['result']['edge_exists'] is False
    assert response['result']['not_in_layer_gene_ids'] == [absent]


def test_fabricated_native_weight_is_rejected(fixture):
    row, _ = make(fixture, 'S2.1.31')
    row['messages'][-1]['content']['result']['edge_results'][0]['weight'] = 999
    with pytest.raises(ValueError): validate_candidate_row(row, {'native': fixture[0]}, fixture[1])
