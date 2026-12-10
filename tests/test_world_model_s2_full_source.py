"""Source-representation and lossless wire checks on independently built CSR."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_world_model_source_foundation import source_config, built
from runtime.world_model.s2_2_identity import RegistryContext
from runtime.world_model.s2_4_case_repairs import load_build_contract
from runtime.world_model.s1_prompt_banks import load_s2_prompt_banks
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_full_source import CatalogWire, stored_view
from runtime.world_model.s2_full_source_corpus import author, draw_frame, restore_row_order, row_bytes, validate_candidate_row
from runtime.world_model.s2_neighbor_layers import NeighborLayersRuntime
from runtime.world_model.s2_neighbors import NeighborIndex
from runtime.world_model.s2_production_adapter import flatten_row, tools_sha256
from runtime.world_model.s2_reasoning_checks_v4 import unseen_values
from runtime.world_model.s2_sources import GraphView, LayerGraph
from runtime.world_model.s2_trace_policy_v2 import PublicGraph
from runtime.world_model.source_foundation import SourceFoundation, REPRESENTATION, gene_split

ROOT = Path(__file__).resolve().parents[1]


def saved_production_row(row):
    """Exercise the persisted wire through the trainer's actual row adapter."""
    saved = json.loads(row_bytes(row))
    meta = saved['metadata']
    route = {meta['question_family']: {
        'contract_version': meta['tool_contract_version'],
        'system_prompt_sha256': meta['system_prompt_sha256'],
        'tools_sha256': tools_sha256(saved['tools']),
    }}
    flat = flatten_row(saved, expected_split=meta['split'], contract_routes=route)
    assert json.loads(flat['trace_json']) == row
    assert list(saved) == list(row)
    assert list(saved['messages'][-1]['content']) == list(row['messages'][-1]['content'])
    assert saved == row
    return saved


def check_sorted_legacy_copy(row):
    original_bytes = json.dumps(row, sort_keys=True).encode()
    original = json.loads(original_bytes)
    with pytest.raises(ValueError, match='production row field order changed'):
        saved_production_row(original)
    restored = saved_production_row(restore_row_order(original))
    assert restored == row
    assert json.dumps(original, sort_keys=True).encode() == original_bytes


@pytest.mark.parametrize('amount', [2, 5, 10])
def test_layer_stratification_has_correct_inclusion_probabilities(amount):
    frame = {f'{layer}{i}': {'sampling': {'anchor_layer': layer}}
             for layer, size in [('a', 1), ('b', 3), ('c', 6)] for i in range(size)}
    config = {'sampling': {'seed': 19, 'frame_allocation': 'anchor_layer_stratified'}}
    selected, probabilities, sizes = draw_frame(frame, amount, 'S2.4.13', 'train', config)
    assert len(set(selected)) == amount
    if amount >= len(sizes):
        assert {frame[key]['sampling']['anchor_layer'] for key in selected} == set(sizes)
    for key in selected:
        n = sizes[frame[key]['sampling']['anchor_layer']]
        expected = 2 / (3 * n) if amount == 2 else 1 / n + (1 - 1 / n) * (amount - 3) / 7
        assert probabilities[key] == pytest.approx(expected)
    assert draw_frame(frame, amount, 'S2.4.13', 'train', config) == (selected, probabilities, sizes)


@pytest.fixture
def source(built):
    config, output, _ = built
    f = SourceFoundation(output, ROOT)
    view, index = stored_view(f, 'fixture_stored')
    return f, view, index, config


def test_stored_tf_label_does_not_create_directed_arcs(source):
    f, view, index, _ = source
    assert view.multiplex_nodes == frozenset(f.graph.genes)
    assert view.layers['TFs:brain'].directed is False
    assert index.directions('TFs:brain') == ('undirected',)
    with pytest.raises(ValueError, match='no native in/out'):
        index.neighbors('TFs:brain', f.graph.genes[0], 'in')
    assert index.neighbors(view.layer_order[0], f.graph.genes[0], 'undirected') == ((f.graph.genes[1], 0.0),)


def test_global_membership_is_independent_of_selected_layers(source):
    _, view, index, _ = source
    layer = view.layer_order[0]
    elsewhere = next(g for g in view.multiplex_nodes if g not in view.layers[layer].nodes)
    runtime = NeighborLayersRuntime(view, index=index)
    scope = {'kind': 'layers', 'layer_ids': [layer], 'layer_family': None}
    result = runtime.get_neighbor_layers(**runtime.arguments(elsewhere, scope, 'incident'), evidence_id='ev_fixture')
    assert result['status'] == 'resolved'
    assert result['result']['neighbors'] == []
    assert result['result']['layers_without_gene'] == [layer]
    assert result['result']['missing_gene_ids'] == []


def test_catalog_codec_roundtrips_all_layers_and_absence_exceptions(source):
    _, view, _, _ = source
    wire = CatalogWire(view, REPRESENTATION)
    names = list(view.layer_order)
    truth = {'coverage': {'requested_layer_ids': names, 'checked_layer_ids': names, 'unchecked_layer_ids': []},
             'layers_without_gene': names[1:],
             'layer_results': [{'layer_id': n, 'directed': False, 'not_in_layer_gene_ids': [] if i == 0 else ['ENSG00000000001']}
                               for i, n in enumerate(names)]}
    compact = wire.pack(truth)
    assert isinstance(compact['coverage']['requested_layer_ids'], dict)
    assert compact['layers_without_gene']['except_layer_ids'] == [names[0]]
    assert len(compact['layer_results']['exceptions']) == 1
    assert wire.unpack(compact) == truth


def test_codec_preserves_noncanonical_list_order_and_duplicates(source):
    _, view, _, _ = source
    wire = CatalogWire(view, REPRESENTATION)
    for values in (list(reversed(view.layer_order)), [view.layer_order[0]] * 3):
        truth = {'checked_layer_ids': values}
        assert wire.unpack(wire.pack(truth)) == truth


def test_catalog_reference_corruption_is_rejected(source):
    _, view, _, _ = source
    wire = CatalogWire(view, REPRESENTATION)
    truth = wire.pack({'checked_layer_ids': list(view.layer_order)})
    truth['checked_layer_ids']['layer_count'] += 1
    with pytest.raises(ValueError, match='corrupt layer catalog'):
        wire.unpack(truth)
    with pytest.raises(ValueError, match='unsupported field'):
        wire.unpack({'neighbors': wire.reference})


def test_unknown_and_duplicate_layer_exceptions_are_rejected(source):
    _, view, _, _ = source
    wire = CatalogWire(view, REPRESENTATION)
    for exceptions in ([{'layer_id': 'unknown'}], [{'layer_id': view.layer_order[0]}] * 2):
        with pytest.raises(ValueError, match='invalid layer-result exceptions'):
            wire.unpack({'layer_results': {**wire.reference, 'default': {}, 'exceptions': exceptions}})


def test_fresh_missing_gene_trace_is_native_checked_and_wire_reversible(source):
    f, view, index, config = source
    contract = load_build_contract()
    registry = RegistryContext('116', 'ensembl_homo_sapiens_116_fixture',
                              {g: r['gene_symbol'] for g, r in f.genes.items() if r['in_registry']})
    context = {'view': view, 'native_index': index, 'index': SimpleNamespace(native_index=index),
               'representation': REPRESENTATION, 'wire': CatalogWire(view, REPRESENTATION),
               'contract': contract, 'bank': load_s2_prompt_banks(contract['prompt_bank']),
               'registry': registry, 'seed': config['split_policy']['seed'], 'receipt': {'fixture': True},
               '_rollout_public': PublicGraph.from_view(view),
               '_rollout_replay': SimpleNamespace(receipt={'fixture': True}), '_rollout_runtimes': {}}
    gene = next(g for g in f.subject_pool('train', population='registry') if not f.genes[g]['in_graph'])
    coordinate = {'case': 'S2.4.6', 'domain': 'stored', 'split': 'train', 'unit': 'fixture', 'gene_id': gene,
                  'scope': {'kind': 'layers', 'layer_ids': list(view.layer_order[:2]), 'layer_family': None},
                  'direction': 'incident', 'mode': 'complete', 'bound': None, 'sampling': {}}
    config['wire_contract_version'] = 'fixture_catalog_contract'
    row, _ = author(coordinate, context, load_case_specs(), config)
    row = saved_production_row(row)
    check_sorted_legacy_copy(row)
    assert not unseen_values(row)
    expanded = validate_candidate_row(row, {'stored': context}, config)
    assert expanded['messages'][-1]['content']['status'] == 'not_found'
    assert expanded['messages'][-1]['content']['result']['neighbors'] is None
    assert json.loads(row['messages'][1]['content'])['active_graph']['layers']['layer_count'] == len(view.layer_order)
    tampered = deepcopy(row)
    tampered['messages'][1]['content'] = row['messages'][1]['content'].replace('"all_undirected":true', '"all_undirected":false')
    with pytest.raises(ValueError, match='public metadata changed'):
        validate_candidate_row(tampered, {'stored': context}, config)


@pytest.mark.parametrize('number,bound', [(17, 4), (18, None)])
def test_source_declared_pages_replace_the_historical_tiny_fixture_schedule(number, bound):
    policy = {'seed': 20261028, 'buckets': {'train': 8, 'validation': 1, 'test': 1}}
    ids = [f'ENSG{i:011d}' for i in range(1, 12)]
    gene = next(g for g in ids if gene_split(g, policy)[1] == 'train')
    others = [g for g in ids if g != gene][:6]
    layers = {}
    for name, neighbors in [('HumanNetV3:coexpression', others[:4]), ('HumanNetV3:string_ppi', others[4:])]:
        edges = {tuple(sorted((gene, g))): .25 for g in neighbors}
        layers[name] = LayerGraph(name, False, edges, frozenset([gene, *neighbors]))
    view = GraphView('source_page_fixture', 'a' * 64, layers)
    index = NeighborIndex(view)
    contract = load_build_contract()
    context = {'view': view, 'native_index': index, 'index': SimpleNamespace(native_index=index),
               'representation': 'complete_original_native_files', 'wire': CatalogWire(view, 'complete_original_native_files'),
               'contract': contract, 'bank': load_s2_prompt_banks(contract['prompt_bank']),
               'registry': RegistryContext('116', 'ensembl_homo_sapiens_116_fixture', {g: None for g in ids}),
               'seed': policy['seed'], 'receipt': {'fixture': True}, '_rollout_public': PublicGraph.from_view(view),
               '_rollout_replay': SimpleNamespace(receipt={'fixture': True}), '_rollout_runtimes': {}}
    config = {'split_policy': policy, 'sampling': {'seed': 23}, 'wire_contract_version': 'fixture_catalog_contract'}
    coordinate = {'case': f'S2.4.{number}', 'domain': 'native', 'split': 'train', 'unit': 'page_fixture', 'gene_id': gene,
                  'scope': {'kind': 'layers', 'layer_ids': list(view.layer_order), 'layer_family': None},
                  'direction': 'incident', 'mode': 'top_k' if bound else 'complete', 'bound': bound, 'sampling': {}}
    row, _ = author(coordinate, context, load_case_specs(), config)
    row = saved_production_row(row)
    check_sorted_legacy_copy(row)
    expanded = validate_candidate_row(row, {'native': context}, config)
    assert row['metadata']['transport']['page_size'] == 3
    assert len([m for m in row['messages'] if 'tool_call' in m]) == 2
    collection = expanded['messages'][-1]['content']['result']['collection']
    assert collection['returned_count'] == (bound or 6)
    assert collection['complete'] is (bound is None)
    assert not unseen_values(row)
