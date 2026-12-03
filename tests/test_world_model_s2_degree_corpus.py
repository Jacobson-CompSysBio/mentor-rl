"""Catalog degree exports retain the native per-layer family metadata."""
from copy import deepcopy
import json

import pytest

import test_world_model_s2_8_corpus as native
from runtime.world_model.source_catalog_wire import SourceCatalogWire
from runtime.world_model.source_foundation import canonical
from runtime.world_model.s2_full_source_corpus import row_bytes


def test_native_degree_row_roundtrips_with_its_required_family_descriptors():
    native.DegreeCorpusTests.setUpClass()
    fixture=native.DegreeCorpusTests()
    fixture.setUp()
    row=fixture.row()
    layers=native.corpus._active_context(fixture.view)['layers']
    wire=SourceCatalogWire(fixture.view,'fixture_native',active_layers=layers)
    saved=json.loads(row_bytes(wire.compact_row(row,'fixture_degree_catalog')))
    expanded=wire.expand_row(saved,fixture.contract)
    assert expanded==row
    fixture.validate(expanded)
    assert all('family' in layer for layer in json.loads(expanded['messages'][1]['content'])['active_graph']['layers'])
    corrupt=deepcopy(saved)
    harness=json.loads(corrupt['messages'][1]['content'])
    harness['active_graph']['layers']['selected_layers'][0]['family']='scpen'
    corrupt['messages'][1]['content']=canonical(harness)
    with pytest.raises(ValueError,match='catalog direction or population metadata changed'):
        wire.expand_row(corrupt,fixture.contract)


def test_saved_nearest_rank_row_verifies_without_constructor_frame_caches():
    from runtime.world_model import s2_degree_corpus as source
    from runtime.world_model.s2_audit_source import SourceFeatures
    from runtime.world_model.s2_3_corpus import gene_group
    from runtime.world_model.s2_subgraphs import SubgraphIndex
    from runtime.world_model.s2_production_cases_7_10 import _reword,prepare_context
    native.DegreeCorpusTests.setUpClass()
    fixture=native.DegreeCorpusTests();fixture.setUp()
    selected=native.scope(native.PPI);index=fixture.index
    pool=[g for g in index.population([native.PPI]) if gene_group(g,native.SEED)[1]=='train']
    below=[g for g in pool if source._rank(index.rank_support([native.PPI],g,'undirected'))<95]
    gene=max(below,key=lambda g:index.degree([native.PPI],g,'undirected'))
    context={'view':fixture.view,'index':SubgraphIndex(fixture.view,index=index.native_index),
        '_degree_index':index,'contract':fixture.contract,'bank':fixture.bank,'registry':fixture.registry,'seed':native.SEED}
    context['_features']=SourceFeatures(fixture.view,context['index'],seed=native.SEED)
    prepare_context(context,'S2.8')
    fact=native.fact_from_arguments(fixture.view,index,gene,selected,'undirected',native.SEED)
    row=native.corpus.build_row(fixture.view,fact,'step','lookup',0,fixture.bank,fixture.contract,
        index=index,registry=fixture.registry,seed=native.SEED)
    row['metadata']['catalog_case_id']='S2.8.4'
    row=_reword(row,context,0,0)
    row['metadata'].update(source_domain='native',source_representation='fixture')
    parent={'context':context,'contract':fixture.contract,'representation':'fixture','wire':SourceCatalogWire(fixture.view,'fixture'),
        'groups':{g:gene_group(g,native.SEED) for g in fixture.view.multiplex_nodes}}
    source.validate_candidate_row(row,{'native':parent},{})
    assert context['_features'].nearest
