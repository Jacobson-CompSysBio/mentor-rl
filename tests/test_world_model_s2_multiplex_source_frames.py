"""Source-frame qualification precedes selection and ignores donor duplication."""
from types import SimpleNamespace

import pytest

from runtime.world_model import s2_multiplex_corpus as source
from runtime.world_model import s2_2_production as production
from runtime.world_model.s2_corpus import _pair_group
from runtime.world_model.s2_neighbors import NeighborIndex
from runtime.world_model.s2_sources import GraphView,LayerGraph


@pytest.fixture
def parent():
    a,b,c,d,e,f=[f'ENSG{i:011d}' for i in range(1,7)]
    e,f=next((f'ENSG{i:011d}',f'ENSG{i+1:011d}') for i in range(5,50)
        if _pair_group((f'ENSG{i:011d}',f'ENSG{i+1:011d}'),20261028)[1]=='train')
    definitions=[('HumanNetV3:string_ppi',False,{(a,b):.1,(a,c):.2,(a,d):.3}),
        ('HumanNetV3:coexpression',False,{(a,b):.4,(c,d):.5}),
        ('TFs:brain',True,{(a,b):.6,(a,d):.7,(c,d):.8,(d,c):.9,(e,f):.2,(f,e):.3}),
        ('TFs:cd4+t_cells',True,{(b,a):.4})]
    layers={name:LayerGraph(name,directed,edges,frozenset(g for pair in edges for g in pair))
        for name,directed,edges in definitions}
    view=GraphView('multiplex_source_frame_fixture','a'*64,layers)
    return {'domain':'native','view':view,'native_index':NeighborIndex(view),
        'registry':SimpleNamespace(symbols_by_id={},gene_ids_by_symbol={}),
        'seed':20261028,'frames_cache':{}}


@pytest.fixture
def config():
    return {'sampling':{'seed':19,'degree_upper_bounds':[0,1,2,8],
        'anchors_per_degree_stratum':64,'native_anchors_per_degree_stratum':64,'partners_per_anchor':8}}


@pytest.mark.parametrize('case',['S2.2.6','S2.2.15','S2.2.16','S2.2.17','S2.2.18'])
def test_rare_intersections_are_censused_before_random_draws(parent,config,monkeypatch,case):
    monkeypatch.setattr(source.shared,'anchors',lambda *a,**k:pytest.fail('rare branches require a genuine source census'))
    found=[];binding=production.CASE_BINDINGS[case]
    for split in ('train','validation'):
        frame,report=source.frames(case,split,None,{'native':parent},config)
        assert report['eligible_census_pairs']>=2
        for row in frame.values():
            fact=production._fact(parent['view'],row['gene_ids'],binding,parent['seed'])
            assert fact.split==split
            assert production._condition(parent['view'],fact,binding,parent['registry'])
            assert row['sampling']['first_stage_inclusion_probability']==1.0
            found.append(row)
    assert found


@pytest.mark.parametrize('case',['S2.2.12','S2.2.13','S2.2.14','S2.2.21','S2.2.22'])
def test_directed_proposals_realize_the_complete_requested_predicate(parent,config,case):
    found=[];binding=production.CASE_BINDINGS[case]
    for split in ('train','validation'):
        frame,_=source.frames(case,split,None,{'native':parent},config)
        for row in frame.values():
            fact=production._fact(parent['view'],row['gene_ids'],binding,parent['seed'])
            assert production._condition(parent['view'],fact,binding,parent['registry'])
            found.append(row)
    assert found


def test_stored_donor_layers_do_not_inflate_literal_task_coverage(parent,config):
    parent['domain']='stored'
    pair=['ENSG00000000001','ENSG00000000002'];group,split=_pair_group(pair,parent['seed'])
    pools={'train':{},'validation':{}}
    for i,layer in enumerate(parent['view'].layer_order):
        pools[split][str(i)]={'domain':'stored','layer_id':layer,'gene_ids':pair,'split':split,
            'split_unit':group,'unit':str(i),'sampling':{'anchor_layer':layer,'anchor_inclusion_probability':.25}}
    parent['frames_cache']['upos']=pools,{}
    frame,report=source.frames('S2.2.1',split,None,{'stored':parent},config)
    assert len(frame)==1
    assert report['duplicate_donor_proposals']==len(parent['view'].layers)-1
    assert next(iter(frame.values()))['sampling']['unconditional_semantic_inclusion_probability'] is None


@pytest.mark.parametrize('case',['S2.2.1','S2.2.2'])
def test_stored_singleton_and_multiple_states_are_qualified_before_sampling(parent,config,case):
    parent['domain']='stored';pools={'train':{},'validation':{}}
    pairs=list(parent['view'].layers['HumanNetV3:string_ppi'].edges)
    for i,pair in enumerate(pairs):
        group,split=_pair_group(pair,parent['seed'])
        if split not in pools:continue
        pools[split][str(i)]={'domain':'stored','layer_id':'HumanNetV3:string_ppi','gene_ids':list(pair),
            'split':split,'split_unit':group,'unit':str(i),'sampling':{'anchor_layer':'ppi'}}
    parent['frames_cache']['upos']=pools,{}
    found=[];binding=production.CASE_BINDINGS[case]
    for split in pools:
        frame,_=source.frames(case,split,None,{'stored':parent},config)
        for row in frame.values():
            fact=production._fact(parent['view'],row['gene_ids'],binding,parent['seed'])
            assert production._condition(parent['view'],fact,binding,parent['registry'])
            found.append(row)
    assert found


def test_batch_csr_support_census_keeps_structural_zero_weight_edges(tmp_path):
    import numpy as np
    from scipy.sparse import csr_matrix
    genes=['ENSG00000000001','ENSG00000000002','ENSG00000000003']
    matrix=csr_matrix((np.array([0.,0.]),([0,1],[1,0])),shape=(3,3))
    graph=SimpleNamespace(raw_genes=genes,index_by_gene={g:i for i,g in enumerate(genes)})
    index=SimpleNamespace(foundation=SimpleNamespace(graph=graph),
        _arrays=lambda layer:(matrix.indptr,matrix.indices,matrix.data))
    parent={'view':SimpleNamespace(layer_order=['ppi']),'native_index':index}
    pools={'train':{'zero':{'gene_ids':genes[:2]},'absent':{'gene_ids':[genes[0],genes[2]]}},'validation':{}}
    counts=source.stored_support_counts(parent,pools)
    assert counts[tuple(genes[:2])]==1
    assert counts[(genes[0],genes[2])]==0
