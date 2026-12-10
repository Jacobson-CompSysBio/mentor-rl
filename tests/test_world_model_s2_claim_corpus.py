"""Verify full-source specificity keeps native truth, pair splits and vocabulary."""
from copy import deepcopy
import json

import pytest

from test_world_model_s2_production_cases_11_13 import context as native_context
from runtime.world_model import s2_claim_corpus as claims
from runtime.world_model import s2_13_reasoning_v3 as renderer
from runtime.world_model import s2_production_cases_11_13 as producer
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_full_source_corpus import row_bytes
from runtime.world_model.source_claim_context import ClaimCatalogWire
from runtime.world_model.s2_corpus import _pair_group
from test_world_model_source_foundation import built, source_config, ROOT
from runtime.world_model.source_foundation import SourceFoundation,fingerprint
from runtime.world_model.s2_full_source import stored_view


@pytest.fixture
def parent(native_context):
    context = dict(native_context)
    prepared = producer.prepare_context(context,13)
    prepared['features'] = claims.ClaimFeatures(context['view'],context['index'])
    return {'context':context,'prepared_claims':prepared,'view':context['view'],
        'old_view':context['old_view'],'registry':context['registry'],'bank':context['bank'],
        'seed':context['seed'],'domain':'native','representation':'complete_fixture',
        'renderer':renderer,
        'contract':context['contract'],'receipt':{'fixture':True},
        'wire':ClaimCatalogWire(context['view'],'complete_fixture'),
        'templates':{case:{'metadata':{'framing':'direct'}} for case in ('S2.13.1','S2.13.7')}}


def config():
    return {'sampling':{'catalog_threshold':16},'split_policy':{'seed':20261028}}


def test_endpoint_orientation_uses_one_historical_pair_pool(parent):
    first,second='ENSG00000000001','ENSG00000000002'
    a=claims._coordinate(parent,'TFs:brain',[first,second],{},config())
    b=claims._coordinate(parent,'TFs:brain',[second,first],{},config())
    assert a[0]==b[0]
    assert a[1]['split_unit']==b[1]['split_unit']
    assert a[1]['split']==b[1]['split']
    assert a[1]['gene_ids']==b[1]['gene_ids'][::-1]


def make(parent,case,split=None):
    layer='HumanNetV3:string_ppi'
    _,c=claims._coordinate(parent,layer,['ENSG00000000001','ENSG00000000002'],{},config())
    c['case']=case
    if split:c['split']=split
    if case=='S2.13.1':
        c['gene_ids']=[];c['unit']=fingerprint(['family_vocabulary',case,c['split']])
    row,plan,fallback=claims.author(c,parent,load_case_specs(),config())
    saved=json.loads(row_bytes(row))
    claims.validate_candidate_row(saved,{'native':parent},config())
    return saved,plan


@pytest.mark.parametrize('case',['S2.13.1','S2.13.7'])
def test_serialized_claims_replay_without_private_metadata_becoming_supervision(parent,case):
    row,plan=make(parent,case)
    assert row['metadata']['source_representation']=='complete_fixture'
    assert all(t['visible_record_ids']==[r['record_id'] for r in plan['records'] if r['available_at']<=i]
               for i,t in enumerate(plan['turns']))
    if case=='S2.13.1':
        assert not plan['tool_events']
        assert not row['messages'][-1]['content']['provenance']['graph']


def test_fabricated_positive_weight_is_rejected(parent):
    row,_=make(parent,'S2.13.7')
    changed=deepcopy(row)
    response=next(m for m in changed['messages'] if m['role']=='tool')
    response['content']['result']['weight']=999
    with pytest.raises(ValueError):claims.validate_candidate_row(changed,{'native':parent},config())


def test_nonmaximum_questions_do_not_scan_whole_edge_populations(parent,monkeypatch):
    features=claims.ClaimFeatures(parent['view'],parent['context']['index'])
    monkeypatch.setattr(features,'_high_weights',lambda:pytest.fail('irrelevant full-edge census'))
    result=features.for_row({'metadata':{'question_family':'S2.13','catalog_case_id':'S2.13.7',
        'layer_id':'HumanNetV3:string_ppi','gene_ids':['ENSG00000000001','ENSG00000000002'],'split':'train'}})
    assert result['edge_exists'] is True


def test_hidden_endpoint_cannot_move_identical_unresolved_identity_tasks_between_splits(parent,monkeypatch):
    visible='ENSG00000000002'
    wanted=_pair_group(['HER2',visible],parent['seed'])[1]
    assert wanted in ('train','validation')
    pools={'train':{},'validation':{}}
    for i in range(100,200):
        result=claims._coordinate(parent,'HumanNetV3:string_ppi',[f'ENSG{i:011d}',visible],{},config())
        if result:
            key,c=result;pools[c['split']][key]=c
    assert all(pools.values())
    monkeypatch.setattr(claims,'_pair_frames',lambda *args:(pools,{}))
    accepted={split:claims.frames('S2.13.39',split,None,{'native':parent},config())[0]
              for split in pools}
    assert len(accepted[wanted])==1
    assert not accepted['validation' if wanted=='train' else 'train']


def test_unregistered_layer_diagnostic_deduplicates_private_source_layers(parent,monkeypatch):
    pair=['ENSG00000000001','ENSG00000000002'];pools={'train':{},'validation':{}}
    for layer in parent['view'].layer_order:
        key,c=claims._coordinate(parent,layer,pair,{},config())
        pools[c['split']][key]=c
    split=_pair_group(pair,parent['seed'])[1]
    monkeypatch.setattr(claims,'_pair_frames',lambda *args:(pools,{}))
    frame,_=claims.frames('S2.13.35',split,None,{'native':parent},config())
    assert len(frame)==1


def test_task_layer_metadata_keeps_complete_stored_adjacency_and_global_membership(parent,built):
    _,output,_=built
    view,index=stored_view(SourceFoundation(output,ROOT),'claim_fixture_stored')
    parent.update(domain='stored',view=view,native_index=index,claim_contexts={})
    layer=view.layer_order[-1]
    context,_,_=claims.context_for(parent,'S2.13.15',layer)
    assert len(context['view'].layers)==2
    assert context['view'].multiplex_nodes==view.multiplex_nodes
    for gene in view.layers[layer].nodes:
        assert context['index'].native_index.neighbors(layer,gene,'undirected')==index.neighbors(layer,gene,'undirected')


def test_fixed_family_concept_has_distinct_wording_pools_and_original_native_replay(parent):
    train,_=make(parent,'S2.13.1','train');validation,_=make(parent,'S2.13.1','validation')
    a,b=train['metadata'],validation['metadata']
    assert a['split_unit']!=b['split_unit']
    assert a['source_vocabulary_pool']['native_concept_unit']==b['source_vocabulary_pool']['native_concept_unit']
    assert a['split_unit']!=a['source_vocabulary_pool']['native_concept_unit']
    changed=deepcopy(train);changed['metadata']['source_vocabulary_pool']['split']='validation'
    with pytest.raises(ValueError,match='wording-pool'):claims.validate_candidate_row(changed,{'native':parent},config())
    changed=deepcopy(train);meta=changed['metadata'];meta['split']='validation'
    meta['source_vocabulary_pool']=claims.vocabulary_pool(meta);meta['split_unit']=fingerprint(meta['source_vocabulary_pool'])
    meta['source_unit']=fingerprint(['family_vocabulary',meta['catalog_case_id'],'validation'])
    with pytest.raises(ValueError):claims.validate_candidate_row(changed,{'native':parent},config())


def test_ordinary_pair_cannot_claim_a_fixed_vocabulary_pool(parent):
    row,_=make(parent,'S2.13.7')
    row['metadata']['source_vocabulary_pool']=claims.vocabulary_pool(row['metadata'])
    with pytest.raises(ValueError,match='ordinary pair'):claims.validate_candidate_row(row,{'native':parent},config())
