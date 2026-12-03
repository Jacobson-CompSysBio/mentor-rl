"""Independent S2.7 acquisition, source-scope and evidence-state regressions."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from runtime.world_model.s1_prompt_banks import load_s2_prompt_banks
from runtime.world_model.s2_2_identity import RegistryContext
from runtime.world_model.s2_7_corpus import load_build_contract
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_neighbors import NeighborIndex
from runtime.world_model.s2_reasoning_checks_v4 import unseen_values
from runtime.world_model.s2_shared_neighbor_corpus import (
    SCOPE_RULE, author, render_turn, row_bytes, task_context, validate_candidate_row, validate_plan,
)
from runtime.world_model.s2_shared_neighbor_sampling import LayerPopulation, anchors
from runtime.world_model.s2_sources import GraphView, LayerGraph
from runtime.world_model.source_foundation import fingerprint, gene_split

ROOT = Path(__file__).resolve().parents[1]
POLICY = {'seed': 20261028, 'buckets': {'train': 8, 'validation': 1, 'test': 1}}


@pytest.fixture(scope='module')
def fixture():
    ids = [f'ENSG{i:011d}' for i in range(1, 200) if gene_split(f'ENSG{i:011d}', POLICY)[1] == 'train'][:30]
    undirected = {}
    for a, b, w in [(0,2,.9),(0,3,.8),(1,2,.95),(1,3,.85),
                    (4,6,1),(4,3,.5),(5,7,1),(5,3,.4),
                    (8,10,.7),(9,11,1),(9,12,.9),(9,10,.8),(9,13,.7),(9,14,.6)]:
        undirected[tuple(sorted((ids[a],ids[b])))] = w
    layer = 'HumanNetV3:coexpression'
    other = 'HumanNetV3:string_ppi'
    graph = GraphView('whole_fixture', 'a'*64, {
        layer: LayerGraph(layer, False, undirected, frozenset(g for pair in undirected for g in pair)),
        other: LayerGraph(other, False, {(ids[15],ids[16]):1}, frozenset(ids[15:17])),
    })
    tf = 'TFs:brain'
    directed = {(ids[a],ids[b]):w for a,b,w in [(0,2,.9),(3,0,.8),(2,1,.7),
        (4,4,1),(4,5,.8),(6,4,.7),(5,7,.6)]}
    native = GraphView('native_fixture', 'b'*64, {tf: LayerGraph(tf, True, directed, frozenset(g for pair in directed for g in pair))})
    contract = load_build_contract();contract['system_prompt'] += SCOPE_RULE
    entries = json.loads((ROOT/'data/world_model_v4/diagnostics/s2_case_quota_audit_v4/report.json').read_text())['case_entries']
    entries = {e['case_id']:e for e in entries if e['family']=='S2.7'}
    registry = RegistryContext('116','ensembl_homo_sapiens_116_fixture',{gene:'S'+str(i) for i,gene in enumerate(ids)})
    contexts = {}
    for domain,view in [('stored',graph),('native',native)]:
        contexts[domain]={'domain':domain,'view':view,'native_index':NeighborIndex(view),
            'representation':'fixture_complete_source','receipt':{'fixture':domain},'registry':registry,
            'contract':contract,'bank':load_s2_prompt_banks(contract['prompt_bank']), 'entries':entries,
            'seed':POLICY['seed'],'task_contexts':{},'global_membership_sha256':fingerprint(sorted(view.multiplex_nodes))}
    config={'candidate_id':'shared_fixture','split_policy':POLICY,
            'sampling':{'seed':31,'page_size':2,'paging_variants':['paged']}}
    return ids,contexts,config,load_case_specs()


def build(fixture, number, a, b, directions=('undirected','undirected'), variant=None):
    ids,contexts,base,bundle=fixture;config=deepcopy(base)
    if variant:config['sampling']['paging_variants']=[variant]
    domain='native' if directions[0]!='undirected' else 'stored'
    coordinate={'domain':domain,'case':f'S2.7.{number}','split':'train',
                'layer_id':'TFs:brain' if domain=='native' else 'HumanNetV3:coexpression',
                'queries':[[ids[a],directions[0]],[ids[b],directions[1]]],
                'unit':fingerprint([a,b,directions]),'sampling':{}}
    row,plan=author(coordinate,contexts[domain],bundle,config)
    assert not unseen_values(row)
    validate_candidate_row(row,contexts,config)
    return row,plan,config


def test_scoped_metadata_retains_whole_multiplex_membership(fixture):
    ids,contexts,_,_=fixture
    context=task_context(contexts['stored'],'HumanNetV3:coexpression')
    assert context['view'].layer_order==('HumanNetV3:coexpression',)
    assert ids[15] in context['view'].multiplex_nodes
    assert ids[15] not in context['view'].layers['HumanNetV3:coexpression'].nodes
    row,_,_=build(fixture,5,15,0)
    result=row['messages'][-1]['content']['result']
    assert result['shared_neighbors']==[]
    assert result['input_memberships'][0]['present_in_multiplex'] is True
    assert result['input_memberships'][0]['present_in_layer'] is False


def test_published_json_preserves_native_message_contract(fixture):
    from runtime.world_model_training import _validate_v3_message_sequence
    row, _, config = build(fixture, 1, 0, 1)
    saved = json.loads(row_bytes(row))
    _validate_v3_message_sequence(saved['messages'])
    validate_candidate_row(saved, fixture[1], config)
    assert saved == row


def test_two_incomplete_prefixes_do_not_establish_the_complete_intersection(fixture):
    ids,_,_,_=fixture
    row,_,_=build(fixture,27,0,1)
    assert len([m for m in row['messages'] if 'tool_call' in m])==2
    assert row['messages'][-1]['content']['result']['shared_neighbors']==sorted(ids[2:4])
    saved=json.loads(row['messages'][1]['content'])['observations']
    assert all(not o['result']['collection']['complete'] for o in saved)


def test_containment_proves_exact_result_without_another_call(fixture):
    ids,_,_,_=fixture
    row,_,_=build(fixture,28,8,9)
    assert not any('tool_call' in m for m in row['messages'])
    result=row['messages'][-1]['content']['result']
    assert result['shared_neighbors']==[ids[10]]
    assert result['coverage']['unchecked_queries']


@pytest.mark.parametrize('variant',['paged','prefix_context','overlap','empty_page','unknown_total'])
def test_real_paging_states_respect_the_unchanged_four_call_budget(fixture,variant):
    ids,_,_,_=fixture
    row,_,_=build(fixture,13,8,9,variant=variant)
    calls=[m['tool_call'] for m in row['messages'] if 'tool_call' in m]
    assert len(calls)<=4 and any(c['arguments']['cursor'] is not None for c in calls)
    assert row['messages'][-1]['content']['result']['shared_neighbors']==[ids[10]]
    if variant=='empty_page':
        assert any(m['role']=='tool' and m['content']['result']['neighbors']==[] for m in row['messages'])


@pytest.mark.parametrize('a,b',[(9,8),(8,9)])
def test_page_failure_follows_successes_when_the_visible_proof_requires_them(fixture,a,b):
    row,plan,_=build(fixture,14,a,b)
    assert row['messages'][-1]['content']['status']=='error'
    assert row['messages'][-1]['content']['result']['arguments']['cursor'] is not None
    if a==8:
        assert [e['response']['status'] for e in plan['tool_events']]==['resolved','error']
    assert 'failed' not in row['messages'][3]['thinking'].lower()


def test_same_gene_distinct_directions_are_separate_primitive_operations(fixture):
    row,_,_=build(fixture,29,0,0,('out','in'))
    calls=[m['tool_call']['arguments'] for m in row['messages'] if 'tool_call' in m]
    assert [c['direction'] for c in calls]==['out','in']
    assert calls[0]['gene_id']==calls[1]['gene_id']


def test_empty_incoming_set_is_checked_after_nonempty_outgoing_set(fixture):
    row,_,_=build(fixture,29,3,3,('out','in'))
    assert [m['tool_call']['arguments']['direction'] for m in row['messages'] if 'tool_call' in m]==['out','in']
    result=row['messages'][-1]['content']['result']
    assert result['shared_neighbors']==[]
    assert result['input_memberships'][0]['present_in_layer'] is True


def test_identical_roles_share_one_complete_acquisition(fixture):
    row,_,_=build(fixture,23,0,0)
    assert len([m for m in row['messages'] if 'tool_call' in m])==1
    result=row['messages'][-1]['content']['result']
    assert len(result['queries'])==2 and len(result['input_memberships'])==1


def test_future_tool_results_cannot_change_initial_reasoning(fixture):
    row,plan,_=build(fixture,10,0,1)
    before=render_turn(plan,0)
    changed=deepcopy(plan)
    for r in changed['records']:
        if r['available_at']>0:r['observation']['result']={'future_secret':'ENSG99999999999'}
    for e in changed['tool_events']:e['response']={'status':'invented_future_failure'}
    assert render_turn(changed,0)==before


def test_prefix_or_source_tampering_is_rejected(fixture):
    _,contexts,_,_=fixture
    row,plan,config=build(fixture,27,0,1)
    altered=deepcopy(plan);altered['turns'][0]['missing_work']['next_call']=None
    with pytest.raises(ValueError,match='primitive order or cursor'):
        validate_plan(altered,row,task_context(contexts['stored'],row['metadata']['layer_id']),config)
    altered=deepcopy(row);altered['messages'][-1]['content']['result']['shared_neighbors']=[]
    with pytest.raises(ValueError):validate_candidate_row(altered,contexts,config)


def test_degree_stratified_anchor_draws_are_deterministic_and_have_known_probabilities():
    genes=['a','b','c','d'];degrees=dict(zip(genes,[1,1,2,2]));cfg={'sampling':{
        'degree_upper_bounds':[0,1,2],'anchors_per_degree_stratum':1,'native_anchors_per_degree_stratum':2}}
    selected=list(anchors(genes,degrees,key='fixture',config=cfg))
    assert len(selected)==2 and {degrees[g] for g,_ in selected}=={1,2}
    assert all(p['anchor_inclusion_probability']==.5 for _,p in selected)
    assert selected==list(anchors(genes,degrees,key='fixture',config=cfg))


def test_same_gene_census_uses_its_declared_total_budget_not_the_small_pair_cutoff(fixture):
    ids,_,_,_=fixture
    layer='TFs:brain';gene=ids[0]
    edges={(gene,g):.5 for g in ids[1:16]};edges[(ids[16],gene)]=.75
    view=GraphView('larger_same_gene','c'*64,{layer:LayerGraph(layer,True,edges,frozenset(ids[:17]))})
    context={'view':view,'native_index':NeighborIndex(view),'domain':'native',
             'groups':{g:gene_split(g,POLICY) for g in view.multiplex_nodes},
             'global_pools':{'train':sorted(view.multiplex_nodes)}}
    config={'sampling':{'seed':31,'maximum_role_native_entries':12,'maximum_same_gene_native_entries':48,
            'degree_upper_bounds':[0,1,2,4,8,16,32,64],'anchors_per_degree_stratum':1,
            'native_anchors_per_degree_stratum':1,'partners_per_anchor':1,'native_partners_per_anchor':1}}
    population=LayerPopulation(SimpleNamespace(),context,layer,'train',config)
    selected=list(population.coordinates(29))
    assert {row['queries'][0][0] for row in selected}=={gene,ids[16]}
    assert all(row['queries']==[[row['queries'][0][0],'out'],[row['queries'][0][0],'in']] for row in selected)
    assert all(row['sampling']['anchor_inclusion_probability']==1 for row in selected)


@pytest.mark.parametrize('incoming',[False,True])
def test_large_role_reasoning_uses_the_small_proof_without_clipping_tool_evidence(fixture,incoming):
    ids,contexts,base,bundle=fixture;gene=ids[0];layer='TFs:brain'
    edges={(gene,g):.5 for g in ids[1:16]}
    if incoming:edges[(ids[16],gene)]=.75
    view=GraphView('large_role_fixture','d'*64,{layer:LayerGraph(layer,True,edges,frozenset(g for pair in edges for g in pair))})
    parent={**contexts['native'],'view':view,'native_index':NeighborIndex(view),'task_contexts':{},
            'receipt':{'fixture':'large'},'global_membership_sha256':fingerprint(sorted(view.multiplex_nodes))}
    config=deepcopy(base);config['sampling']['reasoning_operand_limit']=8
    coordinate={'domain':'native','case':'S2.7.29','split':'train','layer_id':layer,
                'queries':[[gene,'out'],[gene,'in']],'unit':'large_fixture','sampling':{}}
    row,_=author(coordinate,parent,bundle,config)
    validate_candidate_row(row,{'native':parent},config)
    tools=[m['content'] for m in row['messages'] if m['role']=='tool']
    assert len(tools[0]['result']['neighbors'])==15
    assert row['messages'][-1]['content']['result']['shared_neighbors']==[]
    text=row['messages'][-1]['thinking']
    assert ('smaller set' if incoming else 'any defined opposite role') in text
    assert ids[14] not in text
    assert not unseen_values(row)
