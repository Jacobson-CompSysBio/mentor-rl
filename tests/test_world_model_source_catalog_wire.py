"""Full-catalog roundtrips preserve native values and visible registration facts."""
from copy import deepcopy
import hashlib
import json

import pytest

from runtime.world_model.source_catalog_wire import SourceCatalogWire
from runtime.world_model.s2_sources import GraphView,LayerGraph
from runtime.world_model.s2_trace_policy_v2 import PublicGraph
from runtime.world_model.source_foundation import canonical
from runtime.world_model.s2_full_source_corpus import row_bytes


@pytest.fixture
def wire():
    layers={f'scPEN:brain:region:cell{i}':LayerGraph(f'scPEN:brain:region:cell{i}',False,{},frozenset())
            for i in range(64)}
    return SourceCatalogWire(GraphView('fixture_catalog','a'*64,layers),'fixture_symmetric')


@pytest.mark.parametrize('indices',[list(range(32)),list(range(63,-1,-2)),[2]*12,list(range(64))])
def test_indexed_lists_are_lossless_including_order_and_duplicates(wire,indices):
    truth={'layer_ids':[wire.names[i] for i in indices]}
    packed=wire.pack(truth)
    assert wire.unpack(json.loads(canonical(packed)))==truth
    assert isinstance(packed['layer_ids'],dict)


def test_registration_and_empty_families_remain_visible(wire):
    descriptor=wire.descriptor({'kind':'layers','layer_ids':[wire.names[3],'TFs:missing_context']})
    assert descriptor['selected_layers']==[{'layer_id':wire.names[3],'directed':False}]
    assert descriptor['unregistered_layer_ids']==['TFs:missing_context']
    counts={c['layer_family']:c['layer_count'] for c in descriptor['families']}
    assert counts['scpen']==64 and counts['tf_target']==0


@pytest.mark.parametrize('bad',[[-1],[64],[True],['2']])
def test_invalid_catalog_indices_are_rejected(wire,bad):
    with pytest.raises(ValueError):
        wire.unpack({'layer_ids':{**wire.reference,'layer_indices':bad}})


def test_serialized_row_roundtrip_preserves_native_envelope_and_source_values(wire):
    contract={'system_prompt':'fixture native prompt','contract_version':'fixture_native'}
    final={'status':'resolved','provenance':{'registry':[],'graph':[]},'result':{
        'layer_ids':wire.names[:32],'coverage':{'requested_layer_ids':wire.names,'checked_layer_ids':wire.names,
                                              'unchecked_layer_ids':[]}},
        'continuation_decision':'stop','blocked_reason':None,'summary':'Fixture complete.'}
    row={'row_id':'fixture_wire','messages':[{'role':'system','content':contract['system_prompt']},
        {'role':'harness','content':canonical({'active_graph':PublicGraph.from_view(wire.view).to_dict(),'observations':[]})},
        {'role':'user','content':'Read the complete pinned inventory.'},
        {'role':'assistant','thinking':'The fixture inventory contains the requested layers.','content':final}],
        'tools':[],'metadata':{'tool_contract_version':contract['contract_version'],
            'system_prompt_sha256':hashlib.sha256(contract['system_prompt'].encode()).hexdigest(),
            'layer_scope':{'kind':'all','layer_ids':[],'layer_family':None}}}
    before=deepcopy(row)
    compact=json.loads(row_bytes(wire.compact_row(row,'fixture_catalog')))
    assert wire.expand_row(compact,contract)==before==row
    assert list(compact)==list(row)
    assert list(compact['messages'][-1]['content'])==list(final)


def test_grouped_tables_preserve_complete_layer_order_and_values(wire):
    truth={'layer_results':[{'layer_id':name,'neighbors':[{'gene_id':'ENSG00000000001','weight':i%2}],
                            'complete':True} for i,name in enumerate(wire.names)]}
    packed=wire.pack(truth)
    assert 'groups' in packed['layer_results']
    assert wire.unpack(json.loads(canonical(packed)))==truth
    for change in ('duplicate','missing','invalid'):
        broken=deepcopy(packed)
        group=broken['layer_results']['groups'][0]['layer_indices']
        if change=='duplicate':group.append(group[0])
        elif change=='missing':group.pop()
        else:group[0]=True
        with pytest.raises(ValueError):wire.unpack(broken)


def test_calls_and_declared_schema_support_reversible_catalog_selection(wire):
    layer_ids={'type':'array','items':{'type':'string'}}
    tools=[{'type':'function','function':{'name':'fixture','parameters':{'type':'object','properties':{
        'layer_scope':{'type':'object','properties':{'layer_ids':layer_ids}}}}}}]
    revised=wire._tools(tools)
    choices=revised[0]['function']['parameters']['properties']['layer_scope']['properties']['layer_ids']['oneOf']
    assert choices[0]==layer_ids and len(choices)==4
    args={'layer_scope':{'kind':'layers','layer_ids':wire.names[:32],'layer_family':None}}
    packed=wire.pack(args)
    assert isinstance(packed['layer_scope']['layer_ids'],dict)
    assert wire.unpack(packed)==args
    assert tools[0]['function']['parameters']['properties']['layer_scope']['properties']['layer_ids']==layer_ids


def test_visible_partial_inventory_reasoning_uses_exact_index_ranges(wire):
    checked,remaining=wire.names[:32],wire.names[32:]
    text=f'Reuse [{", ".join(checked)}]. Query [{", ".join(remaining)}].'
    compact=wire.compact_reasoning(text,[checked,remaining])
    assert compact=='Reuse catalog indices 0 through 31. Query catalog indices 32 through 63.'


def test_reasoning_catalog_complement_retains_the_excluded_index(wire):
    selected=[name for i,name in enumerate(wire.names) if i!=7]
    compact=wire.compact_reasoning(str(selected),[selected])
    assert compact=='all 64 catalog indices except [7]'


def test_reasoning_index_runs_preserve_order_and_duplicates(wire):
    indices=[10,11,12,4,4,5,6,7,8]
    selected=[wire.names[i] for i in indices]
    compact=wire.compact_reasoning(str(selected),[selected])
    assert compact=='catalog indices 10 through 12, 4, 4 through 8'


def test_inventory_catalog_keeps_call_reasoning_within_its_visible_prefix(wire,monkeypatch):
    from runtime.world_model import s2_inventory_corpus as inventory
    from runtime.world_model.s2_reasoning_checks_v4 import unseen_values

    gene='ENSG00000000001'
    scope={'kind':'all','layer_ids':[],'layer_family':None}
    coverage={'operation':'layer_membership','requested_layer_ids':wire.names,
              'checked_layer_ids':wire.names,'unchecked_layer_ids':[]}
    contract={'system_prompt':'fixture native prompt','contract_version':'fixture_native','tools':[]}
    native={'row_id':'fixture_inventory','messages':[
        {'role':'system','content':contract['system_prompt']},
        {'role':'harness','content':canonical({'active_graph':PublicGraph.from_view(wire.view).to_dict(),
                                              'observations':[]})},
        {'role':'user','content':f'List all layers containing {gene}.'},
        {'role':'assistant','thinking':f'Query the complete containing-layer list for {gene}.',
         'tool_call':{'name':'get_gene_layers','arguments':{'gene_id':gene,'layer_scope':scope}}},
        {'role':'tool','name':'get_gene_layers','content':{'result':{'layer_ids':wire.names[:12],
                                                                  'coverage':coverage}}},
        {'role':'assistant','thinking':'The visible result lists twelve containing layers.',
         'content':{'result':{'layer_ids':wire.names[:12],'coverage':coverage}}}],
        'tools':[],'metadata':{'layer_scope':scope,'tool_contract_version':contract['contract_version'],
          'system_prompt_sha256':hashlib.sha256(contract['system_prompt'].encode()).hexdigest()}}
    plan={'turns':[{'decision':{'kind':'call'},'missing_work':{'coverage':coverage}},{}]}
    monkeypatch.setattr(inventory,'_native_row',lambda coordinate,parent:deepcopy(native))
    monkeypatch.setattr(inventory,'plan_from_row',lambda *args:plan)
    monkeypatch.setattr(inventory,'render_row',lambda row,*args:(deepcopy(row),0))
    parent={'renderer':None,'receipt':{},'view':wire.view,'wire':wire,'contract':contract,
            'domain':'stored','representation':wire.representation}
    row,_,_=inventory.author({'unit':'fixture','sampling':{}},parent,{},
        {'sampling':{'catalog_threshold':16},'wire_contract_version':'fixture_catalog'})
    assert not unseen_values(row)
    assert row['messages'][3]['thinking']==native['messages'][3]['thinking']
    expanded=wire.expand_row(row,contract)
    assert expanded['messages']==native['messages']
