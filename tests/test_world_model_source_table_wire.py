"""Full-catalog tables retain every exact value under column compression."""
from copy import deepcopy
import json
import pytest
from runtime.world_model.source_table_wire import TableCatalogWire
from runtime.world_model.s2_sources import GraphView,LayerGraph
from runtime.world_model.source_foundation import canonical


def test_varying_native_weights_and_nested_coverage_roundtrip():
    names=[f'scPEN:brain:region:cell{i}' for i in range(64)]
    view=GraphView('fixture','a'*64,{n:LayerGraph(n,False,{},frozenset()) for n in names})
    wire=TableCatalogWire(view,'fixture')
    rows=[{'layer_id':n,'directed':False,'edge_exists':True,'edges':[{'gene_ids':['ENSG00000000001','ENSG00000000002'],
        'weight':float(i)/7}],'coverage':{'requested_pairs':[['ENSG00000000001','ENSG00000000002']],
        'checked_pairs':[['ENSG00000000001','ENSG00000000002']],'unchecked_pairs':[]}} for i,n in enumerate(names)]
    packed=wire.pack({'layer_results':rows})
    assert 'column_groups' in packed['layer_results']
    assert len(canonical(packed))<len(canonical(rows))/3
    assert wire.unpack(json.loads(canonical(packed)))=={'layer_results':rows}
    bad=deepcopy(packed);group=bad['layer_results']['column_groups'][0]
    if 'layer_indices' in group:group['layer_indices'].append(0)
    else:group['layer_index_ranges'].append([0,0])
    with pytest.raises(ValueError):wire.unpack(bad)
    bad=deepcopy(packed);bad['layer_results']['column_groups'][0]['columns']={'values':[]}
    with pytest.raises(ValueError):wire.unpack(bad)


def test_partial_tables_keep_order_and_never_invent_missing_layer_rows():
    names=[f'scPEN:brain:region:cell{i}' for i in range(64)]
    view=GraphView('fixture','a'*64,{n:LayerGraph(n,False,{},frozenset()) for n in names})
    wire=TableCatalogWire(view,'fixture')
    order=list(range(60,1,-2))
    rows=[{'layer_id':names[i],'edge_exists':False,'edges':[],
           'coverage':{'requested_pairs':[['ENSG00000000001','ENSG00000000002']],
                       'checked_pairs':[['ENSG00000000001','ENSG00000000002']],'unchecked_pairs':[]}}
          for i in order]
    packed=wire.pack({'layer_results':rows})
    assert packed['layer_results']['row_layer_indices']==order
    assert wire.unpack(json.loads(canonical(packed)))=={'layer_results':rows}
    bad=deepcopy(packed);bad['layer_results'].pop('row_layer_indices')
    with pytest.raises(ValueError,match='incomplete'):wire.unpack(bad)
    bad=deepcopy(packed);bad['layer_results']['row_layer_indices'].append(order[0])
    with pytest.raises(ValueError,match='incomplete'):wire.unpack(bad)
    bad=deepcopy(packed);bad['layer_results']['row_layer_indices'][0]=True
    with pytest.raises(ValueError,match='incomplete'):wire.unpack(bad)


@pytest.mark.parametrize('ranges',[[[-1,2]],[[0,64]],[[True,2]],[[3,2]],[[0,63],[0,0]]])
def test_column_ranges_reject_invalid_or_repeated_source_positions(ranges):
    names=[f'scPEN:brain:region:cell{i}' for i in range(64)]
    view=GraphView('fixture','a'*64,{n:LayerGraph(n,False,{},frozenset()) for n in names})
    wire=TableCatalogWire(view,'fixture')
    rows=[{'layer_id':n,'edge_exists':False,'edges':[]} for n in names]
    packed={'layer_results':{**wire.reference,'column_groups':[{'layer_index_ranges':[[0,63]],
        'columns':{'constant':{'edge_exists':False,'edges':[]}}}]}}
    assert wire.unpack(packed)=={'layer_results':rows}
    packed['layer_results']['column_groups'][0]['layer_index_ranges']=ranges
    with pytest.raises(ValueError):wire.unpack(packed)


def test_remaining_scope_ranges_roundtrip_and_are_declared_tool_arguments():
    names=[f'scPEN:brain:region:cell{i}' for i in range(64)]
    view=GraphView('fixture','a'*64,{n:LayerGraph(n,False,{},frozenset()) for n in names})
    wire=TableCatalogWire(view,'fixture')
    args={'layer_scope':{'kind':'layers','layer_ids':names[1:63],'layer_family':None}}
    packed=wire.pack(args)
    assert packed['layer_scope']['layer_ids']['layer_index_ranges']==[[1,62]]
    assert wire.unpack(json.loads(canonical(packed)))==args
    tools=[{'function':{'parameters':{'properties':{'layer_scope':{'properties':{'layer_ids':
        {'type':'array','items':{'type':'string'}}}}}}}}]
    revised=wire._tools(tools)
    choices=revised[0]['function']['parameters']['properties']['layer_scope']['properties']['layer_ids']['oneOf']
    assert any('layer_index_ranges' in choice.get('properties',{}) for choice in choices)


def test_partial_row_order_ranges_preserve_a_long_checked_prefix():
    names=[f'scPEN:brain:region:cell{i}' for i in range(64)]
    view=GraphView('fixture','a'*64,{n:LayerGraph(n,False,{},frozenset()) for n in names})
    wire=TableCatalogWire(view,'fixture')
    truth={'layer_results':[{'layer_id':name,'edge_exists':False,'edges':[]} for name in names[:40]]}
    packed=wire.pack(truth)
    assert packed['layer_results']['row_layer_ranges']==[[0,39]]
    assert wire.unpack(json.loads(canonical(packed)))==truth
    packed['layer_results']['row_layer_ranges']=[[0,64]]
    with pytest.raises(ValueError):wire.unpack(packed)
