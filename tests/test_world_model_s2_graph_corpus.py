"""Full-source annotations preserve strict reconstructed component repairs."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_graph_corpus as graph
from runtime.world_model import s2_production_cases_7_10 as production
from runtime.world_model.s1_prompt_banks import load_s2_prompt_banks
from runtime.world_model.s2_3_corpus import gene_group
from runtime.world_model.s2_10_case_repairs import build_case_rows
from runtime.world_model.s2_10_corpus import load_build_contract
from runtime.world_model.s2_sources import GraphView, LayerGraph
from runtime.world_model.s2_subgraphs import SubgraphIndex
from runtime.world_model.source_foundation import fingerprint


@pytest.fixture(scope='module')
def annotated_repairs():
    pools={split:[] for split in ('train','validation','test')}
    for number in range(1,1000):
        gene=f'ENSG{number:011d}';split=gene_group(gene)[1]
        if len(pools[split])<4:pools[split].append(gene)
    undirected={};directed={}
    for a,b,c,d in pools.values():
        undirected[tuple(sorted((a,b)))]=0.0
        undirected[tuple(sorted((c,d)))]=0.7
        directed.update({(a,b):0.1,(b,c):0.2,(c,d):0.3})
    genes=frozenset(g for pool in pools.values() for g in pool)
    view=GraphView('full_source_repair_unit','f'*64,{
        'HumanNetV3:coexpression':LayerGraph('HumanNetV3:coexpression',False,undirected,genes),
        'TFs:brain':LayerGraph('TFs:brain',True,directed,genes)})
    contract=load_build_contract();bank=load_s2_prompt_banks(contract['prompt_bank'])
    context={'view':view,'index':SubgraphIndex(view),'bank':bank,'contract':contract,
             'registry':None,'seed':20261028}
    production.prepare_context(context,'S2.10')
    parent={'domain':'native','representation':'complete_original_native_files','view':view,
            'task_contexts':{layer:context for layer in view.layer_order}}
    rows={}
    for split in ('train','validation'):
        repairs,_=build_case_rows(view,context['index'],bank,contract,None,split=split)
        for repair in repairs:
            row=production._reword(repair,context,5,2);meta=row['metadata']
            meta.update(source_domain='native',source_representation=parent['representation'],
                source_unit=fingerprint(['native',meta['layer_id'],sorted(meta['gene_ids'])]),
                source_sampling={'anchor_layer':'native/'+meta['layer_id']},
                full_source_global_membership_count=len(view.multiplex_nodes))
            rows[split,meta['catalog_case_id']]=row
    return {'native':parent},rows


@pytest.mark.parametrize('split',['train','validation'])
@pytest.mark.parametrize('case',['S2.10.17','S2.10.28'])
def test_original_component_repair_contract_survives_source_annotations(annotated_repairs,split,case):
    parents,rows=annotated_repairs
    row=json.loads(json.dumps(rows[split,case]))
    graph.validate_candidate_row(row,parents,{'family':'S2.10'})


@pytest.mark.parametrize('change',['source_unit','source_population','request','evidence','fault','identity','case'])
def test_source_annotation_projection_cannot_hide_native_tampering(annotated_repairs,change):
    parents,rows=annotated_repairs;row=deepcopy(rows['train','S2.10.28'])
    if change=='source_unit':row['metadata']['source_unit']='wrong'
    elif change=='source_population':row['metadata']['full_source_global_membership_count']+=1
    elif change=='request':row['metadata']['request']['require_all_in_layer']=True
    elif change=='evidence':
        harness=json.loads(row['messages'][1]['content'])
        harness['observations'][0]['result']['neighbors'][0]['weight']=0.9
        row['messages'][1]['content']=json.dumps(harness)
    elif change=='fault':next(m for m in row['messages'] if m['role']=='tool')['content']['retry_after']=99
    elif change=='identity':row['row_id']='wrong'
    else:row['metadata']['catalog_case_id']='S2.10.17'
    with pytest.raises(ValueError):graph.validate_candidate_row(row,parents,{'family':'S2.10'})


def test_strong_prefix_frames_search_beyond_directed_triangles():
    from runtime.world_model.source_graph_sampling import _strong_prefix_frames
    from runtime.world_model.s2_neighbors import NeighborIndex
    genes=[f'ENSG{number:011d}' for number in range(1,100)
           if gene_group(f'ENSG{number:011d}')[1]=='validation'][:4]
    a,b,c,d=genes;layer='TFs:brain'
    edges={(a,b):0.1,(b,c):0.2,(c,d):0.3,(d,a):0.4,(d,d):0.5}
    view=GraphView('native_strong_prefix_unit','f'*64,
                   {layer:LayerGraph(layer,True,edges,frozenset(genes))})
    parent={'view':view,'native_index':NeighborIndex(view),'seed':20261028}
    frame,report=_strong_prefix_frames('S2.10.20','validation',{'native':parent})
    assert len(frame)==1
    assert set(next(iter(frame.values()))['gene_ids'])==set(genes)
    assert report['strong_prefix_source_search']['selected_prefix_arc_count']==4
