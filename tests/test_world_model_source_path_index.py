"""Complete CSR BFS preserves canonical ties, zero edges, and quarantine cuts."""
from collections import OrderedDict
from types import SimpleNamespace
import numpy as np
from runtime.world_model.source_path_index import SourcePathIndex
from runtime.world_model.s2_paths import PathIndex
from runtime.world_model.s2_11_sampling import _path_counts
from runtime.world_model.s2_neighbors import NeighborIndex
from runtime.world_model.s2_sources import GraphView,LayerGraph


def test_complete_csr_paths_and_exact_tie_counts_match_native_bfs(tmp_path):
    genes=[f'ENSG{i:011d}' for i in range(1,6)];raw=[*genes,'source'];name='fixture'
    pairs=[(0,1,0.0),(0,2,1.0),(1,3,1.0),(2,3,0.0),(3,5,2.0),(4,5,2.0),(4,4,0.0)]
    rows=[[] for _ in raw];truth={}
    for a,b,w in pairs:
        rows[a].append((b,w))
        if a!=b:rows[b].append((a,w))
        if a<5 and b<5:truth[tuple(sorted((genes[a],genes[b])))]=w
    ptr=np.r_[0,np.cumsum(list(map(len,rows)))].astype(np.uint64)
    indices=np.array([b for row in rows for b,w in sorted(row)],dtype=np.uint32)
    ptr.tofile(tmp_path/'indptr');indices.tofile(tmp_path/'indices')
    graph=SimpleNamespace(raw_genes=raw,genes=genes,valid_indices=np.arange(5),index_by_gene={g:i for i,g in enumerate(genes)},
        layers=[{'layer_name':name,'indptr_file':'indptr','indices_file':'indices'}],member=lambda n:tmp_path/n)
    foundation=SimpleNamespace(graph=graph,_path_matrices=OrderedDict())
    view=GraphView('fixture','a'*64,{name:LayerGraph(name,False,truth,frozenset(genes))});native=NeighborIndex(view)
    oracle=PathIndex(view,native);actual=SourcePathIndex(view,native,foundation)
    for source in genes:
        assert actual.distances(name,source)==oracle.distances(name,source)
        counts=_path_counts(oracle,name,source)
        for target in genes:
            assert actual.path(name,source,target)==oracle.path(name,source,target)
            assert actual.path_count(name,source,target)==counts.get(target,0)
    assert actual.path(name,genes[0],genes[3])==[genes[0],genes[1],genes[3]]
    assert actual.path_count(name,genes[0],genes[3])==2
    assert actual.path(name,genes[0],genes[4])==[]
    from runtime.world_model.s2_path_corpus import loop_genes
    parent={'domain':'stored','view':view,'foundation':foundation,'loop_inventory':{},
            'native_index':SimpleNamespace(_arrays=lambda layer:(ptr,indices,None))}
    assert loop_genes(parent,name)=={genes[4]}  # A structural zero-weight loop is still a loop.


def test_cached_path_target_strata_keep_cross_split_intermediate_vertices():
    from runtime.world_model.s2_path_corpus import target_profile
    # The shortest source->target route crosses a validation-only intermediate.
    parent={'anchor_cache':{},'groups':{'source':('s','train'),'middle':('m','validation'),
                                     'target':('t','train'),'absent':('a','train')}}
    calls=[]
    def distances(layer,source):
        calls.append((layer,source));return {'source':0,'middle':1,'target':2}
    index=SimpleNamespace(distances=distances)
    members=['source','target','absent']
    first=target_profile(parent,'layer','source','train',index,members)
    assert first['two_hops']==['target'] and first['one_hop']==[]
    assert first['negative']==['absent'] and first['reachable_count']==3
    assert target_profile(parent,'layer','source','train',index,members)==first
    assert calls==[('layer','source')]
