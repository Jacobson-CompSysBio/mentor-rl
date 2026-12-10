"""Stored degree unions preserve zero edges and exclude quarantined endpoints."""
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from runtime.world_model.source_degree_index import SourceDegreeIndex
from runtime.world_model.s2_degrees import DegreeIndex
from runtime.world_model.s2_neighbors import NeighborIndex
from runtime.world_model.s2_sources import GraphView,LayerGraph


def test_union_and_full_population_ranks_match_native_oracle(tmp_path):
    genes=['ENSG00000000001','ENSG00000000002','ENSG00000000003'];raw=[*genes,'source']
    layers={};descriptors=[];degree=[]
    for ordinal,(name,pairs) in enumerate([('a',[(0,1,0.0),(2,3,4.0)]),('b',[(0,1,2.0),(1,2,0.0)])]):
        rows=[[] for _ in raw];truth={}
        for a,b,w in pairs:
            rows[a].append((b,w));rows[b].append((a,w))
            if a<3 and b<3:truth[(genes[a],genes[b])]=w
        indices=np.array([b for r in rows for b,w in sorted(r)],dtype=np.uint32)
        indptr=np.r_[0,np.cumsum(list(map(len,rows)))].astype(np.uint64)
        descriptor={'layer_name':name,'indptr_file':name+'_indptr','indices_file':name+'_indices'}
        indptr.tofile(tmp_path/descriptor['indptr_file']);indices.tofile(tmp_path/descriptor['indices_file']);descriptors.append(descriptor)
        nodes=frozenset(g for p in truth for g in p);layers[name]=LayerGraph(name,False,truth,nodes)
        degree.append([sum(g in p for p in truth) for g in genes])
    view=GraphView('fixture','a'*64,layers);native=NeighborIndex(view)
    graph=SimpleNamespace(raw_genes=raw,genes=genes,valid_indices=np.array([0,1,2]),index_by_gene={g:i for i,g in enumerate(genes)},
        layer_names=list(layers),layers=descriptors,member=lambda name:tmp_path/name)
    index=SourceDegreeIndex(view,native,SimpleNamespace(graph=graph,degrees=np.array(degree)))
    oracle=DegreeIndex(view,native)
    for selected in [('a',),('b',),('a','b'),()]:
        assert index.histogram(selected,'incident')==oracle.histogram(selected,'incident')
        for gene in genes:
            assert index.degree(selected,gene,'incident')==oracle.degree(selected,gene,'incident')
            assert index.rank_support(selected,gene,'incident')==oracle.rank_support(selected,gene,'incident')
    assert index.degree(('a','b'),genes[1],'incident')==2
