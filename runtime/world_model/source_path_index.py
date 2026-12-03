"""Canonical complete CSR BFS and exact shortest-route counts for stored layers.

Traversal uses source structure, including explicit zero-weight edges. Invalid
header endpoints are removed before traversal. Gene-sorted CSR queue order is
identical to the original native BFS's tie rule.
"""
from collections import OrderedDict
from functools import lru_cache
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
from .s2_paths import PathIndex


class SourcePathIndex(PathIndex):
    def __init__(self,view,index,foundation=None):
        self.foundation=foundation
        self.store=getattr(view, 'store', None)
        if foundation is None and self.store is None:
            super().__init__(view,index);return
        self.view,self.native_index,self.global_nodes=view,index,view.multiplex_nodes
        if self.store is not None:
            self.genes,self.gene_index=self.store.genes,self.store.gene_index
            self._path_matrices=OrderedDict()
        else:
            self.genes,self.gene_index=foundation.graph.raw_genes,foundation.graph.index_by_gene
            if not hasattr(foundation,'_path_matrices'):foundation._path_matrices=OrderedDict()
            self._path_matrices=foundation._path_matrices

    @property
    def uses_csr(self):
        return self.foundation is not None or self.store is not None

    def matrix(self,layer):
        cache=self._path_matrices
        if layer not in cache:
            n=len(self.genes)
            if self.store is not None:
                ptr,indices,_=self.store.csr(layer)
                valid=None if self.store.is_pen(layer) else self.view.universe
            else:
                graph=self.foundation.graph
                d=next(d for d in graph.layers if d['layer_name']==layer)
                p,q=graph.member(d['indptr_file']),graph.member(d['indices_file'])
                ptr=np.memmap(p,mode='r',dtype='uint64')
                indices=np.memmap(q,mode='r',dtype='uint32') if q.stat().st_size else np.array([],dtype=np.uint32)
                valid=np.zeros(n,dtype=bool);valid[graph.valid_indices]=True
            selected,offsets=indices,ptr
            if valid is not None:
                rows=np.repeat(np.arange(n,dtype=np.int64),np.diff(ptr).astype(np.int64))
                keep=valid[rows]&valid[indices]
                selected=indices[keep];counts=np.bincount(rows[keep],minlength=n)
                offsets=np.r_[0,np.cumsum(counts)]
            cache[layer]=csr_matrix((np.ones(len(selected),dtype=np.uint8),selected,offsets),shape=(n,n))
            if len(cache)>8:cache.popitem(last=False)
        cache.move_to_end(layer);return cache[layer]

    @lru_cache(maxsize=32)
    def raw_tree(self,layer,source):
        n=len(self.genes)
        distances=np.full(n,-1,dtype=np.int32);parents=np.full(n,-9999,dtype=np.int32)
        if source not in self.view.layers[layer].nodes:return parents,distances
        root=self.gene_index[source]
        order,parents=breadth_first_order(self.matrix(layer),root,directed=True,return_predecessors=True)
        distances[root]=0
        for node in order[1:]:distances[node]=distances[parents[node]]+1
        return parents,distances

    def distances(self,layer_id,source):
        if not self.uses_csr:return super().distances(layer_id,source)
        distances=self.raw_tree(layer_id,source)[1]
        return {self.genes[int(i)]:int(distances[i]) for i in np.flatnonzero(distances>=0)}

    def path(self,layer_id,source,target):
        if not self.uses_csr:return super().path(layer_id,source,target)
        goal=self.gene_index.get(target)
        if goal is None:return []
        parents,distances=self.raw_tree(layer_id,source)
        if distances[goal]<0:return []
        values=[]
        while goal>=0:values.append(self.genes[goal]);goal=int(parents[goal])
        return list(reversed(values))

    def path_count(self,layer,source,target):
        root=self.gene_index.get(source);goal=self.gene_index.get(target)
        if root is None or goal is None:return 0
        distances=self.raw_tree(layer,source)[1]
        if distances[goal]<0:return 0
        matrix=self.matrix(layer)
        if self.view.layers[layer].directed:
            matrix=matrix.transpose().tocsr()
        counts={root:1};pending=[(goal,False)]
        while pending:
            node,ready=pending.pop()
            if node in counts:continue
            neighbors=matrix.indices[matrix.indptr[node]:matrix.indptr[node+1]]
            earlier=[int(i) for i in neighbors if distances[i]==distances[node]-1]
            if ready:counts[node]=sum(counts[i] for i in earlier)
            else:
                pending.append((node,True));pending.extend((i,False) for i in earlier if i not in counts)
        return counts[goal]


class TargetPathCounts:
    def __init__(self,index,layer,source):self.index,self.layer,self.source=index,layer,source
    def __getitem__(self,target):return self.index.path_count(self.layer,self.source,target)
