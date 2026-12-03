"""Exact degree/rank counts over pinned CSR structure, retaining zero edges.

For a stored union, one bit represents each possible native neighbor. ORing
source structure deduplicates across layers without relying on summed weights,
which can cancel or omit stored zero-weight edges in an aggregate graph.
"""
from collections import Counter
import numpy as np
from .s2_degrees import DegreeIndex
from .source_foundation import require


class SourceDegreeIndex(DegreeIndex):
    def __init__(self,view,index,foundation=None):
        super().__init__(view,index)
        self.foundation=foundation

    def _source_counts(self,selected):
        graph=self.foundation.graph
        if len(selected)==1:
            i=graph.layer_names.index(selected[0]);counts=self.foundation.degrees[i]
            return {g:int(counts[j]) for j,g in enumerate(graph.genes) if counts[j]>0}
        raw_size=len(graph.raw_genes);width=(raw_size+7)//8
        bits=np.zeros((raw_size,width),dtype=np.uint8);valid=np.zeros(raw_size,dtype=bool)
        valid[graph.valid_indices]=True
        descriptors={d['layer_name']:d for d in graph.layers}
        for layer in selected:
            d=descriptors[layer]
            paths=[graph.member(d[k+'_file']) for k in ('indptr','indices')]
            indptr=np.memmap(paths[0],mode='r',dtype='uint64')
            indices=np.memmap(paths[1],mode='r',dtype='uint32') if paths[1].stat().st_size else np.array([],dtype=np.uint32)
            for start in range(0,raw_size,128):
                end=min(start+128,raw_size);lo,hi=int(indptr[start]),int(indptr[end])
                if hi==lo:continue
                rows=np.repeat(np.arange(start,end,dtype=np.int64),np.diff(indptr[start:end+1]).astype(np.int64))
                columns=indices[lo:hi].astype(np.int64);keep=valid[rows]&valid[columns]
                rows,columns=rows[keep],columns[keep]
                np.bitwise_or.at(bits,(rows,columns//8),np.left_shift(np.uint8(1),(columns%8).astype(np.uint8)))
        popcount=np.array([int(i).bit_count() for i in range(256)],dtype=np.uint8)
        totals=popcount[bits].sum(axis=1,dtype=np.uint32)
        population=self.population(selected)
        return {g:int(totals[graph.index_by_gene[g]]) for g in population}

    def histogram(self,layer_ids,direction):
        if self.foundation is None:return super().histogram(layer_ids,direction)
        selected=tuple(layer_ids);key=(selected,direction)
        require(direction in ('incident','undirected'),'stored degree index has no original native direction')
        if key not in self._histograms:
            counts=self._source_counts(selected) if selected else {}
            require(set(counts)==set(self.population(selected)),'degree reference population changed')
            histogram=tuple(sorted(Counter(counts.values()).items()));self._counts[key]=counts;self._histograms[key]=histogram
            lower,size,ranks=0,len(counts),{}
            for degree,equal in histogram:ranks[degree]=(lower,equal,size);lower+=equal
            self._ranks[key]=ranks
        return [{'degree':degree,'node_count':count} for degree,count in self._histograms[key]]
