"""Exact maximum-weight source controls within historical pair split pools.

A block top-K bound finds maxima without sorting entire stored networks. The
subsequent census counts every qualifying distinct pair, with reservoir SRS
for exported proposal frames. No maximum is inferred across representations.
"""
from collections import Counter
from copy import deepcopy
import math
import numpy as np
from .s2_corpus import _pair_group
from .s2_audit_source import SourceFeatures
from .source_foundation import fingerprint


def controls(parent,layer,config):
    cache=parent.setdefault('weight_controls',{})
    if layer in cache:return cache[layer]
    capacity=config['sampling']['maximum_weight_proposals_per_layer'];seed=parent['seed']
    rng=np.random.Generator(np.random.PCG64(int(fingerprint([config['sampling']['seed'],'maximum_weights',parent['domain'],layer])[:16],16)))
    maxima={s:-math.inf for s in ('train','validation','test')}
    counts=Counter();reservoir={s:[] for s in maxima}
    def add(pair,weight):
        if pair[0]==pair[1]:return
        split=_pair_group(pair,seed)[1]
        if weight!=maxima[split]:return
        counts[split]+=1;cell=reservoir[split]
        if len(cell)<capacity:cell.append(tuple(pair))
        else:
            position=int(rng.integers(counts[split]))
            if position<capacity:cell[position]=tuple(pair)
    if parent['domain']=='native':
        edges=parent['view'].layers[layer].edges
        for pair,weight in edges.items():
            split=_pair_group(pair,seed)[1];maxima[split]=max(maxima[split],weight)
        for pair,weight in edges.items():add(pair,weight)
    else:
        graph=parent['foundation'].graph;d=next(d for d in graph.layers if d['layer_name']==layer)
        ptr,indices,weights=parent['native_index']._arrays(layer);n=len(weights);block_size=config['sampling']['weight_scan_block_size']
        valid=np.zeros(len(graph.raw_genes),dtype=bool);valid[graph.valid_indices]=True
        window=min(capacity,max(1,n))
        while n:
            bound=-math.inf
            for start in range(0,n,block_size):
                stop=min(start+block_size,n);block=weights[start:stop];amount=min(window,len(block))
                selected=np.argpartition(block,len(block)-amount)[-amount:]
                if amount<len(block):bound=max(bound,float(block[selected].min()))
                positions=start+selected;rows=np.searchsorted(ptr,positions,side='right')-1;cols=indices[positions]
                for pos,a,b in zip(positions,rows,cols):
                    a,b=int(a),int(b)
                    if not valid[a] or not valid[b] or a>b:continue
                    split=_pair_group((graph.raw_genes[a],graph.raw_genes[b]),seed)[1]
                    maxima[split]=max(maxima[split],float(weights[pos]))
            if all(maxima[s]>=bound for s in maxima):break
            if window>=block_size:break
            window=min(block_size,window*2)
        targets=[w for w in maxima.values() if math.isfinite(w)]
        for start in range(0,n,block_size):
            stop=min(start+block_size,n);positions=start+np.flatnonzero(np.isin(weights[start:stop],targets))
            rows=np.searchsorted(ptr,positions,side='right')-1;cols=indices[positions]
            for pos,a,b in zip(positions,rows,cols):
                a,b=int(a),int(b)
                if valid[a] and valid[b] and a<=b:add((graph.raw_genes[a],graph.raw_genes[b]),float(weights[pos]))
    result={'maximum_weight_by_pair_split':{s:w if math.isfinite(w) else None for s,w in maxima.items()},'eligible_distinct_pair_populations':dict(counts),
        'selected_pairs':reservoir,'conditional_maximum_pair_inclusion_probability':{
            s:min(capacity,counts[s])/counts[s] if counts[s] else None for s in maxima},
        'sampling':'reservoir SRS through every exact maximum-weight distinct pair in the declared native layer/split'}
    cache[layer]=result;return result


class ClaimSourceFeatures(SourceFeatures):
    def __init__(self,*args,parent,config,**kwargs):
        super().__init__(*args,**kwargs);self.parent,self.config=parent,config

    def for_row(self,row):
        meta=row['metadata'];plain=deepcopy(row);plain['metadata']['question_family']='S2.1'
        result=deepcopy(super().for_row(plain))
        if meta.get('catalog_case_id') in ('S2.13.16','S2.13.17') or 'catalog_case_id' not in meta:
            layer=meta.get('layer_id');pair=tuple(meta.get('gene_ids') or ())
            if layer in self.view.layers and len(pair)==2:
                native=self.view.layers[layer];key=pair if native.directed else tuple(sorted(pair))
                weight=native.edges.get(key)
                if weight is not None:
                    split=_pair_group(pair,self.seed)[1];source=controls(self.parent,layer,self.config)
                    result['high_weight_control']=weight==source['maximum_weight_by_pair_split'][split]
        return result
