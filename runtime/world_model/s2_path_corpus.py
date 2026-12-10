"""Full-layer shortest-path tasks sampled throughout complete native sources."""
from collections import Counter
from copy import deepcopy
import json
import numpy as np
from types import FunctionType,SimpleNamespace

from . import source_family_corpus as shared
from . import s2_11_corpus as base,s2_11_sampling as sampling
from . import s2_production_cases_11_13 as producer
from .s2_audit_source import SourceFeatures
from .s2_3_corpus import gene_group
from .source_path_index import SourcePathIndex,TargetPathCounts
from .source_foundation import fingerprint,pinned,require
from .source_task_reasoning import plan_from_row,render_row
from .s2_reasoning_checks_v4 import unseen_values


def _counts(index,layer,source):
    return TargetPathCounts(index,layer,source) if isinstance(index,SourcePathIndex) and index.uses_csr else sampling._path_counts(index,layer,source)


_fast_fact=FunctionType(sampling.fact_from_genes.__code__,{**sampling.fact_from_genes.__globals__,'_path_counts':_counts},
    sampling.fact_from_genes.__name__,sampling.fact_from_genes.__defaults__,sampling.fact_from_genes.__closure__)
_fast_fact.__kwdefaults__=sampling.fact_from_genes.__kwdefaults__
_fast_validate=FunctionType(base.validate_row.__code__,{**base.validate_row.__globals__,'fact_from_genes':_fast_fact},
    base.validate_row.__name__,base.validate_row.__defaults__,base.validate_row.__closure__)
_fast_validate.__kwdefaults__=base.validate_row.__kwdefaults__
_module=SimpleNamespace(**{k:v for k,v in vars(base).items() if not k.startswith('__')})
_module.validate_row=_fast_validate


def prepare(config, root, *, lattice=None):
    foundation,parents,bundle,baseline=shared.prepare(config, root, lattice=lattice)
    for parent in parents.values():
        parent['path_contexts']={};parent['anchor_cache']={};parent['loop_inventory']={}
    return foundation,parents,bundle,baseline


def loop_genes(parent,layer):
    """Read structural self-edges without sorting every member's neighborhood."""
    if layer not in parent['loop_inventory']:
        index=parent['native_index']
        if parent['domain']=='stored':
            graph=parent['foundation'].graph;ptr,ids,_=index._arrays(layer);values=set()
            for gene in parent['view'].layers[layer].nodes:
                i=graph.index_by_gene[gene];lo,hi=int(ptr[i]),int(ptr[i+1])
                offset=lo+int(np.searchsorted(ids[lo:hi],i))
                if offset<hi and int(ids[offset])==i:values.add(gene)
        elif parent['domain']=='lattice':
            view=parent['view']
            values={gene for gene in view.layers[layer].nodes if (gene,gene) in view.layers[layer].edges}
        else:values={a for a,b in parent['view'].layers[layer].edges if a==b}
        parent['loop_inventory'][layer]=values
    return parent['loop_inventory'][layer]


def target_profile(parent,layer,source,split,index,members,zero_out=False):
    """Reuse exact native hop strata across cases on the same source anchor.

    Only query targets are filtered to the declared split; BFS still traverses
    every native intermediate vertex. Cached target pools do not change draws.
    """
    key=(layer,source,split,zero_out)
    if key not in parent['anchor_cache']:
        distances=index.distances(layer,source)
        same_split=[(g,h) for g,h in distances.items() if parent['groups'][g][1]==split]
        parent['anchor_cache'][key]={
            'reachable_count':len(distances),
            'negative':[g for g in members if g not in distances],
            'one_hop':[g for g,h in same_split if h==1],
            'two_hops':[g for g,h in same_split if h==2],
            'long':[g for g,h in same_split if h>=4]}
    return parent['anchor_cache'][key]


def context_for(parent,layer):
    if layer not in parent['path_contexts']:
        context=shared.context_for(parent,layer);view=context['view'];pin=producer.PATH_REQUEST_BANK
        path=pinned(pin,base.ROOT);requests=json.loads(path.read_text())
        contract={**context['contract'],'_requests':requests,'production_request_bank':dict(pin)}
        prepared={**context,'number':11,'module':_module,'contract':contract,
            'index':SourcePathIndex(view,context['index'].native_index,parent['foundation'] if parent['domain']=='stored' else None),
            'features':SourceFeatures(view,context['index'],seed=parent['seed'])}
        context['_production_11']=prepared;parent['path_contexts'][layer]=context
    return parent['path_contexts'][layer]


def frames(case,split,foundation,parents,config):
    number=int(case.split('.')[-1]);frame={};cells=[];rejected=Counter()
    native_only=number in (9,10,15,25,34)
    negative=number in (1,2,3,4,10,11,18,28,32,34,35,36)
    for domain,parent in parents.items():
        if native_only and domain=='stored':continue
        view=parent['view'];native=parent['native_index']
        for layer in view.layer_order:
            directed=view.layers[layer].directed;side='out' if directed else 'undirected'
            if native_only and not directed or number in (1,35) and directed:continue
            members=[g for g in sorted(view.layers[layer].nodes) if parent['groups'][g][1]==split]
            absent=[g for g in parent['global_pools'][split] if g not in view.layers[layer].nodes]
            missing=parent['outside_pools'][split]
            if number==15:members=[g for g in members if g in loop_genes(parent,layer)]
            if number==16:members=[g for g in members if g not in loop_genes(parent,layer)]
            if number==34:members=[g for g in members if not native.neighbors(layer,g,side)]
            if not members:continue
            if domain=='stored':
                i=foundation.graph.layer_names.index(layer);degrees={g:int(foundation.degrees[i,foundation.genes[g]['graph_column']]) for g in members}
            elif domain=='lattice':degrees=native.degrees(layer,side)
            else:degrees={g:len(native.neighbors(layer,g,side)) for g in members}
            anchors=list(shared.anchors(members,degrees,key=[config['sampling']['seed'],'paths',domain,layer,split,number if number in (15,16,34) else 'ordinary'],config=config,native=domain=='native'))
            cells.append({'domain':domain,'layer_id':layer,'split_members':len(members),'split_layer_exclusions':len(absent),
                          'split_global_exclusions':len(missing),'degree_stratified_sources':len(anchors),
                          'targets_per_hop_stratum':config['sampling']['path_targets_per_hop']})
            context=context_for(parent,layer);index=context['_production_11']['index']
            for source,probability in anchors:
                distances={};pool=[];category=''
                if number in (15,16,17):pool=[source];category='zero_hop'
                elif number in (6,30):pool=absent;category='layer_exclusion'
                elif number in (7,31):pool=missing;category='global_exclusion'
                elif number in (23,24,25,26):pool=[g for g in members if g!=source];category='literal_diagnostic_or_fault'
                else:
                    profile=target_profile(parent,layer,source,split,index,members,zero_out=number==34)
                    if negative:
                        if number==35 and profile['reachable_count']>8:
                            rejected['reviewed closed-component proof requires at most eight members']+=1;continue
                        pool=profile['negative'];category='unreachable_layer_member'
                    elif number==12:pool=profile['one_hop'];category='one_hop'
                    elif number==33:pool=profile['long'];category='at_least_four_hops'
                    else:pool=profile['two_hops'];category='two_hops'
                amount=min(config['sampling']['path_targets_per_hop'],len(pool))
                chosen=shared._pick(sorted(pool),amount,[config['sampling']['seed'],case,domain,layer,source,split]) if amount else []
                if not chosen:rejected['no target in declared source hop or membership stratum']+=1
                for target in chosen:
                    pair=[target,target] if number in (30,31) else [source,target]
                    if number==10 and not index.path(layer,target,source):continue
                    if number==29 and _counts(index,layer,source)[target]<=1:continue
                    unit=fingerprint([domain,layer,pair]);frame[unit]={'case':case,'split':split,'domain':domain,'layer_id':layer,
                        'gene_ids':pair,'unit':unit,'sampling':{**probability,'anchor_layer':domain+'/'+layer,'construction':category,
                            'conditional_target_population':len(pool),'target_draws':amount,'conditional_target_probability':amount/len(pool),
                            'unconditional_semantic_inclusion_probability':None}}
    return frame,{'source_population_cells':cells,'restrictions':dict(rejected),
        'search_scope':'complete native layer adjacency; query endpoint split never filters intermediate vertices'}


def author(coordinate,parent,bundle,config):
    context=context_for(parent,coordinate['layer_id']);prepared=context['_production_11']
    case=coordinate['case'];template=parent['templates'][case]['metadata'];ordinal=int(fingerprint([coordinate['unit'],case])[:16],16)%4
    fact=_fast_fact(prepared['view'],prepared['index'],coordinate['layer_id'],coordinate['gene_ids'],parent['seed'],
                    split=coordinate['split'],category='full_source_path')
    require(producer._eligible(11,int(case.split('.')[-1]),fact,prepared),'path proposal does not realize reviewed source predicate')
    wrapper=int(fingerprint([coordinate['unit'],case,'wrapper'])[:16],16)%len(parent['bank'][coordinate['split']][template['framing']])
    row=producer._build(prepared,case,fact,template['framing'],wrapper,ordinal);producer.validate_row(row,context)
    plan=plan_from_row(row,parent['renderer'],bundle,{**parent['receipt'],'task_layers':list(prepared['view'].layer_order)})
    row,fallback=render_row(row,parent['renderer'],plan)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],source_unit=coordinate['unit'],
        source_sampling=deepcopy(coordinate['sampling']),full_source_global_membership_count=len(prepared['view'].multiplex_nodes))
    require(not unseen_values(row),'path reasoning contains unseen values')
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    parent=parents[row['metadata']['source_domain']]
    require(row['metadata']['source_representation']==parent['representation'],'path source representation changed')
    producer.validate_row(row,context_for(parent,row['metadata']['layer_id']))
    require(not unseen_values(row),'saved path reasoning contains unseen values')
