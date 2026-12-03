"""Declared finite source-set proposals across complete native layer populations.

Anchor genes are stratified by full native degree after fixed source splitting.
Partners are SRS draws from explicitly recorded eligible membership/adjacency
pools. Motif restrictions are source predicates, not changes to source edges.
The deduplicated combinatorial subset marginal is intentionally not claimed.
"""
from collections import Counter
from copy import deepcopy
from itertools import combinations

from . import source_family_corpus as shared
from .s2_2_identity import get_symbols
from .s2_3_corpus import gene_group
from .source_foundation import fingerprint
from .s2_2_corpus import VariantUnavailable


def _scope(layer):return {'kind':'layers','layer_ids':[layer],'layer_family':None}


def _draw(pool,n,key):return shared._pick(sorted(pool),n,key)


def _members(parent,layer,split):
    view=parent['view']
    return [g for g in sorted(view.layers[layer].nodes) if parent['groups'][g][1]==split]


def _strong_prefix_frames(case,split,parents):
    """Retain every reduced native SCC witness, beyond size-three motifs.

    A sufficient proper strong prefix need not exist on a directed triangle.
    The existing complete-source decomposition visits all same-split directed
    components and peels the last canonical arc when a component is unsuitable.
    Its reductions choose source subsets; every edge is recomputed unchanged.
    """
    from .s2_10_supplemental import select_fact,_reduce_witness
    from .s2_subgraphs import SubgraphIndex
    domain='lattice' if 'lattice' in parents else 'native'
    parent=parents[domain];view=parent['view']
    index=SubgraphIndex(view,index=parent['native_index'])
    try:
        _,report=select_fact(view,index,split=split,seed=parent['seed'])
    except VariantUnavailable:
        if domain!='lattice':
            raise
        return {}, {'restrictions': {'no native proper strong-prefix witness in this context': 1}}
    frame={}
    for entry in report['examined_strong_components']:
        if entry['proper_strong_prefix'] is None:continue
        layer=entry['layer_id'];genes,removed=_reduce_witness(index,layer,entry['gene_ids'])
        unit=fingerprint([domain,layer,sorted(genes)])
        frame.setdefault(unit,{'case':case,'split':split,'domain':domain,'layer_id':layer,
            'gene_ids':genes,'unit':unit,'sampling':{'anchor_layer':domain+'/'+layer,
                'construction':'native_strong_component_proper_prefix',
                'source_component_gene_ids':entry['gene_ids'],'removed_gene_ids':removed,
                'proposal_scheme':report['search'],
                'unconditional_semantic_inclusion_probability':None}})
    return frame,{'source_population_cells':report['source_domains'],
        'restrictions':{},'strong_prefix_source_search':report,
        'subset_distribution':'one deterministic reduced witness per qualifying native component; all qualifying reduced units retained in the proposal frame; no uniform combinatorial-subset claim'}


def graph_frames(case,split,foundation,parents,config):
    family,number=map(int,case.split('.')[1:]);frame={};cells=[];rejected=Counter()
    strong_report=None
    if family==10 and number==20:
        frame,strong_report=_strong_prefix_frames(case,split,parents)
    native_only=(family==9 and number in (4,7,8,9,23,27) or family==10 and number in (12,13,14,15,16,17,20,21,24))
    undirected_only=(family==9 and number==21 or family==10 and number in (1,2,22,23,28))
    loops=(family==9 and number in (9,27) or family==10 and number==12)
    for domain,parent in parents.items():
        if native_only and domain=='stored':continue
        view,native=parent['view'],parent['native_index']
        template=parent['templates'][case]['metadata']
        for layer in view.layer_order:
            directed=view.layers[layer].directed;direction='out' if directed else 'undirected'
            if native_only and not directed or undirected_only and directed:continue
            members=_members(parent,layer,split)
            absent=[g for g in parent['global_pools'][split] if g not in view.layers[layer].nodes]
            missing=parent['outside_pools'][split]
            if loops:members=[g for g in members if g in dict(native.neighbors(layer,g,direction))]
            if not members:rejected['empty member anchor pool']+=1;continue
            if domain=='stored':
                i=foundation.graph.layer_names.index(layer)
                degrees={g:int(foundation.degrees[i,foundation.genes[g]['graph_column']]) for g in members}
            elif domain=='lattice':degrees=native.degrees(layer,direction)
            else:degrees={g:len(native.neighbors(layer,g,direction)) for g in members}
            selected=list(shared.anchors(members,degrees,key=[config['sampling']['seed'],case,split,domain,layer],config=config,native=domain=='native'))
            cells.append({'domain':domain,'layer_id':layer,'split_member_population':len(members),
                'outside_layer_population':len(absent),'outside_multiplex_population':len(missing),
                'degree_stratified_anchors':len(selected),'partner_draws_per_anchor':config['sampling']['graph_partners_per_anchor']})
            for anchor,probability in selected:
                neighbors=[g for g,w in native.neighbors(layer,anchor,direction)
                    if g!=anchor and parent['groups'][g][1]==split]
                all_neighbors={g for d in native.directions(layer) for g,w in native.neighbors(layer,anchor,d)}
                nonneighbors=([g for g in members if g!=anchor and g not in all_neighbors]
                    if family==9 and number in (2,3,21) or family==10 and number in (7,28) else [])
                for ordinal in range(config['sampling']['graph_partners_per_anchor']):
                    key=[config['sampling']['seed'],case,split,domain,layer,anchor,ordinal]
                    genes=None;partners=None;population=None;kind=''
                    if family==9:
                        if number==1:
                            a=_draw(absent,1,key+['outside']);b=_draw(missing,1,key+['missing'])
                            if a and b:genes=[anchor,*a,*b];kind='three_membership_categories'
                        elif number in (2,21):
                            partners=_draw(neighbors,1,key+['edge'])
                            if partners:
                                partner_neighbors={g for d in native.directions(layer) for g,w in native.neighbors(layer,partners[0],d)}
                                isolated=[g for g in nonneighbors if g!=partners[0] and g not in partner_neighbors]
                                tail=_draw(isolated,1,key+['isolate'])
                                if tail:genes=[anchor,*partners,*tail];kind='edge_and_selected_isolate';population=len(isolated)
                        elif number==3:
                            partners=_draw(nonneighbors,1,key);genes=[anchor,*partners] if partners else None;kind='edgeless_pair';population=len(nonneighbors)
                        elif number in (9,10,25,27,30):genes=[anchor];kind='singleton'
                        elif number in (11,26):
                            source=absent if number==11 else missing
                            genes=_draw(source,1,key);kind='excluded_input';population=len(source)
                        elif number==12:genes=[];kind='empty_input'
                        elif number in (13,14,15,16,17,18):
                            if number==15 and directed:
                                pool=[g for g in neighbors if anchor in dict(native.neighbors(layer,g,'out'))]
                                partners=_draw(pool,1,key);population=len(pool)
                            else:partners=_draw(neighbors,2,key);population=len(neighbors)
                            if partners:genes=[anchor,*partners];kind='native_connected_set'
                        elif number==22:
                            tail=_draw(missing,1,key)
                            if tail:genes=[anchor,*tail];kind='projection_with_exclusion';population=len(missing)
                        else:
                            pool=neighbors
                            if number==7:pool=[g for g in neighbors if anchor>g and anchor not in dict(native.neighbors(layer,g,'out'))]
                            if number==8:pool=[g for g in neighbors if anchor in dict(native.neighbors(layer,g,'out'))]
                            partners=_draw(pool,1,key);population=len(pool)
                            if partners:genes=[anchor,*partners];kind='native_pair'
                    else:
                        if number in (2,22):
                            sides=[g for g,w in native.neighbors(layer,anchor,direction) if g!=anchor and parent['groups'][g][1]==split]
                            choices=_draw(sides,min(8,len(sides)),key+['bridge']) or []
                            candidates=[(a,b) for a,b in combinations(choices,2) if not any(t==b for d in native.directions(layer) for t,w in native.neighbors(layer,a,d))]
                            chosen=_draw(candidates,1,key+['pair'])
                            if chosen:genes=list(chosen[0]);kind='unselected_bridge';population=len(candidates)
                        elif number==28:
                            partners=_draw(neighbors,1,key+['edge'])
                            if partners:
                                other_neighbors={g for d in native.directions(layer) for g,w in native.neighbors(layer,partners[0],d)}
                                pool=[g for g in nonneighbors if g!=partners[0] and g not in other_neighbors]
                                tail=_draw(pool,1,key+['isolate'])
                                if tail:genes=[anchor,*partners,*tail];kind='native_pair_and_unclassified_isolate';population=len(pool)
                        elif number==3:
                            tail=_draw(absent,1,key)
                            if tail:genes=[anchor,*tail];kind='one_member_one_layer_exclusion';population=len(absent)
                        elif number==5:
                            partners=_draw(neighbors,1,key);tail=_draw(absent,1,key+['outside'])
                            if partners and tail:genes=[anchor,*partners,*tail];kind='native_pair_with_exclusion'
                        elif number==7:
                            partners=_draw(nonneighbors,1,key);genes=[anchor,*partners] if partners else None;kind='edgeless_pair';population=len(nonneighbors)
                        elif number in (6,11,12):genes=[anchor];kind='singleton'
                        elif number==9:genes=[];kind='empty_input'
                        elif number in (10,33):genes=_draw(missing,1,key);kind='excluded_input';population=len(missing)
                        elif number in (13,14,21):
                            incoming=[g for g,w in native.neighbors(layer,anchor,'in') if g!=anchor and parent['groups'][g][1]==split]
                            before=_draw(incoming,1,key+['in']);after=_draw(neighbors,1,key+['out'])
                            if before and after and before!=after:genes=[*before,anchor,*after];kind='directed_chain';population=[len(incoming),len(neighbors)]
                        elif number==20:
                            partners=_draw(neighbors,1,key+['cycle_first'])
                            incoming={g for g,w in native.neighbors(layer,anchor,'in')}
                            if partners:
                                pool=[g for g,w in native.neighbors(layer,partners[0],'out')
                                    if g!=anchor and g!=partners[0] and g in incoming and parent['groups'][g][1]==split]
                                tail=_draw(pool,1,key+['cycle_last'])
                                if tail:genes=[anchor,*partners,*tail];kind='native_directed_cycle';population=len(pool)
                        elif number==15:
                            pool=[g for g in neighbors if anchor in dict(native.neighbors(layer,g,'out'))]
                            partners=_draw(pool,1,key);population=len(pool)
                            if partners:genes=[anchor,*partners];kind='reciprocal_pair'
                        elif number==18:
                            partners=_draw(neighbors,1,key+['triangle_first'])
                            if partners:
                                other_neighbors={g for d in native.directions(layer) for g,w in native.neighbors(layer,partners[0],d)}
                                pool=[g for g in neighbors if g!=partners[0] and g in other_neighbors]
                                tail=_draw(pool,1,key+['triangle_last'])
                                if tail:genes=[anchor,*partners,*tail];kind='native_triangle';population=len(pool)
                        elif number in (4,17,19,25,26,32,34):
                            partners=_draw(neighbors,2,key);population=len(neighbors)
                            if partners:genes=[anchor,*partners];kind='native_connected_set'
                        else:
                            partners=_draw(neighbors,1,key);population=len(neighbors)
                            if partners:genes=[anchor,*partners];kind='native_pair'
                    if genes is None:rejected['source motif or membership pool unavailable']+=1;continue
                    if not genes and gene_group('empty-set:'+domain+':'+layer,parent['seed'])[1]!=split:continue
                    if family==9 and number==10 and anchor in all_neighbors or family==10 and number==11 and anchor in all_neighbors:continue
                    if family==9 and number in (4,30) or family==10 and number in (4,34):
                        try:get_symbols(genes,parent['registry'])
                        except ValueError:rejected['unique assigned symbols required']+=1;continue
                    if (family==9 and number in (5,6,21,23) or family==10 and number in (23,24,28)):
                        total=sum(len(native.neighbors(layer,g,direction)) for g in genes if g in view.layers[layer].nodes)
                        if total>config['sampling']['maximum_complete_native_entries']:
                            rejected['declared saved complete-native-list size restriction']+=1;continue
                    unit=fingerprint([domain,layer,sorted(genes)])
                    frame.setdefault(unit,{'case':case,'split':split,'domain':domain,'layer_id':layer,'gene_ids':genes,
                        'unit':unit,'sampling':{**probability,'anchor_layer':domain+'/'+layer,'proposal_draw':ordinal,
                            'construction':kind,'partner_population':population,'conditional_partner_scheme':'SRS without replacement from the declared source motif pool',
                            'unconditional_semantic_inclusion_probability':None}})
    report={'source_population_cells':cells,'restrictions':dict(rejected),
        'subset_distribution':'finite degree-stratified anchor and conditional motif proposals; no uniform combinatorial-subset claim'}
    if strong_report is not None:report['supplemental_strong_prefix_frame']=strong_report
    return frame,report
