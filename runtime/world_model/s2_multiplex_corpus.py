"""Fresh multiplex predicates from complete stored and original native sources."""
from collections import Counter
from copy import deepcopy
from functools import lru_cache
import json
from types import SimpleNamespace

from . import source_family_corpus as shared
from . import s2_edge_corpus as edges
from . import s2_2_production as production
from .full_source_views import task_view,TaskIndex
from .s2_corpus import _pair_group
from .s2_context_sampling import SCOPE_RULE as LATTICE_SCOPE_RULE
from .s2_production_cases_1_3 import _multiplex_row
from .s2_reasoning_checks_v4 import unseen_values
from .source_foundation import fingerprint,require
from .source_table_wire import TableCatalogWire
from .source_task_reasoning import plan_from_row,render_row
from .s2_full_source import StoredNeighborIndex


class CatalogNeighborIndex(StoredNeighborIndex):
    """Retain read-only arrays across repeated complete-inventory edge scans.

    A multiplex predicate revisits every registered layer. The small rolling
    cache used for local neighborhood tasks would reopen all CSR files on each
    scan. These mappings are bounded by the pinned layer inventory and share
    the same immutable source bytes and native lookup implementation.
    """
    @lru_cache(maxsize=None)
    def _arrays(self,layer):
        return super()._arrays(layer)


def prepare(config, root, *, lattice=None):
    foundation,parents,bundle,baseline=shared.prepare(config, root, lattice=lattice)
    contract=production.load_build_contract()
    contract['system_prompt']+=LATTICE_SCOPE_RULE if lattice else shared.SCOPE_RULE
    for parent in parents.values():
        if parent['domain']=='stored':
            original=parent['native_index']
            parent['native_index']=CatalogNeighborIndex(original.foundation,original.view)
        parent['contract']=contract
        view=task_view(parent,parent['view'].layer_order);native=TaskIndex(parent['native_index'],view)
        parent['context']={'view':view,'index':SimpleNamespace(native_index=native),'native_index':native,
            'contract':contract,'registry':parent['registry'],'bank':parent['bank'],'seed':parent['seed']}
        parent['wire']=TableCatalogWire(view,parent['representation'])
        parent['frames_cache']={}
    return foundation,parents,bundle,baseline


def _native_pairs(parent,config,kind):
    view,index=parent['view'],parent['native_index'];cells=[]
    frames = {split: {} for split in parent.get('source_splits', ('train', 'validation'))}
    domain=parent['domain']
    directed=[name for name in view.layer_order if view.layers[name].directed]
    undirected=[name for name in view.layer_order if not view.layers[name].directed]
    if kind in ('first','subset') and domain!='lattice':
        # The reviewed prefix needs a first-layer positive and another support;
        # the subset needs both an included undirected and an excluded directed
        # support. Census intersections directly, rather than hoping a bounded
        # edge proposal happens to hit these rare complete-source branches.
        eligible=set();first_layer=view.layer_order[0]
        donors=directed if kind=='subset' else view.layer_order[1:]
        for donor in donors:
            for pair in view.layers[donor].edges:
                if pair[0]==pair[1]:continue
                canonical=tuple(sorted(pair))
                if (canonical in view.layers[first_layer].edges if kind=='first' else
                        any(canonical in view.layers[name].edges for name in undirected)):
                    eligible.add(canonical)
        pools=Counter()
        for pair in sorted(eligible):
            unit,split=_pair_group(pair,parent['seed']);pools[split]+=1
            if split not in frames:continue
            anchor=(first_layer if kind=='first' else next(name for name in undirected
                if pair in view.layers[name].edges))
            key=fingerprint(['native',kind,pair])
            frames[split][key]={'domain':'native','layer_id':anchor,'gene_ids':list(pair),'split':split,
                'split_unit':unit,'unit':key,'sampling':{'anchor_layer':'native/'+anchor,
                    'native_pair_frame':'complete_source_intersection_census',
                    'first_stage_inclusion_probability':1.0,'eligible_census_pairs':len(eligible),
                    'unconditional_semantic_inclusion_probability':None}}
        return frames,{'native_pair_predicate':kind,'proposal_cells':[],
            'native_source_layers':list(view.layer_order),'eligible_census_pairs':len(eligible),
            'eligible_pair_split_populations':dict(pools),
            'selection':'complete native pair-set intersection, followed by conditional frame sampling'}
    for layer in view.layer_order:
        native=view.layers[layer];direction='out' if native.directed else 'undirected'
        if kind in ('oneway','reverse','reciprocal','reciprocal_one','later','subset') and not native.directed:continue
        if kind=='first' and layer!=view.layer_order[0]:continue
        members=sorted(native.nodes)
        degrees=index.degrees(layer,direction) if domain=='lattice' else {g:len(index.neighbors(layer,g,direction)) for g in members}
        proposed=list(shared.anchors(members,degrees,key=[config['sampling']['seed'],'multiplex',kind,layer],config=config,native=True))
        for first,probability in proposed:
            partners=[g for g,w in index.neighbors(layer,first,direction) if g!=first]
            if kind=='first':
                partners=[g for g in partners if any((first,g) in view.layers[name].edges
                    or (g,first) in view.layers[name].edges for name in view.layer_order[1:])]
            if kind=='subset':
                partners=[g for g in partners if any(tuple(sorted((first,g))) in view.layers[name].edges
                    for name in undirected)]
            if kind in ('oneway','reverse'):
                partners=[g for g in partners if not any((g,first) in view.layers[name].edges for name in directed)]
            if kind.startswith('reciprocal'):
                partners=[g for g in partners if (g,first) in native.edges]
            if kind=='reciprocal_one':
                partners=[g for g in partners if sum(
                    ((first,g) in view.layers[name].edges or (g,first) in view.layers[name].edges)
                    if view.layers[name].directed else tuple(sorted((first,g))) in view.layers[name].edges
                    for name in view.layer_order)==1]
            amount=min(config['sampling']['partners_per_anchor'],len(partners))
            cells.append({'layer_id':layer,'anchor':first,'partner_population':len(partners),'partner_draws':amount,**probability})
            for second in edges._draw(partners,amount,[config['sampling']['seed'],kind,layer,first]):
                pair=[second,first] if kind=='reverse' else [first,second]
                unit,split=_pair_group(pair,parent['seed'])
                if split not in frames:continue
                key=fingerprint([domain,layer,pair])
                frames[split][key]={'domain':domain,'layer_id':layer,'gene_ids':pair,'split':split,
                    'split_unit':unit,'unit':key,'sampling':{**probability,'anchor_layer':domain+'/'+layer,
                        'partner_population':len(partners),'partner_draws':amount,'partner_inclusion_probability':amount/len(partners),
                        'unconditional_semantic_inclusion_probability':None}}
    return frames,{'proposal_cells':cells,'native_pair_predicate':kind}


def stored_support_counts(parent,pools):
    """Qualify singleton/multiple support by structural CSR point queries.

    Batch sparse lookups retain explicitly stored zero-weight edges. Counting
    before the draw avoids spending a type's quota on a different source state.
    """
    cache=parent.setdefault('stored_support_counts',{})
    pairs=sorted({tuple(sorted(c['gene_ids'])) for pool in pools.values() for c in pool.values()}-cache.keys())
    if not pairs:return cache
    index=parent['native_index'];foundation=getattr(index,'foundation',None)
    if foundation is None:
        for pair in pairs:
            cache[pair]=sum((pair in layer.edges or pair[::-1] in layer.edges) if layer.directed else pair in layer.edges
                            for layer in parent['view'].layers.values())
        return cache
    import numpy as np
    from scipy.sparse import csr_matrix
    graph=foundation.graph
    left=np.array([graph.index_by_gene[a] for a,b in pairs],dtype=np.int64)
    right=np.array([graph.index_by_gene[b] for a,b in pairs],dtype=np.int64)
    counts=np.zeros(len(pairs),dtype=np.uint32);n=len(graph.raw_genes)
    for layer in parent['view'].layer_order:
        offsets,indices,_=index._arrays(layer)
        matrix=csr_matrix((np.ones(len(indices),dtype=np.uint8),indices,offsets),shape=(n,n))
        counts+=np.asarray(matrix[left,right]).ravel().astype(np.uint32)
    cache.update((pair,int(count)) for pair,count in zip(pairs,counts))
    return cache


def frames(case,split,foundation,parents,config):
    number=int(case.split('.')[-1]);binding=production.CASE_BINDINGS[case]
    kind=('first' if number in (6,15,16,17) else 'oneway' if number==12 else 'reverse' if number==13
          else 'reciprocal_one' if number==14 else 'reciprocal' if number==21
          else 'later' if number==22 else 'subset' if number==18 else None)
    domain='lattice' if 'lattice' in parents else 'native' if kind else 'stored'
    parent=parents[domain]
    predicate='outside_multiplex' if number==5 else 'uneg' if number in (3,11,20) else 'identity' if number==4 else 'upos'
    key=kind or predicate
    if key not in parent['frames_cache']:
        if kind:values,report=_native_pairs(parent,config,kind)
        else:
            values,report=edges.source_frames(predicate,foundation,parents,config,
                                              requested_split=split if domain=='lattice' else None)
            for pool in values.values():
                for coordinate in pool.values():coordinate['sampling']['anchor_layer']=domain+'/'+coordinate['layer_id']
        parent['frames_cache'][key]=values,report
    values,report=parent['frames_cache'][key]
    counts=(stored_support_counts(parent,values) if not kind and binding.condition in ('multiple','one') else None)
    frame={};duplicates=0;excluded=0
    absent_cache=parent.setdefault('_last_absent_layer',{})
    names=parent['view'].layer_order
    for donor,original in values[split].items():
        pair=original['gene_ids']
        if counts is not None:
            support=counts[tuple(sorted(pair))]
            if not (support>=2 if binding.condition=='multiple' else support==1):
                excluded+=1;continue
        if binding.scope=='absent_layer':
            for gene in pair:
                if gene not in absent_cache:
                    absent_cache[gene]=next((i for i in range(len(names)-1,-1,-1)
                        if gene not in parent['view'].layers[names[i]].nodes),None)
            absent=[absent_cache[g] for g in pair if absent_cache[g] is not None]
            if not absent:continue
            scope={'kind':'layers','layer_ids':[names[max(absent)]],'layer_family':None}
        else:scope=production._scope(parent['view'],binding,pair)
        semantic=fingerprint([domain,pair,scope,binding.query,binding.mode,
            1 if binding.mode=='top_k' else None])
        if semantic in frame:duplicates+=1;continue
        coordinate=deepcopy(original);coordinate.update(case=case,unit=semantic)
        coordinate['sampling'].update(donor_source_unit=donor,
            semantic_unit='literal endpoint order, requested scope, predicate, mode and limit; donor layer is not a new task',
            unconditional_semantic_inclusion_probability=None)
        frame[semantic]=coordinate
    result=deepcopy(report);result.update(proposals_before_semantic_dedup=len(values[split]),
        semantic_units_after_dedup=len(frame),duplicate_donor_proposals=duplicates,
        source_support_predicate_exclusions=excluded,
        probability_note='Anchor/partner proposal paths remain separate from conditional deduplicated-frame draws; no marginal semantic probability is claimed.')
    return frame,result


def _validate(row,parent):
    context=parent['context']
    production.validate_case_row(row,context['view'],bank=context['bank'],contract=context['contract'],registry=context['registry'])


def catalog_result_reasoning(plan,index,wire):
    """Derive a selection from visible predicates without repeating every table row."""
    turn=plan['turns'][index];result=turn['result']
    if not isinstance(result,dict) or result.get('layer_results') is None:return None
    coverage=result['coverage'];rows=result['layer_results']
    positive=[r['layer_id'] for r in rows if r['edge_exists']]
    selected=result['supporting_layer_ids'];request=plan['task']['request']
    text=(f"For {result['gene_ids']}, visible native predicates check {len(coverage['checked_layer_ids'])} "
          f"of {len(coverage['requested_layer_ids'])} requested layers. "
          f"Positive layers in canonical order: {positive}. ")
    if request['mode']=='top_k':
        text+=(f"Select the first {request['top_k']} positives: {selected}. " if len(positive)>=request['top_k'] else
               f"Exhaustive checking yields only {len(positive)} positives; retain all: {selected}. ")
    elif request['mode']=='exists':
        text+=("A checked positive establishes existence. " if selected else
               "Exhaustive checked negatives establish that no requested layer supports the pair. ")
    else:text+=f"Complete retrieval retains all {len(selected)} positive layers. "
    text+=(f"Unchecked layers: {coverage['unchecked_layer_ids']}. "
           f"The visible proof permits {turn['decision']['kind']} for this request.")
    return wire.compact_reasoning(text,[positive,selected,coverage['unchecked_layer_ids']])


def author(coordinate,parent,bundle,config):
    context=parent['context'];binding=production.CASE_BINDINGS[coordinate['case']]
    fact=production._fact(context['view'],coordinate['gene_ids'],binding,parent['seed'])
    require(fact.split==coordinate['split'] and production._condition(context['view'],fact,binding,parent['registry']),
            'multiplex proposal does not realize the reviewed native source predicate')
    ordinal=int(fingerprint([coordinate['unit'],coordinate['case'],'wording'])[:16],16)%4
    row=_multiplex_row(coordinate['case'],fact,context,ordinal);_validate(row,parent)
    plan=plan_from_row(row,parent['renderer'],bundle,parent['receipt']);row,fallback=render_row(row,parent['renderer'],plan)
    require(not unseen_values(row),'native multiplex reasoning contains unseen values')
    if parent['domain']!='lattice' and len(context['view'].layer_order)>config['sampling']['catalog_threshold']:
        from .s2_inventory_corpus import _layer_lists
        native=deepcopy(row);wire=parent['wire'];row=wire.compact_row(row,config['wire_contract_version'])
        require(wire.expand_row(row,parent['contract'])==native,'multiplex table encoding changes native values')
        known=list(_layer_lists(json.loads(native['messages'][1]['content'])))
        known.extend(_layer_lists([m.get('content') for m in native['messages'][3:]]))
        known.extend(_layer_lists([m['tool_call']['arguments'] for m in native['messages'] if 'tool_call' in m]))
        for i,message in enumerate(m for m in row['messages'][3:] if m['role']=='assistant'):
            message['thinking']=wire.compact_reasoning(message['thinking'],known)
            if message.get('tool_call',{}).get('name')=='get_edge_layers':
                turn=plan['turns'][i];args=message['tool_call']['arguments']
                if turn['decision']['kind']=='retry':
                    message['thinking']=(f"The preceding acquisition for {args['gene_ids']} failed. "
                        "One identical retry remains; retain earlier evidence and repeat the same remaining-scope call.")
                else:
                    message['thinking']=(f"The {len(turn['visible_record_ids'])} visible evidence records do not yet "
                        f"settle {args['mode']} retrieval for {args['gene_ids']} with {args['edge_query']}. "
                        "Retain their checked predicates and acquire only the remaining source scope.")
            elif 'tool_call' not in message:
                concise=catalog_result_reasoning(plan,i,wire)
                if concise is not None:message['thinking']=concise
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],
        source_unit=coordinate['unit'],source_sampling=deepcopy(coordinate['sampling']),
        full_source_global_membership_count=len(context['view'].multiplex_nodes))
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    parent=parents[row['metadata']['source_domain']]
    require(row['metadata']['source_representation']==parent['representation'],'multiplex source representation changed')
    native=parent['wire'].expand_row(row,parent['contract'])
    _validate(native,parent);require(not unseen_values(row),'saved multiplex reasoning contains unseen values')
