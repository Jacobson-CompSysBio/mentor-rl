"""Full-source singleton membership and evidence-specific claim supervision."""
from collections import Counter
from copy import deepcopy
import json
import numpy as np
from scipy.sparse import csr_matrix
from . import source_family_corpus as shared,source_claim_context as sources
from . import s2_12_sampling as sampling,s2_production_cases_11_13 as producer
from .s2_3_corpus import gene_group
from .s2_multiplex import MultiplexRuntime
from .s2_reasoning_checks_v4 import unseen_values
from .s2_case_specs_v2 import fingerprint as trace_fingerprint
from .source_foundation import fingerprint,require
from .source_task_reasoning import plan_from_row,render_row


def prepare(config, root, *, lattice=None):
    foundation,parents,bundle,baseline=sources.prepare(config, root, lattice=lattice)
    for parent in parents.values():
        view=parent['view'];profiles={}
        for gene in view.multiplex_nodes:
            if parent['domain']=='stored':
                column=foundation.genes[gene]['graph_column']
                names=tuple(view.layer_order[int(i)] for i in np.flatnonzero(foundation.degrees[:,column]))
            else:names=tuple(layer for layer in view.layer_order if gene in view.layers[layer].nodes)
            profiles[gene]=names
        parent['membership_profiles']=profiles
        producer.prepare_context(parent['context'],12)
    return foundation,parents,bundle,baseline


def _self_loop_genes(parent,foundation,layer):
    """Read structural diagonal membership without ranking every neighborhood."""
    cache=parent.setdefault('self_loop_genes',{})
    if layer not in cache:
        if parent['domain']=='stored':
            graph=foundation.graph
            descriptor=graph.layers[graph.layer_names.index(layer)]
            matrix=graph.matrix(descriptor)
            # An explicitly stored zero is still a native edge. Inspect the CSR
            # structure with boolean values instead of its numerical diagonal.
            structural=csr_matrix((np.ones(len(matrix.indices),dtype=bool),matrix.indices,matrix.indptr),
                                  shape=matrix.shape,copy=False)
            cache[layer]={graph.raw_genes[int(i)] for i in np.flatnonzero(structural.diagonal())}
        else:
            cache[layer]={first for first,second in parent['view'].layers[layer].edges if first==second}
    return cache[layer]


def frames(case,split,foundation,parents,config):
    number=int(case.split('.')[-1]);frame={};cells=[];rejected=Counter()
    for domain,parent in parents.items():
        view=parent['view'];runtime=MultiplexRuntime(view);native=parent['native_index'];profiles=parent['membership_profiles']
        for layer in view.layer_order:
            family=runtime.family_of(layer);member=(number in (6,8,10,11,15,16,18,24,34));outside_global=number in (9,17,23)
            if number==1 and family!='scpen' or number==2 and family!='bulk_pen' or number==3 and family not in ('bulk_pen','scpen'):continue
            if number==10 and not view.layers[layer].directed:continue
            pool=(parent['outside_pools'][split] if outside_global else
                [g for g in parent['global_pools'][split] if (g in view.layers[layer].nodes)==member])
            if number in (15,21,22):pool=[g for g in pool if len(profiles[g])>=2 and profiles[g][0]!=layer]
            if number==16:pool=[g for g in pool if len(profiles[g])>=2 and profiles[g][0]==layer]
            if number==18:pool=[g for g in pool if g not in parent['old_view'].multiplex_nodes]
            if number==19:pool=[g for g in pool if g in view.layers[view.layer_order[0]].nodes]
            if number==34:pool=[g for g in pool if g in parent['registry'].symbols_by_id and parent['registry'].symbols_by_id[g] is None]
            if number in (29,30,31,32):
                chosen=[]
                for gene in pool:
                    try:shared.get_symbols([gene],parent['registry']);chosen.append(gene)
                    except ValueError:pass
                pool=chosen
            if number==10:pool=[g for g in pool if not native.neighbors(layer,g,'out')]
            side='out' if view.layers[layer].directed else 'undirected'
            if number==11:
                loops=_self_loop_genes(parent,foundation,layer)
                pool=[g for g in pool if g not in loops]
            if domain=='stored':
                i=foundation.graph.layer_names.index(layer)
                degrees={g:int(foundation.degrees[i,foundation.genes[g]['graph_column']]) if foundation.genes.get(g,{}).get('graph_column') is not None else 0 for g in pool}
            elif domain=='lattice':
                counts=native.degrees(layer,side)
                degrees={g:counts.get(g,0) for g in pool}
            else:degrees={g:len(native.neighbors(layer,g,side)) for g in pool}
            anchors=list(shared.anchors(pool,degrees,key=[config['sampling']['seed'],case,split,domain,layer],config=config,native=domain=='native'))
            cells.append({'domain':domain,'layer_id':layer,'layer_family':family,'eligible_split_genes':len(pool),
                          'degree_stratified_proposals':len(anchors),'requested_category':'outside_multiplex' if outside_global else 'member' if member else 'outside_layer'})
            for gene,probability in anchors:
                unit=fingerprint([domain,layer,gene]);coordinate={'case':case,'split':split,'domain':domain,'layer_id':layer,
                    'gene_id':gene,'unit':unit,'sampling':{**probability,'anchor_layer':domain+'/'+layer,
                        'unconditional_semantic_inclusion_probability':None}}
                if number in (27,28):
                    unit=fingerprint([domain,layer,'literal_identity_diagnostic',number])
                    if gene_group('literal-identity:'+unit,parent['seed'])[1]!=split:continue
                    coordinate.update(unit=unit,gene_ids=[])
                    coordinate['sampling']['source_unit_note']='literal unresolved/ambiguous identity and layer; private constructor coordinate is not a semantic gene subject'
                frame.setdefault(unit,coordinate)
    return frame,{'source_population_cells':cells,'restrictions':dict(rejected)}


def author(coordinate,parent,bundle,config):
    context=parent['context'];prepared=producer.prepare_context(context,12);case=coordinate['case']
    fact=sampling.fact_from_gene(context['view'],context['index'],parent['registry'],parent['old_view'],coordinate['layer_id'],coordinate['gene_id'],parent['seed'])
    require(fact.split==coordinate['split'] and producer._eligible(12,int(case.split('.')[-1]),fact,prepared),'membership proposal does not realize reviewed source predicate')
    template=parent['templates'][case]['metadata'];ordinal=int(fingerprint([coordinate['unit'],case])[:16],16)%4
    wrapper=int(fingerprint([coordinate['unit'],case,'wrapper'])[:16],16)%len(parent['bank'][coordinate['split']][template['framing']])
    row=producer._build(prepared,case,fact,template['framing'],wrapper,ordinal);producer.validate_row(row,context)
    plan=plan_from_row(row,parent['renderer'],bundle,parent['receipt']);row,fallback=render_row(row,parent['renderer'],plan)
    if parent['domain']=='lattice' and plan.get('explicit_scope_resolver'):
        # The resolver proof validates one literal call and its terminal rejection.
        plan['turns'][0]['decision'] = {'kind': 'call'}
        plan['turns'][1]['decision'] = {'kind': plan['terminal']['continuation_decision']}
        plan['plan_id'] = trace_fingerprint({key: value for key, value in plan.items() if key != 'plan_id'})
    require(not unseen_values(row),'membership claim reasoning contains unseen values')
    if parent['domain']!='lattice' and len(context['view'].layer_order)>config['sampling']['catalog_threshold']:
        native=deepcopy(row);wire=parent['wire'];row=wire.compact_row(row,config['wire_contract_version'])
        require(wire.expand_row(row,parent['contract'])==native,'membership claim catalog changed source values')
        from .s2_inventory_corpus import _layer_lists
        known=list(_layer_lists(json.loads(native['messages'][1]['content'])))
        known.extend(_layer_lists([m.get('content') for m in native['messages'][3:]]))
        for message in row['messages'][3:]:
            if message['role']=='assistant':message['thinking']=wire.compact_reasoning(message['thinking'],known)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],source_unit=coordinate['unit'],
        source_sampling=deepcopy(coordinate['sampling']),full_source_global_membership_count=len(context['view'].multiplex_nodes))
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    parent=parents[row['metadata']['source_domain']]
    require(row['metadata']['source_representation']==parent['representation'],'membership claim representation changed')
    producer.validate_row(parent['wire'].expand_row(row,parent['contract']),parent['context'])
    require(not unseen_values(row),'saved membership claim reasoning contains unseen values')
