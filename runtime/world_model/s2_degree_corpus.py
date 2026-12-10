"""Full-population degree, union and rank tasks with exact native support."""
from collections import Counter
from copy import deepcopy
from fractions import Fraction
import json

from . import source_family_corpus as shared
from . import s2_8_corpus as base
from .full_source_views import task_view,TaskIndex
from .s2_audit_source import SourceFeatures
from .s2_degrees import DegreeRuntime,hub_like
from .s2_multiplex import MultiplexRuntime
from .s2_subgraphs import SubgraphIndex
from .s2_8_sampling import fact_from_arguments
from .s2_production_cases_7_10 import prepare_context,validate_row,_reword
from .s2_reasoning_checks_v4 import unseen_values
from .source_catalog_wire import SourceCatalogWire
from .source_degree_index import SourceDegreeIndex
from .source_foundation import fingerprint,require
from .source_task_reasoning import plan_from_row,render_row


def prepare(config, root, *, lattice=None):
    foundation,parents,bundle,baseline=shared.prepare(config, root, lattice=lattice)
    for parent in parents.values():
        view=task_view(parent,parent['view'].layer_order);native=TaskIndex(parent['native_index'],view)
        context={'view':view,'index':SubgraphIndex(view,index=native),'contract':parent['contract'],'bank':parent['bank'],
            'registry':parent['registry'],'seed':parent['seed']}
        context['_degree_index']=SourceDegreeIndex(view,native,foundation if parent['domain']=='stored' else None)
        context['_features']=SourceFeatures(view,context['index'],seed=parent['seed'])
        prepare_context(context,config['family']);parent['context']=context
        parent['wire']=SourceCatalogWire(view,parent['representation'],active_layers=base._active_context(view)['layers'])
    return foundation,parents,bundle,baseline


def _scope(layer):return {'kind':'layers','layer_ids':[layer],'layer_family':None}


def _rank(support):
    return Fraction(50) if support['population_count']==1 else Fraction(
        100*(2*support['lower_degree_count']+support['equal_degree_count']-1),2*(support['population_count']-1))


def frames(case,split,foundation,parents,config):
    number=int(case.split('.')[-1]);frame={};cells=[];rejected=Counter()
    for domain,parent in parents.items():
        if number in (14,15,16,19,20,22,31) and domain=='stored':continue
        context=parent['context'];view=context['view'];index=context['_degree_index'];runtime=DegreeRuntime(view,index=index)
        scopes=[_scope(layer) for layer in view.layer_order]
        if number==5:scopes=[{'kind':'all','layer_ids':[],'layer_family':None}]
        if number in (8,17,19,20):
            scopes=[{'kind':'all','layer_ids':[],'layer_family':family} for family in runtime.multiplex.families
                if bool(runtime.resolve_scope({'kind':'all','layer_ids':[],'layer_family':family}))==(number not in (19,20))]
        if number==16:
            layers=[l for l in view.layer_order if not view.layers[l].directed]
            scopes=[{'kind':'layers','layer_ids':layers,'layer_family':None}] if len(layers)>=2 else []
        for scope in scopes:
            selected=runtime.resolve_scope(scope)
            directed=bool(selected) and all(view.layers[l].directed for l in selected)
            if number in (14,22,31) and not directed:continue
            if number==26 and (len(selected)!=1 or view.layers[selected[0]].directed):continue
            direction=('out' if number in (14,22) else 'undirected' if number==26 else 'in' if number==15 and directed else 'incident')
            directions=[direction]
            if directed and number not in (5,14,15,16,22,31):directions=['in','out','incident']
            for direction in directions:
                population=index.population(selected)
                pool=(parent['outside_pools'][split] if number==8 else
                    [g for g in parent['global_pools'][split] if g not in population] if number in (7,18) else
                    [g for g in sorted(population) if parent['groups'][g][1]==split] if selected else parent['global_pools'][split])
                histogram=index.histogram(selected,direction)
                degrees={g:index.degree(selected,g,direction) for g in pool}
                nearest=None
                if number==4:
                    below={degrees[g] for g in pool if (support:=index.rank_support(selected,g,direction)) and _rank(support)<95}
                    if below:nearest=max(below)
                    context['_features'].nearest[(json.dumps(scope,sort_keys=True),direction,split)]=nearest
                eligible=[];thresholds={};saved_layers={}
                for gene in pool:
                    degree=degrees[gene];support=index.rank_support(selected,gene,direction) if gene in population else None
                    if number==1 and (support is None or not hub_like(support,95)):continue
                    if number==2 and (support is None or hub_like(support,95)):continue
                    if number==3:
                        if support is None or _rank(support).denominator!=1:continue
                        thresholds[gene]=int(_rank(support))
                    if number==4 and (nearest is None or degree!=nearest):continue
                    if number==6:
                        try:shared.get_symbols([gene],parent['registry'])
                        except ValueError:continue
                    if number in (12,13) and degree<=1:continue
                    if number==14 and degree!=0:continue
                    if number==15 and not any((gene,gene) in view.layers[l].edges for l in selected):continue
                    if number==16:
                        sets=[set(g for g,w in index.native_index.neighbors(l,gene,'undirected')) for l in selected]
                        if sum(map(len,sets))<=len(set().union(*sets)):continue
                    if number==22:
                        saved=[l for l in view.layer_order if l not in selected and view.layers[l].directed
                            and gene in view.layers[l].nodes and index.native_index.neighbors(l,gene,'in')]
                        if not degree or not saved:continue
                        saved_layers[gene]=saved[0]
                    if number in (9,11,16,26):
                        if domain=='stored':
                            column=foundation.genes[gene]['graph_column']
                            total=sum(int(foundation.degrees[foundation.graph.layer_names.index(l),column])
                                      for l in selected)
                        else:
                            total=sum(len(index.native_index.neighbors(l,gene,d)) for l in selected
                                for d in index.native_index.directions(l) if direction=='incident' or d==direction)
                        if total>config['sampling']['maximum_complete_native_entries']:
                            rejected['declared complete-native-context size restriction']+=1;continue
                    eligible.append(gene)
                anchor=(selected[0] if selected else view.layer_order[0])
                proposed=list(shared.anchors(eligible,degrees,key=[config['sampling']['seed'],case,split,domain,scope,direction],config=config,native=domain=='native'))
                cells.append({'domain':domain,'layer_scope':scope,'direction':direction,'reference_population_count':len(population),
                    'degree_histogram':histogram,'split_query_population':len(pool),'source_eligible_queries':len(eligible),'proposals':len(proposed)})
                for gene,probability in proposed:
                    unit=fingerprint([domain,gene,scope,direction]);frame[unit]={'case':case,'split':split,'domain':domain,
                        'gene_id':gene,'layer_id':anchor,'layer_scope':deepcopy(scope),'direction':direction,'unit':unit,
                        'threshold':thresholds.get(gene,95),'saved_layer_id':saved_layers.get(gene,anchor),
                        'sampling':{**probability,'anchor_layer':domain+'/'+anchor,'unconditional_semantic_inclusion_probability':None}}
    return frame,{'source_population_cells':cells,'restrictions':dict(rejected)}


def author(coordinate,parent,bundle,config):
    context=parent['context'];view=context['view'];index=context['_degree_index'];case=coordinate['case']
    template=parent['templates'][case]['metadata'];category='case_repair' if template.get('repair') else 'full_source_query'
    fact=fact_from_arguments(view,index,coordinate['gene_id'],coordinate['layer_scope'],coordinate['direction'],parent['seed'],category=category)
    require(fact.split==coordinate['split'],'degree query crossed its source split')
    ordinal=int(fingerprint([coordinate['unit'],case])[:16],16)%4
    if template.get('repair'):
        from .s2_8_case_repairs import _build_case
        row=_build_case(view,index,parent['bank'],parent['contract'],parent['registry'],fact,case,coordinate['saved_layer_id'],parent['seed'])
    elif template['variant'] in base.DIAGNOSTICS:
        row=base.build_diagnostic(view,fact,template['framing'],ordinal,parent['bank'],parent['contract'],kind=template['variant'],seed=parent['seed'])
    else:
        row=base.build_row(view,fact,template['framing'],template['variant'],ordinal,parent['bank'],parent['contract'],
            index=index,registry=parent['registry'],seed=parent['seed'],request_kind=template['request_kind'],threshold=coordinate['threshold'])
    row['metadata']['catalog_case_id']=case
    wrapper=int(fingerprint([coordinate['unit'],case,'wrapper'])[:16],16)%len(parent['bank'][coordinate['split']][template['framing']])
    row=_reword(row,context,wrapper,ordinal);validate_row(row,context)
    plan=plan_from_row(row,parent['renderer'],bundle,parent['receipt']);row,fallback=render_row(row,parent['renderer'],plan)
    require(not unseen_values(row),'degree reasoning contains unseen values')
    if parent['domain']!='lattice' and len(view.layer_order)>config['sampling']['catalog_threshold']:
        native=deepcopy(row);wire=parent['wire'];row=wire.compact_row(row,config['wire_contract_version'])
        require(wire.expand_row(row,parent['contract'])==native,'degree catalog transport changed source values')
        from .s2_inventory_corpus import _layer_lists
        known=list(_layer_lists(json.loads(native['messages'][1]['content'])))
        known.extend(_layer_lists([m.get('content') for m in native['messages'][3:]]))
        for i,message in enumerate(m for m in row['messages'][3:] if m['role']=='assistant'):
            message['thinking']=wire.compact_reasoning(message['thinking'],known)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],source_unit=coordinate['unit'],
        source_sampling=deepcopy(coordinate['sampling']),full_source_global_membership_count=len(view.multiplex_nodes))
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    parent=parents[row['metadata']['source_domain']]
    require(row['metadata']['source_representation']==parent['representation'],'degree source representation changed')
    if row['metadata']['catalog_case_id']=='S2.8.4':
        # Generation populates this source census while forming its frames.
        # An independent saved-row verifier starts from a fresh context, so
        # rebuild the exact attainable split-specific reference here as well.
        context=parent['context'];meta=row['metadata'];index=context['_degree_index']
        key=(json.dumps(meta['layer_scope'],sort_keys=True),meta['direction'],meta['split'])
        features=context['_features']
        if key not in features.nearest:
            selected=DegreeRuntime(context['view'],index=index).resolve_scope(meta['layer_scope'],meta['direction'])
            histogram=index.histogram(selected,meta['direction'])
            size=sum(item['node_count'] for item in histogram);lower=0;below=set()
            for item in histogram:
                rank={'lower_degree_count':lower,'equal_degree_count':item['node_count'],'population_count':size}
                if _rank(rank)<95:below.add(item['degree'])
                lower+=item['node_count']
            attainable={index.degree(selected,gene,meta['direction']) for gene in index.population(selected)
                        if parent['groups'][gene][1]==meta['split']}
            features.nearest[key]=max(below&attainable,default=None)
            features.cache.clear()
    validate_row(parent['wire'].expand_row(row,parent['contract']),parent['context'])
    require(not unseen_values(row),'saved degree reasoning contains unseen values')
