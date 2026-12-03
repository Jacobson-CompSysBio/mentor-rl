"""Source-sampled S2.13 claims with native pair truth and evidence attribution.

Family vocabulary cards have no gene sampling axis. Pair questions sample
degree-stratified anchors throughout the full stored multiplex and the original
qualified sources; every constructor recomputes observations and supervision.
"""
from collections import Counter
from copy import deepcopy
import json

from . import source_family_corpus as shared, source_claim_context as sources
from . import s2_13_sampling as sampling, s2_production_cases_11_13 as producer
from . import s2_13_corpus as native_claims
from .s2_audit_source import SourceFeatures
from .s2_corpus import _pair_group
from .s2_multiplex import MultiplexRuntime
from .s2_reasoning_checks_v4 import unseen_values
from .source_foundation import fingerprint, require
from .source_task_reasoning import plan_from_row, render_row
from .full_source_views import task_view, TaskIndex
from .s2_subgraphs import SubgraphIndex
from .source_claim_context import ClaimCatalogWire


class ClaimFeatures(SourceFeatures):
    """Compute maximum-weight controls only for the cases that assert them.

    Other specificity predicates use point facts; enumerating every stored edge
    to attach an unused maximum feature would change their sampling cost by
    orders of magnitude. Cases 16/17 still use exact complete native maxima.
    """
    def for_row(self, row):
        meta = row['metadata']
        plain = {**row, 'metadata': {**meta, 'question_family': 'S2.1'}}
        result = dict(super().for_row(plain))
        if meta.get('catalog_case_id') in ('S2.13.16', 'S2.13.17'):
            layer = meta['layer_id']; pair = tuple(meta['gene_ids'])
            native = self.view.layers[layer]
            if not native.directed: pair = tuple(sorted(pair))
            result['high_weight_control'] = (pair in native.edges and
                native.edges[pair] == self._high_weights()[layer, meta['split']])
        return result


def prepare(config, root, *, lattice=None):
    foundation, parents, bundle, baseline = sources.prepare(config, root, lattice=lattice)
    for parent in parents.values():
        parent['view'] = parent['context']['view']
        parent['claim_frames'] = {}
        parent['claim_contexts'] = {}
        prepared = producer.prepare_context(parent['context'], 13)
        prepared['features'] = ClaimFeatures(prepared['view'], prepared['index'], seed=parent['seed'])
        parent['prepared_claims'] = prepared
    return foundation, parents, bundle, baseline


def context_for(parent, case, layer):
    """Expose complete task layers while retaining the full multiplex membership.

    Edge claims never request a census of positive edges across every registered
    layer. The companion preserves each reviewed saved-evidence contrast; case
    25 specifically needs PPI rather than an arbitrary first registered layer.
    """
    if parent['domain']!='stored':
        return parent['context'],parent['prepared_claims'],parent['wire']
    names=parent['view'].layer_order
    companion=(next(n for n in names if MultiplexRuntime(parent['view']).family_of(n)=='ppi')
               if case=='S2.13.25' else next(n for n in names if n!=layer))
    key=layer,companion
    if key not in parent['claim_contexts']:
        view=task_view(parent,[layer,companion])
        context={**parent['context'],'view':view,'index':SubgraphIndex(view,index=TaskIndex(parent['native_index'],view))}
        for key in tuple(context):
            if key.startswith('_production_'):context.pop(key)
        prepared=producer.prepare_context(context,13)
        prepared['features']=ClaimFeatures(view,context['index'],seed=parent['seed'])
        wire=ClaimCatalogWire(view,parent['representation'])
        parent['claim_contexts'][key]=context,prepared,wire
    return parent['claim_contexts'][key]


def _coordinate(parent, layer, pair, probability, config):
    group, split = _pair_group(pair, config['split_policy']['seed'])
    if split not in parent.get('source_splits', ('train', 'validation')): return None
    key = fingerprint([parent['domain'], layer, sorted(pair)])
    return key, {'split': split, 'domain': parent['domain'], 'layer_id': layer,
        'gene_ids': list(pair), 'unit': key, 'split_unit': group,
        'sampling': {**probability, 'anchor_layer': parent['domain']+'/'+layer,
            'unconditional_semantic_inclusion_probability': None}}


def _pair_frames(kind, parent, foundation, config):
    """Draw proposal paths before assigning same-pair tasks to fixed splits."""
    if kind in parent['claim_frames']: return parent['claim_frames'][kind]
    view, native = parent['view'], parent['native_index']
    frames = {split: {} for split in parent.get('source_splits', ('train', 'validation'))}
    cells = []; rejected = Counter()
    missing = sorted(parent['registry'].symbols_by_id.keys()-view.multiplex_nodes)
    for layer in view.layer_order:
        graph = view.layers[layer]; side = 'out' if graph.directed else 'undirected'
        if kind in ('reverse', 'reciprocal') and not graph.directed: continue
        members = sorted(graph.nodes)
        degrees = (native.degrees(layer, side) if parent['domain']=='lattice' else
                   {g: int(foundation.degrees[foundation.graph.layer_names.index(layer),
                     foundation.genes[g]['graph_column']]) for g in members}
                   if parent['domain']=='stored' else {g: len(native.neighbors(layer,g,side)) for g in members})
        anchors = list(shared.anchors(members, degrees,
            key=[config['sampling']['seed'],'specificity',parent['domain'],layer,kind],
            config=config, native=parent['domain']=='native'))
        outside = sorted(view.multiplex_nodes-graph.nodes)
        for first, probability in anchors:
            neighbors = [g for g,w in native.neighbors(layer,first,side) if g!=first]
            if kind=='outside_multiplex': pool=missing
            elif kind=='outside_layer': pool=outside
            elif kind=='no_edge': pool=members
            else: pool=neighbors
            if kind in ('reverse','reciprocal'):
                pool=[g for g in pool if (first in dict(native.neighbors(layer,g,'out')))==(kind=='reciprocal')]
            amount=min(config['sampling']['partners_per_anchor'],len(pool))
            cells.append({'domain':parent['domain'],'layer_id':layer,'anchor':first,
                'anchor_population':len(members),'partner_population':len(pool),'partner_draws':amount,**probability})
            chosen=shared._pick(pool,amount,[config['sampling']['seed'],kind,parent['domain'],layer,first]) if amount else []
            for second in chosen:
                if first==second or kind=='no_edge' and second in neighbors:
                    rejected['proposal does not realize a distinct checked nonedge']+=1; continue
                pair=[second,first] if kind=='reverse' else [first,second]
                result=_coordinate(parent,layer,pair,{**probability,'partner_population':len(pool),
                    'partner_draws':amount,'conditional_partner_probability':amount/len(pool)},config)
                if result:
                    key,coordinate=result;frames[coordinate['split']].setdefault(key,coordinate)
    report={'source_population_cells':cells,'restrictions':dict(rejected),
        'proposal_kind':kind,'population_unit':'unordered canonical endpoint pair and native layer; orientation retained',
        'split_policy':'historical unordered-pair hash; all layers and orientations share a split'}
    parent['claim_frames'][kind]=frames,report
    return frames,report


def _native_controls(case, parent, config):
    """Census rare controls in the complete original interpretation sources."""
    cache_key='control:'+case
    if cache_key in parent['claim_frames']:return parent['claim_frames'][cache_key]
    number=int(case.split('.')[-1]);view=parent['view'];native=parent['native_index']
    family=MultiplexRuntime(view); counts=Counter()
    frames = {split: {} for split in parent.get('source_splits', ('train', 'validation'))}
    candidates=[]
    if number in (16,17):
        wanted='bulk_pen' if number==16 else 'scpen'
        for layer in view.layer_order:
            if family.family_of(layer)!=wanted: continue
            best={}
            for pair,weight in view.layers[layer].edges.items():
                if pair[0]==pair[1]:continue
                split=_pair_group(pair,parent['seed'])[1]
                if split not in frames:continue
                if split not in best or weight>best[split][0]:best[split]=(weight,[])
                if weight==best[split][0]:best[split][1].append(pair)
            for weight,pairs in best.values():candidates.extend((layer,pair) for pair in pairs)
    elif number in (19,20):
        wanted='scpen' if number==19 else 'bulk_pen'
        for layer in view.layer_order:
            if family.family_of(layer)!=wanted:continue
            other=next((n for n in view.layer_order if {family.family_of(n),wanted}=={'bulk_pen','scpen'}), None)
            if other is None:
                continue
            for pair in view.layers[other].edges:
                if pair[0]!=pair[1] and set(pair)<=view.layers[layer].nodes and pair not in view.layers[layer].edges:
                    candidates.append((layer,pair))
    elif number==37:
        for layer in view.layer_order:
            if family.family_of(layer)!='ppi':continue
            members=sorted(view.layers[layer].nodes)
            degrees={g:len(native.neighbors(layer,g,'undirected')) for g in members}
            selected=list(shared.anchors(members,degrees,key=[config['sampling']['seed'],'route',layer],
                config=config,native=True))
            for first,probability in selected:
                left=native.neighbors(layer,first,'undirected')
                middle_count=min(config['sampling']['partners_per_anchor'],len(left))
                middles=shared._pick([g for g,w in left],middle_count,[config['sampling']['seed'],'route_middle',first]) if middle_count else []
                for middle in middles:
                    if middle==first:continue
                    targets=[g for g,w in native.neighbors(layer,middle,'undirected')
                        if g!=first and tuple(sorted((first,g))) not in view.layers[layer].edges]
                    amount=min(config['sampling']['partners_per_anchor'],len(targets))
                    for last in shared._pick(targets,amount,[config['sampling']['seed'],'route',first,middle]) if amount else []:
                        candidates.append((layer,[first,last],{**probability,
                            'middle_population':len(left),'middle_draws':middle_count,
                            'conditional_middle_probability':middle_count/len(left),
                            'route_target_population':len(targets),'route_target_draws':amount,
                            'conditional_route_target_probability':amount/len(targets)}))
                # Anchors cover the complete native degree strata; routes are bounded proposals.
    for candidate in candidates:
        layer,pair=candidate[:2]
        probability=candidate[2] if len(candidate)==3 else {'first_stage_inclusion_probability':1.0}
        result=_coordinate(parent,layer,pair,{'control_frame':'native_'+str(number),**probability},config)
        if result:
            key,c=result;frames[c['split']].setdefault(key,c);counts[layer]+=1
    report={'control_case':case,'source_population_cells':[{'layer_id':l,'qualified_paths':n} for l,n in counts.items()],
        'restrictions':{},'selection':'native census' if number!=37 else 'degree-stratified anchors and sampled two-edge partner paths'}
    parent['claim_frames'][cache_key]=frames,report
    return frames,report


def frames(case, split, foundation, parents, config):
    number=int(case.split('.')[-1]); frame={};reports=[];rejected=Counter()
    if number<=6:
        parent=parents.get('lattice') or parents['native'];unit=fingerprint(['family_vocabulary',case,split])
        return {unit:{'case':case,'split':split,'domain':parent['domain'],'layer_id':parent['view'].layer_order[0],
            'gene_ids':[],'unit':unit,'sampling':{'anchor_layer':'native/family_vocabulary',
                'population_unit':'one fixed family capability concept; wording split, no gene source axis',
                'first_stage_inclusion_probability':1.0}}}, {'source_population_cells':[],
                    'restrictions':{},'semantic_units':1,'wording_variants_are_not_source_coverage':True}
    if number in (16,17,19,20,37):
        pools,report=_native_controls(case,parents.get('lattice') or parents['native'],config)
        return {k:{**v,'case':case} for k,v in pools[split].items()},report
    kind=('reverse' if number in (12,26) else 'reciprocal' if number==13 else
        'outside_layer' if number==28 else 'outside_multiplex' if number in (29,38) else
        'no_edge' if number in (8,10) else 'recorded')
    families={7:'ppi',8:'ppi',9:'coexpression',10:'coexpression',11:'tf_target',12:'tf_target',13:'tf_target',
        14:'bulk_pen',15:'scpen',22:'ppi',23:'ppi',24:'ppi',25:'coexpression',26:'tf_target',27:'ppi',28:'ppi',
        29:'ppi',30:'ppi',31:'bulk_pen',33:'tf_target',36:'ppi',38:'ppi',40:'ppi'}
    for domain,parent in parents.items():
        if number in (11,12,13,26,33) and domain=='stored':continue
        pools,report=_pair_frames(kind,parent,foundation,config);reports.append(report)
        family=MultiplexRuntime(parent['view'])
        for key,c in pools[split].items():
            if number in families and family.family_of(c['layer_id'])!=families[number]:continue
            pair=c['gene_ids'];view=parent['view']
            if number==25:
                ppi=native_claims._ppi_context_layer(view)
                if tuple(sorted(pair)) in view.layers[ppi].edges:continue
            if number==32:
                try:shared.get_symbols(pair,parent['registry'])
                except ValueError:continue
            if number==34:
                other=next(l for l in view.layer_order if l!=c['layer_id'])
                native_pair=tuple(pair) if view.layers[other].directed else tuple(sorted(pair))
                if native_pair not in view.layers[other].edges:continue
            if number==35:
                key=fingerprint([domain,'unregistered_layer_request',sorted(pair)])
            if number==39:
                # The first canonical endpoint is private once replaced by HER2.
                # Its identity cannot assign identical literal tasks to new pools.
                _,literal_split=_pair_group(['HER2',pair[1]],config['split_policy']['seed'])
                if literal_split!=split:
                    rejected['private constructor pair differs from preassigned literal-identity task pool']+=1;continue
                key=fingerprint([domain,c['layer_id'],'HER2',pair[1]])
            frame.setdefault(key,{**c,'case':case,'unit':key})
    return frame,{'source_population_cells':reports,'restrictions':dict(rejected),'case_family_restriction':families.get(number)}


def author(coordinate, parent, bundle, config):
    case=coordinate['case'];context,prepared,wire=context_for(parent,case,coordinate['layer_id'])
    number=int(case.split('.')[-1]);prepared['_family_split']=coordinate['split']
    fact=None if number<=6 else sampling.fact_from_pair(context['view'],context['index'],parent['registry'],
        parent['old_view'],coordinate['layer_id'],coordinate['gene_ids'],parent['seed'])
    if fact is not None:require(fact.split==coordinate['split'],'claim pair crossed its fixed split')
    template=parent['templates'][case]['metadata'];ordinal=int(fingerprint([coordinate['unit'],case])[:16],16)%4
    wrapper=int(fingerprint([coordinate['unit'],case,'wrapper'])[:16],16)%len(parent['bank'][coordinate['split']][template['framing']])
    row=producer._build(prepared,case,fact,template['framing'],wrapper,ordinal);producer.validate_row(row,context)
    plan=plan_from_row(row,parent['renderer'],bundle,parent['receipt']);row,fallback=render_row(row,parent['renderer'],plan)
    require(not unseen_values(row),'claim reasoning contains unseen values')
    if parent['domain']!='lattice' and len(context['view'].layer_order)>config['sampling']['catalog_threshold']:
        native=deepcopy(row);row=wire.compact_row(row,config['wire_contract_version'])
        require(wire.expand_row(row,parent['contract'])==native,'claim catalog changed source values')
        from .s2_inventory_corpus import _layer_lists
        known=list(_layer_lists(json.loads(native['messages'][1]['content'])))
        known.extend(_layer_lists([m.get('content') for m in native['messages'][3:]]))
        for message in row['messages'][3:]:
            if message['role']=='assistant':message['thinking']=wire.compact_reasoning(message['thinking'],known)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],source_unit=coordinate['unit'],
        source_sampling=deepcopy(coordinate['sampling']),full_source_global_membership_count=len(context['view'].multiplex_nodes))
    if number<=6:
        pool=vocabulary_pool(row['metadata'])
        row['metadata'].update(source_vocabulary_pool=pool,split_unit=fingerprint(pool))
    return row,plan,fallback


def vocabulary_pool(meta):
    """Separate wording pools for fixed concepts that have no source split axis."""
    return {'kind':'s2_13_family_concept_wording_pool','family':meta['layer_family'],
        'native_concept_unit':native_claims.digest(['S2.13.family',meta['layer_family']]),'split':meta['split']}


def validate_candidate_row(row, parents, config):
    parent=parents[row['metadata']['source_domain']]
    require(row['metadata']['source_representation']==parent['representation'],'claim source representation changed')
    context,prepared,wire=context_for(parent,row['metadata']['catalog_case_id'],row['metadata'].get('layer_id'))
    expanded=wire.expand_row(row,parent['contract'])
    if expanded['metadata']['category']=='family_capability':
        meta=expanded['metadata'];pool=vocabulary_pool(meta)
        require(meta.get('source_vocabulary_pool')==pool and meta['split_unit']==fingerprint(pool),
            'family vocabulary wording-pool identity changed')
        require(meta['source_unit']==fingerprint(['family_vocabulary',meta['catalog_case_id'],meta['split']]),
            'family vocabulary source identity differs from its declared wording split')
        meta['split_unit']=pool['native_concept_unit'];meta.pop('source_vocabulary_pool')
    else:require('source_vocabulary_pool' not in expanded['metadata'],'ordinary pair cannot use a vocabulary wording-pool exception')
    for key in ('source_domain','source_representation','source_unit','source_sampling','full_source_global_membership_count'):
        expanded['metadata'].pop(key,None)
    producer.validate_row(expanded,context)
    require(not unseen_values(row),'saved claim reasoning contains unseen values')
