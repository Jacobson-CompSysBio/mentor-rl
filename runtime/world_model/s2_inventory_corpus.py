"""Full-population gene-to-layer inventory tasks with reversible catalog output."""
from collections import Counter
from copy import deepcopy
import hashlib
import json
from types import FunctionType, SimpleNamespace

import numpy as np

from . import source_family_corpus as shared
from . import s2_5_corpus as corpus, s2_5_case_repairs as repairs
from .s2_2_identity import get_symbols
from .s2_gene_layers import GeneLayersRuntime
from .s2_full_source_corpus import row_bytes
from .s2_production_cases_4_6 import _reword, validate_row as validate_production
from .s2_reasoning_checks_v4 import unseen_values
from .s2_subgraphs import SubgraphIndex
from .source_catalog_wire import SourceCatalogWire
from .source_foundation import fingerprint, require
from .source_task_reasoning import plan_from_row, render_row


def _family_runtime(view, **kwargs):
    """Select the reviewed TF saved scope from a larger family inventory.

    The historical constructor selected its last nonempty family. Its four-layer
    fixture made that TF; the complete store has additional families. Reorder
    this constructor's selection menu only. Native execution and validation use
    the unchanged full inventory, canonical scope order, and source values.
    """
    runtime=GeneLayersRuntime(view,**kwargs)
    runtime.multiplex.families=tuple(f for f in runtime.multiplex.families if f!='tf_target')+('tf_target',)
    return runtime


_family_builder=FunctionType(corpus.build_row.__code__,
    {**corpus.build_row.__globals__,'GeneLayersRuntime':_family_runtime},
    corpus.build_row.__name__,corpus.build_row.__defaults__,corpus.build_row.__closure__)
_family_builder.__kwdefaults__=corpus.build_row.__kwdefaults__
_repair_base=SimpleNamespace(**{k:v for k,v in vars(corpus).items() if not k.startswith('__')})
_repair_base.build_row=_family_builder
_repair_builder=FunctionType(repairs.build_row.__code__,{**repairs.build_row.__globals__,'base':_repair_base},
    repairs.build_row.__name__,repairs.build_row.__defaults__,repairs.build_row.__closure__)
_repair_builder.__kwdefaults__=repairs.build_row.__kwdefaults__


def prepare(config, root, *, lattice=None):
    foundation,parents,bundle,baseline=shared.prepare(config, root, lattice=lattice)
    for parent in parents.values():
        parent['inventory_context']={'view':parent['view'],'index':SubgraphIndex(parent['view'],index=parent['native_index']),
            'bank':parent['bank'],'contract':parent['contract'],'registry':parent['registry'],'seed':parent['seed']}
        parent['inventory_runtime']=GeneLayersRuntime(parent['view'])
        view=parent['view'];sizes={layer:len(view.layers[layer].nodes) for layer in view.layer_order}
        parent['membership_profiles']={}
        for gene in view.multiplex_nodes:
            if parent['domain']=='stored':
                column=foundation.genes[gene]['graph_column']
                names=tuple(view.layer_order[int(i)] for i in np.flatnonzero(foundation.degrees[:,column]))
            else:names=tuple(layer for layer in view.layer_order if gene in view.layers[layer].nodes)
            parent['membership_profiles'][gene]=names
        parent['rarest_layer']={gene:min(names,key=lambda name:(sizes[name],name))
                               for gene,names in parent['membership_profiles'].items() if names}
        parent['wire']=SourceCatalogWire(view,parent['representation'])
    return foundation,parents,bundle,baseline


def frames(case,split,foundation,parents,config):
    number=int(case.split('.')[-1]);frame={};rejected=Counter();populations=[]
    for domain,parent in parents.items():
        view=parent['view'];runtime=parent['inventory_runtime'];multiplex=runtime.multiplex
        scopes=[{'kind':'all','layer_ids':[],'layer_family':None}]
        if number in (3,4,9,21):
            scopes=[{'kind':'all','layer_ids':[],'layer_family':family} for family in multiplex.families
                if bool(runtime.resolve_scope({'kind':'all','layer_ids':[],'layer_family':family}))==(number!=21)]
        if number==19:scopes=[{'kind':'layers','layer_ids':[n],'layer_family':None}
                             for n in view.layer_order if view.layers[n].directed]
        genes=parent['outside_pools'][split] if number in (6,20,24) else parent['global_pools'][split]
        for scope in scopes:
            selected=runtime.resolve_scope(scope);selected_set=set(selected);eligible=0
            for gene in genes:
                present_layers=parent['membership_profiles'].get(gene,())
                count=sum(layer in selected_set for layer in present_layers)
                if number not in (4,6,20,21,22,24) and not count:continue
                if number==4 and count:continue
                if number==5:
                    try:get_symbols([gene],parent['registry'])
                    except ValueError:continue
                if number==10 and count!=1:continue
                if number in (11,12,13,17,18) and count<2:continue
                if number in (7,14,15,16) and not any(multiplex.family_of(layer)=='tf_target' for layer in present_layers):continue
                if number==19 and (not selected or parent['native_index'].neighbors(selected[0],gene,'out')):continue
                anchor=parent['rarest_layer'].get(gene,view.layer_order[int(fingerprint(gene)[:16],16)%len(view.layer_order)])
                key=fingerprint([domain,gene,scope]);eligible+=1
                frame[key]={'case':case,'split':split,'domain':domain,'gene_id':gene,'layer_id':anchor,
                    'layer_scope':scope,'unit':key,'sampling':{'anchor_layer':domain+'/'+anchor,
                        'population_unit':'canonical gene and declared native scope',
                        'first_stage_inclusion_probability':1.0,'rarest_containing_layer_stratification':True,
                        'unconditional_semantic_inclusion_probability':None}}
            populations.append({'domain':domain,'layer_scope':scope,'eligible_population':eligible,
                                'candidate_gene_population':len(genes),'selection':'census frame then rarest-layer stratified SRS'})
    return frame,{'source_population_cells':populations,'restrictions':dict(rejected)}


def _native_row(coordinate,parent):
    context=parent['inventory_context'];view=context['view'];case=coordinate['case'];number=int(case.split('.')[-1])
    split=coordinate['split'];fact=corpus._fact(parent['inventory_runtime'],coordinate['gene_id'],coordinate['layer_scope'],parent['seed'])
    template=parent['templates'][case]['metadata'];framing,variant=template['framing'],template['variant']
    ordinal=int(fingerprint([coordinate['unit'],'wording'])[:16],16)%4
    mode='top_k' if number in (11,13,17,25) else 'complete'
    bound=fact.layer_count+1 if number==25 else 1 if mode=='top_k' else None
    if case in repairs.CASE_IDS:
        row=_repair_builder(view,fact,case,parent['bank'],parent['contract'],parent['registry'],
                             index=parent['native_index'],seed=parent['seed'],variant_index=ordinal)
    elif number==22:
        row=corpus.build_diagnostic(view,fact,framing,ordinal,parent['bank'],parent['contract'],kind='unknown_layer',seed=parent['seed'])
    else:
        builder=_family_builder if variant=='family_context' else corpus.build_row
        row=builder(view,fact,mode,bound,framing,variant,ordinal,parent['bank'],parent['contract'],
                            index=parent['native_index'],registry=parent['registry'],seed=parent['seed'])
    row['metadata']['catalog_case_id']=case
    wrapper=int(fingerprint(['wrapper',coordinate['unit']])[:16],16)%len(parent['bank'][split][framing])
    row=_reword(row,context,wrapper,ordinal);validate_production(row,context)
    return row


def _layer_lists(value):
    if isinstance(value,list):
        if value and all(isinstance(n,str) for n in value):yield value
        else:
            for child in value:yield from _layer_lists(child)
    elif isinstance(value,dict):
        for child in value.values():yield from _layer_lists(child)


def author(coordinate,parent,bundle,config):
    row=_native_row(coordinate,parent)
    plan=plan_from_row(row,parent['renderer'],bundle,parent['receipt'])
    row,fallback=render_row(row,parent['renderer'],plan)
    require(not unseen_values(row),'native inventory reasoning leaks unseen values')
    if parent['domain']!='lattice' and len(parent['view'].layer_order)>config['sampling']['catalog_threshold']:
        native=deepcopy(row);wire=parent['wire']
        row=wire.compact_row(row,config['wire_contract_version'])
        require(wire.expand_row(row,parent['contract'])==native,'inventory catalog changed native truth')
        known=list(_layer_lists(json.loads(native['messages'][1]['content'])))
        known.extend(_layer_lists([m.get('content') for m in native['messages'][3:]]))
        known.extend(_layer_lists([m['tool_call']['arguments'] for m in native['messages'] if 'tool_call' in m]))
        for message in (m for m in row['messages'][3:] if m['role']=='assistant'):
            message['thinking']=wire.compact_reasoning(message['thinking'],known)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],
        source_unit=coordinate['unit'],source_sampling=deepcopy(coordinate['sampling']),
        full_source_global_membership_count=len(parent['view'].multiplex_nodes))
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    parent=parents[row['metadata']['source_domain']]
    require(row['metadata']['source_representation']==parent['representation'],'inventory representation changed')
    expanded=parent['wire'].expand_row(row,parent['contract'])
    validate_production(expanded,parent['inventory_context'])
    require(not unseen_values(row),'catalog inventory reasoning contains unseen values')
