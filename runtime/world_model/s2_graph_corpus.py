"""Fresh source execution for induced graphs, components and path/claim tasks.

The config selects a retained family. Original constructors and case validators
operate on new source coordinates; no cached evidence or answer is transplanted.
"""
from copy import deepcopy
import json
from types import FunctionType

from . import source_family_corpus as shared
from .source_graph_sampling import graph_frames
from .s2_reasoning_checks_v4 import unseen_values
from .source_foundation import fingerprint,require
from .source_task_reasoning import plan_from_row,render_row


def prepare(config, root, *, lattice=None):
    return shared.prepare(config, root, lattice=lattice)


def frames(case,split,foundation,parents,config):
    number=int(config['family'].split('.')[1])
    if number in (9,10):return graph_frames(case,split,foundation,parents,config)
    raise ValueError('source graph sampling is not implemented for this family')


def _loop_row(context,fact,framing):
    """Use an original issued loop page on this newly sampled native singleton."""
    from . import s2_9_loop_context as loop
    native=context['index'].native_index;gene=fact.gene_ids[0];layer=fact.layer_id
    selections=[]
    for direction in native.directions(layer):
        values=native.neighbors(layer,gene,direction)
        rank=next(i for i,(g,w) in enumerate(values,1) if g==gene)
        if rank<len(values):selections.append({'layer_id':layer,'gene_id':gene,'split':fact.split,'direction':direction,
            'weight':dict(values)[gene],'native_neighbor_count':len(values),'loop_rank':rank,'has_later_page':True})
    require(selections,'loop must have an original incomplete page with a trailing entry')
    selection=min(selections,key=lambda item:(item['loop_rank'],item['direction']))
    report={'selection':selection,'native_loop_direction_inventory':selections,'inventory_exhaustive_for_pinned_view':False,
        'split_policy':'historical canonical query-gene split','native_transport':deepcopy(loop.NATIVE_TRANSPORT)}
    def choose(*args,**kwargs):return fact,report
    bound=FunctionType(loop.build_rows.__code__,{**loop.build_rows.__globals__,'select_fact':choose},
                       loop.build_rows.__name__,loop.build_rows.__defaults__,loop.build_rows.__closure__)
    bound.__kwdefaults__=loop.build_rows.__kwdefaults__
    rows,_=bound(context['view'],context['index'],context['bank'],context['contract'],context['registry'],
                 split=fact.split,seed=context['seed'])
    return next(r for r in rows if r['metadata']['framing']==framing)


def construct(coordinate,parent,config):
    number=parent['number'];case=coordinate['case'];case_number=int(case.split('.')[-1])
    context=shared.context_for(parent,coordinate['layer_id']);base=shared.module(number)
    from . import s2_production_cases_7_10 as producer
    producer.prepare_context(context,config['family'])
    template=parent['templates'][case]['metadata'];framing=template['framing'];variant=template['variant']
    category='case_repair' if template.get('repair') else 'native_loop_page' if template.get('extension') else 'full_source_proposal'
    if number==10 and template.get('repair'):
        category='directed_unavailable_kind' if case_number==17 else 'membership_remainder_after_native'
    sampling=shared.module(number,'sampling');args=[context['view'],context['index'],coordinate['layer_id'],coordinate['gene_ids']]
    if number==10:
        directed=context['view'].layers[coordinate['layer_id']].directed
        kind=template['connectivity_kind'] if directed else 'undirected'
        if directed and kind=='undirected':kind='weak'
        args.append(kind)
    fact=sampling.fact_from_genes(*args,parent['seed'],split=coordinate['split'],category=category)
    ordinal=int(fingerprint([coordinate['unit'],case,'request'])[:16],16)%4
    kwargs={'index':context['index'],'registry':parent['registry'],'seed':parent['seed']}
    if template.get('repair'):
        repair=shared.module(number,'case_repairs')
        if number==9:
            saved=tuple(fact.gene_ids[:2]) if case_number==21 else ()
            row=repair._build_case(context['view'],context['index'],context['bank'],context['contract'],
                context['registry'],fact,case,saved,parent['seed'])
        elif case_number==17:row=repair._diagnostic_row(context['view'],context['index'],fact,context['bank'],context['contract'],context['registry'],parent['seed'])
        else:row=repair._membership_row(context['view'],context['index'],fact,context['bank'],context['contract'],parent['seed'])
    elif number==9 and template.get('extension'):
        row=_loop_row(context,fact,framing)
    elif variant in base.DIAGNOSTICS:
        row=base.build_diagnostic(context['view'],fact,framing,ordinal,context['bank'],context['contract'],
            kind=variant,registry=parent['registry'],seed=parent['seed'])
    else:
        if number==9:
            request=template['request'];kwargs.update(mode=request['mode'],top_k=request['top_k'],require_all_in_layer=request['require_all_in_layer'])
        else:
            kwargs.update(question_kind=template['question_kind'],require_all_in_layer=template['request']['require_all_in_layer'],
                          membership_first=template['membership_first'])
        row=base.build_row(context['view'],fact,framing,variant,ordinal,context['bank'],context['contract'],**kwargs)
    row['metadata']['catalog_case_id']=case
    wrapper=int(fingerprint([coordinate['unit'],case,'wrapper'])[:16],16)%len(parent['bank'][coordinate['split']][framing])
    row=producer._reword(row,context,wrapper,ordinal)
    producer.validate_row(row,context)
    return row,context


def author(coordinate,parent,bundle,config):
    row,context=construct(coordinate,parent,config)
    plan=plan_from_row(row,parent['renderer'],bundle,{**parent['receipt'],'task_layers':list(context['view'].layer_order)})
    row,fallback=render_row(row,parent['renderer'],plan)
    row['metadata'].update(source_domain=parent['domain'],source_representation=parent['representation'],
        source_unit=coordinate['unit'],source_sampling=deepcopy(coordinate['sampling']),
        full_source_global_membership_count=len(parent['view'].multiplex_nodes))
    require(not unseen_values(row),'fresh graph reasoning contains unseen values')
    return row,plan,fallback


def validate_candidate_row(row,parents,config):
    meta=row['metadata'];parent=parents[meta['source_domain']]
    context=shared.context_for(parent,meta['layer_id'])
    require(meta['source_representation']==parent['representation'],'source graph representation changed')
    require(meta['full_source_global_membership_count']==len(parent['view'].multiplex_nodes),
            'source graph global membership population changed')
    require(meta['source_unit']==fingerprint([meta['source_domain'],meta['layer_id'],sorted(meta['gene_ids'])]),
            'source graph sampling unit changed')
    require(isinstance(meta['source_sampling'],dict),'source graph sampling receipt is missing')
    # The exact repair validators reconstruct their entire original metadata.
    # Check our provenance separately, then pass the original native contract
    # through unchanged; no request, evidence, fault, case or identity is removed.
    native=deepcopy(row)
    for key in ('source_domain','source_representation','source_unit','source_sampling',
                'full_source_global_membership_count'):
        native['metadata'].pop(key)
    from .s2_production_cases_7_10 import validate_row
    validate_row(native,context);require(not unseen_values(row),'saved graph reasoning contains unseen values')
