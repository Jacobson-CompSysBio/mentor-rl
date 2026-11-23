"""Author editable map pairs on identical source scopes and supplied evidence.

The frozen production sampler chose a single directed layer for bounded
reciprocal examples. This additive source sampler includes an absent selected
layer so the same fixture also satisfies complete mixed-membership case 3.
Every trajectory is executed by its original constructor and checked by the
unchanged original source validator and numbered-case predicate.
"""
from copy import deepcopy
import heapq

from . import s2_4_corpus as corpus
from .s2_neighbor_layers import NeighborLayersRuntime
from .s2_production_cases_4_6 import _map_facts, _reword, _subjects, prepare_context, validate_row


DIMENSIONS = {'complete_vs_bounded', 'standalone_vs_workflow', 'direction_and_representation'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_row(context, fact, case_id, *, bound=None):
    """Execute one narrowly supported ordinary source row, before adaptation."""
    require(case_id in {'S2.4.1', 'S2.4.2', 'S2.4.3', 'S2.4.11', 'S2.4.21'},
            'unsupported shared map case')
    require(fact.split == 'train', 'shared map fixtures must retain original training assignment')
    view, bank, contract = context['view'], context['bank'], context['contract']
    kwargs = {'seed': context['seed']}
    if case_id == 'S2.4.21':
        row = corpus.build_diagnostic(view, fact, 'direct', 0, bank, contract, **kwargs)
    else:
        kwargs.update(index=context['index'].native_index, registry=context['registry'])
        bounded = case_id == 'S2.4.11'
        require(not bounded or type(bound) is int and 0 < bound < fact.unique_neighbor_count,
                'reciprocal map contrast requires a genuinely incomplete positive bound')
        row = corpus.build_row(view, fact, 'top_k' if bounded else 'complete', bound if bounded else None,
            'step' if case_id == 'S2.4.2' else 'direct', 'scope_order' if case_id == 'S2.4.1' else 'lookup',
            0, bank, contract, **kwargs)
    row['metadata']['catalog_case_id'] = case_id
    row = _reword(row, context, 0, 0)
    validate_row(row, context)
    return row


def reciprocal_mixed_facts(context, *, limit=128):
    """Select compact training-only scopes with reciprocal support and absence.

    The bound is computed from the earliest reciprocal neighbor in the native
    canonical union, and a strictly later neighbor proves incompleteness.
    Adding a layer in which the subject is absent changes no neighbor support.
    """
    require(type(limit) is int and limit > 0, 'positive source limit required')
    prepare_context(context, 'S2.4')
    view, native, seed = context['view'], context['index'].native_index, context['seed']
    directed = [layer for layer in view.layer_order if view.layers[layer].directed]
    candidates = []
    for gene in _subjects(context, 'train'):
        absent = [layer for layer in view.layer_order if gene not in view.layers[layer].nodes]
        if not absent:
            continue
        for layer in directed:
            if gene not in view.layers[layer].nodes:
                continue
            incoming = {other for other, _ in native.neighbors(layer, gene, 'in')}
            outgoing = {other for other, _ in native.neighbors(layer, gene, 'out')}
            reciprocal = incoming.intersection(outgoing) - {gene}
            ordered = sorted(incoming | outgoing)
            if not reciprocal:
                continue
            bound = min(ordered.index(other) + 1 for other in reciprocal)
            if bound >= len(ordered):
                continue
            for missing in absent:
                layers = tuple(value for value in view.layer_order if value in (layer, missing))
                candidates.append((len(ordered), context['_production46']['groups'][gene][0], layers, gene, bound))
    runtime = NeighborLayersRuntime(view, index=native)
    for _, _, layers, gene, bound in heapq.nsmallest(limit, candidates):
        scope = {'kind': 'layers', 'layer_ids': list(layers), 'layer_family': None}
        fact = corpus._fact(runtime, gene, scope, 'incident', seed)
        require(fact.split == 'train', 'native map source left its original training assignment')
        yield fact, bound


def iter_shared_source_pairs(context, *, dimensions=None, minimum_sources=32):
    """Yield ``(dimension, original_anchor, original_partner)`` source pairs.

    Endpoints are editable and still use the frozen literal request banks.
    Callers independently adapt them, apply the versioned canonical request,
    check actual pair minimality, and measure the final complete token wire.
    """
    dimensions = DIMENSIONS if dimensions is None else set(dimensions)
    require(dimensions <= DIMENSIONS and type(minimum_sources) is int and minimum_sources > 0,
            'invalid shared map dimensions or source count')
    prepare_context(context, 'S2.4')
    if 'complete_vs_bounded' in dimensions:
        for fact, bound in reciprocal_mixed_facts(context, limit=minimum_sources):
            anchor = build_row(context, fact, 'S2.4.3')
            yield 'complete_vs_bounded', anchor, build_row(context, fact, 'S2.4.11', bound=bound)
    if dimensions & {'standalone_vs_workflow', 'direction_and_representation'}:
        runtime = NeighborLayersRuntime(context['view'], index=context['index'].native_index)
        for fact, _, _ in _map_facts(1, context, 'train')[:minimum_sources]:
            anchor = build_row(context, fact, 'S2.4.1')
            # Case 1 explicitly repeats/reverses its literal scope. Keep those
            # exact request bytes in case 2; native execution normalizes them.
            shared = corpus._fact(runtime, fact.gene_id, deepcopy(anchor['metadata']['layer_scope']),
                                  'incident', context['seed'])
            if 'standalone_vs_workflow' in dimensions:
                yield 'standalone_vs_workflow', anchor, build_row(context, shared, 'S2.4.2')
            if 'direction_and_representation' in dimensions:
                yield 'direction_and_representation', anchor, build_row(context, shared, 'S2.4.21')
