"""Native direction contrasts within the reviewed layer-absence case S2.7.5.

The original predicate requires a resolved empty intersection, a known global
input absent from the requested layer, and step framing. It permits either
incoming or outgoing roles; both source trajectories retain that same fixture.
"""

from . import s2_7_corpus as corpus
from .s2_3_corpus import gene_group
from .s2_7_sampling import fact_from_queries
from .s2_7_trace_rollout_v2 import _validate_source_row
from .s2_case_specs_v2 import fingerprint
from .s2_production_cases_7_10 import _reword


CASE = 'S2.7.5'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _build(context, layer_id, genes, direction, *, wrapper=0, request=0):
    view, index = context['view'], context['index'].native_index
    fact = fact_from_queries(view, index, layer_id, [(gene, direction) for gene in genes],
                             context['seed'], split='train', category='native_pair')
    bank = {**context['bank'], 'train': {**context['bank']['train'],
            'step': [context['bank']['train']['step'][wrapper]]}}
    row = corpus.build_row(view, fact, 'step', 'lookup', request, bank, context['contract'],
                           index=index, registry=context['registry'], seed=context['seed'])
    row['metadata'].update(catalog_case_id=CASE, wrapper_index=wrapper)
    row = _reword(row, context, wrapper, request)
    _validate_source_row(row, context)
    return row


def construct_direction_partner(anchor, context):
    """Reexecute the opposite native direction on an unchanged training fixture."""
    meta = anchor['metadata']
    require(meta['catalog_case_id'] == CASE and meta['question_family'] == 'S2.7'
            and meta['split'] == 'train' and meta['framing'] == 'step' and meta['variant'] == 'lookup'
            and meta['directions'] in (['in', 'in'], ['out', 'out']),
            'expected reviewed directed layer-absence training anchor')
    _validate_source_row(anchor, context)
    direction = 'out' if meta['directions'][0] == 'in' else 'in'
    partner = _build(context, meta['layer_id'], [query['gene_id'] for query in meta['queries']], direction,
                     wrapper=meta['wrapper_index'], request=meta['request_template_index'])
    require(partner['messages'][1] == anchor['messages'][1]
            and partner['metadata']['transport'] == meta['transport'],
            'direction contrast changed supplied evidence or transport')
    return partner


def _native_anchors(context):
    """Search at most 64 small native fixtures using training subjects only."""
    view, index, seed = context['view'], context['index'].native_index, context['seed']
    training = {gene for gene in view.multiplex_nodes if gene_group(gene, seed)[1] == 'train'}
    emitted = 0
    for layer_id, layer in sorted(view.layers.items()):
        if not layer.directed:
            continue
        absent = sorted(training - layer.nodes)[:8]
        present = sorted((len(index.neighbors(layer_id, gene, 'in'))
                          + len(index.neighbors(layer_id, gene, 'out')), gene)
                         for gene in training & layer.nodes)[:8]
        for missing in absent:
            for _, member in present:
                yield _build(context, layer_id, [missing, member], 'in')
                emitted += 1
                if emitted == 64:
                    return


def iter_direction_pairs(rows, context, templates=None, *, minimum_sources=32):
    """Yield ordinary source-validated pairs from caller rows and a finite pool.

    Wording variants never increase the distinct-source count. The caller must
    independently validate, canonically overlay, and tokenize both endpoints.
    No baseline or held-out row bodies are loaded by the native fallback.
    """
    require(type(minimum_sources) is int and minimum_sources > 0, 'positive source target required')
    if templates is not None:
        require(CASE in templates, 'the reviewed layer-absence template is unavailable')
    seen = set()
    for source in (rows, _native_anchors(context)):
        for anchor in source:
            meta = anchor['metadata']
            if meta['catalog_case_id'] != CASE or meta['directions'] not in (['in', 'in'], ['out', 'out']):
                continue
            key = fingerprint({'layer_id': meta['layer_id'], 'genes': [query['gene_id'] for query in meta['queries']],
                               'selection_seed': meta['selection_seed'], 'graph_version': meta['graph_version']})
            if key in seen:
                continue
            partner = construct_direction_partner(anchor, context)
            seen.add(key)
            yield anchor, partner
            if len(seen) >= minimum_sources:
                return
