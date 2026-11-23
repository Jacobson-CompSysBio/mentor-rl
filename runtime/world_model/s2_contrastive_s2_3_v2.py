"""Native complete/bounded contrasts within the reviewed S2.3.22 failure case.

The original constructor and predicate support either selection mode while
preserving the compound request, completed incoming acquisition, and terminal
outgoing failure. This adds no fault schedule or source semantics.
"""

from . import s2_3_corpus as corpus
from .s2_3_trace_rollout_v2 import _validate_source_row
from .s2_case_specs_v2 import fingerprint


CASE = 'S2.3.22'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def construct_bounded_partner(anchor, context, *, top_k=1):
    """Return an ordinary source-validated bounded row with the same fixture."""
    meta = anchor['metadata']
    require(meta['catalog_case_id'] == CASE and meta['question_family'] == 'S2.3'
            and meta['split'] == 'train' and meta['mode'] == 'complete'
            and meta['framing'] == 'step' and meta['direction'] == 'both'
            and meta['variant'] == 'second_terminal', 'expected reviewed complete compound-failure training anchor')
    require(type(top_k) is int and top_k > 0, 'bounded compound request needs a positive integer limit')
    _validate_source_row(anchor, context)
    fact = corpus._fact(context['view'], context['index'].native_index, meta['gene_id'],
                        meta['layer_id'], meta['direction'], context['seed'])
    require((fact.split, fact.split_unit) == ('train', meta['split_unit']), 'native compound source assignment changed')
    bank = {**context['bank'], 'train': {**context['bank']['train'],
            meta['framing']: [context['bank']['train'][meta['framing']][meta['wrapper_index']]]}}
    row = corpus.build_row(context['view'], fact, 'top_k', top_k, meta['framing'], meta['variant'],
                           meta['request_template_index'], bank, context['contract'],
                           index=context['index'].native_index, registry=context['registry'], seed=context['seed'])
    row['metadata'].update(catalog_case_id=CASE, wrapper_index=meta['wrapper_index'])
    require(row['metadata']['transport'] == meta['transport']
            and row['messages'][1] == anchor['messages'][1], 'compound mode contrast changed transport or supplied observations')
    _validate_source_row(row, context)
    return row


def iter_mode_pairs(rows, context, templates=None, *, minimum_sources=32):
    """Yield distinct native training fixtures, including a finite pool fallback.

    Return ``(ordinary_complete_anchor, ordinary_bounded_partner)``. An empty
    caller iterator is supported; the frozen native generator contributes at
    most its existing finite set of 64 source facts. Wording copies do not count
    toward the source target. The caller performs independent v2/token gates.
    """
    require(type(minimum_sources) is int and minimum_sources > 0, 'positive source target required')
    if templates is not None:
        require(CASE in templates, 'the reviewed compound-failure template is unavailable')
    from .s2_production_cases_1_3 import production_candidates
    seen = set()
    for source in (rows, production_candidates(CASE, context, split='train')):
        for anchor in source:
            meta = anchor['metadata']
            if meta['catalog_case_id'] != CASE or meta['mode'] != 'complete':
                continue
            key = fingerprint({field: meta[field] for field in
                               ('gene_id', 'layer_id', 'direction', 'split_unit', 'selection_seed', 'graph_version')})
            if key in seen:
                continue
            partner = construct_bounded_partner(anchor, context)
            seen.add(key)
            yield anchor, partner
            if len(seen) >= minimum_sources:
                return
