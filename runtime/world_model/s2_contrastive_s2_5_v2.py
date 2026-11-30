"""Execute S2.5 mode contrasts on the anchor's unchanged visible fixture.

The historical constructor couples its variant to default transport/context.
This additive constructor retains the anchor's explicit transport and initial
observations, and reruns the frozen source-blind policy and native runtime.
All ordinary source, case, prompt, and later independent v2 checks still apply.
"""

from copy import deepcopy
import json

from . import s2_5_corpus as corpus
from .s2_case_specs_v2 import fingerprint
from .s2_gene_layers import GeneLayersRuntime
from .s2_production_cases_4_6 import _reword, validate_row


CASES = {'S2.5.8', 'S2.5.9', 'S2.5.11', 'S2.5.17', 'S2.5.23'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def build_partner_on_shared_transport(anchor, template, context):
    """Return a freshly source-executed ordinary row, before v2 adaptation.

    Only selection mode and its coupled positive bound change. Protected
    anchors remain byte-identical. The caller must independently validate the
    actual pair's source fixture and literal request difference.
    """
    a, t = anchor['metadata'], template['metadata']
    require(a['question_family'] == t['question_family'] == 'S2.5'
            and a['split'] == t['split'] == 'train', 'shared membership fixture must belong to training family five')
    require(t['catalog_case_id'] in CASES, 'unsupported editable membership contrast target')
    require(a['framing'] == t['framing'] == 'direct', 'mode contrast cannot also change approved framing')
    require({a['mode'], t['mode']} == {'complete', 'top_k'}, 'membership mode must change complete versus bounded')
    view, seed = context['view'], context['seed']
    require(a['selection_seed'] == seed, 'anchor seed differs from the pinned source assignment')
    transport = deepcopy(a['transport'])
    expected_transport = {'page_size': 1 if t['catalog_case_id'] == 'S2.5.17' else None,
                          'disclose_total': t['catalog_case_id'] != 'S2.5.17',
                          'overlap': 0, 'empty_page_at': None}
    require(transport == expected_transport,
            'shared transport is outside the frozen independent target-case contract')
    native = GeneLayersRuntime(view, **transport)
    fact = corpus._fact(native, a['gene_id'], deepcopy(a['layer_scope']), seed)
    require((fact.split, fact.split_unit) == (a['split'], a['split_unit']), 'membership source assignment changed')
    ordinal, wrapper = a['request_template_index'], a['wrapper_index']
    row = corpus.build_row(view, fact, t['mode'], t['top_k'], a['framing'], t['variant'], ordinal,
                           context['bank'], context['contract'], index=context['index'].native_index,
                           registry=context['registry'], seed=seed)
    row['metadata'].update(catalog_case_id=t['catalog_case_id'], transport=transport,
                           wrapper_index=wrapper, request_template_index=ordinal)
    # Initial supplied evidence is an immutable part of the fixture, not a
    # field regenerated from the partner's requested selection mode.
    row['messages'][1] = deepcopy(anchor['messages'][1])
    harness = json.loads(row['messages'][1]['content'])
    observations = deepcopy(harness['observations'])
    arguments = corpus._arguments(view, fact, t['mode'], t['top_k'])
    messages = deepcopy(row['messages'][:3])
    calls = 0
    while True:
        proof, used = corpus._plan(view, arguments, observations)
        if proof.next_arguments is None:
            break
        require(proof.next_tool == 'get_gene_layers' and calls < 64,
                'shared membership execution requested an unsupported or unbounded acquisition')
        pending = deepcopy(proof.next_arguments)
        identity = 'ev_s2v2_shared_' + fingerprint({'case_id': t['catalog_case_id'],
            'source_fixture': harness, 'request': arguments, 'call': pending, 'ordinal': calls})[:32]
        response = native.get_gene_layers(**pending, evidence_id=identity)
        require(response['status'] == 'resolved', 'shared membership source acquisition did not resolve')
        messages.extend([{'role': 'assistant', 'thinking': 'The visible membership proof requires get_gene_layers with '
                           + json.dumps(pending, sort_keys=True) + '.',
                          'tool_call': {'name': proof.next_tool, 'arguments': pending}},
                         {'role': 'tool', 'name': proof.next_tool, 'content': response}])
        observations.append(corpus._observation(proof.next_tool, pending, deepcopy(response)))
        calls += 1
    require(proof.result is not None, 'shared membership source execution has no final result')
    answer = {'status': 'resolved', 'provenance': corpus._provenance(used), 'result': deepcopy(proof.result),
              'continuation_decision': 'stop', 'blocked_reason': None,
              'summary': 'The requested scoped membership classification is complete.'}
    messages.append({'role': 'assistant', 'thinking': corpus._reason(proof.result, a['framing'], used),
                     'content': answer})
    row['messages'] = messages
    row = _reword(row, context, wrapper, ordinal)
    validate_row(row, context)
    return row


def construct_complete_anchor(bounded_row, context, template8):
    """Build eligible S2.5.8 with complete context on a checked S2.5.11 source.

    The source's existing bound need not become a training anchor. Both emitted
    pair endpoints are new editable rows; no protected counterpart is changed.
    """
    meta = bounded_row['metadata']
    require(meta['catalog_case_id'] == 'S2.5.11' and meta['split'] == 'train'
            and template8['metadata']['catalog_case_id'] == 'S2.5.8', 'shared context requires reviewed editable cases eight and eleven')
    validate_row(bounded_row, context)
    view, seed = context['view'], context['seed']
    fact = corpus._fact(GeneLayersRuntime(view), meta['gene_id'], deepcopy(meta['layer_scope']), seed)
    require(fact.layer_count >= 2 and (fact.split, fact.split_unit) == ('train', meta['split_unit']),
            'shared context source cannot support a distinct complete/bounded selection')
    ordinal, wrapper = meta['request_template_index'], meta['wrapper_index']
    row = corpus.build_row(view, fact, 'complete', None, 'direct', 'context', ordinal,
                           context['bank'], context['contract'], index=context['index'].native_index,
                           registry=context['registry'], seed=seed)
    row['metadata']['catalog_case_id'] = 'S2.5.8'
    row = _reword(row, context, wrapper, ordinal)
    validate_row(row, context)
    return row


def iter_shared_anchors(rows, context, templates, *, minimum_sources=32):
    """Yield distinct eligible complete-context anchors from native train facts.

    First consume qualified caller rows, then the original finite training-only
    S2.5.11 source generator if more fixtures are needed. Wording copies of one
    fixture never satisfy the distinct-source target.
    """
    require(type(minimum_sources) is int and minimum_sources > 0, 'positive shared-source target required')
    require({'S2.5.8', 'S2.5.11'} <= set(templates), 'shared context pair templates are unavailable')
    from .s2_production_cases_4_6 import production_candidates
    seen = set()
    for source in (rows, production_candidates('S2.5.11', context, split='train')):
        for row in source:
            meta = row['metadata']
            if meta['catalog_case_id'] != 'S2.5.11':
                continue
            key = fingerprint({field: meta[field] for field in
                               ('gene_id', 'layer_scope', 'split_unit', 'selection_seed', 'graph_version')})
            if key in seen:
                continue
            anchor = construct_complete_anchor(row, context, templates['S2.5.8'])
            seen.add(key)
            yield anchor
            if len(seen) >= minimum_sources:
                return


def iter_shared_context_pairs(rows, context, templates_by_case, *, minimum_sources=32):
    """Return both original source-validated editable endpoints for the caller."""
    for anchor in iter_shared_anchors(rows, context, templates_by_case, minimum_sources=minimum_sources):
        yield anchor, build_partner_on_shared_transport(anchor, templates_by_case['S2.5.11'], context)
