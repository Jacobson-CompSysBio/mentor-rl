"""Field-specific conventions for the five cases flagged by the S2 v1 memo.

These checks preserve approved semantics. They reject inconsistent rows and
never rewrite evidence, requests, answers, or registered identifiers. Native
truth and full trajectory replay remain separate checks.
"""

from collections.abc import Mapping
import json
import re


VERSION = 'mentor-rl-s2-conventions-v2'
CASE_IDS = ('S2.1.37', 'S2.2.6', 'S2.2.16', 'S2.13.19', 'S2.13.20')
DECISIONS = dict(zip(CASE_IDS, ('stop', 'continue', 'continue', 'stop', 'continue')))
RULES = {
    'pair_wide_reference': 'Keep user reference order in the outer result and edge-check coverage.',
    'native_edge_pair': 'Sort undirected edge/subject endpoints; preserve native directed source,target order.',
    'all_selector': 'Keep {kind:all,layer_ids:[],layer_family:null} in the final result; expand coverage in manifest order.',
    'acquisition_scope': 'Keep each cited acquisition scope exactly as observed; a remaining-scope call is not an all-scope acquisition.',
    'registered_layer_ids': 'Use exact manifest spelling in structured fields and known layer-ID mentions; never case-fold tool arguments.',
    'claim_subjects': 'Preserve declared card order and lowercase taxonomy family labels independently of layer-ID spelling.',
}
LAYER_LIST_FIELDS = frozenset(('layer_ids', 'resolved_layer_ids', 'supporting_layer_ids',
                             'requested_layer_ids', 'checked_layer_ids', 'unchecked_layer_ids'))


class ConventionError(ValueError):
    """One row violates a field-specific convention."""


def _require(condition, case, path, rule):
    if not condition:
        raise ConventionError(f'{case} {path}: {rule}')


def native_pair(view, layer_id, gene_ids):
    """Construct an edge/subject key without changing the caller's reference."""
    if layer_id not in view.layers:
        raise ConventionError('layer_id: exact registered spelling required')
    if (not isinstance(gene_ids, (list, tuple)) or len(gene_ids) != 2
            or any(not isinstance(g, str) or re.fullmatch(r'ENSG[0-9]{11}', g) is None for g in gene_ids)
            or gene_ids[0] == gene_ids[1]):
        raise ConventionError('gene_ids: two distinct canonical IDs required')
    return list(gene_ids) if view.layers[layer_id].directed else sorted(gene_ids)


def validate_row_conventions(row, view):
    """Validate a flagged ordinary row against metadata-only native conventions.

    This API is deliberately limited to CASE_IDS; it is not a replacement for
    family validators and does not silently normalize an unlisted type.
    """
    meta = row['metadata']
    case = meta['catalog_case_id']
    _require(case in CASE_IDS, case, '$', 'case is outside this convention profile')
    final = row['messages'][-1]['content']
    result = final['result']
    reference = list(meta['gene_ids'])
    _require(len(reference) == 2 and len(set(reference)) == 2, case, '$.metadata.gene_ids',
             'two distinct reference IDs required')
    _require(final['status'] == 'resolved' and final['continuation_decision'] == DECISIONS[case]
             and final['blocked_reason'] is None, case, '$.final', 'preserve approved outcome and workflow')
    registered, layer_references = set(view.layer_order), []

    def walk(value, path):
        if isinstance(value, Mapping):
            for key, item in value.items():
                location = f'{path}.{key}'
                if key == 'layer_id' and item is not None:
                    _require(item in registered, case, location, 'exact registered layer-ID spelling required')
                    layer_references.append(item)
                elif key in LAYER_LIST_FIELDS:
                    _require(isinstance(item, list) and all(layer in registered for layer in item),
                             case, location, 'exact registered layer IDs required')
                    layer_references.extend(item)
                walk(item, location)
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f'{path}[{index}]')

    walk(meta, '$.metadata')
    available = []
    for index, message in enumerate(row['messages']):
        path = f'$.messages[{index}]'
        if message['role'] == 'harness':
            context = json.loads(message['content'])
            walk(context, path + '.content')
            available.extend(context.get('observations', []))
        elif message['role'] == 'tool':
            walk(message['content'], path + '.content')
            if message['content']['status'] != 'error':
                call = row['messages'][index - 1]['tool_call']
                available.append({'operation': call['name'], 'arguments': call['arguments'],
                                  **message['content']})
        elif 'tool_call' in message:
            walk(message['tool_call']['arguments'], path + '.tool_call.arguments')
        elif message['role'] == 'user':
            # Detect changed casing of registered IDs without parsing free prose
            # as if it were a new request language or normalizing invalid input.
            for layer in view.layer_order:
                for match in re.finditer(re.escape(layer), message['content'], re.IGNORECASE):
                    _require(match[0] == layer, case, path + '.content', 'registered layer-ID case changed')
    walk(final, '$.final')
    for index, observation in enumerate(available):
        arguments = observation['arguments']
        if observation['operation'] == 'get_edge':
            scope = {'kind': 'layers', 'layer_ids': [arguments['layer_id']], 'layer_family': None}
        else:
            _require(observation['operation'] == 'get_edge_layers', case, '$.observations',
                     'unexpected acquisition in this convention profile')
            source_scope = arguments['layer_scope']
            scope = {**source_scope, 'layer_ids': [layer for layer in view.layer_order
                                                  if layer in source_scope['layer_ids']]}
            result_scope = observation['result']
            if result_scope['missing_gene_ids']:
                scope = {'kind': 'all', 'layer_ids': [], 'layer_family': None}
            elif result_scope['coverage']['unchecked_layer_ids']:
                scope = {'kind': 'layers', 'layer_ids': result_scope['coverage']['checked_layer_ids'],
                         'layer_family': None}
        for record in observation['provenance']['graph']:
            _require(record['layer_scope'] == scope, case, f'$.observations[{index}].provenance',
                     'preserve the actual acquisition scope declared by its arguments')
    observed_graph = [record for observation in available
                      for record in observation['provenance']['graph']]
    for index, record in enumerate(final['provenance']['graph']):
        _require(record in observed_graph, case, f'$.final.provenance.graph[{index}]',
                 'preserve the cited observation and its actual acquisition scope')

    if case == 'S2.1.37':
        layer = meta['layer_id']
        _require(not view.layers[layer].directed, case, '$.metadata.layer_id', 'this case is undirected')
        _require(result['query_kind'] == 'directionality' and result['gene_ids'] == reference,
                 case, '$.final.result.gene_ids', 'outer pair preserves reference order')
        expected = {'operation': 'edge_checks', 'requested_pairs': [reference],
                    'checked_pairs': [reference], 'unchecked_pairs': []}
        _require(result['coverage'] == expected, case, '$.final.result.coverage',
                 'pair-wide coverage preserves reference order even on an undirected layer')
        _require(len(result['edge_results']) == 1 and
                 result['edge_results'][0]['gene_ids'] == native_pair(view, layer, reference),
                 case, '$.final.result.edge_results', 'native undirected edge endpoints are sorted')
    elif case in ('S2.2.6', 'S2.2.16'):
        all_scope = {'kind': 'all', 'layer_ids': [], 'layer_family': None}
        _require(meta['layer_scope'] == result['layer_scope'] == all_scope,
                 case, '$.final.result.layer_scope', 'keep the original all selector, not a remaining-call scope')
        _require(result['gene_ids'] == reference, case, '$.final.result.gene_ids', 'preserve reference order')
        expected = {'operation': 'layer_edge_checks', 'requested_layer_ids': list(view.layer_order),
                    'checked_layer_ids': list(view.layer_order), 'unchecked_layer_ids': []}
        _require(result['coverage'] == expected, case, '$.final.result.coverage',
                 'complete all-scope coverage expands in manifest order')
        _require([item['layer_id'] for item in result['layer_results']] == list(view.layer_order),
                 case, '$.final.result.layer_results', 'retain every registered layer in manifest order')
        for index, item in enumerate(result['layer_results']):
            layer = item['layer_id']
            for edge in item['edges']:
                _require(edge['gene_ids'] == native_pair(view, layer, edge['gene_ids']),
                         case, f'$.final.result.layer_results[{index}].edges', 'native edge ordering changed')
    else:
        from .s2_13_evidence import pair_subject
        layer = meta['layer_id']
        _require(result['layer_id'] == layer and result['gene_ids'] == native_pair(view, layer, reference),
                 case, '$.final.result', 'retain the exact requested layer and native result ordering')
        expected_subjects = [pair_subject(view, subject) for subject in meta['subjects']]
        _require([card['subject'] for card in result['claim_cards']] == expected_subjects,
                 case, '$.final.result.claim_cards', 'retain exact layer spelling, taxonomy labels, and declared subject order')
    return {'descending_reference': reference != sorted(reference),
            'registered_layer_references_checked': len(layer_references)}
