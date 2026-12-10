"""Explain neighbor-map decisions from the request and the visible execution prefix.

This renderer adds explicit direction and representation checks, canonicalizes
scope before planning, and distinguishes multiplex-map acquisition from native
list completion. It reuses the independently checked S2.4 execution plans and
short evidence derivations rather than the general request-restatement wrapper.
Corpus versions, source paths, quotas, and build limits belong to the caller's
config. Historical renderers retain their behavior.
"""
from collections import Counter
from copy import deepcopy
from itertools import combinations

from . import s2_4_reasoning_v3 as native
from . import s2_validation_reasoning_v3 as validation
from .s2_case_specs_v2 import fingerprint


CASE_IDS = native.CASE_IDS
prepare_context = native.execution.prepare_context


def semantic_key(row):
    """Identify a subject/scope/direction independently of wording and layer order."""
    meta = row['metadata']
    scope = dict(meta['layer_scope'])
    scope['layer_ids'] = sorted(set(scope['layer_ids']))
    return fingerprint([meta['gene_id'], scope, meta['direction']])


def _coordinates(case, context, options, templates):
    """Cross same-split subjects with compatible scopes, not just source-template scopes."""
    groups, view = context['_production46']['groups'], context['view']
    outside = all(row['metadata']['category'] == 'outside_multiplex' for row in templates)
    genes = sorted((gene for gene, (_, split) in groups.items() if split == 'train'
                    and (gene not in view.multiplex_nodes) == outside),
                   key=lambda gene: fingerprint([options['seed'], case, gene]))
    if case == 'S2.4.11':
        # Reciprocal supports are rare among all graph subjects. Apply this
        # type's source predicate before the attempt cap so a broad node pool
        # cannot crowd every eligible small-prefix example out of the sample.
        index = context['index'].native_index
        eligible = set()
        training = set(genes)
        for layer in view.layer_order:
            if not view.layers[layer].directed:
                continue
            for gene in training & view.layers[layer].nodes:
                incoming = {other for other, _ in index.neighbors(layer, gene, 'in')}
                outgoing = {other for other, _ in index.neighbors(layer, gene, 'out')}
                if (incoming & outgoing) - {gene}:
                    eligible.add(gene)
        genes = [gene for gene in genes if gene in eligible]
    for ordinal, gene in enumerate(genes[:options['source_attempts_per_type']]):
        template = templates[int(fingerprint([case, gene])[:8], 16) % len(templates)]
        meta = template['metadata']
        scope = meta['layer_scope']
        if scope['kind'] == 'all':
            scopes = [scope]
        else:
            width = len(set(scope['layer_ids']))
            layers = list(view.layer_order)
            if meta['direction'] in ('in', 'out') or case in ('S2.4.11', 'S2.4.19'):
                layers = [layer for layer in layers if view.layers[layer].directed]
            elif meta['direction'] == 'undirected':
                layers = [layer for layer in layers if not view.layers[layer].directed]
            scopes = [{'kind': 'layers', 'layer_ids': list(group), 'layer_family': None}
                      for group in combinations(layers, width)]
        for offset, scope in enumerate(scopes):
            yield ordinal * max(1, len(scopes)) + offset, gene, template, scope


def replacement_candidates(case, context, options, templates):
    """Rebuild familiar task forms on fresh real subjects from the training split.

    The historical sampler keeps its exact pins and selection schedule. This
    authoring sampler passes new coordinates to its unchanged native constructor,
    which recomputes identity, observations, calls, results and case predicates.
    A candidate's old private labels and tool results are never reused.
    """
    from .s2_contrastive_v2 import rebuild_partner
    view, index = context['view'], context['index'].native_index
    existing = {semantic_key(row) for row in templates}
    rejected = context.setdefault('_candidate_rejections', Counter())
    for ordinal, gene, template, scope in _coordinates(case, context, options, templates):
        anchor = deepcopy(template)
        meta = anchor['metadata']
        meta['gene_id'] = gene
        meta['input_gene'] = gene
        meta['layer_scope'] = scope
        meta['request_template_index'] = options['request_indices'][ordinal % len(options['request_indices'])]
        meta['wrapper_index'] = options['wrapper_indices'][ordinal % len(options['wrapper_indices'])]
        if semantic_key(anchor) in existing:
            continue
        scope = meta['layer_scope']
        layers = scope['layer_ids'] if scope['kind'] == 'layers' else view.layer_order
        layers = list(dict.fromkeys(layers))
        present = sum(gene in view.layers[layer].nodes for layer in layers)
        category = template['metadata']['category']
        if (category == 'present' and present != len(layers)
                or category == 'absent_some' and not 0 < present < len(layers)
                or category in ('absent_all', 'outside_multiplex') and present):
            continue
        neighbors = set()
        for layer in layers:
            directions = index.directions(layer) if meta['direction'] == 'incident' else [meta['direction']]
            for direction in directions:
                neighbors.update(other for other, _ in index.neighbors(layer, gene, direction))
        target = template
        if case == 'S2.4.11':
            # This type must show both orientations of a reciprocal support in
            # a genuinely incomplete prefix. Its bound depends on the NEW map,
            # rather than the source template's old canonical-ID positions.
            layer = layers[0]
            incoming = {other for other, _ in index.neighbors(layer, gene, 'in')}
            outgoing = {other for other, _ in index.neighbors(layer, gene, 'out')}
            reciprocal = (incoming & outgoing) - {gene}
            if not reciprocal:
                continue
            ordered = sorted(neighbors)
            bound = min(ordered.index(other) + 1 for other in reciprocal)
            if bound >= len(ordered):
                continue
            target = deepcopy(template)
            meta['top_k'] = target['metadata']['top_k'] = bound
        displayed = min(len(neighbors), meta['top_k']) if meta['mode'] == 'top_k' else len(neighbors)
        if displayed > options['maximum_displayed_neighbors']:
            rejected['new map exceeds configured displayed-neighbor count'] += 1
            continue
        old_count = template['metadata'].get('unique_neighbor_count')
        if old_count is not None and bool(neighbors) != bool(old_count):
            continue
        try:
            candidate = rebuild_partner(anchor, target, context)
            displayed_rows = (candidate['messages'][-1]['content'].get('result') or {}).get('neighbors') or []
            if len(displayed_rows) > options['maximum_displayed_neighbors']:
                rejected['new map exceeds configured displayed-neighbor count'] += 1
                continue
            yield candidate
        except (ValueError, KeyError) as error:
            rejected[f'{type(error).__name__}: {error}'] += 1


def request_scope(plan):
    """Resolve only public layer metadata, retaining manifest order and uniqueness."""
    request = plan['task']['request']
    scope = request['layer_scope']
    layers = plan['public_graph']['layers']
    if scope['kind'] == 'all':
        if scope['layer_family'] is not None:
            raise ValueError('family scopes require explicit public family metadata')
        selected = [layer['layer_id'] for layer in layers]
    else:
        wanted = set(scope['layer_ids'])
        selected = [layer['layer_id'] for layer in layers if layer['layer_id'] in wanted]
        if set(selected) != wanted:
            raise ValueError('request contains an undeclared layer')
    return selected


def interpretation(plan):
    """Interpret direction without inferring it from an edge or a future tool call."""
    request = plan['task']['request']
    gene, direction = request['gene_id'], request['direction']
    layers = request_scope(plan)
    scope = native.items(layers)
    representations = {layer['layer_id']: layer['directed'] for layer in plan['public_graph']['layers']}
    directed = [layer for layer in layers if representations[layer]]
    undirected = [layer for layer in layers if not representations[layer]]
    if direction == 'incident':
        lines = [f'For {gene}, combine incoming and outgoing native arcs with unordered adjacency: '
                 'the requested direction is incident.']
    elif direction == 'in':
        lines = [f'For {gene}, the requested incoming arcs point from a neighbor into the query: direction in.']
    elif direction == 'out':
        lines = [f'For {gene}, the requested outgoing arcs start at the query and point to a neighbor: direction out.']
    elif direction == 'undirected':
        lines = [f'For {gene}, the request selects unordered adjacency: direction undirected.']
    else:
        raise ValueError('unsupported neighbor-map direction')
    original = request['layer_scope']
    if original['kind'] == 'all':
        lines.append(f'All registered layers expand to {scope} in manifest order.')
    elif original['layer_ids'] != layers:
        lines.append(f'Normalize {native.items(original["layer_ids"])} to the distinct manifest-order scope {scope}.')
    else:
        lines.append(f'The requested scope is {scope}, already distinct and in manifest order.')
    if directed:
        lines.append(f'{native.items(directed)} store directed arcs.')
    if undirected:
        lines.append(f'{native.items(undirected)} store unordered edges.')
    conflict = (undirected if direction in ('in', 'out') else directed if direction == 'undirected' else [])
    if conflict:
        lines.append(f'Direction {direction} is unavailable in {native.items(conflict)}; '
                     f'do not change the requested direction for {gene}.')
    elif direction == 'incident':
        lines.append(f'Incident is valid throughout {scope}; retain each layer\'s native edge orientation.')
    else:
        lines.append(f'Direction {direction} is supported throughout {scope}.')
    if plan['task']['options'].get('ranking') == 'strongest_unspecified':
        lines.append(f'The strongest {request["top_k"]} neighbors of {gene} require a cross-layer '
                     'weight-comparison rule, which the request does not supply.')
    elif request['mode'] == 'top_k':
        lines.append(f'For {gene}, select at most the first {request["top_k"]} distinct canonical IDs, '
                     'in ascending order, while retaining every scoped support for each returned neighbor.')
    return ' '.join(lines)


def render_turn(plan, index):
    """Render only decisions and evidence available at this assistant turn."""
    text = native.render_turn(plan, index)
    request = plan['task']['request']
    gene = request['gene_id']
    if index > 0 and request['layer_scope']['kind'] == 'layers':
        # A normalized call/result must not be explained using the request's
        # repeated or reversed raw scope, which would reintroduce the copy bias.
        normalized = {**request, 'layer_scope': {**request['layer_scope'], 'layer_ids': request_scope(plan)}}
        text = text.replace(native.scope_text(request), native.scope_text(normalized))
    text = text.replace('The map satisfies this standalone request; stop without another call.',
                        f'The map for {gene} settles the standalone request, so stop.')
    text = text.replace('The requested map step is complete; continue with the later work requested by the user.',
                        f'The map for {gene} is ready for the requested later step, so continue.')
    call = plan['turns'][index]['missing_work']['next_call']
    if call is not None and call['name'] == 'get_neighbors':
        args = call['arguments']
        text = (f'The remaining native input is {args["layer_id"]}, direction {args["direction"]}, '
                f'for {gene}; get_neighbors acquires this single-layer list. ' + text)
    return interpretation(plan) + ' ' + text if index == 0 else text


def adapt_row(row, context, bundle, cache):
    """Validate the native trace first; replace reasoning for train or validation."""
    split = row['metadata']['split']
    if split == 'train':
        revised, plan = native.adapt_row(row, context, bundle, cache)
    elif split == 'validation':
        revised, plan = validation.adapt_row('S2.4', row, context, bundle, cache)
    else:
        raise ValueError('neighbor-map authoring accepts train and validation only')
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    for index, message in enumerate(assistants):
        message['thinking'] = render_turn(plan, index)
    return revised, plan
