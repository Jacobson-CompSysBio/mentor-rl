"""Construct and check S2 minimal pairs using frozen training fixtures.

This module never loads a corpus or a seed pool. Callers supply authenticated
training rows and a source context from the family rollout builder. Partners
are executed through the original native constructors and original validators;
the caller subsequently applies the independent v2 reasoning adapter.

The specification's selector links are proposals, not proof of applicability.
Every realized pair keeps the actual source coordinates, supplied evidence,
transport, and non-contrast request fields fixed. Evidence labels may change
only by a bijective renaming because frozen constructors derive them from row
identities. Such renamings are recorded, never treated as different fixtures.
"""

from collections import Counter
from copy import deepcopy
import importlib
import json
import re
from difflib import SequenceMatcher

from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_production_identity import model_trace_sha256


VERSION = 'mentor-rl-s2-contrastive-pairs-v2'
DIMENSIONS = ('complete_vs_bounded', 'existence_vs_exhaustive',
              'standalone_vs_workflow', 'direction_and_representation')
AXIS_SELECTORS = {
    'complete_vs_bounded': ('mode',), 'existence_vs_exhaustive': ('mode', 'query_kind'),
    'standalone_vs_workflow': ('framing',),
    'direction_and_representation': ('direction', 'directions', 'edge_query', 'connectivity_kind', 'query_kind'),
}
# These reviewed component cases differ in connectivity interpretation of the
# same directed chain. Step 3's conservative selector scan did not include the
# connectivity_kind field; the original predicates remain the authority.
EXTRA_CANDIDATES = {
    'S2.1.28': [{'dimension': 'direction_and_representation', 'selector': 'query_kind',
                 'counterpart_case_ids': ['S2.1.37']}],
    'S2.1.37': [{'dimension': 'direction_and_representation', 'selector': 'query_kind',
                 'counterpart_case_ids': ['S2.1.28']}],
    # The native second-terminal policy accepts both complete and bounded
    # requests; the frozen baseline happens to contain only complete requests.
    'S2.3.22': [{'dimension': 'complete_vs_bounded', 'selector': 'mode',
                 'counterpart_case_ids': ['S2.3.22']}],
    # Both map predicates accept the same repeated/reversed literal scope;
    # only case 1's authoring variant happens to introduce that scope itself.
    'S2.4.1': [{'dimension': 'standalone_vs_workflow', 'selector': 'framing',
                'counterpart_case_ids': ['S2.4.2']}],
    'S2.4.2': [{'dimension': 'standalone_vs_workflow', 'selector': 'framing',
                'counterpart_case_ids': ['S2.4.1']}],
    'S2.7.5': [{'dimension': 'direction_and_representation', 'selector': 'directions',
                'counterpart_case_ids': ['S2.7.5']}],
    'S2.10.13': [{'dimension': 'direction_and_representation', 'selector': 'connectivity_kind',
                  'counterpart_case_ids': ['S2.10.14']}],
    'S2.10.14': [{'dimension': 'direction_and_representation', 'selector': 'connectivity_kind',
                  'counterpart_case_ids': ['S2.10.13']}],
}
# The shared-neighbor request stores its two role directions as a list, which
# the scalar-only Step 3 selector scan also omitted. These are precisely the
# reviewed fresh, positive, distinct-gene directed-role cases.
for _case in ('S2.7.15', 'S2.7.16', 'S2.7.17', 'S2.7.18', 'S2.7.24'):
    EXTRA_CANDIDATES[_case] = [{'dimension': 'direction_and_representation', 'selector': 'directions',
        'counterpart_case_ids': [other for other in ('S2.7.15', 'S2.7.16', 'S2.7.17', 'S2.7.18', 'S2.7.24') if other != _case]}]


class PairUnavailable(ValueError):
    """An attempted fixture does not realize a particular approved contrast."""


def require(condition, message):
    if not condition:
        raise PairUnavailable(message)


def _meta(row):
    require(isinstance(row, dict) and set(row) == {'row_id', 'messages', 'tools', 'metadata'},
            'ordinary production row required')
    meta = row['metadata']
    require(meta.get('split') == 'train' and 'source_stage' not in meta,
            'contrastive authoring accepts S2 training rows only')
    require([item['role'] for item in row['messages'][:3]] == ['system', 'harness', 'user'],
            'literal system/harness/user prefix required')
    return meta


def request_state(row):
    """Read literal inputs and task selectors, never a final answer or label."""
    meta = _meta(row)
    number = int(meta['question_family'].split('.')[1])
    harness = json.loads(row['messages'][1]['content'])
    common = {'multiplex_id': harness['active_graph']['multiplex_id']}
    if number == 1:
        behavior = meta['variant']
        kind = ('any_direction' if behavior == 'any_direction' else
                'both_directions' if behavior == 'both_directions' else
                'conflict' if behavior == 'direction_conflict' else
                'directionality' if behavior.startswith('direction_') or behavior == 'directionality' else 'edge')
        request = {**common, 'layer_id': meta['layer_id'], 'gene_ids': meta['gene_ids'], 'query_kind': kind}
        # Symbols are a request difference even when they resolve to the same IDs.
        request['identity_form'] = 'symbol' if behavior.startswith('symbol_') else 'canonical'
    elif number == 2:
        # The native S2.2 literal interpreter falls back to canonical IDs when
        # the raw-input field is absent (including its representation diagnostic).
        request = {**common, 'input_genes': deepcopy(meta.get('input_genes', meta['gene_ids'])),
                   **{key: meta[key] for key in ('layer_scope', 'edge_query', 'mode', 'top_k')}}
    elif number in (3, 4, 5):
        keys = ['input_gene', 'mode', 'top_k', 'layer_id' if number == 3 else 'layer_scope']
        if number in (3, 4):
            keys.append('direction')
        if number == 4:
            keys.append('ranking')
        request = {**common, **{key: meta[key] for key in keys}}
    elif number == 6:
        request = {**common, **{key: meta[key] for key in ('input_genes', 'layer_id')}}
    elif number == 7:
        request = {**common, **{key: meta[key] for key in ('input_genes', 'layer_id', 'directions')}}
    else:
        request = deepcopy(meta['request'])
        for key in ('question_kind', 'claim', 'truth_scope', 'truth_layer_ids', 'truth_family',
                    'statement', 'membership_cards', 'require_membership', 'subjects',
                    'graph_claim', 'graph_truth_scope', 'membership_first'):
            if key in meta:
                request[key] = deepcopy(meta[key])
    return {**request, 'framing': meta['framing']}


def _normalized_evidence(value):
    """Alpha-rename evidence labels only; preserve all source facts and ordering."""
    labels = {}

    def collect(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if key == 'evidence_id':
                    require(isinstance(child, str) and child, 'empty evidence identity')
                    labels.setdefault(child, f'evidence_{len(labels)}')
                else:
                    collect(child)
        elif isinstance(item, list):
            for child in item:
                collect(child)

    def replace(item):
        if isinstance(item, dict):
            return {key: replace(child) for key, child in item.items()}
        if isinstance(item, list):
            return [replace(child) for child in item]
        return labels.get(item, item) if isinstance(item, str) else item

    collect(value)
    return replace(value), labels


def fixture_state(row):
    meta = _meta(row)
    harness = json.loads(row['messages'][1]['content'])
    require(set(harness) == {'active_graph', 'observations'}, 'unexpected supplied context')
    normalized, _ = _normalized_evidence(harness)
    coordinates = {key: deepcopy(meta[key]) for key in ('gene_id', 'gene_ids', 'layer_id', 'layer_scope') if key in meta}
    if 'queries' in meta:
        coordinates['query_genes'] = [query['gene_id'] for query in meta['queries']]
    number = int(meta['question_family'].split('.')[1])
    transport = deepcopy(meta.get('transport'))
    if number in (3, 4, 5, 7, 8, 9, 10):
        defaults = {'page_size': None, 'disclose_total': True}
        if number != 8:
            defaults.update(overlap=0, empty_page_at=None)
        transport = {**defaults, **(transport or {})}
    return {'family': meta['question_family'], 'graph_version': meta['graph_version'],
            'split': meta['split'], 'source_coordinates': coordinates,
            'selection_seed': meta['selection_seed'], 'harness': normalized,
            'transport': transport, 'batch_limit': meta.get('batch_limit'),
            'fault_policy': meta['variant'] if any(kind in meta['variant'] for kind in
                ('terminal', 'recovered', 'exhausted', 'execution_limit')) else None,
            'system': row['messages'][0], 'tools': row['tools']}


def _literal_delta(first, second, unchanged_fields, dimension):
    """Mask selector phrases while preserving intervening literal input tokens."""
    prefix = 0
    while prefix < min(len(first), len(second)) and first[prefix] == second[prefix]:
        prefix += 1
    suffix = 0
    while (suffix < min(len(first), len(second)) - prefix
           and first[len(first) - suffix - 1] == second[len(second) - suffix - 1]):
        suffix += 1
    old = first[prefix:len(first) - suffix if suffix else None]
    new = second[prefix:len(second) - suffix if suffix else None]
    values = []
    def collect(value):
        if isinstance(value, str) and len(value) > 3:
            values.append(value)
        elif isinstance(value, dict):
            for child in value.values():
                collect(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                collect(child)
    collect(unchanged_fields)
    vocabularies = {
        'complete_vs_bounded': {'complete', 'top_k', 'all', 'every', 'full', 'entire', 'exhaustive', 'bounded',
            'first', 'top', 'k', 'null', 'none', 'at', 'most', 'up', 'to', 'limit', 'prefix', 'selection'},
        'existence_vs_exhaustive': {'complete', 'exists', 'existence', 'any', 'all', 'every', 'full', 'exhaustive',
            'any_direction', 'both_directions', 'directionality', 'either', 'both', 'at', 'least', 'one', 'whether'},
        'direction_and_representation': {'in', 'out', 'both', 'undirected', 'incident', 'incoming', 'outgoing',
            'source_to_target', 'target_to_source', 'any_direction', 'both_directions', 'weak', 'strong',
            'weakly', 'strongly', 'either', 'forward', 'reverse', 'native', 'directed', 'orientation', 'orientations',
            'joined', 'through', 'adjacency', 'pointing', 'into', 'to', 'from', 'receiving', 'sending',
            'an', 'arc', 'arcs', 'target', 'source', 'using', 'unordered', 'plus', 'and',
            'whose', 'terminate', 'at'},
    }
    before_tokens = re.findall(r'\w+|[^\w\s]', first.lower())
    after_tokens = re.findall(r'\w+|[^\w\s]', second.lower())
    changed_tokens = []
    edits = []
    for kind, i, j, k, end in SequenceMatcher(a=before_tokens, b=after_tokens, autojunk=False).get_opcodes():
        if kind != 'equal':
            changed_tokens.extend(before_tokens[i:j] + after_tokens[k:end])
            edits.append({'before_tokens': before_tokens[i:j], 'after_tokens': after_tokens[k:end]})
    require(all(token in vocabularies[dimension] or not re.search(r'\w', token) or
                dimension == 'complete_vs_bounded' and token.isdigit() for token in changed_tokens),
            'request edit changes words outside the declared selector vocabulary')
    # No source token may be deleted/reinserted under a selector mask, even if
    # its spelling happens to be a small numeric bound or a direction word.
    unchanged_tokens = {token for value in values for token in re.findall(r'\w+', value.lower())}
    require(not unchanged_tokens.intersection(changed_tokens), 'request edit moves or rewrites an unchanged literal input')
    return {'prefix_characters': prefix, 'suffix_characters': suffix, 'before': old, 'after': new,
            'selector_phrase_edits': edits}


def _candidate_link(left, right, dimension, selector, bundle):
    if left == right:
        return (get_case_spec(bundle, left)['disposition'] == 'editable'
                and selector in AXIS_SELECTORS[dimension])
    for own, other in ((left, right), (right, left)):
        spec = get_case_spec(bundle, own)
        if any(item['dimension'] == dimension and item['selector'] == selector
               and other in item['counterpart_case_ids'] for item in candidate_links(spec)):
            return True
    return False


def candidate_links(spec):
    links = [*spec['contrastive_candidates'], *EXTRA_CANDIDATES.get(spec['case_id'], [])]
    if spec['disposition'] == 'editable':
        selectors = spec['request']['selector_values']
        for dimension, fields in AXIS_SELECTORS.items():
            for field in fields:
                values = selectors.get(field, [])
                if any(_selector_changes(dimension, field, first, second)
                       for first in values for second in values):
                    links.append({'dimension': dimension, 'selector': field,
                                  'counterpart_case_ids': [spec['case_id']]})
    return links


def _selector_changes(dimension, selector, first, second):
    if encoded(first) == encoded(second):
        return False
    if selector == 'mode':
        return {first, second} == ({'complete', 'top_k'} if dimension == 'complete_vs_bounded' else {'complete', 'exists'})
    if selector == 'framing':
        return {first, second} == {'direct', 'step'}
    return True


def _links_with_observed_templates(spec, templates):
    links = candidate_links(spec)
    if spec['disposition'] == 'editable':
        states = [request_state(row) for row in templates]
        for dimension, selectors in AXIS_SELECTORS.items():
            for selector in selectors:
                values = [state[selector] for state in states if selector in state]
                if any(_selector_changes(dimension, selector, first, second)
                       for first in values for second in values):
                    links.append({'dimension': dimension, 'selector': selector,
                                  'counterpart_case_ids': [spec['case_id']]})
    unique = {(item['dimension'], item['selector'], tuple(item['counterpart_case_ids'])): item for item in links}
    return list(unique.values())


def applicability_report(bundle, family, diagnostics):
    """Distinguish proved unavailable cells from unresolved generation gaps."""
    cases = {case['case_id']: case for case in bundle['cases'] if case['family'] == family}
    counts = {item['dimension']: item['pairs'] for item in diagnostics.get('counts', []) if item['family'] == family}
    proofs = {
        ('S2.2', 'existence_vs_exhaustive'): (
            'The frozen mode bindings have disjoint fixed fixtures. Fresh existence cases S2.2.3/11 require zero support; same-framing complete fresh cases require positive support or a missing global endpoint. S2.2.7 requires a complete reversed full-scope saved batch; no complete counterpart permits that prefix. S2.2.8/22 require exactly one native get_edge observation, whereas complete counterparts require no observations, two registry observations, or a get_edge_layers batch. S2.2.20 requires zero support in its absent-layer scope; its complete subset counterpart S2.2.18 requires positive support. Preserving the request scope, framing, supplied evidence, and fault schedule leaves no eligible pair.',
            'runtime/world_model/s2_2_production.py', list(cases)),
        ('S2.10', 'standalone_vs_workflow'): (
            'The only framing links require zero selected members (S2.10.10) versus a directed chain with at least three members (S2.10.13/14). A fixed source fixture cannot satisfy both.',
            'runtime/world_model/s2_audit_cases_7_10.py', ['S2.10.10', 'S2.10.13', 'S2.10.14']),
        ('S2.11', 'standalone_vs_workflow'): (
            'The only framing link requires no path (S2.11.4) versus an exact two-hop path (S2.11.5) for the same ordered endpoints and layer. These native predicates are mutually exclusive.',
            'runtime/world_model/s2_audit_cases_11_13.py', ['S2.11.4', 'S2.11.5']),
        ('S2.11', 'direction_and_representation'): (
            'Approved path facts derive source_to_target for a directed layer and undirected for an undirected layer. Holding the layer and its native representation fixed leaves no second valid direction. The protected missing-direction case S2.11.25 has an ordinary path request and empty supplied context. Every editable ordinary-path counterpart requires supplied edge, route, subgraph, or stale-path evidence, or a different fault schedule; other editable cases change claim/task options. Thus that diagnostic has no eligible counterpart with its request options, supplied context, and fault schedule fixed.',
            'runtime/world_model/s2_11_sampling.py', list(cases)),
        ('S2.12', 'standalone_vs_workflow'): (
            'The only framing link requires outside_layer with global membership (S2.12.2) versus outside_multiplex (S2.12.9). A fixed gene and graph cannot satisfy both membership predicates.',
            'runtime/world_model/s2_audit_cases_11_13.py', ['S2.12.2', 'S2.12.9']),
    }
    reports = []
    for dimension in DIMENSIONS:
        links = {(min(case['case_id'], other), max(case['case_id'], other), item['selector'])
                        for case in cases.values() for item in candidate_links(case) if item['dimension'] == dimension
                        for other in item['counterpart_case_ids']
                        if case['disposition'] == 'editable' or cases[other]['disposition'] == 'editable'}
        links.update((item['case_id'], item['counterpart_case_id'], item['selector'])
                     for item in diagnostics.get('considered_candidate_links', [])
                     if item['family'] == family and item['dimension'] == dimension)
        links = sorted(links)
        evidence = {'case_spec_bundle_id': bundle['bundle_id'], 'approved_candidate_links': [list(link) for link in links]}
        count = counts.get(dimension, 0)
        if count:
            status, reason = 'applicable', 'Native constructors and unchanged predicates realized independently checked pairs.'
            evidence['realized_pairs'] = count
        elif not links:
            status, reason = 'not_applicable', 'No reviewed case selector pair in the retained revision scope supports this dimension.'
        elif (family, dimension) in proofs and (not any(left == right for left, right, _ in links)
                                               or (family, dimension) == ('S2.11', 'direction_and_representation')):
            status = 'not_applicable'
            reason, source, referenced = proofs[family, dimension]
            from pathlib import Path
            import hashlib
            source_path = Path(__file__).resolve().parents[2] / source
            evidence.update(predicate_source=source, predicate_source_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
                            case_requirements={case: cases[case]['binding']['definition']['requirements'] for case in referenced},
                            case_bindings={case: cases[case]['binding']['definition'] for case in referenced})
        else:
            status, reason = 'unresolved', 'Approved selector candidates remain; failed construction or search does not prove inapplicability.'
        reports.append({'family': family, 'dimension': dimension, 'status': status, 'reason': reason, 'evidence': evidence})
    return reports


def _validate_pair(anchor, partner, proposal, bundle, *, check_literal):
    left, right = _meta(anchor), _meta(partner)
    dimension, selector = proposal['dimension'], proposal['selector']
    require(dimension in DIMENSIONS, 'unknown contrast dimension')
    require(left['question_family'] == right['question_family'], 'cross-family pair')
    require(_candidate_link(left['catalog_case_id'], right['catalog_case_id'], dimension, selector, bundle),
            'pair lacks an approved selector-level candidate link')
    require(get_case_spec(bundle, right['catalog_case_id'])['disposition'] == 'editable',
            'new partner must belong to an editable type')
    first, second = request_state(anchor), request_state(partner)
    require(set(first) == set(second), 'request field set changes')
    changed = sorted(key for key in first if encoded(first[key]) != encoded(second[key]))
    allowed = {selector, 'top_k'} if dimension == 'complete_vs_bounded' and selector == 'mode' else {selector}
    require(selector in changed and set(changed) <= allowed, 'more than one request dimension changes: ' + ','.join(changed))
    if selector == 'mode':
        expected = {'complete', 'top_k'} if dimension == 'complete_vs_bounded' else {'complete', 'exists'}
        require({first['mode'], second['mode']} == expected, 'selection modes do not realize the named contrast')
        if 'top_k' in allowed:
            for state in (first, second):
                require(state['top_k'] is None if state['mode'] == 'complete'
                        else type(state['top_k']) is int and state['top_k'] > 0, 'invalid bound coupled to selection mode')
    before_fixture, after_fixture = fixture_state(anchor), fixture_state(partner)
    require(encoded(before_fixture) == encoded(after_fixture), 'source fixture, visible evidence, or transport changes')
    left_user, right_user = (row['messages'][2]['content'] for row in (anchor, partner))
    literal_delta = None
    canonical = bool(left.get('contrastive_request') or right.get('contrastive_request'))
    if check_literal and canonical:
        from .s2_pair_requests_v2 import parse_request
        require(left.get('contrastive_request') and right.get('contrastive_request'),
                'a canonical contrast must bind both endpoints')
        require(get_case_spec(bundle, left['catalog_case_id'])['disposition'] == 'editable',
                'a protected anchor cannot enter the canonical request authoring contract')
        tasks = [parse_request(row) for row in (anchor, partner)]
        changes = _changed_paths(*tasks)
        permitted = {'framing', 'workflow_target'} if selector == 'framing' else allowed
        if selector == 'directions':
            permitted = {'direction'}
        require(bool(changes) and all(path[-1] in permitted for path in changes),
                'canonical task changes an undeclared dimension: ' + ','.join('.'.join(p) for p in changes))
        literal_delta = {'canonical_task_sha256': [fingerprint(task) for task in tasks],
                         'changed_task_paths': [list(path) for path in changes]}
    elif check_literal and selector == 'framing':
        require('\n' in left_user and '\n' in right_user
                and left_user.split('\n', 1)[1] == right_user.split('\n', 1)[1],
                'framing pair changes unrelated request wording')
        literal_delta = {'before': left_user.split('\n', 1)[0], 'after': right_user.split('\n', 1)[0]}
    elif check_literal:
        require(left_user.split('\n', 1)[0] == right_user.split('\n', 1)[0],
                'non-framing pair changes its wrapper')
        literal_delta = _literal_delta(left_user, right_user,
                                       {key: value for key, value in first.items() if key not in allowed}, dimension)
    if check_literal:
        require(left_user != right_user, 'declared contrast is absent from visible request')
    require(model_trace_sha256(anchor) != model_trace_sha256(partner), 'pair members must be distinct model-visible traces')
    labels = [_normalized_evidence(json.loads(row['messages'][1]['content']))[1] for row in (anchor, partner)]
    payload = {'schema_version': VERSION, 'family': left['question_family'],
               'dimension': dimension, 'selector': selector, 'changed_request_fields': changed,
               'case_ids': [left['catalog_case_id'], right['catalog_case_id']],
               'row_ids': [anchor['row_id'], partner['row_id']],
               'model_trace_sha256': [model_trace_sha256(anchor), model_trace_sha256(partner)],
               'source_fixture_sha256': fingerprint(before_fixture),
               'split_units': [left['split_unit'], right['split_unit']], 'literal_request_delta': literal_delta,
               'request_values': [first[selector], second[selector]],
               'supplied_evidence_label_maps': labels,
               'protected_anchor': get_case_spec(bundle, left['catalog_case_id'])['disposition'] == 'protected',
               'wording_indices': {key: left.get(key) for key in ('wrapper_index', 'request_template_index', 'wording_index')}}
    payload['pair_id'] = fingerprint(payload)
    return payload


def _changed_paths(first, second, path=()):
    if encoded(first) == encoded(second):
        return []
    if isinstance(first, dict) and isinstance(second, dict):
        require(set(first) == set(second), 'canonical task field set changes')
        return [changed for key in first for changed in _changed_paths(first[key], second[key], (*path, key))]
    if isinstance(first, list) and isinstance(second, list):
        require(len(first) == len(second), 'canonical task list arity changes')
        return [changed for index, (a, b) in enumerate(zip(first, second))
                for changed in _changed_paths(a, b, (*path, str(index)))]
    return [path]


def validate_semantic_pair(anchor, partner, proposal, bundle):
    """Prove source/task minimality before applying an explicit request contract."""
    return _validate_pair(anchor, partner, proposal, bundle, check_literal=False)


def validate_pair(anchor, partner, proposal, bundle):
    """Recheck final source/task and literal request minimality on retained rows."""
    return _validate_pair(anchor, partner, proposal, bundle, check_literal=True)


def _source_fact(number, anchor, template, context):
    """Recompute facts from native sources using only the anchor coordinates."""
    a, t = anchor['metadata'], template['metadata']
    view, seed = context['view'], context['seed']
    if number == 1:
        from .s2_1_production import CaseFact
        return CaseFact(a['layer_id'], tuple(a['gene_ids']), a['split'], a['split_unit'])
    if number == 2:
        from .s2_2_production import _fact, CASE_BINDINGS
        # The original binding handles representation diagnostics without
        # interpreting an invalid native response as a successful inventory.
        return _fact(view, a['gene_ids'], CASE_BINDINGS[t['catalog_case_id']], seed)
    index = context['index']
    native = index.native_index
    if number == 3:
        from .s2_3_corpus import _fact
        direction = a['direction'] if t['variant'] == 'direction_invalid' else t['direction']
        allowed = (*native.directions(a['layer_id']), 'both') if view.layers[a['layer_id']].directed else ('undirected',)
        require(direction in allowed, 'target requires another native layer representation')
        return _fact(view, native, a['gene_id'], a['layer_id'], direction, seed)
    if number == 4:
        from .s2_4_corpus import _fact
        from .s2_neighbor_layers import NeighborLayersRuntime
        direction = a['direction'] if t['variant'] == 'direction_invalid' else t['direction']
        return _fact(NeighborLayersRuntime(view, index=native), a['gene_id'], a['layer_scope'], direction, seed)
    if number == 5:
        from .s2_5_corpus import _fact
        from .s2_gene_layers import GeneLayersRuntime
        return _fact(GeneLayersRuntime(view), a['gene_id'], a['layer_scope'], seed)
    if number == 6:
        from .s2_6_corpus import _fact
        return _fact(view, a['layer_id'], a['gene_ids'], seed, split='train')
    if number == 7:
        from .s2_7_sampling import fact_from_queries
        queries = [(q['gene_id'], direction) for q, direction in zip(a['queries'], t['directions'])]
        return fact_from_queries(view, native, a['layer_id'], queries, seed, split='train', category=a['category'])
    if number == 8:
        from .s2_8_sampling import fact_from_arguments
        from .s2_8_corpus import DIAGNOSTICS
        direction = a['direction'] if t['variant'] in DIAGNOSTICS else t['direction']
        return fact_from_arguments(view, context['_degree_index'], a['gene_id'], a['layer_scope'],
                                   direction, seed, category=a['category'])
    if number in (9, 10, 11):
        module = importlib.import_module(f'.s2_{number}_sampling', __package__)
        if number == 11:
            from .s2_production_cases_11_13 import prepare_context
            index = prepare_context(context, number)['index']
        args = [view, index, a['layer_id'], a['gene_ids']]
        if number == 10:
            args.append(t['connectivity_kind'])
        return module.fact_from_genes(*args, seed, split='train', category=a['category'])
    if number == 12:
        from .s2_12_sampling import fact_from_gene
        return fact_from_gene(view, index, context['registry'], context['old_view'], a['layer_id'], a['gene_id'], seed)
    from .s2_13_sampling import fact_from_pair
    require(a.get('gene_ids') is not None, 'taxonomy cards have no pair fixture')
    return fact_from_pair(view, index, context['registry'], context['old_view'], a['layer_id'], a['gene_ids'], seed)


def rebuild_partner(anchor, template, context, *, selector=None):
    """Execute an approved target constructor on the anchor's source fixture."""
    a = _meta(anchor)
    template = deepcopy(template)
    t = _meta(template)
    if selector is not None:
        changed = {selector, 'top_k'} if selector == 'mode' else {selector}
        # Target prototypes describe one observed execution, not a restriction
        # on every supported target request. Retain the anchor's unrelated task
        # options; unchanged original validators decide whether they are legal.
        for key in ('mode', 'top_k', 'framing', 'direction', 'directions', 'edge_query', 'query_kind',
                    'request_kind', 'question_kind', 'claim', 'truth_scope', 'truth_layer_ids', 'truth_family',
                    'statement', 'membership_cards', 'require_membership', 'subjects', 'graph_claim',
                    'graph_truth_scope', 'membership_first', 'connectivity_kind', 'hub_policy', 'ranking'):
            if key not in changed and key in a and key in t:
                t[key] = deepcopy(a[key])
        if 'request' in a and 'request' in t:
            selected = {key: deepcopy(value) for key, value in t['request'].items() if key in changed}
            t['request'] = {**deepcopy(a['request']), **selected}
    require(a['question_family'] == t['question_family'], 'partner template belongs to another family')
    number = int(a['question_family'].split('.')[1])
    case_id = t['catalog_case_id']
    fact = _source_fact(number, anchor, template, context)
    require(fact.split == 'train', 'source constructor changes training split')
    ordinal = a.get('wording_index', a.get('request_template_index', 0))
    wrapper = a['wrapper_index']
    view, bank, contract = context['view'], context['bank'], context['contract']
    if number <= 3:
        from . import s2_production_cases_1_3 as producer
        function = {1: producer._edge_row, 2: producer._multiplex_row, 3: producer._neighbor_row}[number]
        # First-three-family constructors couple these two frozen coordinates
        # through a common ordinal. Original production uses 32 train ordinals.
        row = function(case_id, fact, context, ordinal if number == 1 else wrapper)
        producer.validate_row(row, context)
        return row
    if number in (11, 12, 13):
        from . import s2_production_cases_11_13 as producer
        prepared = producer.prepare_context(context, number)
        row = producer._build(prepared, case_id, fact, t['framing'], wrapper, ordinal)
        producer.validate_row(row, context)
        return row
    module = importlib.import_module(f'.s2_{number}_corpus', __package__)
    kwargs = {'registry': context['registry'], 'seed': context['seed']}
    kwargs['index'] = (context['index'].native_index if number in (4, 5, 6, 7)
                       else context['_degree_index'] if number == 8 else context['index'])
    # Bind one frozen wrapper so the requested template coordinate cannot also
    # choose an unrelated wrapper. Restore its authentic bank index afterwards.
    single_bank = {**bank, 'train': {**bank['train'], t['framing']: [bank['train'][t['framing']][wrapper]]}}
    args = [view, fact]
    if number in (4, 5):
        args.extend([t['mode'], t['top_k']])
    args.extend([t['framing'], t['variant'], ordinal, single_bank, contract])
    if number == 8:
        kwargs.update(request_kind=t['request_kind'], threshold=(t['hub_policy'] or {}).get('threshold_percentile', 95))
    elif number == 9:
        kwargs.update({key: t['request'][key] for key in ('mode', 'top_k', 'require_all_in_layer')})
    elif number == 10:
        kwargs.update(question_kind=t['question_kind'], require_all_in_layer=t['request']['require_all_in_layer'],
                      membership_first=t['membership_first'])
    if number in (4, 5) and t.get('repair'):
        repair = importlib.import_module(f'.s2_{number}_case_repairs', __package__)
        row = repair.build_row(view, fact, case_id, single_bank, contract, context['registry'],
                               index=kwargs['index'], seed=context['seed'], variant_index=ordinal)
    elif number == 8 and t.get('repair'):
        from .s2_8_case_repairs import _build_case
        saved_layer = a.get('saved_layer_id', t.get('saved_layer_id'))
        require(saved_layer is not None, 'degree repair requires its explicitly supplied saved layer')
        row = _build_case(view, kwargs['index'], single_bank, contract, context['registry'], fact,
                           case_id, saved_layer, context['seed'])
    elif number == 4 and t['variant'] == 'direction_invalid':
        row = module.build_diagnostic(view, fact, t['framing'], ordinal, single_bank, contract, seed=context['seed'])
    elif t['variant'] in getattr(module, 'DIAGNOSTICS', ()):
        diagnostic_kwargs = {'kind': t['variant'], 'seed': context['seed']}
        if number in (7, 9, 10):
            diagnostic_kwargs['registry'] = context['registry']
        row = module.build_diagnostic(view, fact, t['framing'], ordinal, single_bank, contract, **diagnostic_kwargs)
    else:
        require(not t.get('extension'), 'special extension counterpart requires its dedicated constructor')
        row = module.build_row(*args, **kwargs)
    row['metadata'].update(catalog_case_id=case_id, wrapper_index=wrapper)
    if number in (4, 5, 6):
        from . import s2_production_cases_4_6 as producer
        if number == 6 and len(fact.gene_ids) == 1:
            row['metadata']['gene_id'] = fact.gene_ids[0]
        row = producer._reword(row, context, wrapper, ordinal)
    else:
        from . import s2_production_cases_7_10 as producer
        producer.prepare_context(context, a['question_family'])
        # The base validator must see the wrapper index actually used above.
        row['metadata']['wrapper_index'] = wrapper
        row = producer._reword(row, context, wrapper, ordinal)
    producer.validate_row(row, context)
    return row


def validate_source_row(row, context):
    """Use the same unchanged predicate/source gate as the family's adapter."""
    number = int(row['metadata']['question_family'].split('.')[1])
    if number == 1:
        from .s2_1_production import validate_case_row
        validate_case_row(row, context['view'], contract=context['contract'],
                          registry=context['registry'], index=context['index'].native_index)
    elif number == 4:
        from .s2_production_cases_4_6 import validate_row
        validate_row(row, context)
    else:
        adapter = importlib.import_module(f'.s2_{number}_trace_rollout_v2', __package__)
        adapter._validate_source_row(row, context)


def iter_pairs(anchor_rows, context, bundle, *, templates_by_case, min_pairs=32, diagnostics=None,
               accept_partner=None, deferred_cells=()):
    """Yield source-executed partner proposals, without retaining corpus rows.

    Yield ``(anchor_row_id, original_partner_row, proposal)``. The caller must
    independently adapt/tokenize the partner, then validate_pair on the actual
    retained rows. If provided, ``accept_partner(anchor_id, row, proposal)``
    must return true only after the row passes final adaptation and token gates;
    rejected partners do not count toward the minimum. ``diagnostics`` receives
    attempted/rejected counts, not a
    claim that an unsuccessful search proves semantic inapplicability.
    ``deferred_cells`` may name explicit caller-policy exceptions; these are
    separately reported and never converted to semantic non-applicability.
    """
    require(type(min_pairs) is int and min_pairs > 0, 'positive pair target required')
    diagnostics = {} if diagnostics is None else diagnostics
    counts, rejected, attempts, seen, replayed, failures = Counter(), Counter(), Counter(), set(), set(), {}
    specs = {case['case_id']: case for case in bundle['cases']}
    families = {case['family'] for case in specs.values() if case['case_id'] in templates_by_case}
    retained_families = {case['family'] for case in specs.values()}
    deferred = set()
    for cell in deferred_cells:
        require(isinstance(cell, (list, tuple)) and len(cell) == 2 and all(isinstance(value, str) for value in cell)
                and cell[0] in retained_families and cell[1] in DIMENSIONS,
                'deferred cell must identify a retained family and declared dimension')
        deferred.add(tuple(cell))
    diagnostics['deferred_cells'] = [{'family': family, 'dimension': dimension,
        'status': 'deferred_by_caller_policy'} for family, dimension in sorted(deferred) if family in families]
    templates = {}
    alternate = context.get('_contrastive_templates', {})
    for case, default in templates_by_case.items():
        values = alternate.get(case, default if isinstance(default, list) else [default])
        templates[case] = values if isinstance(values, list) else [values]
    links = {case: _links_with_observed_templates(specs[case], values) for case, values in templates.items()}
    diagnostics['considered_candidate_links'] = [
        {'family': specs[case]['family'], 'case_id': case, 'counterpart_case_id': target,
         'dimension': item['dimension'], 'selector': item['selector']}
        for case, items in links.items() for item in items for target in item['counterpart_case_ids']
        if target in templates and specs[target]['disposition'] == 'editable']
    excluded_cells = {(record['family'], record['dimension']) for family in families
                      for record in applicability_report(bundle, family, diagnostics) if record['status'] == 'not_applicable'}
    skipped_cells = excluded_cells | deferred
    required_cells = {(item['family'], item['dimension']) for item in diagnostics['considered_candidate_links']} - skipped_cells
    # Baseline selector observations are not exhaustive policy domains. Native
    # helpers reexecute approved request alternatives on distinct genuine
    # training fixtures, authoring both endpoints before the general scan.
    for family, dimension, selector in (
            ('S2.3', 'complete_vs_bounded', 'mode'),
            ('S2.5', 'complete_vs_bounded', 'mode'),
            ('S2.7', 'direction_and_representation', 'directions')):
        shared_cell = (family, dimension)
        if family not in families or shared_cell in skipped_cells or counts[shared_cell] >= min_pairs:
            continue
        first_templates = {case: values[0] for case, values in templates.items()}
        if family == 'S2.3':
            from .s2_contrastive_s2_3_v2 import iter_mode_pairs
            pairs = iter_mode_pairs([], context, templates=first_templates, minimum_sources=64)
        elif family == 'S2.5':
            from .s2_contrastive_s2_5_v2 import iter_shared_context_pairs
            pairs = iter_shared_context_pairs([], context, first_templates, minimum_sources=64)
        else:
            from .s2_contrastive_s2_7_v2 import iter_direction_pairs
            pairs = iter_direction_pairs([], context, templates=first_templates, minimum_sources=64)
        for anchor, partner in pairs:
            proposal = {'dimension': dimension, 'selector': selector}
            attempts[shared_cell] += 1
            receipt = validate_semantic_pair(anchor, partner, proposal, bundle)
            validate_source_row(anchor, context)
            validate_source_row(partner, context)
            receipt.update(_anchor_candidate=anchor, _canonical_request_pair=True,
                           native_constructor_reexecuted=True, anchor_source_replayed=True)
            if accept_partner is not None and not accept_partner(anchor['row_id'], partner, receipt):
                rejected[(shared_cell, 'final_candidate_gate_rejected')] += 1
                continue
            counts[shared_cell] += 1
            yield anchor['row_id'], partner, receipt
            if counts[shared_cell] >= min_pairs:
                break
    if 'S2.4' in families:
        missing = {dimension for family, dimension in required_cells
                   if family == 'S2.4' and counts[(family, dimension)] < min_pairs}
        if missing:
            from .s2_contrastive_s2_4_v2 import iter_shared_source_pairs
            for dimension, anchor, partner in iter_shared_source_pairs(context, dimensions=missing, minimum_sources=64):
                cell = ('S2.4', dimension)
                if counts[cell] >= min_pairs:
                    continue
                proposal = {'dimension': dimension, 'selector':
                    {'complete_vs_bounded': 'mode', 'standalone_vs_workflow': 'framing',
                     'direction_and_representation': 'direction'}[dimension]}
                attempts[cell] += 1
                receipt = validate_semantic_pair(anchor, partner, proposal, bundle)
                validate_source_row(anchor, context)
                validate_source_row(partner, context)
                receipt.update(_anchor_candidate=anchor, _canonical_request_pair=True,
                               native_constructor_reexecuted=True, anchor_source_replayed=True)
                if accept_partner is not None and not accept_partner(anchor['row_id'], partner, receipt):
                    rejected[(cell, 'final_candidate_gate_rejected')] += 1
                    continue
                counts[cell] += 1
                yield anchor['row_id'], partner, receipt
                if all(counts[('S2.4', axis)] >= min_pairs for axis in missing):
                    break
    for anchor in anchor_rows:
        if all(counts[cell] >= min_pairs for cell in required_cells):
            break
        meta = _meta(anchor)
        own = specs[meta['catalog_case_id']]
        anchor_state = request_state(anchor)
        proposals = ((item, target, template) for item in links[own['case_id']]
                     for target in item['counterpart_case_ids']
                     if target in templates and specs[target]['disposition'] == 'editable'
                     for template in templates[target])
        for item, target, template in proposals:
            cell = (meta['question_family'], item['dimension'])
            if cell in skipped_cells or counts[cell] >= min_pairs:
                continue
            template_state = request_state(template)
            selector = item['selector']
            if (selector not in anchor_state or selector not in template_state
                    or not _selector_changes(item['dimension'], selector, anchor_state[selector], template_state[selector])):
                continue
            attempts[cell] += 1
            proposal = {'dimension': item['dimension'], 'selector': selector}
            failure_key = fingerprint([fixture_state(anchor), anchor_state, target, selector,
                template_state, template['metadata']['variant'], template['metadata'].get('saved_layer_id'),
                meta.get('request_template_index', meta.get('wording_index'))])
            if failure_key in failures:
                rejected[(cell, failures[failure_key])] += 1
                continue
            try:
                partner = rebuild_partner(anchor, template, context, selector=selector)
                receipt = validate_semantic_pair(anchor, partner, proposal, bundle)
                validate_source_row(partner, context)
                if anchor['row_id'] not in replayed:
                    validate_source_row(anchor, context)
                    replayed.add(anchor['row_id'])
                try:
                    receipt = validate_pair(anchor, partner, proposal, bundle)
                except PairUnavailable:
                    require(own['disposition'] == 'editable',
                            'protected anchor requires an unchanged literal minimal pair')
                    receipt['_anchor_candidate'] = anchor
                    receipt['_canonical_request_pair'] = True
            except (ValueError, StopIteration) as error:
                reason = type(error).__name__ + ': ' + str(error)
                failures[failure_key] = reason
                rejected[(cell, reason)] += 1
                continue
            key = tuple(sorted(receipt['model_trace_sha256']))
            if key in seen:
                continue
            seen.add(key)
            receipt['native_constructor_reexecuted'] = True
            receipt['anchor_source_replayed'] = True
            if accept_partner is not None and not accept_partner(anchor['row_id'], partner, receipt):
                rejected[(cell, 'final_candidate_gate_rejected')] += 1
                continue
            counts[cell] += 1
            yield anchor['row_id'], partner, receipt
    diagnostics.update(schema_version=VERSION, counts=[{'family': family, 'dimension': dimension, 'pairs': count}
        for (family, dimension), count in sorted(counts.items())],
        attempts=[{'family': family, 'dimension': dimension, 'attempts': count}
                  for (family, dimension), count in sorted(attempts.items())],
        rejections=[{'family': cell[0], 'dimension': cell[1], 'reason': reason, 'count': count}
                    for (cell, reason), count in sorted(rejected.items())])
    diagnostics['applicability'] = [record for family in sorted(families)
                                  for record in applicability_report(bundle, family, diagnostics)]
