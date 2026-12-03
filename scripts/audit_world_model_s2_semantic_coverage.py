#!/usr/bin/env python3
"""Measure visible semantic coverage in published S2 corpora.

Pass one --config per family and an explicit --output. Config paths and corpus
paths resolve against the repository root. Only fresh train/validation files
are read; their SHA256 and byte counts must match the published manifest.
Alternatively, --assembly-manifest reads the assembled train/validation files
with their aligned, manifest-pinned row receipts and measures only cohort=fresh.
Protected S2 replay and S0/S1 stage replay never enter assembled fresh coverage.

This analysis measures public request, identity, scope, evidence and execution
coverage. It does not construct examples, validate model behavior, read test
bodies, or reinterpret private sampler coordinates as queried subjects. Existing
native validators establish the literal metadata/request correspondence.

Use a .gz output suffix for deterministic gzip compression. The analysis writes
only the requested report, outside the immutable input corpus directories.
"""
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path
import argparse
import gzip
import hashlib
import json
import re
ROOT = Path(__file__).resolve().parents[1]
ID = re.compile('ENSG[0-9]{11}\\Z')
SUBJECT_FIELDS = {'gene', 'genes', 'gene_id', 'gene_ids', 'input_gene', 'source_gene', 'target_gene', 'source_gene_id', 'target_gene_id', 'subjects', 'endpoints', 'queries', 'query', 'source', 'target'}
GRAPH_OPS = {
    'get_neighbors', 'get_edge', 'get_edge_layers', 'get_multiplex_edge',
    'get_gene_layers', 'get_nodes_by_layer', 'get_degree', 'induce_subgraph',
    'shortest_path', 'get_neighbor_layers',
}
SEMANTIC_OPTIONS = ('question_kind', 'claim', 'truth_scope', 'truth_layer_ids', 'truth_family', 'statement', 'require_membership', 'graph_claim', 'graph_truth_scope', 'subjects', 'layer_family', 'membership_cards')

def js(x):
    return json.dumps(x, sort_keys=True, separators=(',', ':'), ensure_ascii=False)

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def pin(path):
    raw = path.read_bytes()
    return {
        'path': str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        'sha256': sha(raw),
        'bytes': len(raw),
    }

def digest_set(values):
    return sha(('\n'.join(sorted(values)) + '\n').encode())

def canon(value):
    return isinstance(value, str) and bool(ID.fullmatch(value))

def subjects(data):
    out = []
    states = []

    def get(value, label):
        if value is None:
            states.append(label + ':null')
        elif isinstance(value, str):
            out.append(value)
            states.append(label + ':string')
        elif isinstance(value, list):
            states.append(label + (':empty_list' if not value else ':list'))
            for item in value:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, dict):
                    scan(item)
        elif isinstance(value, dict):
            scan(value)
        else:
            states.append(label + ':nonstring')

    def scan(mapping):
        for key, value in mapping.items():
            if key in SUBJECT_FIELDS:
                get(value, key)
    if isinstance(data, dict):
        scan(data)
    if not states:
        states = ['subject_field_omitted']
    return (out, sorted(set(states)))

def request_for(row, harness):
    """Read public query fields under the already checked native wording contract."""
    meta = row['metadata']
    if isinstance(meta.get('request'), dict):
        return (meta['request'], 'validated_metadata.request')
    if meta['question_family'] == 'S2.2':
        if 'input_genes' in meta:
            literal_genes = meta['input_genes']
        else:
            # The native direction diagnostic stores its public pair only in
            # gene_ids. Require both canonical values in the actual user turn;
            # never infer an unmentioned request from sampler coordinates.
            literal_genes = meta.get('gene_ids', [])
            user = row['messages'][2]['content']
            if not literal_genes or not all(
                canon(gene) and re.search(
                    r'(?<![A-Za-z0-9_.-])' + re.escape(gene) + r'(?![A-Za-z0-9_-]|\.[0-9])',
                    user,
                )
                for gene in literal_genes
            ):
                raise ValueError('The S2.2 diagnostic pair is not visible in the user request')
        return ({
            'gene_ids': literal_genes,
            'multiplex_id': harness.get('active_graph', {}).get('multiplex_id'),
            'layer_scope': meta.get('layer_scope'),
            'edge_query': meta.get('edge_query'),
            'mode': meta.get('mode'),
            'top_k': meta.get('top_k'),
        }, 'validated_S2.2_literal_fields')
    if meta['question_family'] == 'S2.5':
        return ({
            'gene': meta.get('input_gene'),
            'multiplex_id': harness.get('active_graph', {}).get('multiplex_id'),
            'layer_scope': meta.get('layer_scope'),
            'mode': meta.get('mode'),
            'top_k': meta.get('top_k'),
        }, 'validated_S2.5_literal_fields')
    family = meta['question_family']
    if family in {'S2.1', 'S2.6', 'S2.7'}:
        # Native diagnostic results echo the literal rejected request. Their
        # top-level layer_id/queries can instead describe a private proposal.
        terminal = row['messages'][-1].get('content', {})
        echoed = terminal.get('result', {}).get('request') if isinstance(terminal, dict) else None
        if isinstance(echoed, dict):
            allowed = {'genes', 'gene_ids', 'multiplex_id', 'layer_id', 'direction', 'directions'}
            if not set(echoed) <= allowed:
                raise ValueError('Unexpected native diagnostic request fields')
            return (echoed, 'validated_native_literal_request_echo')
    if family == 'S2.1':
        user = row['messages'][2]['content']
        pair = meta.get('gene_ids', [])
        if not pair or not all(canon(gene) for gene in pair):
            raise ValueError('S2.1 lacks its validated ordered pair')
        if meta.get('variant', '').startswith('symbol_'):
            _, initial, acquired = records(row)
            literal_pair = []
            for gene in pair:
                literals = {
                    obs.get('arguments', {}).get('gene_symbol')
                    for obs in [*initial, *acquired]
                    if obs.get('operation') == 'lookup_human_gene_symbol'
                    and obs.get('status') == 'resolved'
                    and obs.get('result', obs).get('gene_id') == gene
                }
                literals = {value for value in literals if isinstance(value, str) and literal_present(value, user)}
                if len(literals) != 1:
                    raise ValueError('S2.1 symbol pair lacks an exact visible literal lookup')
                literal_pair.append(next(iter(literals)))
        else:
            if not all(literal_present(gene, user) for gene in pair):
                raise ValueError('S2.1 canonical pair is not visible in the user request')
            literal_pair = pair
        behavior = meta.get('variant', '')
        if behavior in {'any_direction', 'both_directions'}:
            kind = behavior
        elif behavior.startswith('direction_') or behavior == 'directionality':
            kind = 'directionality'
        else:
            layer = next((item for item in harness.get('active_graph', {}).get('layers', [])
                          if item.get('layer_id') == meta.get('layer_id')), None)
            if layer is None or not isinstance(layer.get('directed'), bool):
                raise ValueError('S2.1 visible native representation is unavailable')
            kind = 'directed' if layer['directed'] else 'undirected'
        return ({
            'genes': literal_pair,
            'multiplex_id': harness.get('active_graph', {}).get('multiplex_id'),
            'layer_id': meta.get('layer_id'),
            'query_kind': kind,
            'direction': 'source_to_target' if kind == 'directed' else kind,
        }, 'validated_S2.1_literal_fields_and_visible_identity')
    literal_fields = {
        'S2.3': {'gene': 'input_gene', 'layer_id': 'layer_id', 'direction': 'direction', 'mode': 'mode', 'top_k': 'top_k'},
        'S2.4': {'gene': 'input_gene', 'layer_scope': 'layer_scope', 'direction': 'direction', 'mode': 'mode', 'top_k': 'top_k', 'ranking': 'ranking'},
        'S2.6': {'genes': 'input_genes', 'layer_id': 'layer_id'},
        'S2.7': {'genes': 'input_genes', 'layer_id': 'layer_id', 'directions': 'directions'},
    }
    if family in literal_fields:
        request = {key: meta[value] for key, value in literal_fields[family].items() if value in meta}
        request['multiplex_id'] = harness.get('active_graph', {}).get('multiplex_id')
        return (request, 'validated_' + family + '_literal_fields')
    return ({}, 'unavailable_no_private_metadata_fallback')

def literal_present(value, user):
    """Match a literal token without accepting versioned or longer identifiers."""
    return bool(re.search(
        r'(?<![A-Za-z0-9_.-])' + re.escape(value) + r'(?![A-Za-z0-9_-]|\.[0-9])', user,
    ))

def vocabulary_only(meta):
    return meta.get('question_kind') in {'family_card', 'family_support', 'vocabulary', 'vocabulary_card', 'vocabulary_support'} or meta.get('variant') == 'vocabulary_card'

def records(row):
    harness = json.loads(row['messages'][1]['content'])
    initial = harness.get('observations', [])
    acquired = []
    pending = None
    for message in row['messages'][3:]:
        if 'tool_call' in message:
            pending = message['tool_call']
        elif message.get('role') == 'tool' and pending:
            acquired.append({'operation': pending['name'], 'arguments': pending['arguments'], **message['content']})
            pending = None
    return (harness, initial, acquired)

def aliases(observations, ensembl_release):
    """Resolve exact literal aliases only from explicit unique current records."""
    candidates = defaultdict(set)
    for obs in observations:
        if not obs.get('operation', '').startswith('lookup_human_') or obs.get('status') != 'resolved':
            continue
        provenance = obs.get('provenance', {}).get('registry', [])
        if not provenance or not all((str(p.get('release')) == str(ensembl_release) and p.get('registry') == 'ensembl' for p in provenance)):
            continue
        result = obs.get('result', obs)
        gene = result.get('gene_id')
        if not canon(gene):
            continue
        a = obs.get('arguments', {})
        for key in ('gene_symbol', 'gene_id'):
            if isinstance(a.get(key), str):
                candidates[a[key]].add(gene)
    return ({literal: next(iter(ids)) for literal, ids in candidates.items() if len(ids) == 1}, sum((len(v) > 1 for v in candidates.values())))

def resolve(tokens, mapping):
    direct = {token for token in tokens if canon(token)}
    resolved = {mapping[token] for token in tokens if token in mapping and (not canon(token))}
    unresolved = {token for token in tokens if not canon(token) and token not in mapping}
    return (direct, resolved, unresolved)

def scope(data):
    if not isinstance(data, dict):
        return {}
    result = {k: data[k] for k in ('multiplex_id', 'layer_id', 'layer_scope', 'layer_ids', 'layer_family', 'graph_truth_scope', 'truth_scope', 'truth_layer_ids', 'truth_family') if k in data}
    return result

def norm_scope(data):
    out = scope(data)
    if 'layer_id' in out:
        out['layer_scope'] = {'kind': 'layers', 'layer_ids': [out.pop('layer_id')], 'layer_family': None}
    return out

def direction(data):
    return {k: data[k] for k in ('direction', 'directions') if isinstance(data, dict) and k in data}

def card_count(value):
    if isinstance(value, list):
        return len(value)
    if isinstance(value, dict):
        if isinstance(value.get('layer_indices'), list):
            return len(value['layer_indices'])
        if 'layer_index_ranges' in value:
            ranges = value['layer_index_ranges']
            if isinstance(ranges, list) and all(
                isinstance(pair, list) and len(pair) == 2
                and all(isinstance(i, int) for i in pair) and pair[0] <= pair[1]
                for pair in ranges
            ):
                return sum(last - first + 1 for first, last in ranges)
            return None
        if isinstance(value.get('layer_count'), int):
            return value['layer_count'] - len(value.get('except_layer_ids', [])) - len(value.get('except_layer_indices', []))
    return None

def size_bin(n):
    if n is None:
        return 'unknown_or_encoded'
    for upper in (0, 1, 2, 4, 8, 16, 32, 64, 128, 512, 2048):
        if n <= upper:
            return str(n) if upper <= 2 else f'<= {upper}'
    return '> 2048'

def observation_state(obs, active, requested, initial_subjects):
    op = obs.get('operation')
    args = obs.get('arguments', {})
    result = obs.get('result', obs)
    summary = {'operation': op, 'status': obs.get('status')}
    for key in ('error_code', 'issue_code'):
        if key in obs:
            summary[key] = obs[key]
        elif isinstance(result, dict) and key in result:
            summary[key] = result[key]
    text = obs.get('message', '')
    match = re.search('retries_remaining=([0-9]+)', text)
    if match:
        summary['retries_remaining'] = int(match.group(1))
    if op in GRAPH_OPS:
        summary['current_multiplex'] = args.get('multiplex_id') == active.get('multiplex_id')
        ps = obs.get('provenance', {}).get('graph', [])
        summary['graph_versions'] = 'none' if not ps else 'current' if all((p.get('graph_version') == active.get('graph_version') for p in ps)) else 'noncurrent_or_mixed'
        summary['same_literal_scope'] = norm_scope(args) == norm_scope(requested)
        ids = {t for t in subjects(args)[0] if canon(t)}
        if not initial_subjects:
            summary['requested_subject_relation'] = 'unresolved_or_no_requested_subject'
        elif ids == initial_subjects:
            summary['requested_subject_relation'] = 'exact'
        elif ids > initial_subjects:
            summary['requested_subject_relation'] = 'proper_superset'
        elif ids < initial_subjects:
            summary['requested_subject_relation'] = 'proper_subset'
        elif ids & initial_subjects:
            summary['requested_subject_relation'] = 'overlap'
        else:
            summary['requested_subject_relation'] = 'disjoint'
        summary['argument_subject_count_bin'] = size_bin(len(ids))
    if direction(args):
        summary['directions'] = direction(args)
    if isinstance(result, dict):
        collection = result.get('collection')
        if isinstance(collection, dict):
            summary['collection'] = {k: collection[k] for k in ('mode', 'complete') if k in collection}
            summary['collection'].update(
                total_known=collection.get('total_count') is not None,
                next_cursor_present=bool(collection.get('next_cursor')),
                returned_count_bin=size_bin(collection.get('returned_count')),
            )
        if isinstance(result.get('coverage'), dict):
            cov = result['coverage']
            summary['coverage'] = {'operation': cov.get('operation')}
            for key in ('requested_gene_ids', 'checked_gene_ids', 'unchecked_gene_ids', 'requested_layer_ids', 'checked_layer_ids', 'unchecked_layer_ids'):
                if key in cov:
                    summary['coverage'][key + '_count_bin'] = size_bin(card_count(cov[key]))
        for key in ('present', 'edge_exists', 'exists', 'claim_supported', 'statement_true'):
            if key in result and isinstance(result[key], (bool, type(None))):
                summary[key] = result[key]
        if isinstance(result.get('membership'), dict):
            summary['membership'] = result['membership']
        for key in ('layer_gene_ids', 'not_in_layer_gene_ids', 'missing_gene_ids', 'neighbors', 'edges', 'layer_ids', 'supporting_layer_ids', 'candidate_gene_ids'):
            if key in result:
                summary[key + '_count_bin'] = size_bin(card_count(result[key]))
    return summary

def exec_branch(row, acquired, active):
    sequence = []
    for obs in acquired:
        args = obs.get('arguments', {})
        result = obs.get('result', obs)
        step = {'operation': obs.get('operation'), 'status': obs.get('status')}
        if obs.get('operation') in GRAPH_OPS:
            step.update(
                current_multiplex=args.get('multiplex_id') == active.get('multiplex_id'),
                cursor_present=bool(args.get('cursor')),
            )
        for key in ('error_code', 'issue_code'):
            if key in obs:
                step[key] = obs[key]
            elif isinstance(result, dict) and key in result:
                step[key] = result[key]
        match = re.search('retries_remaining=([0-9]+)', obs.get('message', ''))
        if match:
            step['retries_remaining'] = int(match.group(1))
        if isinstance(result, dict) and isinstance(result.get('collection'), dict):
            c = result['collection']
            step['collection'] = {k: c[k] for k in ('mode', 'complete') if k in c}
            step['collection']['next_cursor_present'] = bool(c.get('next_cursor'))
        sequence.append(step)
    final = row['messages'][-1].get('content', {})
    result = final.get('result', {}) if isinstance(final, dict) else {}
    terminal = {k: final.get(k) for k in ('status', 'continuation_decision')} if isinstance(final, dict) else {}
    if isinstance(result, dict):
        for key in ('issue_code', 'failed_tool', 'error_code', 'present', 'edge_exists', 'claim_supported', 'statement_true', 'single_component'):
            if key in result:
                terminal[key] = result[key]
    return {'calls': sequence, 'terminal': terminal}

def outcome_profile(row):
    final = row['messages'][-1].get('content', {})
    result = final.get('result', {}) if isinstance(final, dict) else {}
    out = {'status': final.get('status'), 'continuation_decision': final.get('continuation_decision')}
    if not isinstance(result, dict):
        return out
    for key in ('issue_code', 'failed_tool', 'error_code', 'present', 'edge_exists', 'exists', 'single_component', 'path_found', 'claim_supported', 'statement_true'):
        if key in result:
            out[key] = result[key]
    for key in ('hop_count', 'component_count', 'degree', 'supporting_layer_count'):
        if key in result:
            out[key + '_bin'] = size_bin(result[key])
    for key in ('missing_gene_ids', 'not_in_layer_gene_ids', 'layer_gene_ids'):
        if key in result:
            out[key + '_count_bin'] = size_bin(card_count(result[key]))
    cards = []
    for card in result.get('claim_cards', []):
        cards.append({key: card[key] for key in ('claim_vocabulary', 'claim', 'claim_supported', 'statement_true', 'supported_claims', 'unsupported_claims') if key in card})
    if cards:
        out['claim_cards'] = cards
    return out

class Metrics:

    def __init__(self, ensembl_release):
        self.ensembl_release = ensembl_release
        self.rows = 0
        self.sets = defaultdict(set)
        self.counts = defaultdict(Counter)
        self.n = Counter()
        self.examples = defaultdict(list)

    def add(self, row):
        self.rows += 1
        meta = row['metadata']
        harness, initial, acquired = records(row)
        active = harness.get('active_graph', {})
        requested, method = request_for(row, harness)
        vocab = vocabulary_only(meta)
        tokens, field_state = subjects(requested)
        public_card_subjects = meta.get('subjects', []) if meta.get('question_family') == 'S2.13' else []
        if public_card_subjects:
            more, extra_states = subjects({'subjects': public_card_subjects})
            tokens.extend(more)
            field_state = sorted(set(field_state + extra_states))
        mapping, conflicts = aliases([*initial, *acquired], self.ensembl_release)
        initial_map, _ = aliases(initial, self.ensembl_release)
        direct, resolved, unresolved = resolve(tokens, mapping)
        d0, a0, _ = resolve(tokens, initial_map)
        request_ids = direct | resolved
        initial_ids = d0 | a0
        current_calls = []
        other_calls = []
        for obs in acquired:
            if obs.get('operation') not in GRAPH_OPS:
                continue
            values = {v for v in subjects(obs.get('arguments', {}))[0] if canon(v)}
            (current_calls if obs.get('arguments', {}).get('multiplex_id') == active.get('multiplex_id') else other_calls).append(values)
        call_ids = set().union(*current_calls) if current_calls else set()
        private = {v for v in subjects({k: meta[k] for k in ('gene_id', 'gene_ids', 'queries') if k in meta})[0] if canon(v)}
        if vocab:
            tokens = []
            direct = set()
            resolved = set()
            unresolved = set()
            request_ids = set()
            call_ids = set()
            initial_ids = set()
        visible = request_ids | call_ids
        self.sets['literal_request_values'].add(js(requested))
        semantic = {
            'request': requested,
            'framing': meta.get('framing'),
            **{key: meta[key] for key in SEMANTIC_OPTIONS if key in meta},
        }
        self.sets['visible_request_semantics'].add(js(semantic))
        self.sets['user_wording'].add(row['messages'][2]['content'])
        self.sets['wording_index_pairs'].add(js([meta.get('wrapper_index'), meta.get('request_template_index')]))
        self.sets['source_coordinate_units'].add(meta.get('source_unit', meta.get('split_unit', '')))
        self.sets['private_coordinate_subjects'].update(private)
        self.sets['private_coordinate_subjects_not_visible'].update(private - visible)
        self.sets['literal_canonical_subjects'].update(direct)
        self.sets['canonical_subjects_from_visible_registry'].update(resolved)
        self.sets['canonical_literal_request_subjects'].update(request_ids)
        self.sets['current_graph_call_subjects'].update(call_ids)
        self.sets['canonical_requested_subjects'].update(visible)
        self.sets['unresolved_literal_subjects'].update(unresolved)
        self.sets['literal_subject_tokens'].update(tokens)
        self.counts['request_field_states'][js(field_state)] += 1
        self.counts['request_extraction_methods'][method] += 1
        self.counts['scope_selectors'][js(scope(requested))] += 1
        self.counts['public_card_subject_scope_sequences'][js([scope(item) for item in public_card_subjects if isinstance(item, dict)])] += 1
        self.counts['requested_directions'][js(direction(requested))] += 1
        self.counts['requested_edge_query_predicates'][js(requested.get('edge_query', 'not_applicable'))] += 1
        self.counts['connectivity_kinds'][js(requested.get('connectivity_kind', 'not_applicable'))] += 1
        self.counts['initial_evidence_states'][js([observation_state(obs, active, requested, initial_ids) for obs in initial])] += 1
        self.counts['execution_branches'][js(exec_branch(row, acquired, active))] += 1
        self.counts['terminal_outcome_states'][js(outcome_profile(row))] += 1
        path_states = []
        for obs in [*initial, *acquired]:
            if obs.get('operation') != 'shortest_path':
                continue
            r = obs.get('result', obs)
            path_states.append({
                'status': obs.get('status'),
                'path_found': r.get('path_found'),
                'hop_count_bin': size_bin(r.get('hop_count')),
                'direction': r.get('direction'),
                'missing_count_bin': size_bin(card_count(r.get('missing_gene_ids'))),
                'outside_layer_count_bin': size_bin(card_count(r.get('not_in_layer_gene_ids'))),
            })
        self.counts['path_evidence_states'][js(path_states)] += 1
        transport = []
        for obs in [*initial, *acquired]:
            if obs.get('operation') not in GRAPH_OPS:
                continue
            state = observation_state(obs, active, requested, initial_ids)
            transport.append({key: state[key] for key in ('operation', 'status', 'error_code', 'issue_code', 'retries_remaining', 'collection') if key in state})
            transport[-1]['argument_mode'] = obs.get('arguments', {}).get('mode', 'not_applicable')
            transport[-1]['argument_cursor_present'] = bool(obs.get('arguments', {}).get('cursor'))
        self.counts['observed_transport_states'][js(transport)] += 1
        self.counts['literal_request_subject_count_bins'][size_bin(len(set(tokens)))] += 1
        self.counts['canonical_requested_subject_count_bins'][size_bin(len(visible))] += 1
        self.counts['source_domains'][str(meta.get('source_domain'))] += 1
        self.counts['source_representations'][str(meta.get('source_representation'))] += 1
        self.counts['question_kinds'][str(meta.get('question_kind'))] += 1
        self.counts['framing'][str(meta.get('framing'))] += 1
        self.counts['declared_variants'][str(meta.get('variant'))] += 1
        self.counts['visible_call_counts'][str(len(acquired))] += 1
        for obs in acquired:
            if obs.get('operation') in GRAPH_OPS:
                self.counts['graph_call_directions'][js(direction(obs.get('arguments', {})))] += 1
        if not tokens:
            self.n['rows_with_no_literal_subjects'] += 1
        if not visible:
            self.n['rows_with_no_canonical_visible_subjects'] += 1
        if vocab:
            self.n['vocabulary_only_rows'] += 1
        if unresolved:
            self.n['rows_with_unresolved_literal_subjects'] += 1
        if resolved:
            self.n['rows_with_visible_unique_registry_resolution'] += 1
        if conflicts:
            self.n['rows_with_conflicting_visible_registry_maps'] += 1
        if current_calls:
            self.n['rows_with_current_multiplex_graph_calls'] += 1
        if other_calls:
            self.n['rows_with_noncurrent_multiplex_graph_calls'] += 1
        if private - visible:
            self.n['rows_with_private_coordinate_subjects_not_visible'] += 1
            if len(self.examples['private_coordinate_mismatch']) < 3:
                self.examples['private_coordinate_mismatch'].append({
                    'row_id': row['row_id'],
                    'literal_request': requested,
                    'visible_canonical_subjects': sorted(visible),
                    'private_coordinate_subjects': sorted(private),
                })
        if not visible and private:
            self.n['rows_with_private_subjects_but_no_visible_canonical_subjects'] += 1
        if not tokens and private:
            self.n['rows_with_private_subjects_but_no_literal_subjects'] += 1

    def export(self, published=None):
        result = {
            'rows': self.rows,
            'distinct_counts': {key: len(value) for key, value in self.sets.items()},
            'subject_set_sha256': {key: digest_set(value) for key, value in self.sets.items() if 'subjects' in key},
            'row_flags': dict(self.n),
            'state_counts': {},
            'examples': dict(self.examples),
        }
        structured = {'scope_selectors', 'requested_directions', 'requested_edge_query_predicates', 'connectivity_kinds', 'request_field_states', 'initial_evidence_states', 'execution_branches', 'observed_transport_states', 'graph_call_directions', 'public_card_subject_scope_sequences', 'terminal_outcome_states', 'path_evidence_states'}
        for key, value in self.counts.items():
            result['distinct_counts'][key] = len(value)
            entries = [{'state': json.loads(k) if key in structured else k, 'rows': n} for k, n in sorted(value.items())]
            selected = entries if len(entries) <= 16 else sorted(entries, key=lambda item: (-item['rows'], js(item['state'])))[:8]
            compact = []
            for entry in selected:
                raw_state = js(entry['state'])
                if len(raw_state.encode()) <= 1500:
                    compact.append({**entry, 'state_value_complete': True})
                else:
                    compact.append({
                        'state_sha256': sha(raw_state.encode()),
                        'state_json_bytes': len(raw_state.encode()),
                        'state_preview': raw_state[:400],
                        'state_value_complete': False,
                        'rows': entry['rows'],
                    })
            result['state_counts'][key] = {
                'distinct_states': len(value),
                'frequency_total': sum(value.values()),
                'full_frequency_sha256': sha(js(entries).encode()),
                'complete_distribution_included': len(entries) <= 16 and all((e['state_value_complete'] for e in compact)),
                'complete_frequency_counts_included': len(entries) <= 16,
                'values': compact,
            }
        result['actual_visible_literal_request_count'] = len(self.sets['visible_request_semantics'])
        result['distinct_counts']['nonempty_literal_scope_selectors'] = sum((any((v not in (None, [], {}) for v in json.loads(k).values())) for k in self.counts['scope_selectors']))
        if published is not None:
            result['published_coordinate_based_summary_separate_from_visible_coverage'] = published
        return result

def checked_json(reference):
    """Check a manifest/config reference without opening any corpus body."""
    path = (ROOT / reference['path']).resolve()
    actual = pin(path)
    if any(actual[key] != reference[key] for key in ('sha256', 'bytes') if key in reference):
        raise ValueError('Pinned JSON input changed: ' + str(path))
    return path, json.loads(path.read_text()), actual

def audit_assembly(manifest_path, result):
    """Recompute selected fresh coverage using byte-aligned immutable receipts."""
    manifest_path = (ROOT / manifest_path).resolve()
    manifest_pin = pin(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('schema_version') != 'mentor-rl-s2-source-production-v1':
        raise ValueError('Expected a source-production assembly manifest')
    config_path, config, config_pin = checked_json(manifest['config'])
    root = manifest_path.parent
    if (ROOT / config['output']).resolve() != root:
        raise ValueError('Assembly config output and manifest directory differ')
    input_paths = {manifest_path, config_path}
    roots = [root]
    stable_pins = [(manifest_path, manifest_pin), (config_path, config_pin)]
    manifest_inputs = {entry['path']: entry for entry in manifest['input_pins']}
    family_configs, family_manifests, expected_sources = {}, {}, {}
    for entry in config['families']:
        for kind in ('config', 'manifest'):
            declared = entry[kind]
            pinned = manifest_inputs.get(declared['path'])
            if pinned is None or any(pinned[key] != declared[key] for key in ('sha256', 'bytes') if key in declared):
                raise ValueError('Family reference is not pinned by the assembly manifest')
        path, candidate, candidate_pin = checked_json(entry['config'])
        family_path, family_manifest, family_pin = checked_json(entry['manifest'])
        family = candidate['family']
        # Some native family manifests predate the optional family label; the
        # hash-pinned config and per-split case inventory still identify them.
        if family in family_configs or family_manifest.get('family', family) != family:
            raise ValueError('Duplicate or inconsistent assembly family')
        if any(not case.startswith(family + '.') for split in ('train', 'validation')
               for case in family_manifest['splits'][split]['cases']):
            raise ValueError('Family manifest case inventory names a different family')
        if not isinstance(candidate.get('ensembl_release'), (str, int)):
            raise ValueError('Family config must declare its Ensembl release')
        if any(candidate_pin[key] != family_manifest['config'][key] for key in ('sha256', 'bytes')):
            raise ValueError('Family config differs from its published manifest')
        if (ROOT / candidate['output']).resolve() != family_path.parent:
            raise ValueError('Family config output differs from its manifest directory')
        family_configs[family], family_manifests[family] = candidate, family_manifest
        input_paths.update((path, family_path))
        roots.append(family_path.parent)
        stable_pins.extend(((path, candidate_pin), (family_path, family_pin)))
        result['families'][family] = {
            'candidate_id': family_manifest['candidate_id'],
            'build_id': family_manifest['build_id'],
            'input_config': candidate_pin,
            'input_manifest': family_pin,
            'ensembl_release': str(candidate['ensembl_release']),
            'measurement_population': 'assembled_selected_fresh_rows_only',
            'splits': {},
        }
        for split in ('train', 'validation'):
            name = entry.get('exports', {}).get('fresh_' + split, split + '.jsonl')
            if Path(name).name != name:
                raise ValueError('Fresh source filename escapes its corpus directory')
            source = family_path.parent / name
            source_name = str(source.relative_to(ROOT))
            source_pin = family_manifest['files'][name]
            if source_name not in manifest_inputs or any(
                manifest_inputs[source_name][key] != source_pin[key] for key in ('sha256', 'bytes')
            ):
                raise ValueError('Fresh source file pin differs between assembly and family manifests')
            expected_sources[family, split] = source_name
    result['scope'].update({
        'families': list(family_configs),
        'input_mode': 'assembly_manifest',
        'fresh_files_only': False,
        'fresh_rows_only': True,
        'required_receipt_cohort': 'fresh',
        'selection_applied_before_measurement': True,
        'protected_and_stage_replay_rows_excluded': True,
    })
    result['input_assembly'] = {
        'manifest': manifest_pin, 'config': config_pin, 'build_id': manifest['build_id'],
        'production_id': manifest['production_id'], 'splits': {},
    }
    result['method_definitions']['assembled_population'] = (
        'Read only assembled train/validation JSONL and byte-aligned row receipts. Check both complete '
        'file hashes/byte counts/row counts against the assembly manifest, and each receipt row_id and '
        'raw_sha256 against its row. Include only receipt cohort=fresh with source_stage S2, matching '
        'family and a fresh source path pinned identically by the assembly and family manifests. '
        'Recompute every metric after selection; do not inherit full-candidate cardinalities. Source '
        'line numbers are recorded provenance, not independently rejoined to original source bodies. '
        'Receipt model_trace_sha256 is retained by the pinned ledger; this coverage pass does not '
        'recompute trace canonicalization or production tokenization.'
    )
    for split in ('train', 'validation'):
        path = root / (split + '.jsonl')
        receipts_path = root / (split + '_row_receipts.jsonl')
        input_paths.update((path, receipts_path))
        digests = [hashlib.sha256(), hashlib.sha256()]
        sizes, rows = [0, 0], 0
        cohorts = Counter()
        cases = {family: defaultdict(lambda release=candidate['ensembl_release']: Metrics(release))
                 for family, candidate in family_configs.items()}
        totals = {family: Metrics(candidate['ensembl_release']) for family, candidate in family_configs.items()}
        with path.open('rb') as stream, receipts_path.open('rb') as receipts:
            for raw, receipt_raw in zip_longest(stream, receipts):
                if raw is None or receipt_raw is None:
                    raise ValueError('Assembly rows and receipts have different lengths')
                for index, content in enumerate((raw, receipt_raw)):
                    digests[index].update(content)
                    sizes[index] += len(content)
                rows += 1
                row, receipt = json.loads(raw), json.loads(receipt_raw)
                if receipt['row_id'] != row['row_id'] or receipt['raw_sha256'] != sha(raw):
                    raise ValueError('Assembly row receipt does not match its aligned row')
                cohort = receipt['cohort']
                if cohort not in {'fresh', 'protected', 'stage_replay'}:
                    raise ValueError('Unknown assembly receipt cohort')
                cohorts[cohort] += 1
                if cohort != 'fresh':
                    continue
                meta = row['metadata']
                family = meta['question_family']
                if meta.get('source_stage', 'S2') != 'S2' or family not in family_configs:
                    raise ValueError('A fresh receipt contains a non-S2 or undeclared family row')
                if meta['split'] != split or receipt['source_file'] != expected_sources[family, split]:
                    raise ValueError('A fresh receipt names a different split or source file')
                if type(receipt['source_line']) is not int or receipt['source_line'] < 1:
                    raise ValueError('A fresh receipt lacks a source line number')
                case = meta['catalog_case_id']
                if case not in family_manifests[family]['splits'][split]['cases']:
                    raise ValueError('A fresh row has an undeclared family case')
                cases[family][case].add(row)
                totals[family].add(row)
                if rows % 10000 == 0:
                    print('covered selected fresh', split, rows, 'assembled rows', flush=True)
        checked_files = {}
        for index, item in enumerate((path, receipts_path)):
            actual = {'sha256': digests[index].hexdigest(), 'bytes': sizes[index], 'row_count': rows}
            expected = manifest['files'][item.name]
            if any(actual[key] != expected[key] for key in actual):
                raise ValueError('Assembled input file bytes/count changed: ' + str(item))
            checked_files[item.name] = {'path': str(item.relative_to(ROOT)), **actual}
        if rows != manifest['splits'][split]['rows']:
            raise ValueError('Assembled split row count differs from its manifest')
        if split == 'validation' and cohorts.get('fresh', 0) != rows:
            raise ValueError('Expected assembled validation to contain only fresh rows')
        result['input_assembly']['splits'][split] = {
            'input_file': checked_files[path.name], 'row_receipts': checked_files[receipts_path.name],
            'rows_by_receipt_cohort': dict(sorted(cohorts.items())),
            'measured_fresh_rows': sum(metric.rows for metric in totals.values()),
        }
        for family in family_configs:
            expected_cases = set(family_manifests[family]['splits'][split]['cases'])
            if set(cases[family]) != expected_cases:
                raise ValueError('Selected fresh rows lost native case coverage: ' + family + '/' + split)
            result['families'][family]['splits'][split] = {
                'input_file': checked_files[path.name], 'row_receipts': checked_files[receipts_path.name],
                'fresh_source_file': manifest_inputs[expected_sources[family, split]],
                'totals': totals[family].export(),
                'cases': {case: metric.export() for case, metric in sorted(
                    cases[family].items(), key=lambda item: int(item[0].split('.')[-1]))},
            }
            print('covered selected fresh', family, split, totals[family].rows, flush=True)
    for path, expected in stable_pins:
        if pin(path) != expected:
            raise ValueError('JSON input changed during assembled coverage analysis: ' + str(path))
    return input_paths, roots

def main(config_paths, output, assembly_manifest=None):
    configs = []
    seen_families = set()
    input_paths = {Path(__file__).resolve()}
    corpus_roots = []
    for path in config_paths:
        path = (path if path.is_absolute() else ROOT / path).resolve()
        config = json.loads(path.read_text())
        if config['family'] in seen_families:
            raise ValueError('Pass only one candidate config per family in a report')
        if not isinstance(config['ensembl_release'], (str, int)):
            raise ValueError('Config must declare its Ensembl release')
        seen_families.add(config['family'])
        configs.append((path, config))
        input_paths.add(path)
    output = output.resolve()
    result = {
        'schema_version': 'mentor-rl-visible-semantic-coverage-evidence-v1',
        'generator_script': pin(Path(__file__).resolve()),
        'scope': {
            'families': [config['family'] for _, config in configs],
            'splits': ['train', 'validation'],
            'fresh_files_only': True,
            'test_bodies_read': False,
            'production_ready_assessed': False,
        },
        'method_definitions': {
            'literal_requests': (
                'Distinct structured native-validated metadata.request values. S2.2/S2.5 expose literal '
                'inputs, scope, predicate, mode and bound separately, so reconstruct those fields. '
                'S2.2 direction-diagnostic IDs must also occur verbatim in the actual user request. '
                'S2.1/3/4/6/7 use validated literal input/control fields. S2.1 symbol tokens require '
                'exact visible lookup arguments in the user turn; canonicalization still requires '
                'configured-release registry evidence. Native diagnostic request echoes take priority '
                'over private original S2.1/6/7 proposal scopes and genes. '
                'User prose is counted separately.'
            ),
            'visible_request_semantics': (
                'Literal request plus validated framing, question kind, claim, truth scope/statement, '
                'requested membership cards and public card-subject options; constructor result labels are '
                'excluded. actual_visible_literal_request_count equals this count; literal_request_values '
                'counts only native query arguments.'
            ),
            'canonical_identifier': 'Exact ENSG followed by11digits; no current-release membership is inferred from syntax.',
            'canonical_requested_subjects': (
                'Union of canonical literal request subjects (including explicitly requested S2.13 '
                'card-subject lists), canonical IDs established for exact literal aliases by visible unique'
                ' successful configured-release Ensembl registry records, and explicit canonical subjects '
                'of actual current-multiplex graph calls. Saved-neighbor/edge result IDs and private '
                'constructor genes are excluded.'
            ),
            'alias_resolution': (
                'Require status resolved, nonempty Ensembl registry provenance all at the configured '
                'release, exact lookup argument matching the literal, and one explicit canonical '
                'result.gene_id. Flat and result-wrapped registry wires are supported; candidates, '
                'ambiguous statuses, suffix stripping and inferred alias matches are never used. Counts use'
                ' evidence visible by the terminal turn, not a prefix-policy claim.'
            ),
            'scope_selectors': (
                'Distinct literal multiplex/layer/family selectors. Catalog references are retained as '
                'visible references; equivalent selectors are not merged or expanded into a population '
                'census.'
            ),
            'directions': (
                'Count explicit literal direction/directions selectors and actual graph-call selectors '
                'separately. Connectivity kind is a separate field; no native direction is inferred from a '
                'symmetric stored network. Multiplex edge-query predicates are counted separately.'
            ),
            'evidence_states': (
                'Ordered saved-harness observation summaries by operation/status, current '
                'multiplex/version, exact normalized literal-scope match, relation to initially resolvable '
                'request subjects, visible collection/coverage state and size bins. Evidence IDs, gene '
                'values and weights do not create extra evidence-state variants.'
            ),
            'terminal_outcome_states': (
                'Identifier-free terminal profiles count availability, scoped positives/negatives, '
                'component/degree/path size bins, and exact closed-vocabulary claim permissions/verdicts; '
                'path_evidence_states separately retain observed path_found and hop bins. These add outcome'
                ' coverage without conflating it with tool control flow.'
            ),
            'execution_branches': (
                'Ordered actual tool names/statuses, current-multiplex flag, cursor/collection states, '
                'explicit error/retry allowance, and terminal status/decision/issue. Does not assert policy'
                ' use beyond independently verified saved traces.'
            ),
            'source_coordinates': (
                'Published source_unit sets, constructor gene sets and published semantic_units labels are '
                'reported separately as proposal coordinates; they are not relabeled visible semantic '
                'subjects.'
            ),
            'wording': (
                'Distinct literal user strings and exact frozen wrapper/request-template index pairs are '
                'separate from literal request and source coverage.'
            ),
            'vocabulary_only': (
                'family_card/family_support/vocabulary variants are non-source tasks with zero canonical '
                'requested subjects even if private sampling metadata carries genes.'
            ),
        },
        'limits': [
            (
                'Counts describe only published fresh examples, not coverage of every eligible gene, '
                'subset, scope, topology or execution condition.'
            ),
            (
                'Structured fields are trusted only as native-validated literal/task values; this pass does'
                ' not parse arbitrary free-form prose or rerun source/prefix adjudication.'
            ),
            (
                'Alias canonicalization is conservative: only explicit successful unique current registry '
                'evidence is used; unresolved names and versioned IDs without such evidence remain '
                'unresolved.'
            ),
            (
                'Current-multiplex graph-call subjects include attempted failed calls and legitimate '
                'acquisition helpers; they are reported separately from literal-request subjects and do not'
                ' imply established source facts.'
            ),
            (
                'No canonical subjects are taken from unqueried neighbor/result sets, ambiguous candidate '
                'sets, private source metadata, or biological claim labels.'
            ),
            (
                'Evidence-state cardinalities use size bins and summarized observable states, so they are '
                'lower bounds on detailed semantic variations; no equivalence theorem or evaluator '
                'representativeness is claimed.'
            ),
            (
                'Literal scope signatures retain native references; catalog expansion, source distribution '
                'comparisons and full-corpus mixture checks remain separate work.'
            ),
            (
                'For state distributions with more than16distinct states, exact distinct counts/frequency '
                'totals and a digest are retained, while values contains only the8most frequent examples. '
                'State examples exceeding1500UTF8bytes retain SHA256/length and a400character preview. '
                'Completeness flags distinguish full frequencies from complete state values; '
                'full_frequency_sha256 always describes the full unabridged distribution.'
            ),
        ],
        'families': {},
    }
    if assembly_manifest is not None:
        if configs:
            raise ValueError('Candidate configs and an assembly manifest are mutually exclusive')
        assembly_paths, assembly_roots = audit_assembly(assembly_manifest, result)
        input_paths.update(assembly_paths)
        corpus_roots.extend(assembly_roots)
    for config_path, config in configs:
        root = (ROOT / config['output']).resolve()
        manifest_path = root / 'manifest.json'
        manifest = json.loads(manifest_path.read_text())
        config_pin = pin(config_path)
        if {k: config_pin[k] for k in ('sha256', 'bytes')} != {k: manifest['config'][k] for k in ('sha256', 'bytes')}:
            raise ValueError('Config bytes differ from the published manifest: ' + str(config_path))
        if manifest['family'] != config['family']:
            raise ValueError('Config and manifest family differ')
        corpus_roots.append(root)
        input_paths.add(manifest_path)
        family = {
            'candidate_id': manifest['candidate_id'],
            'build_id': manifest['build_id'],
            'input_config': config_pin,
            'ensembl_release': str(config['ensembl_release']),
            'input_manifest': pin(manifest_path),
            'splits': {},
        }
        for split in ('train', 'validation'):
            path = root / (split + '.jsonl')
            input_paths.add(path)
            expected = manifest['files'][path.name]
            digest = hashlib.sha256()
            size = 0
            cases = defaultdict(lambda: Metrics(config['ensembl_release']))
            total = Metrics(config['ensembl_release'])
            with path.open('rb') as stream:
                for raw in stream:
                    digest.update(raw)
                    size += len(raw)
                    row = json.loads(raw)
                    cases[row['metadata']['catalog_case_id']].add(row)
                    total.add(row)
            actual = {'sha256': digest.hexdigest(), 'bytes': size}
            assert actual == expected, (path, 'input bytes changed')
            family['splits'][split] = {
                'input_file': {'path': str(path.relative_to(ROOT)), **actual},
                'totals': total.export(),
                'cases': {case: metrics.export(manifest['splits'][split]['cases'].get(case)) for case, metrics in sorted(cases.items(), key=lambda kv: int(kv[0].split('.')[-1]))},
            }
        if pin(manifest_path) != family['input_manifest']:
            raise ValueError('Input manifest changed during analysis')
        result['families'][config['family']] = family
        print(
            'covered',
            config['family'],
            {s: family['splits'][s]['totals']['rows'] for s in ('train', 'validation')},
            flush=True,
        )
    if output in input_paths or any((output.is_relative_to(root) for root in corpus_roots)):
        raise ValueError('Report output must not overwrite source inputs or lie inside an input corpus directory')
    payload = (json.dumps(result, indent=2, ensure_ascii=False) + '\n').encode()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(payload, compresslevel=9, mtime=0) if output.suffix == '.gz' else payload)
    print('wrote', output, 'bytes', output.stat().st_size, flush=True)
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        '--config',
        type=Path,
        action='append',
        help='Candidate config; repeat once per family. Relative paths resolve against the repository root.',
    )
    inputs.add_argument(
        '--assembly-manifest', type=Path,
        help='Published assembled manifest; measure only receipt cohort=fresh in train/validation.',
    )
    parser.add_argument(
        '--output',
        type=Path,
        required=True,
        help='Coverage report path; .gz enables deterministic gzip.',
    )
    args = parser.parse_args()
    main(args.config or [], args.output, args.assembly_manifest)
