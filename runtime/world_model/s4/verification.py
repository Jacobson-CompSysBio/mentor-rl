"""Check S4 source evidence, visible prefixes, arithmetic and the shared scorer.

Validation consumes the rendered wire independently of its reasoning renderer.
Native walk values are checked against the hashed generation receipts. This
check does not rerun the external RWR executable or recover discarded vectors.
"""

from fractions import Fraction
import json
import math

import numpy as np
from jsonschema import Draft7Validator

from .contract import ROW_SCHEMA, TOOLS
from .seeds import TYPES, STRATA
from ..contract import load_contract
from ..s2_production_adapter import _wire, evaluation_target
from ..s2_reasoning_checks_v4 import unseen_values
from ..source_foundation import require, fingerprint, gene_split
from scripts.evaluate_world_model_s2 import score_s2_record
from scripts.world_model_s1_eval_common import validate_answer_payload

SCHEMAS = {t['function']['name']: Draft7Validator(t['function']['parameters']) for t in TOOLS}
CONTRACT = load_contract()


def expected_answer(seed, rules):
    """Derive the requested answer afresh from the source seed's numeric facts."""
    kind, s, e = seed['type'], seed['subjects'], seed['evidence']
    if kind == 'S4.1.1':
        return e['target']
    if kind == 'S4.1.2':
        return {'metric': s['metric'], 'lower_is_closer': True, 'value': e['value']}
    if kind == 'S4.1.3':
        return e['asked']['gene']
    if kind == 'S4.1.4':
        return {'gene': s['target'], 'rank': None, 'score': None, 'outside_gene_ids': e['outside_genes']}
    if kind in ('S4.2.1', 'S4.2.3'):
        genes = [r | {'reachable': r['score'] > 0} for r in e['genes']]
        closer = min(genes, key=lambda r: r['rank'])['gene'] if all(r['reachable'] for r in genes) else None
        return {'genes': genes, 'closer_gene': closer}
    if kind == 'S4.2.2':
        return {'metric': s['metric'], 'lower_is_closer': True, 'values': e['values'],
                'closer_gene': min(e['values'], key=lambda r: r['value'])['gene']}
    if kind in ('S4.3.1', 'S4.3.4'):
        return {'top': e['top'], 'reachable_count': e['walk']['reachable'], 'complete': True}
    if kind == 'S4.3.2':
        return {'ranked': sorted(e['ranked'], key=lambda r: (r['rank'], r['gene']))}
    if kind == 'S4.3.3':
        return {'metric': s['metric'], 'closest': e['closest'], 'lower_is_closer': True}
    if kind == 'S4.4.1':
        cutoff = e['walk']['cutoff']
        keep = [r['gene'] for r in sorted(e['genes'], key=lambda r: (r['rank'], r['gene'])) if r['rank'] < cutoff]
        return {'cutoff': cutoff, 'retained': keep, 'excluded': [g for g in s['candidates'] if g not in keep]}
    if kind == 'S4.4.2':
        rank, c = e['gene']['rank'], e['walk']['cutoff']
        boundaries = [c] + [c * n for n in rules['band_multiples']]
        label = ('inside', 'just_beyond', 'moderately_beyond', 'far_beyond')[sum(rank >= n for n in boundaries)]
        return {'gene': s['gene'], 'rank': rank, 'cutoff': c, 'band': label}
    if kind == 'S4.4.3':
        sets = [{r['gene'] for r in n['genes']} for n in e['neighborhoods']]
        return {'sizes': list(map(len, sets)), 'shared': sorted(sets[0] & sets[1]),
                'jaccard': len(sets[0] & sets[1]) / len(sets[0] | sets[1])}
    if kind.startswith('S4.5.'):
        rows = e['support']
        count = sum(r['rank'] < r['cutoff'] for r in rows)
        if kind == 'S4.5.1':
            row = max(rows, key=lambda r: r['rank'])
            return {'least_supported_gene': row['gene'], 'rank': row['rank']}
        if kind == 'S4.5.4':
            return {'module': Fraction(count, len(rows)) >= Fraction(rules['module_min_supported_share']),
                    'supported_count': count, 'member_count': len(rows)}
        return {'ranks': [{'gene': r['gene'], 'rank': r['rank']} for r in rows],
                'drop': [r['gene'] for r in rows if r['rank'] >= r['cutoff']]}
    if kind in ('S4.6.1', 'S4.6.3'):
        b, a = (e[key]['target']['rank'] for key in ('before', 'after'))
        t = Fraction(str(rules['proximity_tolerance']))
        unchanged = a <= b * t and b <= a * t
        result = {'before_rank': b, 'after_rank': a,
                  'change': 'unchanged' if unchanged else 'closer' if a < b else 'farther'}
        if kind == 'S4.6.3':
            result['rank_shift'] = a - b
        return result
    if kind == 'S4.6.2':
        return {'most_changed_seed': min(e['removals'], key=lambda r: r['overlap'])['seed'],
                'overlaps': [{'seed': r['seed'], 'jaccard': r['overlap']} for r in e['removals']]}
    if kind == 'S4.7.1':
        p, (low, high) = e['percentile'], rules['percentile_classes']
        return {'metric': s['metric'], 'value': e['value'], 'percentile': p,
                'class': 'close' if p < low else 'far' if p > high else 'typical'}
    if kind == 'S4.7.2':
        keys = {'context': 'context', 'layers': 'scope', 'seeds': 'seed_set'}
        changed = [keys[key] for key in keys if s['first'][key] != s['second'][key]]
        require(len(changed) <= 1, 'A consistency seed changes several walk identities')
        return {'differs_in': changed[0] if changed else None}
    raise ValueError(f'Unknown S4 case {kind}')


def source_observations(seed, config):
    """Index the operation inputs and values authorized by one generation seed."""
    s, e, kind = seed['subjects'], seed['evidence'], seed['type']
    cid = seed['multiplex_id']
    observations = []

    def add(name, args, result, context=cid):
        observations.append((name, {'multiplex_id': context, **args}, result))

    def walk(subject, evidence, *, neighborhood=False):
        args = {'seed_gene_ids': subject['seeds'], 'layer_scope': subject['layers']}
        if neighborhood:
            args['neighborhood_limit'] = config['sampling']['listed_neighborhood_cap']
            result = {'gene_ids': [r['gene'] for r in evidence['genes']], 'cutoff': evidence['walk']['cutoff'], 'complete': True}
        elif 'k' in subject:
            args['top_k'] = subject['k']
            result = {'top': evidence['top'], 'reachable_count': evidence['walk']['reachable'],
                      'ranked_count': evidence['walk']['ranked_genes']}
        else:
            args['query_gene_ids'] = subject['genes']
            result = {'genes': evidence['genes'], 'cutoff': evidence['walk']['cutoff']}
        add('rwr', args, result)

    if kind == 'S4.1.4':
        add('rwr', {'seed_gene_ids': s['seeds'], 'layer_scope': s['layers'], 'query_gene_ids': [s['target']]},
            {'evaluated': False, 'outside_gene_ids': e['outside_genes']})
    elif kind in ('S4.1.3', 'S4.7.2'):
        keys = ('earlier', 'asked') if kind == 'S4.1.3' else ('first', 'second')
        for label in keys:
            subject, values = s[label], e[label]
            genes = subject.get('genes', [subject.get('gene')])
            entries = values.get('genes', [values.get('gene')])
            add('rwr', {'seed_gene_ids': subject['seeds'], 'layer_scope': subject['layers'], 'query_gene_ids': genes},
                {'genes': entries, 'cutoff': values['walk']['cutoff']}, subject.get('context', cid))
        if kind == 'S4.1.3' and seed['stratum'] == 'answered':
            observations.pop()
    elif kind == 'S4.4.3':
        for seeds, values in zip(s['seed_sets'], e['neighborhoods'], strict=True):
            walk({'seeds': seeds, 'layers': s['layers']}, values, neighborhood=True)
    elif kind.startswith('S4.5.'):
        add('rwr_loe', {'member_gene_ids': s['members'], 'layer_scope': 'all'},
            {'ranks': [{k: r[k] for k in ('gene', 'rank', 'cutoff')} for r in e['support']]})
    elif kind.startswith('S4.6.'):
        args = {'seed_gene_ids': s['seeds'], 'layer_scope': s['layers']}
        if kind == 'S4.6.2':
            args['removal'] = {'kind': 'seed', 'gene_ids': s['seeds']}
            output = {'removals': e['removals']}
        else:
            removal = 'layer' if kind == 'S4.6.1' else 'node'
            args.update(target_gene_id=s['target'], removal={'kind': removal, 'id': s['removed_' + removal]})
            output = {'before': e['before']['target'], 'after': e['after']['target'], 'rank_tolerance': config['rules']['proximity_tolerance']}
            if removal == 'node':
                output['rank_excluded_gene_ids'] = [s['removed_node']]
        add('rwr_perturbation', args, output)
    elif kind in ('S4.1.2', 'S4.2.2', 'S4.3.3', 'S4.7.1'):
        base = {'metric': s['metric']}
        if kind == 'S4.3.3':
            add('compare_rank_vectors', base | {'anchor_gene_id': s['anchor'], 'top_k': s['k']},
                {'closest': e['closest'], 'lower_is_closer': True})
        elif kind == 'S4.2.2':
            for row in e['values']:
                add('compare_rank_vectors', base | {'gene_ids': [s['anchor'], row['gene']], 'include_context_percentile': False},
                    {'value': row['value'], 'lower_is_closer': True})
        else:
            fields = ('metric', 'value', 'lower_is_closer') if kind == 'S4.1.2' else ('value', 'percentile', 'lower_is_closer', 'percentile_classes')
            values = {'metric': s['metric'], **e}
            add('compare_rank_vectors', base | {'gene_ids': s['genes'], 'include_context_percentile': kind == 'S4.7.1'},
                {key: values[key] for key in fields})
    else:
        genes = s.get('genes', s.get('candidates', [s.get('target', s.get('gene'))]))
        values = e
        if kind in ('S4.1.1', 'S4.4.2'):
            values = e | {'genes': [e['target'] if kind == 'S4.1.1' else e['gene']]}
        if kind == 'S4.3.2':
            index = {row['gene']: row for row in e['ranked']}
            values = e | {'genes': [index[g] for g in genes]}
        walk(s | {'genes': genes}, values)
    return observations


def check_seed(seed, config, lattice, masks):
    """Check source membership, assigned units and each declared case predicate."""
    kind, s, e = seed['type'], seed['subjects'], seed['evidence']
    split, cid = seed['split'], seed['multiplex_id']
    require(kind in TYPES and seed['stratum'] in STRATA.get(kind, ('all',)), 'Unknown seed stratum')
    require(lattice.contexts[cid, split]['graph_version'] == seed['graph_version'], 'Graph version changed')
    unit, assigned = gene_split(fingerprint([cid, sorted(source_subjects(seed))]),
                                {'seed': config['sampling']['seed'], 'buckets': config['sampling']['split_buckets']})
    require((unit, assigned) == (seed['split_unit'], split), 'Seed subject split changed')
    for _, args, _ in source_observations(seed, config):
        context = lattice.contexts[args['multiplex_id'], split]
        allowed = {'train'} if split == 'train' else {'train', 'validation'} if split == 'validation' else {'train', 'validation', 'test'}
        require(all(lattice.networks[g]['split'] in allowed for g in context['pen_layers']), 'Network holdout crossed')
        scope = args.get('layer_scope', 'all')
        layers = set(context['backbone_layers'] + context['pen_layers'])
        require(scope == 'all' or set(scope) <= layers, 'Scope is outside its context')
        key = context['multiplex_id'], split
        if key not in masks:
            masks[key] = np.logical_or.reduce([lattice.store.gene_mask(layer) for layer in context['pen_layers']])
        import re
        for gene in re.findall(r'ENSG[0-9]{11}', json.dumps(args)):
            index = lattice.store.gene_index.get(gene)
            present = index is not None and masks[key][index]
            require(bool(present) == (gene not in e.get('outside_genes', [])), 'Context gene membership differs')
    answer = expected_answer(seed, config['rules'])
    if kind == 'S4.4.2':
        require(answer['band'] == e['band'] == seed['stratum'], 'Rank-band predicate changed')
    if kind == 'S4.4.3':
        require(answer == {k: e[k] for k in ('sizes', 'shared', 'jaccard')}, 'Neighborhood overlap changed')
        require(bool(answer['shared']) == (seed['stratum'] == 'shared'), 'Shared-neighborhood predicate changed')
        for neighborhood, seeds in zip(e['neighborhoods'], s['seed_sets'], strict=True):
            entries = neighborhood['genes']
            require(entries and len(entries) <= config['sampling']['listed_neighborhood_cap'], 'Neighborhood exceeds cap')
            require(all(r['rank'] < neighborhood['walk']['cutoff'] and r['gene'] not in seeds for r in entries), 'Invalid neighborhood member')
            require(entries == sorted(entries, key=lambda r: (r['rank'], r['gene'])), 'Neighborhood order changed')
    if kind.startswith('S4.5.'):
        rows = e['support']
        count = sum(r['rank'] < r['cutoff'] for r in rows)
        require([r['gene'] for r in rows] == sorted(s['members']), 'Leave-one-out members differ')
        require(count == e['supported'] and len(rows) == e['members'], 'Support counts differ')
        require(all(r['supported'] == (r['rank'] < r['cutoff']) for r in rows), 'Support flags differ')
        require(e['module'] == (Fraction(count, len(rows)) >= Fraction(config['rules']['module_min_supported_share'])), 'Module predicate differs')
        if kind == 'S4.5.1':
            require(answer['least_supported_gene'] == e['least_supported'], 'Support maximum differs')
        elif kind in ('S4.5.2', 'S4.5.3'):
            require(answer['drop'] == e['drop'] and e['module'], 'Drop set or module differs')
            require(bool(answer['drop']) == (kind == 'S4.5.2'), 'Drop-set predicate differs')
        else:
            require(not answer['module'], 'Nonmodule seed is a module')
    if kind in ('S4.3.1', 'S4.3.4'):
        require(len(e['top']) == min(s['k'], e['walk']['reachable']), 'Retrieval count differs')
        require(all(r['score'] > 0 and r['gene'] not in s['seeds'] for r in e['top']), 'Invalid reachable entry')
        require(e['top'] == sorted(e['top'], key=lambda r: (r['rank'], r['gene'])), 'Retrieval order differs')
    if kind in ('S4.6.1', 'S4.6.3'):
        require(answer['change'] == e['outcome'] == seed['stratum'], 'Perturbation predicate differs')
        require(e['rank_shift'] == answer['after_rank'] - answer['before_rank'], 'Rank shift differs')
    if kind == 'S4.6.2':
        require([r['seed'] for r in e['removals']] == s['seeds'], 'Seed-removal coverage differs')
        require(answer['most_changed_seed'] == e['most_changed'], 'Seed-removal winner differs')
    if kind == 'S4.7.1':
        require(answer['class'] == e['class'] == seed['stratum'], 'Percentile class differs')
    if kind == 'S4.7.2':
        require(answer['differs_in'] == e['differs_in'], 'Consistency predicate differs')


def source_subjects(seed):
    s, e, kind = seed['subjects'], seed['evidence'], seed['type']
    if kind.startswith('S4.5.'):
        return s['members']
    if kind == 'S4.4.3':
        return s['seed_sets']
    if kind == 'S4.1.3':
        return s['earlier']['seeds']
    if kind == 'S4.7.2':
        return s['first']['seeds']
    if kind in ('S4.1.2', 'S4.7.1'):
        return s['genes']
    if kind == 'S4.2.2':
        return [s['anchor'], *s['genes']]
    if kind == 'S4.3.3':
        return [s['anchor']]
    if kind == 'S4.1.4':
        return [g for g in s['seeds'] if g not in e['outside_genes']]
    return s['seeds']


def check_row(row, seed, config, contexts, layers):
    meta = _wire(row)
    require(meta['source_seed_sha256'] == fingerprint(seed) and meta['schema_version'] == ROW_SCHEMA, 'Wrong source seed')
    require(meta['split_unit'] == seed['split_unit'] and meta['split'] == seed['split'], 'Wrong row split')
    require(row['tools'] == TOOLS, 'S4 tool definitions changed')
    harness = json.loads(row['messages'][1]['content'])
    graphs = [harness['active_graph'], *harness.get('other_graphs', [])]
    for graph in graphs:
        context = contexts[graph['multiplex_id'], seed['split']]
        selected = set(context['backbone_layers'] + context['pen_layers'])
        require(graph['graph_version'] == context['graph_version'], 'Wrong harness graph version')
        require(graph['layers'] == [{'layer_id': n, 'directed': d['directed']} for n, d in layers.items() if n in selected], 'Incomplete native layer inventory')
    prefix = row['messages'][3:]
    seen = [(obs['operation'], obs['arguments'], obs) for obs in harness['observations']]
    seen.extend((call['tool_call']['name'], call['tool_call']['arguments'], tool['content'])
                for call, tool in zip(prefix[:-1:2], prefix[1:-1:2], strict=True))
    sources = source_observations(seed, config)
    require(len(seen) == len(sources), 'Observation coverage differs from the seed')
    available = []
    for (name, args, output), (expected_name, expected_args, expected_output) in zip(seen, sources, strict=True):
        SCHEMAS[name].validate(args)
        require((name, args, output['result']) == (expected_name, expected_args, expected_output), 'Tool evidence differs from its seed')
        require(output['status'] == ('not_found' if seed['type'] == 'S4.1.4' else 'resolved'), 'Tool status changed')
        pin, = output['provenance']['graph']
        require(pin['multiplex_id'] == args['multiplex_id'] and pin['graph_version'] == contexts[args['multiplex_id'], seed['split']]['graph_version'], 'Tool graph identity changed')
        require(pin['evidence_id'] not in [r['evidence_id'] for r in available], 'Duplicate evidence ID')
        available.append(pin)
    final = prefix[-1]['content']
    validate_answer_payload(final, CONTRACT)
    require(final['result'] == expected_answer(seed, config['rules']), 'Derived answer differs from source facts')
    require(all(p in available for p in final['provenance']['graph']), 'Answer cites unseen evidence')
    expected_pins = available[1:] if seed['type'] == 'S4.1.3' and seed['stratum'] != 'answered' else available
    require(final['provenance'] == {'registry': [], 'graph': expected_pins}, 'Answer evidence coverage differs')
    leaks = unseen_values(row)
    require(not leaks, f'Reasoning mentions unseen identifiers or fields {leaks}')
    target = evaluation_target(row)
    calls = len(target['expected_tool_calls'])
    prediction = {'row_id': row['row_id'], 'generated_messages': prefix, 'stop_reason': 'final',
                  'tool_call_count': calls, 'executed_tool_call_count': calls}
    score = score_s2_record({'question_family': meta['question_family']},
                           {'target': target, 'scoring_metadata': {'catalog_case_id': meta['catalog_case_id']}}, prediction)
    require(score['structured_accuracy'], 'The existing structured scorer rejects the gold transcript')
    return score
