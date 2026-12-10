"""Sample ordered S2.7 source roles throughout declared gene/layer populations.

Anchors are sampled within degree strata before case qualification. Partners
come from complete eligible postings, or a documented sampled prefix frame.
Frame probabilities are conditional; they are never mislabeled as marginal
inclusion probabilities for deduplicated semantic pairs.
"""
from collections import Counter, defaultdict
from bisect import bisect_left
from functools import cached_property

import numpy as np

from .source_foundation import fingerprint, gene_split


CASES = tuple(f'S2.7.{n}' for n in range(1, 30))
DIRECTED = {15, 16, 17, 18, 20, 24, 29}
MATCHED = {7, 8, 9, 10, 11, 21}


def pick(values, key):
    values = sorted(values)
    return values[int(fingerprint(key)[:16], 16) % len(values)] if values else None


def anchors(genes, degrees, *, key, config, native=False, census=False):
    upper = config['sampling']['degree_upper_bounds']
    cells = defaultdict(list)
    for gene in genes:
        cell = bisect_left(upper, degrees[gene])
        cells[cell].append(gene)
    limit = config['sampling']['native_anchors_per_degree_stratum' if native else 'anchors_per_degree_stratum']
    for cell, values in sorted(cells.items()):
        values = sorted(values)
        count = len(values) if census else min(limit, len(values))
        generator = np.random.Generator(np.random.PCG64(int(fingerprint([key, cell])[:16], 16)))
        chosen = values if count == len(values) else [values[int(i)] for i in sorted(generator.choice(len(values), size=count, replace=False))]
        for gene in chosen:
            yield gene, {'anchor_degree_stratum': cell, 'anchor_stratum_population': len(values),
                         'anchor_stratum_sample_size': count, 'anchor_inclusion_probability': count / len(values)}


class LayerPopulation:
    def __init__(self, foundation, context, layer, split, config):
        self.foundation, self.context, self.layer, self.split, self.config = foundation, context, layer, split, config
        self.view, self.index = context['view'], context['native_index']
        self.members = sorted(g for g in self.view.layers[layer].nodes if context['groups'][g][1] == split)
        self.global_genes = context['global_pools'][split]
        self.seed = config['sampling']['seed']
        self.profile_cache, self.posting_cache, self.anchor_cache = {}, {}, {}
        self.restrictions = Counter()

    def profile(self, gene, direction):
        key = gene, direction
        if key not in self.profile_cache:
            sides = ('in', 'out') if direction == 'both' else (direction,)
            lists = [self.index.neighbors(self.layer, gene, side) for side in sides]
            self.profile_cache[key] = {'members': frozenset(g for rows in lists for g, _ in rows),
                'ranked': lists[0] if len(lists) == 1 else None, 'work': sum(map(len, lists))}
        return self.profile_cache[key]

    def low(self, direction):
        key = ('low', direction)
        if key not in self.profile_cache:
            limit = self.config['sampling']['maximum_role_native_entries']
            if self.context['domain'] == 'stored':
                index = self.context['layer_indices'][self.layer]
                genes = [g for g in self.members if int(self.foundation.degrees[index, self.foundation.genes[g]['graph_column']]) <= limit]
            else:
                sides = ('in', 'out') if direction == 'both' else (direction,)
                genes = [g for g in self.members if sum(len(self.index.neighbors(self.layer, g, s)) for s in sides) <= limit]
            self.profile_cache[key] = {g: self.profile(g, direction) for g in genes}
        return self.profile_cache[key]

    def postings(self, direction):
        if direction not in self.posting_cache:
            values = defaultdict(set)
            for gene, profile in self.low(direction).items():
                for neighbor in profile['members']:
                    values[neighbor].add(gene)
            self.posting_cache[direction] = values
        return self.posting_cache[direction]

    @cached_property
    def prefix_frame(self):
        """All small partners plus degree-stratified larger partners, with pins."""
        low = self.low('undirected')
        result = {g: {'profile': p, 'pool_inclusion_probability': 1.0} for g, p in low.items()}
        if self.context['domain'] == 'stored':
            i = self.context['layer_indices'][self.layer]
            degrees = {g: int(self.foundation.degrees[i, self.foundation.genes[g]['graph_column']]) for g in self.members}
        else:
            degrees = {g: len(self.index.neighbors(self.layer, g, 'undirected')) for g in self.members}
        large = [g for g in self.members if g not in low]
        for gene, probability in anchors(large, degrees, key=[self.seed, 'large_prefix_partners', self.layer, self.split],
                                         config=self.config, native=self.context['domain'] == 'native'):
            result[gene] = {'profile': self.profile(gene, 'undirected'),
                           'pool_inclusion_probability': probability['anchor_inclusion_probability']}
        return result

    @cached_property
    def prefix_postings(self):
        result = defaultdict(set)
        limit = self.config['sampling']['maximum_containment_prefix']
        for gene, item in self.prefix_frame.items():
            for neighbor, _ in item['profile']['ranked'][:limit]:
                result[neighbor].add(gene)
        return result

    def directions(self, number):
        return {15: ('out', 'out'), 16: ('in', 'in'), 17: ('out', 'in'),
                18: ('both', 'both'), 20: ('out', 'in'), 24: ('in', 'in'),
                29: ('out', 'in')}.get(number, ('undirected', 'undirected'))

    def coordinates(self, number):
        d1, d2 = self.directions(number)
        case = f'S2.7.{number}'
        namespace = 'matched_positive' if number in MATCHED else case
        key = self.seed, namespace, self.context['domain'], self.layer, self.split
        role = self.low(d1)
        if number in (5, 19, 26):
            pool = [g for g in self.global_genes if g not in self.view.layers[self.layer].nodes]
            if number == 26:
                pool = self.context['outside_pools'][self.split]
            counts = dict.fromkeys(pool, 0)
        elif number == 6:
            pool = self.context['outside_pools'][self.split]; counts = dict.fromkeys(pool, 0)
        elif number == 22:
            pool = self.context['union_pools'][self.split]; counts = dict.fromkeys(pool, 0)
        elif number == 14:
            if self.context['domain'] == 'stored':
                i = self.context['layer_indices'][self.layer]
                counts = {g: int(self.foundation.degrees[i, self.foundation.genes[g]['graph_column']]) for g in self.members}
            else:
                counts = {g: self.profile(g, d1)['work'] for g in self.members}
            pool = [g for g in self.members if counts[g] > self.config['sampling']['page_size']]
        elif number == 29:
            counts = {g: len(self.index.neighbors(self.layer, g, 'out')) + len(self.index.neighbors(self.layer, g, 'in'))
                      for g in self.members}
            pool = [g for g in self.members if self.index.neighbors(self.layer, g, 'out')
                    and counts[g] <= self.config['sampling']['maximum_same_gene_native_entries']]
        else:
            pool = [g for g, p in role.items() if p['members']]
            if number == 24:
                pool = [g for g in pool if g in role[g]['members']]
            counts = {g: role[g]['work'] for g in pool}
        if number == 23 and not pool:
            pool = self.global_genes; counts = dict.fromkeys(pool, 0)
        cache_key = namespace, d1
        if cache_key not in self.anchor_cache:
            self.anchor_cache[cache_key] = list(anchors(pool, counts, key=key, config=self.config,
                native=self.context['domain'] == 'native', census=number in (24, 29)))
        for first, probability in self.anchor_cache[cache_key]:
            partner_probability = 1.0
            if number in (6, 14, 19, 22):
                candidates = [g for g in (self.context['union_pools'][self.split] if number == 22 else self.global_genes) if g != first]
            elif number == 26:
                candidates = [g for g in self.global_genes if g not in self.view.layers[self.layer].nodes]
            elif number == 5:
                candidates = list(role) or [g for g in self.global_genes if g != first]
            elif number in (23, 29):
                candidates = [first]
            elif number in (13, 28):
                members = role[first]['members']
                cap = self.config['sampling']['maximum_containment_prefix']
                if len(members) > cap:
                    continue
                candidates = set.intersection(*(set(self.prefix_postings[n]) for n in members)) - {first}
                qualified = []
                for other in sorted(candidates):
                    p = self.prefix_frame[other]['profile']
                    ranks = {g: i + 1 for i, (g, _) in enumerate(p['ranked'][:cap])}
                    bound = max(ranks[g] for g in members)
                    if bound >= len(p['ranked']):
                        continue
                    if number == 13 and (role[first]['work'] > self.config['sampling']['page_size'] or bound <= self.config['sampling']['page_size']):
                        continue
                    qualified.append(other)
                candidates = qualified
            else:
                opposite = self.low(d2)
                near = set().union(*(self.postings(d2).get(n, set()) for n in role[first]['members'])) - {first}
                if number in (3, 25):
                    candidates = {g for g, p in opposite.items() if p['members']} - near - {first}
                else:
                    candidates = near
                qualified = []
                for other in sorted(candidates):
                    shared = role[first]['members'] & opposite[other]['members']
                    if role[first]['work'] + opposite[other]['work'] > self.config['sampling']['maximum_pair_native_entries']:
                        continue
                    adjacent = other in role[first]['members']
                    if number in (1, 2) and adjacent != (number == 2):
                        continue
                    if number == 4 and (first not in self.context['symbol_eligible'] or other not in self.context['symbol_eligible']):
                        continue
                    if number == 16 and shared & {first, other}:
                        continue
                    if number == 20 and len(self.index.neighbors(self.layer, first, 'in')) > self.config['sampling']['maximum_role_native_entries']:
                        continue
                    if number == 24 and first not in shared:
                        continue
                    if number in (12, 27):
                        a = role[first]['ranked']; b = opposite[other]['ranked']
                        prefix = {a[0][0]} & {b[0][0]}
                        lower = len(a) > 1 and len(b) > 1 and bool(prefix) and len(prefix) < len(shared)
                        omission = not shared <= {a[0][0]} or not shared <= {b[0][0]}
                        if (number == 27 and not lower) or (number == 12 and (not omission or lower)):
                            continue
                    qualified.append(other)
                candidates = qualified
            if not candidates:
                self.restrictions[f'{case}: no qualified partner in declared frame'] += 1
                continue
            limit = self.config['sampling']['native_partners_per_anchor' if self.context['domain'] == 'native' else 'partners_per_anchor']
            values = sorted(candidates) if not isinstance(candidates, list) else candidates
            if number == 24:
                chosen = values
            else:
                generator = np.random.Generator(np.random.PCG64(int(fingerprint([key, first, 'partner'])[:16], 16)))
                chosen = [values[int(i)] for i in sorted(generator.choice(len(values), size=min(limit, len(values)), replace=False))]
            for second in chosen:
                if number in (13, 28):
                    partner_probability = self.prefix_frame[second]['pool_inclusion_probability']
                coordinate = {'domain': self.context['domain'], 'layer_id': self.layer,
                    'queries': [[first, d1], [second, d2]], 'split': self.split, 'case': case,
                    'sampling': {**probability, 'anchor_layer': self.layer,
                        'partner_candidate_population': len(candidates),
                        'conditional_partner_probability': len(chosen) / len(candidates),
                        'partner_pool_inclusion_probability': partner_probability,
                        'unconditional_semantic_inclusion_probability': None}}
                coordinate['unit'] = fingerprint([coordinate[k] for k in ('domain', 'layer_id', 'queries')])
                yield coordinate


def build_frames(foundation, contexts, split, config, *, cases=CASES):
    frames = {case: {} for case in cases}
    allowed = {int(case.rsplit('.', 1)[1]) for case in frames}
    reports = []
    for domain, context in contexts.items():
        for layer in context['view'].layer_order:
            directed = context['view'].layers[layer].directed
            if domain == 'native' and not directed:
                continue
            native_cases = domain == 'native' or domain == 'lattice' and directed
            numbers = sorted(allowed & DIRECTED if native_cases else allowed - DIRECTED)
            population = LayerPopulation(foundation, context, layer, split, config)
            for number in numbers:
                for coordinate in population.coordinates(number):
                    frames[coordinate['case']].setdefault(coordinate['unit'], coordinate)
            reports.append({'domain': domain, 'layer_id': layer, 'source_layer_genes_in_split': len(population.members),
                            'frame_restrictions': dict(population.restrictions)})
            if len(reports) % 32 == 0:
                print(f'{split}: sampled source frames across {len(reports)} layers', flush=True)
    return frames, reports
