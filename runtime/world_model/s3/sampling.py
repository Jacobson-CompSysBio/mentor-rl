"""Sample S3 task coordinates and test their gold-case predicates on native views."""

from collections import Counter, defaultdict
from functools import cached_property
import math

import numpy as np
from scipy.sparse.csgraph import connected_components, dijkstra

from .paths import ScopedPaths
from ..source_foundation import fingerprint, gene_split


CASE_COUNTS = (6, 8, 8, 8, 8)
CASES = tuple(f"S3.{family}.{case}" for family, count in enumerate(CASE_COUNTS, 1) for case in range(1, count + 1))
ALL = {"kind": "all"}
TF = "TFs:brain"


def layer_scope(*names):
    return {"kind": "layers", "layer_ids": list(names)}


def subject_split(context_id, subjects, config):
    """Assign unordered query subjects before sampling, shared across direction and scope."""
    key = fingerprint([context_id, sorted(subjects)])
    return gene_split(key, {"seed": config["seed"], "buckets": config["split_buckets"]})


def small_clades(tree, lower, upper):
    """Retain whole clades in the requested size range, with stable node identities."""
    retained = {}
    for node_id in tree.postorder:
        node = tree.nodes[node_id]
        if node.is_leaf:
            retained[node_id] = (node.label,)
        elif node.left_id in retained and node.right_id in retained:
            genes = retained[node.left_id] + retained[node.right_id]
            if len(genes) <= upper:
                retained[node_id] = tuple(sorted(genes))
    return [(node_id, genes) for node_id, genes in sorted(retained.items()) if len(genes) >= lower]


class ContextSampler:
    def __init__(self, view, split, config, rng, hop_usage, registry_genes=()):
        self.view = view
        self.store = view.store
        self.tools = ScopedPaths(view, bridge_page_size=config["bridge_page_size"])
        self.split, self.config, self.rng, self.hop_usage = split, config, rng, hop_usage
        self.context_id = view.multiplex_id
        self.order = view.layer_order
        self._members = {}
        self._components = {}
        self._clade_components = {}
        self.registry_genes = registry_genes
        self.target_populations = Counter()

    @cached_property
    def outside(self):
        return sorted(set(self.registry_genes) - self.view.multiplex_nodes)

    @cached_property
    def pens(self):
        return [layer for layer in self.order if self.store.is_pen(layer)]

    def choose(self, values):
        return self.rng.choice(values) if values else None

    def members(self, scope):
        layers = self.tools.layers(scope)
        if layers not in self._members:
            genes = set().union(*(self.view.layers[layer].nodes for layer in layers))
            values = np.array([self.store.gene_index[gene] for gene in sorted(genes)], dtype=np.int32)
            self._members[layers] = values
        return self._members[layers]

    def allowed(self, genes):
        return subject_split(self.context_id, genes, self.config)[1] == self.split

    def scope(self, mode):
        if mode == "one":
            families = sorted(set(self.tools.families.values()))
            family = self.choose(families)
            return layer_scope(self.choose([name for name in self.order if self.tools.families[name] == family]))
        if mode == "named":
            n = self.rng.randint(2, min(4, len(self.order)))
            chosen = set(self.rng.sample(self.order, n))
            return layer_scope(*(layer for layer in self.order if layer in chosen))
        if mode == "family":
            options = sorted(family for family, count in Counter(self.tools.families.values()).items() if count > 1)
            return {"kind": "family", "layer_family": self.choose(options)} if options else None
        if mode == "directed":
            pen = self.choose(self.pens)
            return layer_scope(*(layer for layer in self.order if layer in {TF, pen}))
        return ALL

    def comparison_scope(self, subtype):
        if subtype in {1, 6}:
            draw = self.rng.random()
            if draw < .80:
                pen = self.choose(self.pens)
                companion = self.choose([name for name in self.order if name != pen and name != TF])
                return layer_scope(*(name for name in self.order if name in {pen, companion}))
            if draw < .90:
                return self.scope("family") or ALL
            return ALL
        return self.scope("named") if self.rng.random() < .65 else ALL

    def pair(self, scope, *, outcome="reachable", directed=False, cross_layer=False, min_hops=1,
             shortcut_scope=None):
        layers = self.tools.layers(scope)
        members = self.members(scope)
        if len(members) < 2:
            return None
        matrix = self.tools._union(layers)
        sources = members
        if directed:
            tf = self.tools.index.matrix(TF)
            sources = members[np.diff(tf.indptr)[members] > 0]
        if not len(sources):
            return None
        source_index = int(self.rng.choice(sources))
        distances = dijkstra(matrix, directed=True, unweighted=True, indices=source_index)
        if outcome == "negative":
            targets = members[np.isinf(distances[members])]
            options = {None: targets.tolist()}
        else:
            targets = members[np.isfinite(distances[members]) & (distances[members] >= min_hops)]
            if shortcut_scope is not None and len(targets):
                combined = self.tools._union(self.tools.layers(shortcut_scope))
                combined_distances = dijkstra(combined, directed=True, unweighted=True, indices=source_index)
                targets = targets[combined_distances[targets] < distances[targets]]
            if cross_layer and not any(self.view.layers[layer].directed for layer in layers):
                for layer in layers:
                    labels = self.component_labels((layer,))
                    targets = targets[labels[targets] != labels[source_index]]
            options = defaultdict(list)
            for index in targets:
                options[int(distances[index])].append(int(index))
        first = self.store.genes[source_index]
        families = "+".join(sorted({self.tools.families[layer] for layer in layers}))
        # Prefer unseen lengths, then resample according to the case's realized histogram.
        weighted = sorted(options, key=lambda hop: (self.hop_usage[families, hop], self.rng.random()))
        for hop in weighted:
            pool = options[hop]
            self.target_populations[families, hop] += len(pool)
        for hop in weighted:
            pool = options[hop]
            for index in self.rng.sample(pool, min(32, len(pool))):
                second = self.store.genes[index]
                if self.allowed([first, second]):
                    detail = {"source_pool": len(sources), "target_hop_stratum_size": len(pool),
                              "source_probability": 1 / len(sources), "hop_stratum": hop,
                              "scope_families": families}
                    if shortcut_scope is not None:
                        detail["anchor_scope"] = scope
                        detail["target_predicate"] = "shorter_than_anchor_in_combined_scope"
                    return [first, second], detail
        return None

    def shortest(self, pair, scope, *, separate=False):
        return self.tools.shortest_path(multiplex_id=self.context_id, gene_ids=pair, layer_scope=scope,
                                        per_layer=separate, evidence_id="proposal")["result"]

    def supports(self, path, scope):
        layers = self.tools.layers(scope)
        return [self.tools.supporting_layers(layers, a, b) for a, b in zip(path, path[1:])]

    def mutation(self, path, scope, invalid):
        genes = self.store.genes
        a, b = path[:2]
        i, j = (self.store.gene_index[gene] for gene in (a, b))
        matrix = self.tools._union(self.tools.layers(scope))
        candidates = matrix.indices[matrix.indptr[i]:matrix.indptr[i + 1]]
        candidates = [genes[k] for k in candidates if genes[k] not in path and
                      (bool(matrix[k, j]) != invalid)]
        return [a, self.choose(candidates), *path[1:]] if candidates else None

    def reversed_tf_hop(self):
        tf = self.tools.index.matrix(TF)
        undirected = self.tools._union(tuple(layer for layer in self.order if layer != TF))
        a, b = tf.T.multiply(undirected).nonzero()
        for index in self.rng.sample(range(len(a)), min(64, len(a))):
            i, j = a[index], b[index]
            pair = [self.store.genes[i], self.store.genes[j]]
            if not tf[i, j] and self.allowed(pair):
                return pair
        return None

    def component_labels(self, layers):
        if layers not in self._components:
            self._components[layers] = connected_components(self.tools._union(layers), directed=False)[1]
        return self._components[layers]

    def cross_layer_clades(self, clades, scope):
        """Find in-scope clade pairs using exact components before computing paths."""
        layers = self.tools.layers(scope)
        labels = [self.component_labels(selected) for selected in (layers, *((layer,) for layer in layers))]
        first = self.choose(clades)
        a = np.asarray([self.store.gene_index[gene] for gene in first[1]], dtype=np.int32)
        labels_a = [set(values[a]) for values in labels]
        attempts = min(32, len(clades))
        for second in self.rng.sample(clades, attempts):
            if set(first[1]).intersection(second[1]) or not self.allowed([first[1], second[1]]):
                continue
            b = np.asarray([self.store.gene_index[gene] for gene in second[1]], dtype=np.int32)
            common = [ids.intersection(values[b]) for values, ids in zip(labels, labels_a, strict=True)]
            if common[0] and not any(common[1:]):
                return [first, second]
        return None

    def disconnected_clades(self, clades, layer):
        """Sample two whole clades with disjoint components in one undirected PEN layer."""
        if layer not in self._clade_components:
            members = self.view.layers[layer].nodes
            labels = self.component_labels((layer,))
            self._clade_components[layer] = [
                (record, {labels[self.store.gene_index[gene]] for gene in record[1]})
                for record in clades if members.issuperset(record[1])
            ]
        eligible = self._clade_components[layer]
        if len(eligible) < 2:
            return None
        first, components = self.choose(eligible)
        partners = [record for record, other in eligible if components.isdisjoint(other)]
        attempts = min(32, len(partners))
        for second in self.rng.sample(partners, attempts):
            if self.allowed([first[1], second[1]]):
                return [first, second], {"eligible_clade_pool": len(eligible), "partner_pool": len(partners),
                                         "partner_draw_cap": attempts, "pen_layer_pool": len(self.pens),
                                         "target_predicate": "disjoint_native_components"}
        return None

    def path_case(self, case):
        family, subtype = map(int, case.split(".")[1:])
        mode = ("one" if family == 1 else {1: "all", 2: "named", 3: "family", 4: "directed",
                                           5: "named", 6: "named", 7: "named", 8: "named"}[subtype]
                if family == 2 else "all")
        if case == "S3.1.2":
            scope = layer_scope(TF)
        elif case == "S3.4.8":
            scope = self.scope("directed") if self.rng.random() < .25 else layer_scope(TF)
        elif case == "S3.2.7":
            scope = self.scope("directed")
        elif family == 4 and subtype <= 6:
            scope = self.comparison_scope(subtype)
        else:
            scope = self.scope(mode)
        if scope is None:
            return None

        detail = {}
        directional = case in {"S3.1.2", "S3.2.4", "S3.4.8"}
        negative = case in {"S3.1.4", "S3.4.4"} or case == "S3.2.7" and self.rng.random() < .5
        outside = case == "S3.1.5" or case == "S3.2.7" and not negative
        seed_scope = self.scope("one") if case == "S3.3.6" else ALL if case == "S3.2.8" else scope
        if case == "S3.4.2":
            selected = self.tools.layers(scope)
            pen = [layer for layer in selected if self.store.is_pen(layer)]
            # Sample a native monoplex route first, so the comparison can prove a shortcut.
            seed_scope = layer_scope(self.choose(pen or list(selected)))
        if case == "S3.4.4":
            pen = self.choose(self.pens)
            seed_scope = layer_scope(pen)
            if scope["kind"] == "layers" and pen not in scope["layer_ids"]:
                added = {*scope["layer_ids"], pen}
                scope = layer_scope(*(name for name in self.order if name in added))
        if outside:
            members = [self.store.genes[index] for index in self.members(scope)]
            exclude = sorted(self.view.multiplex_nodes - set(members))
            if family == 1 and self.rng.random() < .35:
                exclude = self.outside
            if not members or not exclude:
                return None
            pair = [self.choose(members), self.choose(exclude)]
            if self.rng.random() < .5:
                pair.reverse()
            if not self.allowed(pair):
                return None
        elif case == "S3.3.5":
            pair = self.reversed_tf_hop()
        else:
            draw = self.pair(seed_scope, outcome="negative" if negative else "reachable", directed=directional,
                             cross_layer=case in {"S3.4.1", "S3.4.6"}, min_hops=2 if case == "S3.3.1" else 1,
                             shortcut_scope=scope if case == "S3.4.2" else None)
            if draw is None:
                return None
            pair, detail = draw
        if not pair:
            return None

        route = None
        if family == 3 or case in {"S3.1.6", "S3.2.8", "S3.4.7", "S3.4.8"}:
            route = self.shortest(pair, seed_scope)["path_gene_ids"]
            if not route or len(route) < 2:
                return None
        if case == "S3.1.6" or case == "S3.3.7":
            route = self.mutation(route, scope, invalid=case == "S3.3.7" or self.rng.random() < .5)
            if not route:
                return None
        layers = self.supports(route, scope) if route else []
        if case == "S3.2.8" and all(layers):
            return None
        if case == "S3.3.1" and (len(layers) < 2 or any(len(hop) != 1 for hop in layers)):
            return None
        if case == "S3.3.2" and not any(len(hop) > 1 for hop in layers):
            return None
        if case == "S3.3.3" and not any(len(hop) > len({self.tools.families[name] for name in hop}) for hop in layers):
            return None
        if case == "S3.3.4" and len(set().union(*map(set, layers))) == len(self.order):
            return None
        if case == "S3.4.7" and len({self.tools.families[name] for hop in layers for name in hop}) < 2:
            return None

        if directional:
            forward, reverse = self.shortest(pair, scope), self.shortest(pair[::-1], scope)
            if forward["hop_count"] == reverse["hop_count"] or case == "S3.4.8" and reverse["path_found"]:
                return None
            if case != "S3.1.2" and not any(hop == [TF] for hop in self.supports(forward["path_gene_ids"], scope)):
                return None
        if case == "S3.2.5":
            if self.shortest(pair, ALL)["hop_count"] >= self.shortest(pair, scope)["hop_count"]:
                return None
        if family == 4 and subtype <= 6:
            separate = self.shortest(pair, scope, separate=True)["layer_results"]
            best = min((result["hop_count"] for result in separate if result["path_found"]), default=math.inf)
            if subtype == 4:
                if not any(not result["path_found"] and not result["not_in_layer_gene_ids"] for result in separate):
                    return None
                if not any(result["not_in_layer_gene_ids"] for result in separate):
                    return None
            elif subtype in {1, 6} and math.isfinite(best):
                return None
            elif subtype == 2 and (not math.isfinite(best) or self.shortest(pair, scope)["hop_count"] >= best):
                return None
            elif subtype == 3 and self.shortest(pair, scope)["hop_count"] != best:
                return None
        return {"pair": pair, "scope": scope, "path": route, "sampling": detail}

    def bridge_case(self, case, clades):
        subtype = int(case.rsplit(".", 1)[1])
        if subtype == 4:
            scope = layer_scope(self.choose(["HumanNetV3:gene_neighbor", "HumanNetV3:gene_interaction"]), self.choose(self.pens))
        elif subtype == 5:
            scope = layer_scope(TF)
        elif subtype == 6:
            scope = layer_scope(self.choose(self.pens))
        else:
            scope = self.scope(self.choose(["all", "named", "family"]))
        if scope is None:
            return None
        if len(clades) < 3:
            return None
        sampling = {"clade_pool": len(clades), "partner_draw_cap": 32 if subtype == 4 else 1}
        if subtype == 6:
            draw = self.disconnected_clades(clades, scope["layer_ids"][0])
            if draw is None:
                return None
            records, detail = draw
            sampling.update(detail)
        elif subtype == 4:
            records = self.cross_layer_clades(clades, scope)
        else:
            records = self.rng.sample(clades, 3 if subtype == 2 else 2)
        if not records:
            return None
        members = {self.store.genes[index] for index in self.members(scope)}
        clusters = [list(record[1]) for record in records]
        genes = [gene for cluster in clusters for gene in cluster]
        if len(genes) != len(set(genes)) or not all(members.intersection(cluster) for cluster in clusters):
            return None
        # Order-independent clade-set identity. The same genes keep their split if tree node IDs move.
        if not self.allowed([tuple(cluster) for cluster in clusters]):
            return None
        if subtype == 6 and not set(genes) <= members or subtype == 7 and set(genes) <= members:
            return None

        def search(a, b, selected=scope):
            return self.tools.get_bridges(multiplex_id=self.context_id, cluster_gene_ids=[a, b], layer_scope=selected,
                                          evidence_id="proposal")["result"]

        a, b = clusters[:2]
        report = search(a, b)
        total = report["total_bridge_count"]
        if (total > 0) == (subtype == 6):
            return None
        if subtype != 3 and report["next_cursor"]:
            return None
        if subtype == 1 and report["bridge_hop_count"] < 2:
            return None
        if subtype == 2:
            other = search(a, clusters[2])
            if total != 1 or other["total_bridge_count"] < 2 or other["next_cursor"]:
                return None
        if subtype == 3 and (total < 2 or total > self.tools.bridge_page_size * 4):
            return None
        if subtype == 3 and not report["next_cursor"]:
            path_counts = Counter(gene for bridge in report["bridges"] for gene in bridge["path_gene_ids"])
            if len(set(path_counts.values())) < 2:
                return None
        if subtype == 4 and (report["bridge_hop_count"] < 2 or any(
                search(a, b, layer_scope(layer))["total_bridge_count"] for layer in scope["layer_ids"])):
            return None
        if subtype == 5 and search(b, a)["total_bridge_count"]:
            return None
        claim = None
        if subtype == 8:
            supported = sorted(set().union(*map(set, report["bridge_gene_ids"].values())))
            unsupported = sorted(set(a + b) - set(supported))
            # A supposed bridge gene may be a member of either clade even when no minimum route uses it.
            claim = self.choose(unsupported) if unsupported and self.rng.random() < .5 else self.choose(supported)
        return {"clusters": clusters, "clade_node_ids": [record[0] for record in records],
                "scope": scope, "claim": claim, "sampling": sampling}
