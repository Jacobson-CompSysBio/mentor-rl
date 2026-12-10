"""Reference path tools for a frozen lattice view, with native edge direction."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import re

import numpy as np
from scipy.sparse.csgraph import breadth_first_order, dijkstra

from ..s2_multiplex import MultiplexRuntime
from ..source_path_index import SourcePathIndex


GENE_ID = re.compile(r"ENSG[0-9]{11}\Z")


class ScopedPaths:
    """Search unweighted unions of native CSR layers and explain their hops."""

    def __init__(self, view, *, bridge_page_size=16):
        if type(bridge_page_size) is not int or bridge_page_size < 1:
            raise ValueError("bridge_page_size must be a positive integer")
        self.view = view
        self.store = view.store
        self.index = SourcePathIndex(view, None)
        self.families = MultiplexRuntime(view).layer_families
        self.bridge_page_size = bridge_page_size
        self._union = lru_cache(maxsize=4)(self._build_union)

    def layers(self, scope):
        kind = scope.get("kind")
        if kind == "all" and set(scope) == {"kind"}:
            return self.view.layer_order
        if kind == "layers" and set(scope) == {"kind", "layer_ids"}:
            names = scope["layer_ids"]
            if (isinstance(names, list) and names and all(isinstance(name, str) for name in names)
                    and len(set(names)) == len(names) and set(names) <= self.view.layers.keys()):
                return tuple(name for name in self.view.layer_order if name in names)
        if kind == "family" and set(scope) == {"kind", "layer_family"}:
            layers = tuple(name for name in self.view.layer_order if self.families[name] == scope["layer_family"])
            if layers:
                return layers
        raise ValueError(f"Invalid or empty layer scope for {self.view.multiplex_id}: {scope!r}")

    def _build_union(self, layers):
        matrix = self.index.matrix(layers[0])
        for layer in layers[1:]:
            # Structural ones include edges with native weight zero, and merging
            # preserves the oriented arc without duplicating it across layers.
            matrix = matrix.maximum(self.index.matrix(layer))
        matrix.sort_indices()
        return matrix

    def _request(self, multiplex_id, layer_scope, genes):
        if multiplex_id != self.view.multiplex_id:
            raise ValueError(f"Unknown multiplex: {multiplex_id!r}")
        if not isinstance(genes, list) or not all(isinstance(g, str) and GENE_ID.fullmatch(g) for g in genes):
            raise ValueError("Expected a list of canonical Ensembl gene IDs")
        return self.layers(layer_scope)

    def _base(self, scope):
        return {"multiplex_id": self.view.multiplex_id, "layer_scope": scope}

    def envelope(self, scope, evidence_id, status, result):
        return {"status": status, "provenance": {"registry": [], "graph": [{
            "multiplex_id": self.view.multiplex_id, "graph_version": self.view.graph_version,
            "layer_scope": {"kind": scope["kind"], "layer_ids": scope.get("layer_ids"),
                            "layer_family": scope.get("layer_family")},
            "evidence_id": evidence_id,
        }]}, "result": result}

    def _presence(self, genes, layers):
        missing = sorted({gene for gene in genes if gene not in self.view.multiplex_nodes})
        outside = sorted({gene for gene in genes if gene in self.view.multiplex_nodes
                          and not any(gene in self.view.layers[layer].nodes for layer in layers)})
        return missing, outside

    def _path(self, layers, source, target):
        if len(layers) == 1:
            return self.index.path(layers[0], source, target)
        start, end = self.store.gene_index[source], self.store.gene_index[target]
        _, parents = breadth_first_order(self._union(layers), start, directed=True)
        if start != end and parents[end] < 0:
            return []
        path = [end]
        while path[-1] != start:
            path.append(int(parents[path[-1]]))
        return [self.store.genes[index] for index in reversed(path)]

    @staticmethod
    def _path_fields(path):
        return {"path_found": None if path is None else bool(path), "path_gene_ids": path,
                "hop_count": len(path) - 1 if path else None}

    def shortest_path(self, *, multiplex_id, gene_ids, layer_scope, per_layer, evidence_id):
        layers = self._request(multiplex_id, layer_scope, gene_ids)
        if len(gene_ids) != 2 or type(per_layer) is not bool:
            raise ValueError("shortest_path requires two ordered gene IDs and a boolean per_layer")
        missing, outside = self._presence(gene_ids, layers)
        result = self._base(layer_scope) | {"gene_ids": gene_ids}
        if per_layer:
            reports = []
            for layer in layers:
                absent = sorted(set(gene_ids) - self.view.layers[layer].nodes)
                path = None if missing else [] if absent else self._path((layer,), *gene_ids)
                reports.append({"layer_id": layer, **self._path_fields(path), "not_in_layer_gene_ids": absent})
            result.update(layer_results=reports, missing_gene_ids=missing)
        else:
            path = None if missing else [] if outside else self._path(layers, *gene_ids)
            result.update(self._path_fields(path), missing_gene_ids=missing, not_in_scope_gene_ids=outside)
        return self.envelope(layer_scope, evidence_id, "not_found" if missing else "resolved", result)

    def supporting_layers(self, layers, source, target):
        undirected_pair = tuple(sorted((source, target)))
        return [name for name in layers if (
            (source, target) if self.view.layers[name].directed else undirected_pair
        ) in self.view.layers[name].edges]

    def get_path_layer_counts(self, *, multiplex_id, path_gene_ids, layer_scope, evidence_id):
        layers = self._request(multiplex_id, layer_scope, path_gene_ids)
        if len(path_gene_ids) < 2:
            raise ValueError("get_path_layer_counts requires an ordered path with at least two genes")
        hops = []
        layer_hops = defaultdict(list)
        for number, (source, target) in enumerate(zip(path_gene_ids, path_gene_ids[1:]), 1):
            supporting = self.supporting_layers(layers, source, target)
            hops.append({"hop": number, "gene_ids": [source, target], "supporting_layer_ids": supporting})
            for name in supporting:
                layer_hops[name].append(number)
        missing = list(dict.fromkeys(gene for gene in path_gene_ids if gene not in self.view.multiplex_nodes))
        result = self._base(layer_scope) | {
            "path_gene_ids": path_gene_ids, "hop_count": len(hops), "hops": hops,
            "layer_counts": [{"layer_id": name, "hop_count": len(layer_hops[name]), "hops": layer_hops[name]}
                             for name in layers if name in layer_hops],
            "layers_without_hops": [name for name in layers if name not in layer_hops],
            "unrecorded_hops": [hop["hop"] for hop in hops if not hop["supporting_layer_ids"]],
            "missing_gene_ids": missing,
        }
        return self.envelope(layer_scope, evidence_id, "not_found" if missing else "resolved", result)

    def _bridge_dag(self, layers, starts, ends):
        if not starts or not ends:
            return None, {}, {}
        matrix = self._union(layers)
        forward = dijkstra(matrix, indices=starts, directed=True, unweighted=True, min_only=True)
        minimum = min(forward[ends])
        if not np.isfinite(minimum):
            return None, {}, {}
        reverse = dijkstra(matrix.T.tocsr(), indices=ends, directed=True, unweighted=True, min_only=True)
        on_route = forward + reverse == minimum
        # Edges in the shortest-path DAG increase the forward distance by one.
        # Suffix counts let paging skip whole branches, even with many ties.
        successors, suffix_counts = {}, {}
        for node in sorted(np.flatnonzero(on_route).tolist(), key=forward.__getitem__, reverse=True):
            if forward[node] == minimum:
                suffix_counts[node] = 1
                continue
            columns = matrix.indices[matrix.indptr[node]:matrix.indptr[node + 1]]
            children = [int(column) for column in columns
                        if on_route[column] and forward[column] == forward[node] + 1]
            successors[node] = children
            suffix_counts[node] = sum(suffix_counts[child] for child in children)
        return int(minimum), successors, suffix_counts

    @staticmethod
    def _page(starts, successors, counts, offset, size):
        pending = [(node, []) for node in reversed(starts) if node in counts]
        paths = []
        while pending and len(paths) < size:
            node, prefix = pending.pop()
            if offset >= counts[node]:
                offset -= counts[node]
                continue
            path = [*prefix, node]
            if node in successors:
                pending.extend((child, path) for child in reversed(successors[node]))
            else:
                paths.append(path)
        return paths

    def get_bridges(self, *, multiplex_id, cluster_gene_ids, layer_scope, evidence_id, cursor=None):
        if not isinstance(cluster_gene_ids, list) or len(cluster_gene_ids) != 2:
            raise ValueError("get_bridges requires two ordered gene sets")
        for cluster in cluster_gene_ids:
            self._request(multiplex_id, layer_scope, cluster)
            if not cluster or len(set(cluster)) != len(cluster):
                raise ValueError("Each cluster must be nonempty and contain unique genes")
        if set(cluster_gene_ids[0]) & set(cluster_gene_ids[1]):
            raise ValueError("Bridge clusters must be disjoint")
        layers = self.layers(layer_scope)
        labels = ("cluster_a", "cluster_b")
        missing, outside, members = {}, {}, []
        for label, cluster in zip(labels, cluster_gene_ids):
            missing[label], outside[label] = self._presence(cluster, layers)
            members.append(sorted(self.store.gene_index[gene] for gene in cluster
                                  if gene not in missing[label] and gene not in outside[label]))
        size = self.bridge_page_size
        encoded = json.dumps([self.view.graph_version, layer_scope, cluster_gene_ids, size], sort_keys=True)
        cursor_key = hashlib.sha256(encoded.encode()).hexdigest()[:24]
        offset = 0
        if cursor is not None:
            match = re.fullmatch(rf"bridge_{cursor_key}_([1-9][0-9]*)", cursor) if isinstance(cursor, str) else None
            if not match or int(match[1]) % size:
                raise ValueError("Invalid cursor for this bridge search")
            offset = int(match[1])
        length, successors, counts = self._bridge_dag(layers, *members)
        total = sum(counts.get(start, 0) for start in members[0])
        if offset and offset >= total:
            raise ValueError("Bridge cursor is beyond the result")
        bridges = []
        for path in self._page(members[0], successors, counts, offset, size):
            genes = [self.store.genes[node] for node in path]
            bridges.append({"path_gene_ids": genes,
                            "supporting_layer_ids": [self.supporting_layers(layers, a, b) for a, b in zip(genes, genes[1:])]})
        on_route = {self.store.genes[node] for node in counts}
        group_a, group_b = map(set, cluster_gene_ids)
        result = self._base(layer_scope) | {
            "cluster_gene_ids": cluster_gene_ids, "bridge_hop_count": length, "bridges": bridges,
            "bridge_gene_ids": {"cluster_a": sorted(on_route & group_a), "cluster_b": sorted(on_route & group_b),
                                "outside": sorted(on_route - group_a - group_b)},
            "missing_gene_ids": missing, "not_in_scope_gene_ids": outside,
            "total_bridge_count": total,
            "next_cursor": f"bridge_{cursor_key}_{offset + size}" if offset + size < total else None,
        }
        status = "not_found" if any(len(missing[label]) == len(cluster)
                                    for label, cluster in zip(labels, cluster_gene_ids)) else "resolved"
        return self.envelope(layer_scope, evidence_id, status, result)
