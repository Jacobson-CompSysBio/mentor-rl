"""Native graph interfaces over complete pinned CSR and original source files.

Task metadata may name selected layers; global membership and every selected
layer's adjacency remain complete. Point lookups read CSR weights directly.
"""
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from .s2_sources import GraphView


class CSREdges(Mapping):
    def __init__(self, index, layer):
        self.index, self.layer = index, layer

    def __getitem__(self, pair):
        if not isinstance(pair, tuple) or len(pair) != 2 or pair[0] > pair[1]:
            raise KeyError(pair)
        graph = self.index.foundation.graph
        left, right = (graph.index_by_gene.get(g) for g in pair)
        if left is None or right is None:
            raise KeyError(pair)
        offsets, indices, weights = self.index._arrays(self.layer)
        start, end = int(offsets[left]), int(offsets[left + 1])
        position = start + int(np.searchsorted(indices[start:end], right))
        if position == end or int(indices[position]) != right:
            raise KeyError(pair)
        return float(weights[position])

    def __iter__(self):
        graph = self.index.foundation.graph
        offsets, indices, _ = self.index._arrays(self.layer)
        for left in graph.valid_indices:
            a = graph.raw_genes[int(left)]
            start, end = int(offsets[left]), int(offsets[left + 1])
            for right in indices[start:end]:
                b = graph.raw_genes[int(right)]
                if b in graph.index_by_gene and a <= b:
                    yield a, b

    def __len__(self):
        return sum(1 for _ in self)


@dataclass(frozen=True)
class SourceLayer:
    layer_id: str
    directed: bool
    nodes: frozenset
    edges: object


@dataclass(frozen=True)
class SourceView:
    multiplex_id: str
    graph_version: str
    layers: object
    multiplex_nodes: frozenset
    manifest_sha256: str
    source_pins: tuple

    @property
    def layer_order(self):
        return tuple(self.layers)

    get_edge = GraphView.get_edge


def task_view(parent, selected):
    """Expose truthful task metadata without changing the native population."""
    view, index = parent['view'], parent['native_index']
    wanted = set(selected)
    if not wanted <= set(view.layer_order):
        raise ValueError('task names an unknown native layer')
    if parent['domain'] == 'lattice':
        return view
    layers = {}
    for name in view.layer_order:
        if name in wanted:
            layer = view.layers[name]
            edges = CSREdges(index, name) if parent['domain'] == 'stored' else layer.edges
            layers[name] = SourceLayer(name, layer.directed, layer.nodes, edges)
    return SourceView(view.multiplex_id, view.graph_version, layers, view.multiplex_nodes,
                      view.manifest_sha256, view.source_pins)


class TaskIndex:
    """Bind complete native lists to the task view's immutable metadata object."""
    def __init__(self, parent, view):
        self.parent, self.view = parent, view

    def directions(self, layer):
        if layer not in self.view.layers: raise ValueError('layer outside task metadata')
        return self.parent.directions(layer)

    def neighbors(self, layer, gene, direction):
        if layer not in self.view.layers: raise ValueError('layer outside task metadata')
        return self.parent.neighbors(layer, gene, direction)
