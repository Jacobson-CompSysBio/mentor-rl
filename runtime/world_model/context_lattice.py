"""Serve lattice contexts as native S2 graph views over the full brain store.

A context is a set of PEN networks; `scripts/build_context_lattice.py` writes
the catalog. A context's view follows the lattice rule: the genes of its PEN
layers form the gene universe, and each backbone (non-PEN) layer keeps only
the edges with both endpoints in that universe.

A view offers the interface the S2 tools use on `s2_sources.GraphView`:
`multiplex_id`, `graph_version`, ordered `layers` (each with `directed`,
`nodes` and an `edges` mapping), `multiplex_nodes` and `get_edge`. As in
GraphView, undirected edges are keyed by the sorted gene pair and directed
arcs by (source, target), with native weights. Edges are read lazily from the
store's memory-mapped CSR arrays, so even a 60-network context makes no copy
of its edges.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

from .s2_sources import GraphView


REPO_ROOT = Path(__file__).resolve().parents[2]
STORE_FORMAT = "mentor-rl-multiplex-store-v3"
DEFAULT_LATTICE_DIR = REPO_ROOT / "data" / "runtime" / "full_brain_context_lattice"


class MultiplexStore:
    """Memory-mapped CSR arrays of one v3 multiplex store."""

    def __init__(self, store_dir: str | Path) -> None:
        self.directory = Path(store_dir)
        manifest_bytes = (self.directory / "manifest.json").read_bytes()
        self.manifest = json.loads(manifest_bytes)
        self.manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        if self.manifest["format_version"] != STORE_FORMAT:
            raise ValueError(f"{self.directory} is not a {STORE_FORMAT} store.")
        offsets = np.fromfile(self.directory / "genes_offsets.bin", dtype=np.uint64)
        blob = (self.directory / "genes_data.bin").read_bytes()
        self.genes = [blob[int(a):int(b)].decode("utf-8") for a, b in zip(offsets[:-1], offsets[1:])]
        if self.genes != sorted(self.genes):
            raise ValueError("Store genes must be sorted so index order matches gene-ID order.")
        self.gene_index = {gene: index for index, gene in enumerate(self.genes)}
        self.layers = {layer["layer_name"]: layer for layer in self.manifest["layers"]}
        self.pen_families = set(self.manifest["construction"]["pen_families"])
        self._arrays: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def is_pen(self, layer_name: str) -> bool:
        return self.layers[layer_name]["family"] in self.pen_families

    def csr(self, layer_name: str, view: str = "") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """CSR arrays of one layer.

        `view` is "" (undirected edges in both rows, or directed arcs by
        source), "in_" (directed arcs by target) or "undirected_" (a directed
        layer's one-edge-per-pair view).
        """

        key = (layer_name, view)
        if key not in self._arrays:
            layer = self.layers[layer_name]
            arrays = []
            for part, dtype in (("indptr", np.uint64), ("indices", np.uint32), ("weights", np.float64)):
                path = self.directory / layer[f"{view}{part}_file"]
                arrays.append(np.memmap(path, mode="r", dtype=dtype) if path.stat().st_size else np.zeros(0, dtype))
            self._arrays[key] = tuple(arrays)
        return self._arrays[key]

    def walk_csr(self, layer_name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One edge per gene pair in both rows, for any layer."""

        return self.csr(layer_name, "undirected_" if self.layers[layer_name]["directed"] else "")

    @lru_cache(maxsize=None)
    def gene_mask(self, layer_name: str) -> np.ndarray:
        """Genes with at least one edge in the layer."""

        return np.diff(self.walk_csr(layer_name)[0]) > 0


def _row_position(indptr: np.ndarray, indices: np.ndarray, source: int, target: int) -> int | None:
    start, end = int(indptr[source]), int(indptr[source + 1])
    position = start + int(np.searchsorted(indices[start:end], target))
    return position if position < end and int(indices[position]) == target else None


class ContextEdges(Mapping):
    """Lazy edge map of one layer inside a context's gene universe."""

    def __init__(self, store: MultiplexStore, layer_name: str, universe: np.ndarray | None) -> None:
        self.store = store
        self.layer_name = layer_name
        self.directed = bool(store.layers[layer_name]["directed"])
        self.indptr, self.indices, self.weights = store.csr(layer_name)
        self.universe = universe  # None keeps every edge: PEN layers lie inside the universe.

    def __getitem__(self, pair: Any) -> float:
        if not isinstance(pair, tuple) or len(pair) != 2 or (not self.directed and pair[0] > pair[1]):
            raise KeyError(pair)
        source, target = (self.store.gene_index.get(gene) for gene in pair)
        if source is None or target is None:
            raise KeyError(pair)
        if self.universe is not None and not (self.universe[source] and self.universe[target]):
            raise KeyError(pair)
        position = _row_position(self.indptr, self.indices, source, target)
        if position is None:
            raise KeyError(pair)
        return float(self.weights[position])

    @cached_property
    def _kept(self) -> tuple[np.ndarray, np.ndarray]:
        rows = np.repeat(np.arange(len(self.indptr) - 1, dtype=np.int64), np.diff(self.indptr).astype(np.int64))
        cols = np.asarray(self.indices, dtype=np.int64)
        keep = np.ones(len(cols), dtype=bool) if self.universe is None else self.universe[rows] & self.universe[cols]
        if not self.directed:
            keep &= rows <= cols
        return rows[keep], cols[keep]

    def __iter__(self) -> Iterator[tuple[str, str]]:
        genes = self.store.genes
        for row, col in zip(*self._kept):
            yield genes[row], genes[col]

    def __len__(self) -> int:
        return len(self._kept[0])


@dataclass(frozen=True)
class ContextLayer:
    layer_id: str
    directed: bool
    nodes: frozenset[str]
    edges: ContextEdges


@dataclass(frozen=True)
class ContextView:
    """One lattice context with the GraphView interface used by the S2 tools."""

    multiplex_id: str
    graph_version: str
    layers: Mapping[str, ContextLayer]
    multiplex_nodes: frozenset[str]
    manifest_sha256: str = ""
    source_pins: tuple[tuple[str, str], ...] = ()
    store: MultiplexStore | None = field(default=None, repr=False, compare=False)
    universe: np.ndarray | None = field(default=None, repr=False, compare=False)

    @property
    def layer_order(self) -> tuple[str, ...]:
        """Store (registered) order: backbone layers, then PEN layers."""
        return tuple(self.layers)

    get_edge = GraphView.get_edge

    def neighbors(self, layer_id: str, gene_id: str, direction: str) -> list[tuple[str, float]]:
        """Neighbors of one gene in one layer of this context, with native weights.

        Undirected layers take `direction="undirected"`; directed layers take
        "out" (targets of the gene) or "in" (genes with an arc to it).
        """

        layer = self.layers[layer_id]
        expected = {"out", "in"} if layer.directed else {"undirected"}
        if direction not in expected:
            raise ValueError(f"{layer_id} takes direction {sorted(expected)}, not {direction!r}.")
        index = self.store.gene_index.get(gene_id)
        if index is None or not self.universe[index]:
            return []
        indptr, indices, weights = self.store.csr(layer_id, "in_" if direction == "in" else "")
        start, end = int(indptr[index]), int(indptr[index + 1])
        genes = self.store.genes
        return [(genes[int(col)], float(weight)) for col, weight in zip(indices[start:end], weights[start:end])
                if self.universe[int(col)]]


def _induced_nodes(store: MultiplexStore, layer_name: str, universe: np.ndarray) -> frozenset[str]:
    """Genes of the universe with at least one edge (either direction) inside it."""

    indptr, indices, _ = store.walk_csr(layer_name)
    rows = np.repeat(np.arange(len(indptr) - 1, dtype=np.int64), np.diff(indptr).astype(np.int64))
    keep = universe[rows] & universe[np.asarray(indices, dtype=np.int64)]
    return frozenset(store.genes[int(i)] for i in np.unique(rows[keep]))


def build_context_view(store: MultiplexStore, multiplex_id: str, graph_version: str,
                       pen_layers: list[str]) -> ContextView:
    """Apply the lattice rule to one set of PEN layers."""

    unknown = [name for name in pen_layers if name not in store.layers or not store.is_pen(name)]
    if unknown or not pen_layers:
        raise ValueError(f"A context needs known PEN layers; got unknown {unknown}.")
    chosen = set(pen_layers)
    universe = np.logical_or.reduce([store.gene_mask(name) for name in pen_layers])
    layers = {}
    for name, layer in store.layers.items():
        if store.is_pen(name):
            if name not in chosen:
                continue
            nodes = frozenset(store.genes[int(i)] for i in np.flatnonzero(store.gene_mask(name)))
            edges = ContextEdges(store, name, None)
        else:
            nodes = _induced_nodes(store, name, universe)
            edges = ContextEdges(store, name, universe)
        layers[name] = ContextLayer(name, bool(layer["directed"]), nodes, edges)
    return ContextView(
        multiplex_id=multiplex_id,
        graph_version=graph_version,
        layers=MappingProxyType(layers),
        multiplex_nodes=frozenset(store.genes[int(i)] for i in np.flatnonzero(universe)),
        manifest_sha256=store.manifest_sha256,
        source_pins=(("store_manifest", store.manifest_sha256),),
        store=store,
        universe=universe,
    )


class ContextLattice:
    """The context catalog and its views over the pinned store.

    A context ID names the same context in every split; each split has its own
    view (training networks only, or with that split's held-out networks), so
    views are keyed by (context ID, split).
    """

    def __init__(self, lattice_dir: str | Path = DEFAULT_LATTICE_DIR) -> None:
        self.directory = Path(lattice_dir)
        self.manifest = json.loads((self.directory / "manifest.json").read_text(encoding="utf-8"))
        self.contexts = {(row["multiplex_id"], row["split"]): row for row in self._read("contexts.jsonl")}
        self.networks = {row["layer_name"]: row for row in self._read("networks.jsonl")}
        self.store = MultiplexStore(REPO_ROOT / self.manifest["store_dir"])
        pinned = self.manifest["config"]["content"]["store_manifest"]["sha256"]
        if self.store.manifest_sha256 != pinned:
            raise ValueError("The store has changed since this lattice was built; rebuild the lattice.")

    def _read(self, name: str) -> list[dict[str, Any]]:
        with (self.directory / name).open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle]

    def contexts_in(self, split: str, *, within_s2_cap: bool | None = None) -> list[dict[str, Any]]:
        return [row for row in self.contexts.values()
                if row["split"] == split and (within_s2_cap is None or row["within_s2_cap"] == within_s2_cap)]

    @lru_cache(maxsize=32)
    def view(self, multiplex_id: str, split: str) -> ContextView:
        row = self.contexts[(multiplex_id, split)]
        return build_context_view(self.store, row["multiplex_id"], row["graph_version"], row["pen_layers"])
