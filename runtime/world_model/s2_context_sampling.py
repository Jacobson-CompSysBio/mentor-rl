"""Draw split-specific lattice views before drawing S2 task subjects."""

from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .context_lattice import ContextLattice, ContextView
from .source_foundation import fingerprint, require

SCOPE_RULE = ('\n\nThe active graph is the named lattice context at the stated graph version. '
              'The harness describes every registered layer and its native directedness. '
              'Use evidence that matches the requested context, scope, and direction.')
REPRESENTATION = "lattice_native_float64_csr"


class ContextSampler:
    """Sample canonical context IDs uniformly within PEN-network-count strata."""

    def __init__(self, config: dict, root: Path, *, promotion_draws: int | None = None) -> None:
        pin = config["manifest"]
        path = (root / pin["path"]).resolve()
        require(path.is_relative_to(root) and path.name == "manifest.json",
                "expected a lattice manifest inside the repository")
        payload = path.read_bytes()
        self.manifest_sha256 = hashlib.sha256(payload).hexdigest()
        require(self.manifest_sha256 == pin["sha256"], "lattice manifest does not match its pin")
        manifest = json.loads(payload)
        catalogs = {}
        for name in ("contexts.jsonl", "networks.jsonl", "ontology_terms.jsonl"):
            payload = (path.parent / name).read_bytes()
            require(hashlib.sha256(payload).hexdigest() == manifest["files"][name],
                    f"lattice catalog does not match its pin: {name}")
            catalogs[name] = payload
        self.lattice = ContextLattice(path.parent)
        require(self.lattice.manifest == manifest
                and self.lattice.contexts == {(row["multiplex_id"], row["split"]): row
                                              for row in map(json.loads, catalogs["contexts.jsonl"].splitlines())}
                and self.lattice.networks == {row["layer_name"]: row
                                              for row in map(json.loads, catalogs["networks.jsonl"].splitlines())},
                "lattice catalogs changed while loading")
        self.seed = config["seed"]
        self.upper_bounds = tuple(config["network_count_upper_bounds"])
        self.draws = config["contexts_per_stratum"]
        self.stratify_by_pen_type = config.get("stratify_by_pen_type", False)
        cap = self.lattice.manifest["config"]["content"]["s2_max_networks"]
        require(bool(self.upper_bounds) and all(type(n) is int and n > 0 for n in self.upper_bounds)
                and self.upper_bounds == tuple(sorted(set(self.upper_bounds)))
                and self.upper_bounds[-1] == cap, "context strata must partition the lattice's S2 network cap")
        require(type(self.seed) is int and set(self.draws) == {"train", "validation"}
                and all(type(n) is int and n > 0 for n in self.draws.values()),
                "context sampling requires an integer seed and positive train/validation draws")

        if promotion_draws is not None:
            require(type(promotion_draws) is int and promotion_draws > 0,
                    "promotion sampling requires a positive draw count")
            self.draws = {"test": promotion_draws}

        releases = defaultdict(set)
        for term in map(json.loads, catalogs["ontology_terms.jsonl"].splitlines()):
            releases[term["ontology"]].add(term["release"])
        self.ontology_versions = {name: sorted(versions) for name, versions in sorted(releases.items())}
        self._check_views(cap)

    def _check_views(self, cap: int) -> None:
        allowed = {"train": {"train"}, "validation": {"train", "validation"},
                   "test": {"train", "validation", "test"}}
        for (context_id, split), row in self.lattice.contexts.items():
            layers = row["pen_layers"]
            splits = [self.lattice.networks[layer]["split"] for layer in layers]
            require(len(layers) == len(set(layers)) == row["network_count"] and bool(layers)
                    and set(splits) <= allowed[split] and split in splits
                    and row["within_s2_cap"] is (len(layers) <= cap)
                    and row["held_out_networks"] == [name for name, pool in zip(layers, splits) if pool != "train"],
                    f"lattice view violates its frozen network split or cap: {split}/{context_id}")

    def draw(self, split: str, family: str) -> tuple[list[dict], dict]:
        """Return draws and the eligible population in every sampled stratum."""
        require(split in self.draws, "promotion sampling accepts test only" if "test" in self.draws
                else "SFT context sampling accepts train and validation only")
        eligible = self.lattice.contexts_in(split, within_s2_cap=True)
        cells = defaultdict(list)
        for row in eligible:
            upper = next(upper for upper in self.upper_bounds if row["network_count"] <= upper)
            types = (tuple(sorted({self.lattice.networks[layer]["network_type"] for layer in row["pen_layers"]}))
                     if self.stratify_by_pen_type else ())
            cells[upper, types].append(row)
        samples, strata = [], []
        lower = 1
        for upper in self.upper_bounds:
            types_in_bin = (sorted(types for (bound, types) in cells if bound == upper)
                            if self.stratify_by_pen_type else [()])
            for types in types_in_bin:
                population = cells[upper, types]
                count = min(self.draws[split], len(population))
                stratum = {"pen_network_count_range": [lower, upper]}
                if self.stratify_by_pen_type:
                    stratum["pen_network_types"] = list(types)
                strata.append({**stratum, "eligible_contexts": len(population), "sampled_contexts": count})
                ordered = sorted(population, key=lambda row: (
                    fingerprint([self.seed, family, split, upper, row["multiplex_id"]]), row["multiplex_id"]))
                for row in ordered[:count]:
                    samples.append({"multiplex_id": row["multiplex_id"], "split": split,
                                    "graph_version": row["graph_version"], "pen_network_count": row["network_count"],
                                    **stratum, "eligible_contexts_in_stratum": len(population),
                                    "sampled_contexts_in_stratum": count,
                                    "context_inclusion_probability": count / len(population)})
            lower = upper + 1
        require(bool(samples), f"no eligible S2 lattice contexts for {split}")
        selected = [self.lattice.contexts[(item["multiplex_id"], split)] for item in samples]
        return samples, {
            "strata": strata,
            "eligible_graph_versions": len({row["graph_version"] for row in eligible}),
            "sampled_graph_versions": len({row["graph_version"] for row in selected}),
            "eligible_pen_networks": len({layer for row in eligible for layer in row["pen_layers"]}),
            "sampled_pen_networks": len({layer for row in selected for layer in row["pen_layers"]}),
        }

    def view(self, sample: dict) -> ContextView:
        view = self.lattice.view(sample["multiplex_id"], sample["split"])
        require(view.graph_version == sample["graph_version"], "sampled graph version changed")
        return view

    def parent(self, sample: dict) -> dict:
        view = self.view(sample)
        return {
            "domain": "lattice", "view": view, "native_index": ContextNeighborIndex(view),
            "representation": REPRESENTATION,
            "receipt": {"lattice_context": {
                **sample, "lattice_manifest_sha256": self.manifest_sha256,
                "ontology_versions": self.ontology_versions,
            }},
        }


class ContextNeighborIndex:
    """Rank native neighbor lists lazily on one immutable lattice view."""

    def __init__(self, view: ContextView) -> None:
        self.view = view
        self.neighbors = lru_cache(maxsize=4096)(self._neighbors)
        self.degrees = lru_cache(maxsize=None)(self._degrees)

    def directions(self, layer: str) -> tuple[str, ...]:
        return ("in", "out") if self.view.layers[layer].directed else ("undirected",)

    def _neighbors(self, layer: str, gene: str, direction: str) -> tuple[tuple[str, float], ...]:
        return tuple(sorted(self.view.neighbors(layer, gene, direction), key=lambda pair: (-pair[1], pair[0])))

    def _degrees(self, layer: str, direction: str) -> dict[str, int]:
        require(direction in self.directions(layer), "direction unavailable in the context layer")
        store = self.view.store
        indptr, indices, _ = store.csr(layer, "in_" if direction == "in" else "")
        if store.is_pen(layer):
            counts = np.diff(indptr)
        else:
            prefix = np.empty(len(indices) + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(self.view.universe[indices], out=prefix[1:])
            counts = np.diff(prefix[indptr])
        return {gene: int(counts[store.gene_index[gene]]) for gene in self.view.layers[layer].nodes}
