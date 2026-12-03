"""Full-population source catalogs and explicit, reproducible sampling.

The materialized CSR store is its own representation: symmetric float32 edges,
not the original directed networks or original decimal weights. This module
never upgrades that representation into native source supervision. Query-gene
splits match the historical S2 hash rule; they do not separate adjacent facts.
"""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import asdict
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from .sources import GENE_ID_PATTERN, file_sha256, read_ensembl_gtf


REPRESENTATION = "materialized_symmetric_float32_csr"
SPLITS = ("train", "validation", "test")


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gene_split(gene_id: str, policy: dict) -> tuple[str, str]:
    """Assign before sampling, using the existing S2 gene hash and bucket rule."""
    unit = fingerprint({"seed": policy["seed"], "gene_id": gene_id})
    buckets = policy["buckets"]
    require(set(buckets) == set(SPLITS) and all(type(n) is int and n > 0 for n in buckets.values()),
            "split buckets must be positive integers for train/validation/test")
    bucket = int(unit[:16], 16) % sum(buckets.values())
    for split in SPLITS:
        count = buckets[split]
        if bucket < count:
            return unit, split
        bucket -= count
    raise AssertionError("unreachable split")


def pinned(reference: dict, root: Path) -> Path:
    path = (root / reference["path"]).resolve()
    require(path.is_file() and file_sha256(path) == reference["sha256"], f"source pin changed: {path}")
    return path


def artifact(path: Path) -> dict:
    return {"sha256": file_sha256(path), "bytes": path.stat().st_size}


def write_json(path: Path, value):
    path.write_text(canonical(value) + "\n")


def write_jsonl(path: Path, records):
    with path.open("w") as handle:
        for record in records:
            handle.write(canonical(record) + "\n")


class StoredGraph:
    """Memory-mapped store access with strict semantics and explicit quarantine."""

    def __init__(self, manifest_path: Path, quarantine: list[str]):
        self.root = manifest_path.parent
        self.manifest = json.loads(manifest_path.read_text())
        m = self.manifest
        require(m["dtypes"] == {"indices": "uint32", "indptr": "uint64", "weights": "float32"},
                "unsupported CSR dtypes")
        metadata = m["files"]["binary_metadata"]
        self.raw_genes = self.strings(metadata["genes"])
        require(len(self.raw_genes) == m["num_genes"] and self.raw_genes == sorted(set(self.raw_genes)),
                "gene table must be complete, unique and sorted")
        invalid = [g for g in self.raw_genes if not GENE_ID_PATTERN.fullmatch(g)]
        require(set(invalid) == set(quarantine), "unexpected invalid gene IDs or obsolete quarantine allowlist")
        self.invalid_indices = np.array([i for i, g in enumerate(self.raw_genes) if g in invalid], dtype=np.int64)
        self.valid_indices = np.array([i for i, g in enumerate(self.raw_genes) if g not in invalid], dtype=np.int64)
        self.genes = [self.raw_genes[i] for i in self.valid_indices]
        self.index_by_gene = {g: i for i, g in enumerate(self.raw_genes) if g not in invalid}
        self.layers = m["layers"]
        require(len(self.layers) == m["num_layers"], "layer count mismatch")
        require([r["layer_index"] for r in self.layers] == list(range(len(self.layers))), "layer order mismatch")
        self.layer_names = [r["layer_name"] for r in self.layers]
        self._neighbor_matrices = OrderedDict()
        require(len(set(self.layer_names)) == len(self.layer_names), "duplicate layers")
        require(self.strings(metadata["layers"]) == self.layer_names, "binary layer metadata differs")
        for key, field, dtype in (("node_counts_file", "node_count", "uint32"),
                                  ("stored_nnz_file", "stored_nnz", "uint64"),
                                  ("undirected_edge_counts_file", "undirected_edge_count", "uint64")):
            values = np.fromfile(self.member(metadata["layers"][key]), dtype=dtype)
            require(np.array_equal(values, [r[field] for r in self.layers]), f"layer metadata differs: {field}")

    def member(self, name: str) -> Path:
        path = (self.root / name).resolve()
        require(path.is_relative_to(self.root.resolve()) and path.is_file(), "invalid store member path")
        return path

    def strings(self, descriptor):
        raw = self.member(descriptor["data_file"]).read_bytes()
        offsets = np.fromfile(self.member(descriptor["offsets_file"]), dtype=np.uint64)
        require(len(offsets) > 0 and offsets[0] == 0 and offsets[-1] == len(raw)
                and np.all(offsets[1:] >= offsets[:-1]), "invalid string offsets")
        return [raw[int(a):int(b)].decode("utf-8") for a, b in zip(offsets[:-1], offsets[1:])]

    def matrix(self, descriptor) -> csr_matrix:
        arrays = []
        for key, dtype in (("weights", "float32"), ("indices", "uint32"), ("indptr", "uint64")):
            path = self.member(descriptor[f"{key}_file"])
            require(path.stat().st_size % np.dtype(dtype).itemsize == 0, "partial CSR element")
            arrays.append(np.memmap(path, mode="r", dtype=dtype) if path.stat().st_size else np.array([], dtype=dtype))
        weights, indices, indptr = arrays
        require(len(indptr) == len(self.raw_genes) + 1 and indptr[0] == 0
                and indptr[-1] == len(indices) == len(weights) == descriptor["stored_nnz"]
                and np.all(indptr[1:] >= indptr[:-1]), "invalid CSR offsets/counts")
        require(not len(indices) or int(indices.max()) < len(self.raw_genes), "CSR index out of bounds")
        require(np.all(np.isfinite(weights)), "nonfinite stored weights")
        return csr_matrix((weights, indices, indptr), shape=(len(self.raw_genes), len(self.raw_genes)))

    def audit_matrix(self, descriptor) -> tuple[np.ndarray, dict]:
        matrix = self.matrix(descriptor)
        require(matrix.has_canonical_format, "CSR rows must be sorted and duplicate-free")
        # Compare structure separately: an explicitly stored zero is still an edge.
        transposed = matrix.transpose().tocsr()
        require(np.array_equal(matrix.indptr, transposed.indptr)
                and np.array_equal(matrix.indices, transposed.indices)
                and np.array_equal(matrix.data, transposed.data), "store is not exactly symmetric")
        raw_degree = np.diff(matrix.indptr).astype(np.int64)
        require(np.count_nonzero(matrix.diagonal()) == 0
                and descriptor["stored_nnz"] == 2 * descriptor["undirected_edge_count"],
                "unexpected stored loops or edge counts")
        # Remove all arcs incident to invalid endpoints without rewriting source data.
        degree = raw_degree.copy()
        for index in self.invalid_indices:
            targets = matrix.indices[matrix.indptr[index]:matrix.indptr[index + 1]]
            degree[targets] -= 1
        degree[self.invalid_indices] = 0
        require(np.all(degree >= 0), "negative filtered degree")
        if "node_count" in descriptor:
            require(np.count_nonzero(raw_degree) == descriptor["node_count"], "stored node count differs")
        valid_degree = degree[self.valid_indices].astype(np.uint32)
        return valid_degree, {
            "raw_stored_arcs": int(matrix.nnz), "eligible_stored_arcs": int(valid_degree.sum()),
            "quarantined_arcs": int(matrix.nnz - valid_degree.sum()),
            "eligible_nodes": int(np.count_nonzero(valid_degree)),
            "maximum_degree": int(valid_degree.max(initial=0)),
        }

    def neighbors(self, layer_id: str, gene_id: str, *, direction="incident", offset=0, limit=None) -> dict:
        require(direction == "incident", "stored projection supports incident queries only; native direction is unavailable")
        require(gene_id in self.index_by_gene, "gene absent from eligible stored graph")
        require(type(offset) is int and offset >= 0 and (limit is None or type(limit) is int and limit > 0),
                "invalid neighbor page")
        require(layer_id in self.layer_names, "unknown stored layer")
        if layer_id not in self._neighbor_matrices:
            self._neighbor_matrices[layer_id] = self.matrix(self.layers[self.layer_names.index(layer_id)])
            if len(self._neighbor_matrices) > 8:
                self._neighbor_matrices.popitem(last=False)
        self._neighbor_matrices.move_to_end(layer_id)
        matrix = self._neighbor_matrices[layer_id]
        index = self.index_by_gene[gene_id]
        pairs = [(self.raw_genes[int(j)], float(w)) for j, w in zip(
            matrix.indices[matrix.indptr[index]:matrix.indptr[index + 1]],
            matrix.data[matrix.indptr[index]:matrix.indptr[index + 1]]) if int(j) not in self.invalid_indices]
        page = pairs[offset:None if limit is None else offset + limit]
        end = min(offset + len(page), len(pairs))
        return {"representation": REPRESENTATION, "weight_precision": "stored_float32",
                "neighbors": [{"gene_id": gene, "weight": weight} for gene, weight in page],
                "total_count": len(pairs), "complete": offset == 0 and end == len(pairs),
                "has_more": end < len(pairs), "next_offset": end if end < len(pairs) else None}


def identity_catalog(registry: dict, hgnc: Path, cache_path: Path):
    """Retain candidate sets and origins; enrichment never changes GTF identity."""
    entries = {}
    excluded = Counter()

    def add(query, ids, origin):
        if not isinstance(query, str) or not query.strip():
            return
        valid = {g for g in ids if isinstance(g, str) and GENE_ID_PATTERN.fullmatch(g)}
        if not valid:
            return
        key = query.strip().casefold()
        item = entries.setdefault(key, {"query_key": key, "spellings": set(), "origins": defaultdict(set)})
        item["spellings"].add(query.strip())
        item["origins"][origin].update(valid)

    for gene, row in registry.items():
        add(row["gene_symbol"], [gene], "ensembl_symbol")
    with hgnc.open() as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            if row["status"] != "Approved":
                excluded["hgnc_not_approved"] += 1
                continue
            ids = row["ensembl_gene_id"].split("|")
            add(row["symbol"], ids, "hgnc_symbol")
            for column in ("alias_symbol", "prev_symbol"):
                for query in row[column].split("|"):
                    add(query, ids, "hgnc_" + column)
    cache = json.loads(cache_path.read_text())
    for hits in cache.values():
        require(isinstance(hits, list), "cache entries must be hit lists")
        for hit in hits:
            if hit.get("notfound") or hit.get("taxid") != 9606:
                excluded["mygene_notfound_or_unconfirmed_human"] += 1
                continue
            evidence = hit.get("ensembl", [])
            if isinstance(evidence, dict):
                evidence = [evidence]
            ids = [item.get("gene") for item in evidence if isinstance(item, dict)]
            add(hit.get("symbol"), ids, "mygene_symbol")
            add(hit.get("query"), ids, "mygene_query")
            aliases = hit.get("alias", [])
            for alias in [aliases] if isinstance(aliases, str) else aliases:
                add(alias, ids, "mygene_alias")
    result = []
    for key in sorted(entries):
        entry = entries[key]
        origins = {origin: sorted(ids) for origin, ids in sorted(entry["origins"].items())}
        candidates = sorted({g for ids in origins.values() for g in ids})
        current = [g for g in candidates if g in registry]
        result.append({"query_key": key, "spellings": sorted(entry["spellings"]), "origins": origins,
                       "candidate_gene_ids": candidates, "current_gene_ids": current,
                       "noncurrent_gene_ids": [g for g in candidates if g not in registry]})
    return result, dict(excluded)


def draw_cell(indices, *, count, seed, cell):
    """Simple random sampling without replacement, independent for each cell."""
    require(type(count) is int and count > 0, "sample counts must be positive integers")
    amount = min(count, len(indices))
    generator = np.random.Generator(np.random.PCG64(int(fingerprint({"seed": seed, "cell": cell})[:16], 16)))
    return np.sort(generator.choice(indices, size=amount, replace=False))


def sample_populations(rows, graph, degrees, config, output):
    """Visit every nonempty layer/degree/membership cell, then registry cells."""
    sampling = config["sampling"]
    upper = sampling["degree_upper_bounds"]
    require(upper and upper[0] == 0 and all(type(x) is int for x in upper)
            and upper == sorted(set(upper)), "degree bounds must start at zero and increase")
    labels = ["0"] + [f"{upper[i-1]+1}-{v}" for i, v in enumerate(upper[1:], 1)] + [f"{upper[-1]+1}+"]
    split_codes = np.array([SPLITS.index(row["split"]) for row in rows])
    current = np.array([row["in_registry"] for row in rows])
    in_graph = np.array([row["in_graph"] for row in rows])
    graph_positions = np.array([i for i, row in enumerate(rows) if row["in_graph"]])
    require([rows[i]["gene_id"] for i in graph_positions] == graph.genes, "degree column order differs")
    counts = Counter()
    selected_genes = defaultdict(set)
    handles = {split: (output / f"sampling_preview.{split}.jsonl").open("w") for split in sampling["draws"]}
    require(set(handles) <= {"train", "validation"}, "test subjects are cataloged; test previews stay sealed")
    cells = []

    def emit(indices, cell, population, per_split_key):
        for split, allocation in sampling["draws"].items():
            eligible = indices[split_codes[indices] == SPLITS.index(split)]
            if not len(eligible):
                continue
            selected = draw_cell(eligible, count=allocation[per_split_key], seed=sampling["seed"],
                                 cell={**cell, "population": population, "split": split})
            cells.append({**cell, "population": population, "split": split,
                          "population_size": len(eligible), "sample_size": len(selected)})
            for i in selected:
                row = rows[i]
                proposal = {**cell, "population": population, "split": split, "gene_id": row["gene_id"],
                            "split_unit": row["split_unit"], "stratum_population": len(eligible),
                            "stratum_sample_size": len(selected),
                            "inclusion_probability": len(selected) / len(eligible),
                            "inclusion_probability_fraction": [len(selected), len(eligible)],
                            "supervision_generated": False}
                handles[split].write(canonical(proposal) + "\n")
                counts[(split, population)] += 1
                selected_genes[(split, population)].add(row["gene_id"])

    try:
        states = ("registry_layer_present", "registry_outside_layer", "registry_outside_graph",
                  "nonregistry_layer_present", "nonregistry_outside_layer", "nonregistry_outside_graph")
        for layer_index, layer in enumerate(graph.layers):
            all_degree = np.zeros(len(rows), dtype=np.uint32)
            all_degree[graph_positions] = degrees[layer_index]
            state = (~current).astype(np.int8) * 3 + np.where(in_graph, np.where(all_degree > 0, 0, 1), 2)
            bins = np.searchsorted(upper, all_degree, side="left")
            codes = state * len(labels) + bins
            for code in np.unique(codes):
                indices = np.flatnonzero(codes == code)
                membership, bin_id = divmod(int(code), len(labels))
                emit(indices, {"layer_id": layer["layer_name"], "layer_family": layer["layer_name"].split(":")[0],
                               "representation": REPRESENTATION, "membership": states[membership],
                               "degree_bin": labels[bin_id]}, "gene_layer", "per_layer_stratum")
        registry_cells = defaultdict(list)
        symbol_counts = Counter(row["gene_symbol"].casefold() for row in rows if row["gene_symbol"] and row["in_registry"])
        for i, row in enumerate(rows):
            if row["in_registry"]:
                symbol = row["gene_symbol"]
                status = "unnamed" if symbol is None else "unique" if symbol_counts[symbol.casefold()] == 1 else "ambiguous"
                registry_cells[(row["biotype"], row["in_graph"], status)].append(i)
        for (biotype, graph_member, status), indices in sorted(registry_cells.items()):
            emit(np.array(indices), {"biotype": biotype, "in_graph": graph_member, "symbol_status": status},
                 "registry_gene", "per_registry_stratum")
    finally:
        for handle in handles.values():
            handle.close()
    write_jsonl(output / "sampling_cells.jsonl", cells)
    comparisons = {}
    for (split, population), sample_count in sorted(counts.items()):
        selected_cells = [cell for cell in cells if cell["split"] == split and cell["population"] == population]
        population_count = sum(cell["population_size"] for cell in selected_cells)
        dimensions = ("layer_family", "membership", "degree_bin") if population == "gene_layer" else ("biotype", "in_graph", "symbol_status")
        marginals = {}
        for dimension in dimensions:
            source, sample = Counter(), Counter()
            for cell in selected_cells:
                source[cell[dimension]] += cell["population_size"]
                sample[cell[dimension]] += cell["sample_size"]
            marginals[dimension] = [
                {"value": value, "population_count": source[value], "sample_count": sample[value],
                 "population_fraction": source[value] / population_count, "sample_fraction": sample[value] / sample_count}
                for value in sorted(source)]
        comparisons[f"{split}/{population}"] = {
            "population_units": population_count, "sample_units": sample_count,
            "sample_unit_fraction": sample_count / population_count,
            "distinct_gene_fraction": len(selected_genes[(split, population)]) / sum(
                row["split"] == split and (population == "gene_layer" or row["in_registry"]) for row in rows),
            "marginals": marginals}
    return {"policy": "SRS without replacement within every nonempty cell; fixed cell allocations, no token/degree truncation",
            "target_distribution": "min(config allocation, population size) proposals from every nonempty cell; intentional rare-cell oversampling",
            "probability": "first-order inclusion probability n/N; all declared cells visited with probability one",
            "unit": {"gene_layer": "(gene_id, layer_id) in registry/graph union x stored layers",
                     "registry_gene": "one Ensembl release gene"},
            "strata": {"gene_layer": ["layer_id", "membership", "degree_bin", "split"],
                       "registry_gene": ["biotype", "in_graph", "symbol_status", "split"]},
            "cells": len(cells), "rows": {f"{s}/{p}": n for (s, p), n in sorted(counts.items())},
            "distinct_genes": {f"{s}/{p}": len(ids) for (s, p), ids in sorted(selected_genes.items())},
            "source_sample_comparison": comparisons}


def reconcile_flist(graph, path):
    """Inventory comparison only; a changed list cannot replace the stored graph."""
    names = []
    missing_files = []
    with path.open() as handle:
        for line in handle:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.split()
            require(len(fields) >= 2, "malformed comparison flist")
            names.append(fields[1])
            if not Path(fields[0]).is_file():
                missing_files.append(fields[0])
    require(len(names) == len(set(names)), "duplicate layer labels in comparison flist")
    return {"layers": len(names), "overlap": len(set(names) & set(graph.layer_names)),
            "stored_only": sorted(set(graph.layer_names) - set(names)),
            "comparison_only": sorted(set(names) - set(graph.layer_names)), "missing_files": missing_files,
            "use": "provenance comparison only; no substitution or native-label authority"}


def build_foundation(config: dict, root: Path, output: Path):
    """Verify sources, catalog complete populations, and draw reviewable proposals."""
    require(config["schema_version"] == "mentor-rl-source-foundation-config-v1", "unsupported foundation config")
    output.mkdir(parents=True, exist_ok=True)
    sources = {key: pinned(ref, root) for key, ref in config["sources"].items()}
    graph = StoredGraph(sources["graph_manifest"], config["quarantine_gene_ids"])
    registry = {g.gene_id: asdict(g) for g in read_ensembl_gtf(sources["registry_gtf"])}
    require(len(registry) == config["expected"]["registry_genes"] and len(graph.layers) == config["expected"]["layers"],
            "source population counts changed")
    shape = (len(graph.layers), len(graph.genes))
    degrees = np.memmap(output / "layer_degrees.uint32.bin", mode="w+", dtype=np.uint32, shape=shape)
    layer_stats = []
    for i, layer in enumerate(graph.layers):
        degrees[i], stats = graph.audit_matrix(layer)
        positive = degrees[i][degrees[i] > 0]
        layer_stats.append({"layer_id": layer["layer_name"], "layer_index": i,
                            "layer_family": layer["layer_name"].split(":")[0], "representation": REPRESENTATION,
                            "native_direction_verified": False, "original_decimal_weights_verified": False,
                            **stats, "degree_quantiles_present": np.quantile(positive, [0, .25, .5, .75, .95, 1]).tolist() if len(positive) else []})
    degrees.flush()
    aggregate_degree, aggregate_stats = graph.audit_matrix(graph.manifest["files"]["aggregate"])
    require(np.all(aggregate_degree > 0) and np.all(np.any(degrees > 0, axis=0)),
            "gene universe contains isolates; define membership explicitly before proceeding")
    rows = []
    graph_indices = {gene: i for i, gene in enumerate(graph.genes)}
    for gene in sorted(set(registry) | set(graph.genes)):
        unit, split = gene_split(gene, config["split_policy"])
        rows.append({"gene_id": gene, "gene_symbol": registry.get(gene, {}).get("gene_symbol"),
                     "chromosome": registry.get(gene, {}).get("chromosome"), "biotype": registry.get(gene, {}).get("biotype"),
                     "in_registry": gene in registry, "in_graph": gene in graph_indices,
                     "graph_column": graph_indices.get(gene), "split_unit": unit, "split": split})
    write_jsonl(output / "genes.jsonl", rows)
    identities, excluded = identity_catalog(registry, sources["hgnc"], sources["alias_cache"])
    assignments = {r["gene_id"]: r["split"] for r in rows}
    for identity in identities:
        candidate_splits = sorted({assignments[g] for g in identity["candidate_gene_ids"] if g in assignments})
        identity["candidate_splits"] = candidate_splits
        # Never reduce ambiguity by discarding noncurrent or out-of-universe candidates.
        identity["subject_split"] = candidate_splits[0] if len(candidate_splits) == 1 and not identity["noncurrent_gene_ids"] else None
        identity["subject_sampling_eligible"] = identity["subject_split"] is not None
    write_jsonl(output / "identifiers.jsonl", identities)
    write_jsonl(output / "layers.jsonl", layer_stats)
    sampling = sample_populations(rows, graph, degrees, config, output)
    del degrees
    store_names = {p.name for p in graph.root.iterdir() if p.is_file() and p.suffix == ".bin"}
    source_inventory = {name: artifact(graph.member(name)) for name in sorted(store_names | {sources["graph_manifest"].name})}
    write_json(output / "store_inventory.json", source_inventory)
    intersection = set(registry) & set(graph.genes)
    summary = {
        "registry_genes": len(registry), "graph_raw_genes": len(graph.raw_genes), "graph_genes": len(graph.genes),
        "registry_graph_intersection": len(intersection), "registry_outside_graph": len(set(registry) - set(graph.genes)),
        "graph_outside_registry": len(set(graph.genes) - set(registry)), "union_genes": len(rows),
        "layers": len(graph.layers), "layer_families": dict(Counter(r["layer_family"] for r in layer_stats)),
        "registry_biotypes": dict(sorted(Counter(r["biotype"] for r in registry.values()).items())),
        "registry_chromosomes": dict(sorted(Counter(r["chromosome"] for r in registry.values()).items())),
        "registry_unnamed_genes": sum(r["gene_symbol"] is None for r in registry.values()),
        "split_populations": {s: {"union": sum(r["split"] == s for r in rows),
                                  "registry": sum(r["split"] == s and r["in_registry"] for r in rows),
                                  "graph": sum(r["split"] == s and r["in_graph"] for r in rows)} for s in SPLITS},
        "identity_queries": len(identities), "ambiguous_identity_queries": sum(len(r["candidate_gene_ids"]) > 1 for r in identities),
        "cross_split_identity_queries": sum(len(r["candidate_splits"]) > 1 for r in identities),
        "identity_queries_with_noncurrent_ids": sum(bool(r["noncurrent_gene_ids"]) for r in identities),
        "identity_enrichment_exclusions": excluded, "aggregate": aggregate_stats,
        "quarantined_gene_ids": config["quarantine_gene_ids"], "sampling": sampling,
        "original_flist": {"path": graph.manifest["source_flist"], "exists": Path(graph.manifest["source_flist"]).is_file()},
        "comparison_flist": reconcile_flist(graph, sources["comparison_flist"]),
        "limitations": ["Stored edges are a symmetrized float32 projection; original directed arcs and exact source decimals remain unverified.",
                        "Historical raw-source list is unavailable or changed; the comparison list is not a replacement snapshot.",
                        "Splits separate query genes, not neighboring edge facts. Cross-split ambiguous identity queries are excluded as sampling subjects.",
                        "Previews are source-unit proposals without questions, tool trajectories, labels or token filters; native S2 integration is still required."],
    }
    write_json(output / "coverage.json", summary)
    files = {p.name: artifact(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "manifest.json"}
    manifest = {"schema_version": "mentor-rl-source-foundation-v1", "foundation_id": config["foundation_id"],
                "config": config, "config_sha256": fingerprint(config), "population_catalog_complete": True,
                "production_corpus_ready": False, "source_representation": REPRESENTATION,
                "artifacts": files, "implementation": {
                    str(p.relative_to(root)): artifact(p) for p in (
                        Path(__file__), root / "runtime/world_model/sources.py",
                        root / "scripts/build_world_model_source_foundation.py")},
                "sources": config["sources"]}
    manifest["build_id"] = fingerprint(manifest)
    write_json(output / "manifest.json", manifest)
    return manifest


class SourceFoundation:
    """Verified catalog for new corpus generators; no dependency on frozen panels."""

    def __init__(self, directory: Path, root: Path, *, verify_store=True):
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        payload = {k: v for k, v in self.manifest.items() if k != "build_id"}
        require(fingerprint(payload) == self.manifest["build_id"], "foundation manifest digest differs")
        for name, reference in self.manifest["artifacts"].items():
            path = (self.directory / name).resolve()
            require(path.is_relative_to(self.directory.resolve()) and artifact(path) == reference,
                    f"foundation artifact changed: {name}")
        config = self.manifest["config"]
        self.graph = StoredGraph(pinned(config["sources"]["graph_manifest"], root), config["quarantine_gene_ids"])
        if verify_store:
            for name, reference in json.loads((self.directory / "store_inventory.json").read_text()).items():
                require(artifact(self.graph.member(name)) == reference, f"stored source changed: {name}")
        self.genes = {row["gene_id"]: row for row in self.records("genes.jsonl")}
        self.identifiers = {row["query_key"]: row for row in self.records("identifiers.jsonl")}
        self.degrees = np.memmap(self.directory / "layer_degrees.uint32.bin", mode="r", dtype=np.uint32,
                                 shape=(len(self.graph.layers), len(self.graph.genes)))

    def records(self, name):
        with (self.directory / name).open() as handle:
            yield from (json.loads(line) for line in handle)

    def resolve(self, query: str) -> dict | None:
        """Return the whole candidate set, including split restrictions and origins."""
        return self.identifiers.get(query.strip().casefold())

    def subject_pool(self, split: str, *, population="union") -> tuple[str, ...]:
        require(split in SPLITS and population in ("union", "registry", "graph"), "unknown subject pool")
        return tuple(g for g, row in self.genes.items() if row["split"] == split
                     and (population == "union" or row["in_" + population]))

    def scope(self, *, size: int, seed: int, family: str | None = None) -> dict:
        """Sample any stored layer subset, normalized to original manifest order."""
        eligible = [g for g in self.graph.layer_names if family is None or g.split(":")[0] == family]
        require(type(size) is int and 0 < size <= len(eligible), "unattainable layer scope size")
        generator = np.random.Generator(np.random.PCG64(seed))
        chosen = set(generator.choice(eligible, size=size, replace=False))
        count = math.comb(len(eligible), size)
        return {"layer_ids": [g for g in eligible if g in chosen], "representation": REPRESENTATION,
                "scope_population_size": count, "selection_probability": 1 / count,
                "selection_probability_fraction": [1, count], "family_restriction": family}
