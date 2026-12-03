"""Independent small-source checks for population truth, splits and sampling."""
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.sparse import coo_matrix

from runtime.world_model import source_foundation as foundation


ROOT = Path(__file__).resolve().parents[1]
POLICY = {"seed": 20261028, "buckets": {"train": 8, "validation": 1, "test": 1}}


def reference(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.fixture
def source_config(tmp_path):
    genes = [f"ENSG{i:011d}" for i in range(1, 41)]
    gtf = tmp_path / "genes.gtf.gz"
    with gzip.open(gtf, "wt") as handle:
        for i, gene in enumerate(genes):
            symbol = ' gene_name "SHARED";' if i < 2 else f' gene_name "S{i}";' if i % 2 else ""
            handle.write(f'1\tfixture\tgene\t1\t2\t.\t+\t.\tgene_id "{gene}"; gene_biotype "coding";{symbol}\n')
    # Sample graph IDs across split pools without consulting any question panel.
    selected = [next(g for g in genes if foundation.gene_split(g, POLICY)[1] == split)
                for split in foundation.SPLITS] + genes[20:24]
    graph_only = "ENSG00000009999"
    raw_genes = sorted(set(selected + [graph_only, "source", "target"]))
    graph_dir = tmp_path / "store"
    graph_dir.mkdir()

    def strings(values, prefix):
        encoded = [value.encode() for value in values]
        data, offsets = prefix + "_data.bin", prefix + "_offsets.bin"
        (graph_dir / data).write_bytes(b"".join(encoded))
        np.array([0, *np.cumsum([len(value) for value in encoded])], dtype=np.uint64).tofile(graph_dir / offsets)
        return {"data_file": data, "offsets_file": offsets}

    def save(matrix, prefix):
        matrix.sort_indices()
        result = {"stored_nnz": matrix.nnz, "undirected_edge_count": matrix.nnz // 2}
        for key, values, dtype in (("indptr", matrix.indptr, np.uint64),
                                   ("indices", matrix.indices, np.uint32), ("weights", matrix.data, np.float32)):
            name = prefix + "_" + key + ".bin"
            values.astype(dtype).tofile(graph_dir / name)
            result[key + "_file"] = name
        return result

    def matrix(edges):
        positions = {gene: i for i, gene in enumerate(raw_genes)}
        directed = [(positions[a], positions[b], weight) for a, b, weight in edges
                    for a, b in ((a, b), (b, a))]
        return coo_matrix(([e[2] for e in directed], ([e[0] for e in directed], [e[1] for e in directed])),
                          shape=(len(raw_genes), len(raw_genes)), dtype=np.float32).tocsr()

    valid = [g for g in raw_genes if g not in ("source", "target")]
    edges = [[(valid[0], valid[1], 0.0), (valid[1], graph_only, .5),
              (valid[0], "source", .1), ("source", "target", 1.0)],
             [(valid[0], valid[2], .75), (valid[2], graph_only, 1.0)],
             [(a, b, .25) for a, b in zip(valid, valid[1:] + valid[:1])]]
    names = ["HumanNetV3:a", "TFs:brain", "scPEN:brain:a:cell"]
    matrices = [matrix(e) for e in edges]
    layers = [{"layer_index": i, "layer_name": name, "node_count": int(np.count_nonzero(np.diff(mat.indptr))),
               **save(mat, f"layer_{i:04}")} for i, (name, mat) in enumerate(zip(names, matrices))]
    metadata = strings(names, "layers")
    for key, field, dtype in (("node_counts_file", "node_count", np.uint32),
                               ("stored_nnz_file", "stored_nnz", np.uint64),
                               ("undirected_edge_counts_file", "undirected_edge_count", np.uint64)):
        metadata[key] = key + ".bin"
        np.array([layer[field] for layer in layers], dtype=dtype).tofile(graph_dir / metadata[key])
    manifest = {"dtypes": {"indices": "uint32", "indptr": "uint64", "weights": "float32"},
                "num_genes": len(raw_genes), "num_layers": len(layers), "layers": layers,
                "source_flist": str(tmp_path / "missing.flist"),
                "files": {"binary_metadata": {"genes": strings(raw_genes, "genes"), "layers": metadata},
                          "aggregate": save(sum(matrices), "aggregate")}}
    foundation.write_json(graph_dir / "manifest.json", manifest)
    hgnc = tmp_path / "hgnc.tsv"
    with hgnc.open("w") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=["status", "ensembl_gene_id", "symbol", "alias_symbol", "prev_symbol"])
        writer.writeheader()
        for i, gene in enumerate(genes):
            writer.writerow({"status": "Approved", "ensembl_gene_id": gene, "symbol": f"H{i}",
                             "alias_symbol": "SHARED_ALIAS" if i < 2 else "", "prev_symbol": ""})
    cache = tmp_path / "cache.json"
    cross_genes = [next(g for g in genes if foundation.gene_split(g, POLICY)[1] == s) for s in ("train", "validation")]
    foundation.write_json(cache, {"alias::cross": [{"taxid": 9606, "ensembl": [{"gene": g} for g in cross_genes],
                                                  "query": "CROSS", "symbol": "M", "alias": ["CROSS"]}],
                                  "nonhuman": [{"taxid": 10090, "ensembl": {"gene": genes[0]}, "alias": ["WRONG_SPECIES"]}],
                                  "stale": [{"taxid": 9606, "ensembl": [{"gene": genes[0]}, {"gene": graph_only}], "alias": "STALE"}]})
    flist = tmp_path / "current.flist"
    flist.write_text(f"{gtf}\t{names[0]}\n{gtf}\tNEW:layer\n")
    return {"schema_version": "mentor-rl-source-foundation-config-v1", "foundation_id": "fixture",
            "sources": {"graph_manifest": reference(graph_dir / "manifest.json"), "registry_gtf": reference(gtf),
                        "hgnc": reference(hgnc), "alias_cache": reference(cache), "comparison_flist": reference(flist)},
            "expected": {"registry_genes": len(genes), "layers": len(layers)},
            "quarantine_gene_ids": ["source", "target"], "split_policy": POLICY,
            "sampling": {"seed": 19, "degree_upper_bounds": [0, 1, 4, 16],
                         "draws": {"train": {"per_layer_stratum": 2, "per_registry_stratum": 2},
                                   "validation": {"per_layer_stratum": 2, "per_registry_stratum": 2}}}}


@pytest.fixture
def built(source_config, tmp_path):
    output = tmp_path / "foundation"
    manifest = foundation.build_foundation(source_config, ROOT, output)
    return source_config, output, manifest


def test_historical_gene_split_compatibility():
    # Independent serialization, including non-ASCII-free settings and key order.
    for gene in [f"ENSG{i:011d}" for i in range(1000)]:
        digest = hashlib.sha256(f'{{"gene_id":"{gene}","seed":20261028}}'.encode()).hexdigest()
        bucket = int(digest[:16], 16) % 10
        expected = "train" if bucket < 8 else "validation" if bucket == 8 else "test"
        assert foundation.gene_split(gene, json.loads(json.dumps(POLICY, sort_keys=True))) == (digest, expected)


def test_full_catalog_and_quarantine(built):
    config, output, _ = built
    rows = lines(output / "genes.jsonl")
    assert sum(r["in_registry"] for r in rows) == config["expected"]["registry_genes"]
    assert sum(not r["in_registry"] for r in rows) == 1
    assert {r["split"] for r in rows} == set(foundation.SPLITS)
    assert all(r["gene_id"] not in ("source", "target") for r in rows)
    assert any(r["in_registry"] and not r["in_graph"] for r in rows)
    coverage = json.loads((output / "coverage.json").read_text())
    assert coverage["comparison_flist"]["overlap"] == 1
    assert len(coverage["comparison_flist"]["stored_only"]) == 2
    assert coverage["aggregate"]["quarantined_arcs"] == 4


def test_exact_neighbor_truth_zero_weight_paging_and_direction(built):
    config, output, _ = built
    view = foundation.SourceFoundation(output, ROOT)
    graph = view.graph
    gene = graph.genes[0]
    result = graph.neighbors("HumanNetV3:a", gene)
    assert result["total_count"] == 1  # Quarantined endpoint was removed; stored zero retained.
    assert result["neighbors"] == [{"gene_id": graph.genes[1], "weight": 0.0}]
    page = graph.neighbors("scPEN:brain:a:cell", gene, limit=1)
    assert not page["complete"] and page["has_more"] and page["next_offset"] == 1
    terminal = graph.neighbors("scPEN:brain:a:cell", gene, offset=2, limit=1)
    assert terminal["neighbors"] == [] and not terminal["complete"] and not terminal["has_more"]
    for direction in ("in", "out", "undirected"):
        with pytest.raises(ValueError, match="incident queries only"):
            graph.neighbors("TFs:brain", gene, direction=direction)


def test_candidate_sets_keep_ambiguity_taxonomy_and_split_boundaries(built):
    _, output, _ = built
    view = foundation.SourceFoundation(output, ROOT)
    assert view.resolve("wrong_species") is None
    assert len(view.resolve("shared")["candidate_gene_ids"]) == 2
    cross = view.resolve("cRoSs")
    assert set(cross["candidate_splits"]) == {"train", "validation"}
    assert not cross["subject_sampling_eligible"] and cross["subject_split"] is None
    stale = view.resolve("STALE")
    assert stale["noncurrent_gene_ids"] == ["ENSG00000009999"]
    assert not stale["subject_sampling_eligible"]


def test_previews_match_independent_population_counts_and_inclusion_probabilities(built):
    _, output, _ = built
    view = foundation.SourceFoundation(output, ROOT)
    catalogs = list(view.genes.values())
    for split in ("train", "validation"):
        proposals = list(view.records(f"sampling_preview.{split}.jsonl"))
        graph_proposals = [p for p in proposals if p["population"] == "gene_layer"]
        assert {p["layer_id"] for p in graph_proposals} == set(view.graph.layer_names)
        assert len({(p["gene_id"], p["layer_id"]) for p in graph_proposals}) == len(graph_proposals)
        for proposal in graph_proposals:
            layer = proposal["layer_id"]
            # Count directly from queryable CSR truth, not the constructor's degree bins.
            def belongs(row):
                if row["split"] != split:
                    return False
                count = view.graph.neighbors(layer, row["gene_id"])["total_count"] if row["in_graph"] else 0
                prefix = "registry_" if row["in_registry"] else "nonregistry_"
                state = "layer_present" if count else "outside_layer" if row["in_graph"] else "outside_graph"
                degree_bin = "0" if count == 0 else "1-1" if count == 1 else "2-4" if count <= 4 else "5-16" if count <= 16 else "17+"
                return prefix + state == proposal["membership"] and degree_bin == proposal["degree_bin"]
            population = [r for r in catalogs if belongs(r)]
            assert len(population) == proposal["stratum_population"]
            assert proposal["gene_id"] in {r["gene_id"] for r in population}
            assert proposal["inclusion_probability"] == min(2, len(population)) / len(population)
            assert not proposal["supervision_generated"]
    train = {p["gene_id"] for p in view.records("sampling_preview.train.jsonl")}
    validation = {p["gene_id"] for p in view.records("sampling_preview.validation.jsonl")}
    assert not train & validation
    assert not (output / "sampling_preview.test.jsonl").exists()


def test_identical_rebuild_and_scope_sampling(built, tmp_path):
    config, output, manifest = built
    rebuilt = tmp_path / "rebuild"
    assert foundation.build_foundation(config, ROOT, rebuilt) == manifest
    view = foundation.SourceFoundation(output, ROOT)
    assert view.scope(size=2, seed=13) == view.scope(size=2, seed=13)
    scope = view.scope(size=2, seed=14)
    assert scope["selection_probability_fraction"] == [1, 3]
    assert scope["layer_ids"] == [g for g in view.graph.layer_names if g in scope["layer_ids"]]
    assert view.scope(size=1, seed=2, family="TFs")["layer_ids"] == ["TFs:brain"]
    with pytest.raises(ValueError, match="unattainable"):
        view.scope(size=2, seed=2, family="TFs")


def test_source_and_artifact_tampering_fail_closed(built):
    _, output, _ = built
    view = foundation.SourceFoundation(output, ROOT)
    weights = view.graph.member(view.graph.layers[0]["weights_file"])
    raw = weights.read_bytes()
    weights.write_bytes(b"\x00" * len(raw))
    with pytest.raises(ValueError, match="stored source changed"):
        foundation.SourceFoundation(output, ROOT)
    weights.write_bytes(raw)
    with (output / "genes.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(ValueError, match="foundation artifact changed"):
        foundation.SourceFoundation(output, ROOT)


def test_invalid_ids_and_asymmetric_sources_are_rejected(source_config):
    path = Path(source_config["sources"]["graph_manifest"]["path"])
    with pytest.raises(ValueError, match="unexpected invalid"):
        foundation.StoredGraph(path, [])
    graph = foundation.StoredGraph(path, ["source", "target"])
    weights = graph.member(graph.layers[0]["weights_file"])
    values = np.fromfile(weights, dtype=np.float32)
    values[0] += 2
    values.tofile(weights)
    with pytest.raises(ValueError, match="not exactly symmetric"):
        graph.audit_matrix(graph.layers[0])
