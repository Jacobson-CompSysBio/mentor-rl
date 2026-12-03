"""Build the full-brain context lattice: contexts, held-out networks, and per-split views.

Inputs, pinned by `config/full_brain_context_lattice.json`: the multiplex store
and Ethan Prates' network ontology registry (network map and ready DAG).

A context is a set of PEN networks. Its multiplex follows the lattice rule:
the PEN layers define the gene universe, and the store's non-PEN (backbone)
layers are induced on that universe (`runtime/world_model/context_lattice.py`
serves the views). Context IDs follow `brain:<anatomy>:<cell_type>[:<subtype>]:v1`
(see `build_contexts`): every non-empty combination of an anatomy scope and a
cell-type scope from the full-brain part of the ontology DAG is a context, and
widening a field to `all` names one of its parents.

Splits hold out whole networks. The midbrain subtree (config `test_regions`)
is test-only for the flagship unseen-context evaluations; about 10% more
networks go to validation and 10% to test, stratified by network type and
dataset and spread across regions and cell types. A context then has up to
three views: training (its training networks only), validation (training and
validation networks, if it contains a validation network) and test (all its
networks, if it contains a test network). So a held-out network never appears
in a training multiplex, including the unions that contain it.

Outputs in the config's `output_dir`:
- `networks.jsonl`: one row per placed network, with its split;
- `contexts.jsonl`: one row per (context ID, split) view;
- `ontology_terms.jsonl`: the DAG terms above placed networks, with parents;
- `manifest.json`: pinned inputs, counts, the split summary, the overlap
  report and output hashes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

from scripts.build_multiplex_store import file_sha256


REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "config" / "full_brain_context_lattice.json"
TERM_ONTOLOGIES = {"uberon_term": "UBERON", "cl_term": "CL", "pcl_term": "PCL"}
TERM_RELATIONS = {"is_a", "part_of"}
SPLITS = ("train", "validation", "test")


def pinned_path(entry: dict[str, str]) -> Path:
    """Resolve a pinned input and check its hash."""

    path = Path(entry["path"])
    path = path if path.is_absolute() else REPO_ROOT / path
    digest = file_sha256(path)
    if digest != entry["sha256"]:
        raise ValueError(f"{path} has hash {digest}, not the pinned {entry['sha256']}.")
    return path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def stable_hash(*parts: object) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


class Registry:
    """The ready DAG: nodes, upward edges, and term depths."""

    def __init__(self, nodes: list[dict[str, str]], edges: list[dict[str, str]]):
        self.nodes = {node["Node_ID"]: node for node in nodes}
        self.parents: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for edge in edges:
            self.parents[edge["Source_Node_ID"]].append((edge["Predicate"], edge["Target_Node_ID"]))

    def is_term(self, node_id: str) -> bool:
        return self.nodes.get(node_id, {}).get("Node_Type") in TERM_ONTOLOGIES

    def ancestors(self, start: str, first_predicates: set[str] | None = None) -> set[str]:
        """All nodes above `start`; optionally only through the given first-step predicates."""

        frontier = [parent for predicate, parent in self.parents[start]
                    if first_predicates is None or predicate in first_predicates]
        seen: set[str] = set()
        while frontier:
            node = frontier.pop()
            if node not in seen:
                seen.add(node)
                frontier.extend(parent for _, parent in self.parents[node])
        return seen

    @lru_cache(maxsize=None)
    def depth(self, term: str) -> int:
        """Longest is_a/part_of path from a root term down to `term`."""

        parents = [parent for predicate, parent in self.parents[term]
                   if predicate in TERM_RELATIONS and self.is_term(parent)]
        return 1 + max((self.depth(parent) for parent in parents), default=-1)

    def term_record(self, term: str) -> dict[str, str]:
        node = self.nodes[term]
        return {"id": term, "label": node["Node_Label"], "ontology": TERM_ONTOLOGIES[node["Node_Type"]],
                "release": node.get("Ontology_Release", "")}


def place_networks(store: dict[str, Any], registry: Registry, network_map: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    """Match each store PEN layer to its registry network by source directory."""

    pen_families = set(store["construction"]["pen_families"])
    map_by_directory = {row["Directory_Address"].rstrip("/"): row for row in network_map}
    dag_by_directory = {node["Node_Label"].rstrip("/"): node_id
                        for node_id, node in registry.nodes.items() if node["Node_Type"] == "network"}
    directories = sorted(map_by_directory, key=len, reverse=True)

    placed, excluded = [], []
    for layer in store["layers"]:
        if layer["family"] not in pen_families:
            continue
        directory = next((d for d in directories if layer["source_path"].startswith(d + "/")), None)
        if directory is None:
            raise ValueError(f"Store layer {layer['layer_name']} is not under any registry network directory.")
        row = map_by_directory[directory]
        node_id = dag_by_directory.get(directory)
        if node_id is None:
            excluded.append({"layer_name": layer["layer_name"], "final_dag_status": row["Final_DAG_Status"],
                             "reason": row["Final_DAG_Reason"]})
            continue
        placed.append({
            "layer_name": layer["layer_name"],
            "layer_index": layer["layer_index"],
            "dag_node": node_id,
            "registry_network_key": row["Network_Key"],
            "directory_address": directory,
            "network_type": row["Network_Type"],
            "sample_source": row["Sample_Source"],
            "anatomy_term": {"id": row["Anatomy_Decided_Term_ID"], "label": row["Anatomy_Decided_Term_Label"]},
            "cell_term": ({"id": row["Final_Cell_Term_ID"], "label": row["Final_Cell_Term_Label"]}
                          if row["Final_Cell_Term_ID"] else None),
        })
    return placed, excluded


def largest_remainder(total: int, weights: dict[str, int]) -> dict[str, int]:
    """Split `total` across keys in proportion to their weights."""

    weight_sum = sum(weights.values())
    raw = {key: total * value / weight_sum for key, value in weights.items()}
    quota = {key: int(value) for key, value in raw.items()}
    for key in sorted(raw, key=lambda k: (-(raw[k] - quota[k]), k))[: total - sum(quota.values())]:
        quota[key] += 1
    return quota


def assign_splits(networks: list[dict], registry: Registry, settings: dict[str, Any]) -> dict[str, str]:
    """Hold out the test regions whole, then stratified validation and test networks."""

    seed = settings["seed"]
    region = {n["layer_name"]: n["anatomy_term"]["id"] for n in networks}
    cell = {n["layer_name"]: (n["cell_term"] or {}).get("id", "bulk_tissue") for n in networks}
    stratum = {n["layer_name"]: tuple(n[key] for key in settings["strata"]) for n in networks}
    region_total = Counter(region.values())
    cell_total = Counter(cell.values())

    split: dict[str, str] = {}
    test_regions = set(settings["test_regions"])
    for network in networks:
        anatomy = registry.ancestors(network["dag_node"], {"has_anatomy_address"})
        if anatomy & test_regions:
            split[network["layer_name"]] = "test"

    held_region = Counter(region[name] for name in split)
    held_cell = Counter(cell[name] for name in split)

    def eligible(name: str) -> bool:
        r, c = region[name], cell[name]
        if region_total[r] >= 4 and region_total[r] - held_region[r] - 1 < settings["min_region_train_fraction"] * region_total[r]:
            return False
        return cell_total[c] >= 2 and cell_total[c] - held_cell[c] - 1 >= 1

    remaining = [n["layer_name"] for n in networks if n["layer_name"] not in split]
    shortfalls = {}
    for split_name, fraction in (("validation", settings["validation_fraction"]), ("test", settings["test_fraction"])):
        pool = [name for name in remaining if name not in split]
        quotas = largest_remainder(round(fraction * len(networks)), Counter(stratum[name] for name in pool))
        for group, quota in sorted(quotas.items()):
            candidates = sorted((name for name in pool if stratum[name] == group),
                                key=lambda name: stable_hash(seed, split_name, name))
            for _ in range(quota):
                options = [name for name in candidates if name not in split and eligible(name)]
                if not options:
                    shortfalls[f"{split_name}:{'/'.join(group)}"] = quota
                    break
                choice = min(options, key=lambda name: (held_region[region[name]], held_cell[cell[name]],
                                                         stable_hash(seed, split_name, name)))
                split[choice] = split_name
                held_region[region[choice]] += 1
                held_cell[cell[choice]] += 1
    if shortfalls:
        raise ValueError(f"Not enough eligible networks for: {shortfalls}")
    return {n["layer_name"]: split.get(n["layer_name"], "train") for n in networks}


def store_layer_arrays(store_dir: Path, layer: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    indptr = np.fromfile(store_dir / layer["indptr_file"], dtype=np.uint64)
    indices = np.fromfile(store_dir / layer["indices_file"], dtype=np.uint32)
    return indptr, indices


def overlap_report(store_dir: Path, store: dict[str, Any], networks: list[dict], split: dict[str, str]) -> dict[str, Any]:
    """For each held-out network, its largest edge and gene Jaccard with any training network."""

    layers = {layer["layer_name"]: layer for layer in store["layers"]}
    num_genes = store["num_genes"]
    edge_keys, node_rows = [], []
    for network in networks:
        indptr, indices = store_layer_arrays(store_dir, layers[network["layer_name"]])
        rows = np.repeat(np.arange(num_genes, dtype=np.uint64), np.diff(indptr).astype(np.int64))
        upper = rows <= indices
        edge_keys.append(rows[upper] * np.uint64(num_genes) + indices[upper].astype(np.uint64))
        node_rows.append(np.flatnonzero(np.diff(indptr)))
    columns, inverse = np.unique(np.concatenate(edge_keys), return_inverse=True)
    offsets = np.cumsum([0] + [len(keys) for keys in edge_keys])
    edge_matrix = sparse.csr_matrix((np.ones(len(inverse), dtype=np.float32), inverse, offsets),
                                    shape=(len(networks), len(columns)))
    node_matrix = sparse.csr_matrix((np.ones(sum(map(len, node_rows)), dtype=np.float32), np.concatenate(node_rows),
                                     np.cumsum([0] + [len(rows) for rows in node_rows])), shape=(len(networks), num_genes))

    names = [network["layer_name"] for network in networks]
    train = [i for i, name in enumerate(names) if split[name] == "train"]

    def jaccard(matrix: sparse.csr_matrix, i: int) -> np.ndarray:
        sizes = np.asarray(matrix.sum(axis=1)).ravel()
        shared = (matrix[train] @ matrix[i].T).toarray().ravel()
        return shared / (sizes[train] + sizes[i] - shared)

    per_network = {}
    for i, name in enumerate(names):
        if split[name] == "train":
            continue
        edges, genes = jaccard(edge_matrix, i), jaccard(node_matrix, i)
        per_network[name] = {
            "split": split[name],
            "max_edge_jaccard": round(float(edges.max()), 4),
            "closest_training_network": names[train[int(edges.argmax())]],
            "max_gene_jaccard": round(float(genes.max()), 4),
        }
    summary = {}
    for split_name in ("validation", "test"):
        values = [row["max_edge_jaccard"] for row in per_network.values() if row["split"] == split_name]
        summary[split_name] = {"networks": len(values), "median_max_edge_jaccard": round(float(np.median(values)), 4),
                               "max_max_edge_jaccard": round(float(np.max(values)), 4)}
    return {"summary": summary, "networks": per_network,
            "note": "Jaccard over undirected PEN edges (and over layer genes) against the most similar training network; the shared backbone is excluded."}


def axis_scopes(networks: list[dict], registry: Registry, first_predicates: set[str]) -> tuple[dict[frozenset, str], dict[str, set[str]]]:
    """Distinct network sets of one axis's ontology terms, each named by its most specific term.

    Returns ({network set: representative term}, {term: its networks}). A set
    that holds every network is left out: the grammar writes it as `all`.
    """

    term_networks: dict[str, set[str]] = defaultdict(set)
    for network in networks:
        for node in registry.ancestors(network["dag_node"], first_predicates):
            if registry.is_term(node):
                term_networks[node].add(network["layer_name"])
    everyone = frozenset(network["layer_name"] for network in networks)

    def specificity(term: str) -> tuple:
        return registry.depth(term), -len(registry.nodes[term]["Node_Label"]), term

    representatives: dict[frozenset, str] = {}
    for term, members in term_networks.items():
        members = frozenset(members)
        if members != everyone and (members not in representatives
                                    or specificity(term) > specificity(representatives[members])):
            representatives[members] = term
    return representatives, term_networks


def field_slug(label: str) -> str:
    """Slug of an ontology label, with immediately repeated word runs removed.

    Some PCL labels repeat their class name ("Hippocampal CA1-3 hippocampal
    CA1-3 neuron"); the repeat carries no meaning in an ID.
    """

    tokens = slug(label).split("_")
    changed = True
    while changed:
        changed = False
        for width in (3, 2, 1):
            for start in range(len(tokens) - 2 * width + 1):
                if tokens[start:start + width] == tokens[start + width:start + 2 * width]:
                    del tokens[start + width:start + 2 * width]
                    changed = True
                    break
            if changed:
                break
    return "_".join(tokens)


def native_subtype(layer_name: str) -> str:
    """The native cell-type path of a layer tag (or its region path for bulk tissue), as a slug."""

    family, organ, *rest = layer_name.split(":")
    return slug("_".join(rest if family == "bulkPEN" else rest[1:]))


def build_contexts(networks: list[dict], split: dict[str, str], registry: Registry, store: dict[str, Any],
                   store_dir: Path, store_sha256: str, max_networks: int) -> tuple[list[dict], dict[str, set[str]], dict]:
    """Name every anatomy x cell-type context with the grammar and build its per-split views.

    Context IDs read `brain:<anatomy>:<cell_type>[:<subtype>]:v1`. Each field
    is the slug of the most specific ontology term for the networks it
    selects; `all` widens a field and `bulk` selects bulk-tissue networks.
    Every non-empty combination is a context, so widening any field of an ID
    names one of its parents. When several combinations select the same
    networks, the most specific one is the canonical ID and the rest are
    aliases. A network that shares its anatomy and cell-type terms with
    another network gets its own leaf context with a native subtype field.
    """

    by_name = {network["layer_name"]: network for network in networks}
    layer_order = {layer["layer_name"]: layer["layer_index"] for layer in store["layers"]}
    pen_families = set(store["construction"]["pen_families"])
    backbone = [layer["layer_name"] for layer in store["layers"] if layer["family"] not in pen_families]
    everyone = frozenset(by_name)

    anatomy, anatomy_terms = axis_scopes(networks, registry, {"has_anatomy_address"})
    cells, cell_terms = axis_scopes(networks, registry, {"has_general_cell_address", "has_effective_cell_context"})
    bulk = frozenset(name for name, network in by_name.items() if network["cell_term"] is None)

    def field(term: str | None, value: str, members: frozenset) -> dict[str, Any]:
        return {"slug": value, "term": registry.term_record(term) if term else None, "members": members}

    anatomy_fields = [field(None, "all", everyone)] + [
        field(term, field_slug(registry.nodes[term]["Node_Label"]), members) for members, term in anatomy.items()]
    cell_fields = [field(None, "all", everyone), field(None, "bulk", bulk)] + [
        field(term, field_slug(registry.nodes[term]["Node_Label"]), members) for members, term in cells.items()]
    for axis in (anatomy_fields, cell_fields):
        if len({f["slug"] for f in axis}) != len(axis):
            raise ValueError("Two context-field terms share a slug.")

    def rank(value: dict[str, Any]) -> int:
        if value["slug"] == "all":
            return -1
        return 0 if value["term"] is None else 1 + registry.depth(value["term"]["id"])

    combinations: dict[frozenset, list[tuple[dict, dict]]] = defaultdict(list)
    for anatomy_field in anatomy_fields:
        for cell_field in cell_fields:
            members = anatomy_field["members"] & cell_field["members"]
            if members:
                combinations[members].append((anatomy_field, cell_field))

    def context_id(anatomy_field: dict, cell_field: dict, subtype: str | None = None) -> str:
        return ":".join(["brain", anatomy_field["slug"], cell_field["slug"], *([subtype] if subtype else []), "v1"])

    contexts: dict[frozenset, dict[str, Any]] = {}
    for members, pairs in combinations.items():
        pairs.sort(key=lambda pair: (rank(pair[0]), rank(pair[1]), context_id(*pair)), reverse=True)
        best_anatomy, best_cell = pairs[0]
        contexts[members] = {"context_id": context_id(best_anatomy, best_cell), "anatomy": best_anatomy,
                             "cell_type": best_cell, "subtype": None, "leaf": len(members) == 1,
                             "aliases": sorted(context_id(*pair) for pair in pairs[1:])}

    def own_field(axis: list[dict], term_networks: dict[str, set[str]], term_id: str | None, default: str) -> dict:
        if term_id is None:
            return next(f for f in axis if f["slug"] == default)
        members = frozenset(term_networks[term_id])
        return next(f for f in axis if f["members"] == members)

    for name, network in by_name.items():
        if frozenset({name}) in contexts:
            continue
        anatomy_field = own_field(anatomy_fields, anatomy_terms, network["anatomy_term"]["id"], "all")
        cell_field = own_field(cell_fields, cell_terms, (network["cell_term"] or {}).get("id"), "bulk")
        contexts[frozenset({name})] = {"context_id": context_id(anatomy_field, cell_field, native_subtype(name)),
                                       "anatomy": anatomy_field, "cell_type": cell_field,
                                       "subtype": native_subtype(name), "leaf": True, "aliases": []}
    if len({c["context_id"] for c in contexts.values()}) != len(contexts):
        raise ValueError("Context IDs collide.")

    genes_by_layer = {}
    for layer in store["layers"]:
        if layer["layer_name"] in by_name:
            genes_by_layer[layer["layer_name"]] = np.diff(store_layer_arrays(store_dir, layer)[0]) > 0

    rows = []
    for members, context in contexts.items():
        for split_name in SPLITS:
            allowed = {"train": {"train"}, "validation": {"train", "validation"}, "test": set(SPLITS)}[split_name]
            view = [name for name in members if split[name] in allowed]
            if not view or (split_name != "train" and not any(split[name] == split_name for name in view)):
                continue
            pen_layers = sorted(view, key=layer_order.__getitem__)
            rows.append({
                "multiplex_id": context["context_id"],
                "split": split_name,
                "graph_version": stable_hash({"store_manifest_sha256": store_sha256, "layers": backbone + pen_layers,
                                              "rule": "pen_universe_induction_v1"}),
                "anatomy": {"slug": context["anatomy"]["slug"], "term": context["anatomy"]["term"]},
                "cell_type": {"slug": context["cell_type"]["slug"], "term": context["cell_type"]["term"]},
                "subtype": context["subtype"],
                "leaf": context["leaf"],
                "aliases": context["aliases"],
                "network_count": len(pen_layers),
                "within_s2_cap": len(pen_layers) <= max_networks,
                "num_genes": int(np.count_nonzero(np.logical_or.reduce([genes_by_layer[name] for name in pen_layers]))),
                "pen_layers": pen_layers,
                "backbone_layers": backbone,
                "held_out_networks": [name for name in pen_layers if split[name] != "train"],
            })
    rows.sort(key=lambda r: (SPLITS.index(r["split"]), -r["network_count"], r["multiplex_id"]))

    term_networks = defaultdict(set)
    for mapping in (anatomy_terms, cell_terms):
        for term, members in mapping.items():
            term_networks[term] |= members
    vocabulary = {
        "anatomy": [{"slug": f["slug"], "term": f["term"], "networks": len(f["members"])} for f in anatomy_fields],
        "cell_type": [{"slug": f["slug"], "term": f["term"], "networks": len(f["members"])} for f in cell_fields],
    }
    return rows, term_networks, vocabulary


def write_jsonl(path: Path, rows: list[dict]) -> str:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    return file_sha256(path)


def build_lattice(config_path: Path, out_dir: Path | None = None) -> dict[str, Any]:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    store_manifest_path = pinned_path(config["store_manifest"])
    store_dir = store_manifest_path.parent
    store = json.loads(store_manifest_path.read_text(encoding="utf-8"))
    if store["format_version"] != "mentor-rl-multiplex-store-v3":
        raise ValueError("The context lattice needs a v3 store (directed layers, float64 weights).")
    registry = Registry(read_tsv(pinned_path(config["registry"]["dag_nodes"])),
                        read_tsv(pinned_path(config["registry"]["dag_edges"])))
    network_map = read_tsv(pinned_path(config["registry"]["network_map"]))

    networks, excluded = place_networks(store, registry, network_map)
    split = assign_splits(networks, registry, config["split"])
    for network in networks:
        network["split"] = split[network["layer_name"]]
    overlap = overlap_report(store_dir, store, networks, split)
    contexts, term_networks, vocabulary = build_contexts(networks, split, registry, store, store_dir,
                                                         config["store_manifest"]["sha256"], config["s2_max_networks"])

    terms = []
    for term in sorted(term_networks):
        parents = [{"id": parent, "relation": predicate} for predicate, parent in registry.parents[term]
                   if predicate in TERM_RELATIONS and parent in term_networks]
        terms.append({**registry.term_record(term), "depth": registry.depth(term), "parents": sorted(parents, key=lambda p: p["id"])})

    target = out_dir or REPO_ROOT / config["output_dir"]
    target.mkdir(parents=True, exist_ok=True)
    files = {
        "networks.jsonl": write_jsonl(target / "networks.jsonl", [{k: v for k, v in n.items() if k != "dag_node"} for n in networks]),
        "contexts.jsonl": write_jsonl(target / "contexts.jsonl", contexts),
        "ontology_terms.jsonl": write_jsonl(target / "ontology_terms.jsonl", terms),
    }
    count = lambda rows, **match: sum(1 for row in rows if all(row[k] == v for k, v in match.items()))
    manifest = {
        "schema_version": "mentor-rl-context-lattice-v1",
        "lattice_id": config["lattice_id"],
        "config": {"path": str(config_path), "sha256": file_sha256(config_path), "content": config},
        "store_dir": str(store_dir.relative_to(REPO_ROOT)) if store_dir.is_relative_to(REPO_ROOT) else str(store_dir),
        "construction": {
            "context": "a set of PEN networks; its PEN layers define the gene universe and every backbone layer is induced on it",
            "context_id_grammar": "brain:<anatomy>:<cell_type>[:<subtype>]:v1",
            "fields": ("anatomy and cell_type are slugs of the most specific UBERON or CL/PCL term for the networks "
                       "they select; 'all' widens a field; 'bulk' selects bulk-tissue networks; subtype is the native "
                       "cell-type path, used only when networks share both terms"),
            "sources": "every non-empty anatomy x cell-type combination, plus a leaf for each network that needs a subtype",
            "views": "train = training networks only; validation = training and validation networks; test = all networks",
        },
        "vocabulary": vocabulary,
        "networks": {
            "placed": len(networks),
            "excluded_not_ready": excluded,
            "by_split": dict(Counter(split.values())),
            "by_split_and_stratum": {f"{s}:{t}/{src}": c for (s, t, src), c in sorted(Counter(
                (n["split"], n["network_type"], n["sample_source"]) for n in networks).items())},
            "test_regions": [registry.term_record(term) for term in config["split"]["test_regions"]],
        },
        "contexts": {
            "distinct": len({row["multiplex_id"] for row in contexts}),
            **{split_name: {"views": count(contexts, split=split_name),
                            "within_s2_cap": count(contexts, split=split_name, within_s2_cap=True),
                            "leaf": count(contexts, split=split_name, leaf=True)}
               for split_name in SPLITS},
        },
        "ontology_terms": len(terms),
        "overlap": overlap,
        "files": files,
        "implementation": {path: file_sha256(REPO_ROOT / path) for path in
                           ("scripts/build_context_lattice.py", "runtime/world_model/context_lattice.py")},
    }
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--out-dir", default=None, help="Overrides the config's output_dir.")
    args = parser.parse_args()
    manifest = build_lattice(Path(args.config), Path(args.out_dir) if args.out_dir else None)
    print(json.dumps({"networks": manifest["networks"]["by_split"], "contexts": manifest["contexts"],
                      "overlap": manifest["overlap"]["summary"]}, indent=1))


if __name__ == "__main__":
    main()
