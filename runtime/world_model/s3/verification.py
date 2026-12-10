"""Verify the rendered S3 wire, native evidence and held-out scoring independently."""

from collections import Counter
import json

import numpy as np
from jsonschema import Draft7Validator
from scipy.sparse.csgraph import dijkstra

from .traces import TOOL_DEFINITIONS
from ..s2_production_adapter import evaluation_target
from ..s2_reasoning_checks_v4 import unseen_values
from ..source_foundation import require
from scripts.evaluate_world_model_s2 import score_s2_record


SCHEMAS = {tool["function"]["name"]: Draft7Validator(tool["function"]["parameters"]) for tool in TOOL_DEFINITIONS}
VOCABULARY = {field for schema in SCHEMAS.values() for field in schema.schema["properties"]}


def native_support(view, layers, source, target):
    store = view.store
    a, b = store.gene_index.get(source), store.gene_index.get(target)
    if a is None or b is None or not (view.universe[a] and view.universe[b]):
        return []
    supporting = []
    for layer in layers:
        ptr, values, _ = store.csr(layer)
        low, high = int(ptr[a]), int(ptr[a + 1])
        position = low + int(np.searchsorted(values[low:high], b))
        if position < high and values[position] == b:
            supporting.append(layer)
    return supporting


def _check_path(runtime, scope, genes, report, layers, exclusions):
    view = runtime.view
    if exclusions or any(gene not in view.multiplex_nodes for gene in genes):
        require(not report["path_found"] and report["hop_count"] is None and not report["path_gene_ids"],
                "A path uses an excluded endpoint")
        return
    matrix = runtime._union(layers)
    starts = [view.store.gene_index[gene] for gene in genes]
    length = dijkstra(matrix, directed=True, unweighted=True, indices=starts[0])[starts[1]]
    require(bool(report["path_found"]) == np.isfinite(length), "Reachability disagrees with independent shortest distances")
    path = report["path_gene_ids"]
    if not path:
        require(report["hop_count"] is None, "A disconnected result claims a hop count")
        return
    require([path[0], path[-1]] == genes and len(path) - 1 == report["hop_count"] == length and len(set(path)) == len(path),
            "A recorded path is not an optimal witness for the requested order")
    require(all(native_support(view, layers, a, b) for a, b in zip(path, path[1:])), "A shortest path uses unsupported arcs")


def _check_shortest(runtime, arguments, result):
    scope, genes = arguments["layer_scope"], arguments["gene_ids"]
    view = runtime.view
    layers = runtime.layers(scope)
    missing = sorted(set(genes) - view.multiplex_nodes)
    require(result["gene_ids"] == genes and result["missing_gene_ids"] == missing, "Shortest-path membership or order changed")
    if arguments["per_layer"]:
        require([row["layer_id"] for row in result["layer_results"]] == list(layers), "Layer coverage or order changed")
        for report in result["layer_results"]:
            layer = report["layer_id"]
            exclusions = sorted(set(genes) - view.layers[layer].nodes)
            require(report["not_in_layer_gene_ids"] == exclusions, "A per-layer exclusion differs from source membership")
            _check_path(runtime, scope, genes, report, (layer,), exclusions)
    else:
        excluded = sorted({gene for gene in genes if gene in view.multiplex_nodes and
                           not any(gene in view.layers[layer].nodes for layer in layers)})
        require(result["not_in_scope_gene_ids"] == excluded, "A scoped exclusion differs from source membership")
        _check_path(runtime, scope, genes, result, layers, excluded)


def _check_decomposition(runtime, arguments, result):
    path = arguments["path_gene_ids"]
    layers = runtime.layers(arguments["layer_scope"])
    hops = [{"hop": i, "gene_ids": [a, b], "supporting_layer_ids": native_support(runtime.view, layers, a, b)}
            for i, (a, b) in enumerate(zip(path, path[1:]), 1)]
    layer_to_hops = {layer: [hop["hop"] for hop in hops if layer in hop["supporting_layer_ids"]] for layer in layers}
    require(result["path_gene_ids"] == path and result["hops"] == hops and result["hop_count"] == len(hops)
            and result["layer_counts"] == [{"layer_id": name, "hop_count": len(hops), "hops": hops}
                                           for name, hops in layer_to_hops.items() if hops]
            and result["layers_without_hops"] == [layer for layer, counts in layer_to_hops.items() if not counts]
            and result["unrecorded_hops"] == [hop["hop"] for hop in hops if not hop["supporting_layer_ids"]],
            "Layer decomposition differs from the native directional edge records")


def _check_bridge(runtime, arguments, result):
    view, store = runtime.view, runtime.store
    scope = runtime.layers(arguments["layer_scope"])
    clusters = arguments["cluster_gene_ids"]
    require(result["cluster_gene_ids"] == clusters, "Bridge search changed the ordered clusters")
    endpoints = []
    for key, cluster in zip(("cluster_a", "cluster_b"), clusters, strict=True):
        absent = sorted(set(cluster) - view.multiplex_nodes)
        outside = sorted({gene for gene in cluster if gene in view.multiplex_nodes and
                          not any(gene in view.layers[layer].nodes for layer in scope)})
        require(result["missing_gene_ids"][key] == absent and result["not_in_scope_gene_ids"][key] == outside,
                "Bridge membership exclusion differs from its source")
        endpoints.append([store.gene_index[gene] for gene in cluster if gene not in absent + outside])
    matrix = runtime._union(scope)
    starts, ends = endpoints
    distance = dijkstra(matrix, directed=True, unweighted=True, indices=starts, min_only=True) if starts else None
    best = min(distance[ends], default=np.inf) if distance is not None else np.inf
    if not np.isfinite(best):
        require(result["bridge_hop_count"] is None and not result["bridges"] and result["total_bridge_count"] == 0,
                "An unreachable clade pair claims a bridge")
        return
    require(result["bridge_hop_count"] == best, "Bridge is not minimal across the ordered clades")
    # Propagate counts forward into the exact next depth, independent of the runtime's reverse DAG paging.
    counts = Counter(starts)
    for depth in range(int(best)):
        following = Counter()
        for node, n in counts.items():
            columns = matrix.indices[matrix.indptr[node]:matrix.indptr[node + 1]]
            for column in columns[distance[columns] == depth + 1]:
                following[int(column)] += n
        counts = following
    require(sum(counts[node] for node in ends) == result["total_bridge_count"], "Bridge tie count disagrees with forward search")
    for bridge in result["bridges"]:
        path = bridge["path_gene_ids"]
        supports = [native_support(view, scope, a, b) for a, b in zip(path, path[1:])]
        require(len(path) - 1 == best and path[0] in clusters[0] and path[-1] in clusters[1]
                and all(supports) and supports == bridge["supporting_layer_ids"], "Bridge is not a supported optimal witness")


def check_row(row, runtime, registry):
    meta = row["metadata"]
    harness = json.loads(row["messages"][1]["content"])
    active = harness["active_graph"]
    view = runtime.view
    require((active["multiplex_id"], active["graph_version"]) == (view.multiplex_id, view.graph_version)
            and active["layers"] == [{"layer_id": name, "family": runtime.families[name],
                                      "directed": view.layers[name].directed} for name in view.layer_order],
            "Harness is not the full frozen native inventory")
    prefix = row["messages"][3:]
    seen, available = set(), {"registry": [], "graph": []}
    fixtures = [(obs["operation"], obs["arguments"], obs) for obs in harness["observations"]]
    for call, tool in zip(prefix[:-1:2], prefix[1:-1:2], strict=True):
        fixtures.append((tool["name"], call["tool_call"]["arguments"], tool["content"]))
    for operation, args, observation in fixtures:
        SCHEMAS[operation].validate(args)
        result, prov = observation["result"], observation["provenance"]
        for channel, values in prov.items():
            for item in values:
                require(item["evidence_id"] not in seen, "Evidence ID repeated in a trace")
                seen.add(item["evidence_id"])
                available[channel].append(item)
        if operation == "lookup_human_gene_symbol":
            require(registry.get(args["gene_symbol"].casefold()) == (result["gene_id"], result["gene_symbol"]),
                    "Symbol mapping differs from the pinned registry")
            continue
        pin = prov["graph"][0]
        require(pin["multiplex_id"] == view.multiplex_id and pin["graph_version"] == view.graph_version
                and args["layer_scope"] == result["layer_scope"], "Graph evidence scope or version changed")
        if operation == "shortest_path":
            _check_shortest(runtime, args, result)
        elif operation == "get_path_layer_counts":
            _check_decomposition(runtime, args, result)
        elif operation == "get_bridges":
            _check_bridge(runtime, args, result)
    final = prefix[-1]["content"]
    for channel, items in final["provenance"].items():
        require(items and all(item in available[channel] for item in items) or not items, "Final answer cites unseen evidence")
    require(not [leak for leak in unseen_values(row) if leak[2] != "answer field" or leak[1] not in VOCABULARY],
            "A reasoning block mentions an identifier or answer field before the trace exposes it")
    target = evaluation_target(row)
    score = score_s2_record({"question_family": meta["question_family"]},
                            {"target": target, "scoring_metadata": {"catalog_case_id": meta["catalog_case_id"]}},
                            {"row_id": row["row_id"], "generated_messages": prefix, "stop_reason": "final",
                             "tool_call_count": len(target["expected_tool_calls"]),
                             "executed_tool_call_count": len(target["expected_tool_calls"])})
    require(score["structured_accuracy"], "The exact scorer rejected the verified gold transcript")
