"""The S3 path contract: system prompt and tool schemas shared by gold traces and corpus rows."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S2_CONTRACT = ROOT / "runtime/world_model/s2_11_v1.json"
CONTRACT_VERSION = "mentor-rl-s3-scoped-paths-v2"

# S3 rows keep the identifier lookups and S2's graph tools next to the path tools.
REUSED_TOOLS = ("lookup_human_gene_symbol", "lookup_human_ensembl_gene_id", "check_multiplex_membership",
                "get_edge", "get_neighbors", "induce_subgraph")

# s1_layer_v1, the S1/S2.13 claim vocabulary, in its fixed order.
CLAIM_VOCABULARY = ("context_predictive_expression", "physical_interaction_recorded", "regulatory_link_recorded",
                    "regulation_direction", "global_coexpression", "cofunctional_association",
                    "holds_in_other_contexts", "causal_effect")

# What one recorded hop of each family supports (S2.13). TF support needs the arc in the walked direction.
FAMILY_CLAIMS = {"ppi": ("physical_interaction_recorded",), "coexpression": ("global_coexpression",),
                 "tf_target": ("regulatory_link_recorded", "regulation_direction"),
                 "bulk_pen": ("context_predictive_expression",), "scpen": ("context_predictive_expression",),
                 "other": ()}

PROMPT_PARAGRAPHS = []

PROMPT_PARAGRAPHS.append(
    "Answer path questions about one lattice multiplex. The harness lists the multiplex, its graph version, every "
    "layer with its family and directedness, and any earlier observations.")
PROMPT_PARAGRAPHS.append(
    "A path's length is its number of hops; edge weights are not distances. Every layer keeps its native direction. "
    "An undirected layer can be crossed either way. A directed layer, such as TFs:brain, can be crossed only from "
    "regulator to target, so the reverse of a directed request is a separate question.")
PROMPT_PARAGRAPHS.append(
    "shortest_path takes multiplex_id, gene_ids as [source, target], layer_scope, and per_layer. layer_scope is "
    "{kind: layers, layer_ids} for named layers, {kind: family, layer_family} for every layer of one family, or "
    "{kind: all} for every layer of the multiplex. With per_layer false, it searches the whole scope as one graph, so "
    "a route may switch layers at any gene; with per_layer true, it searches each in-scope layer on its own and "
    "returns layer_results, one entry per in-scope layer with path_found, path_gene_ids, hop_count, and "
    "not_in_layer_gene_ids. It returns one shortest path, and when several tie, any of them is correct. path_found "
    "false, with both genes in scope, means no route exists in that scope and direction. not_in_scope_gene_ids lists "
    "multiplex genes that no in-scope layer contains, which therefore have no path there. missing_gene_ids lists "
    "genes outside the multiplex; the search is then unevaluated and the status is not_found.")
PROMPT_PARAGRAPHS.append(
    "get_path_layer_counts takes multiplex_id, path_gene_ids, and layer_scope. For each hop, supporting_layer_ids "
    "lists the in-scope layers that record that hop in the direction walked; layer_counts lists, for each layer, the "
    "hops it records. unrecorded_hops lists hops that no in-scope layer records. A path is valid in a scope only when "
    "unrecorded_hops is empty.")
PROMPT_PARAGRAPHS.append(
    "Before calling a tool, check the observations. A result with the same multiplex, the same endpoints in the same "
    "order, and the same layer scope answers the question. A result for another layer, scope, or direction does not. "
    "Resolve a supplied symbol or alias with lookup_human_gene_symbol if a matching mapping is absent. Pass canonical "
    "Ensembl IDs to the path tools.")

ANSWER_RULES = [
    "The final answer has status, provenance, result, continuation_decision, blocked_reason, and summary. Use "
    "continuation_decision stop for a direct question and continue when the answer feeds a larger task. result copies "
    "the tool result that answers the question and adds only what no tool returns:",
    "- A path: copy the matching shortest_path result.",
    "- Both directions between two genes: multiplex_id, layer_scope, gene_ids in the order asked, directionality "
    "(both, forward_only, reverse_only, or neither), and path_results, one shortest_path result per direction in the "
    "order asked.",
    "- A path's layers, or a check of a given path: copy the get_path_layer_counts result. When asked, add "
    "shortest_hop_count and path_optimal (whether the path has no more hops than the shortest); family_counts (per "
    "layer family, the hops any of its layers records, each hop counted once per family, in order of first use); "
    "supporting_layer_ids (the in-scope layers that record every hop); or segments (the path split, from hop 1, into "
    "the longest runs of consecutive hops that one layer records throughout, each with its hops and those "
    "supporting_layer_ids).",
    "- A route found one way only: copy the get_path_layer_counts result for the found route and add directionality "
    "and path_results.",
    "- Single layers against the combined scope: copy the combined shortest_path result and add layer_results from "
    "the per-layer search, best_layer_ids (the layers whose own path has the fewest hops), hops_saved (that fewest hop "
    "count minus the combined hop_count, null when either path is missing), and comparison: cross_layer_only, "
    "multiplex_shorter, layer_matches, or no_route.",
    "- Why layers lack a path: copy the per-layer shortest_path result and add supporting_layer_ids (layers with a "
    "path of their own) and layers_without_gene (layers missing an endpoint). The remaining layers hold both genes "
    "but no route.",
]
ANSWER_RULES.append(
    "- A claim about what a route shows: copy the get_path_layer_counts result, add family_counts, and add "
    "claim_cards with one card. The card's subject is {kind: path, multiplex_id, graph_version, layer_scope, "
    "path_gene_ids}, and its claim_vocabulary is s1_layer_v1.")
ANSWER_RULES[-1] += (
    " supported_claims and unsupported_claims divide the eight s1_layer_v1 concepts between them in vocabulary "
    "order. A route supports a concept only when every hop supports it. Per hop, ppi supports "
    "physical_interaction_recorded; coexpression, global_coexpression; bulk_pen and scpen, "
    "context_predictive_expression; other, nothing.")
ANSWER_RULES[-1] += (
    " A TFs:brain hop walked from regulator to target supports regulatory_link_recorded and regulation_direction. "
    "No route supports cofunctional_association, holds_in_other_contexts, or causal_effect. The card adds claim, the "
    "concept the question asks about, and claim_supported.")

BRIDGE_RULES = (
    "get_bridges finds all gene paths tied at the minimum hop count from any member of the first cluster to any "
    "member of the second. Pass the two disjoint sets of Ensembl gene IDs in that order, the requested layer scope, "
    "and cursor null for the first page. Preserve native direction and swap the cluster order for the reverse "
    "search. Follow next_cursor when the answer needs all paths. bridge_gene_ids groups genes across the full tie "
    "set. Use missing_gene_ids for genes outside the multiplex and not_in_scope_gene_ids for multiplex members "
    "absent from every selected layer. Absence is distinct from an eligible member with no connecting path.\n\n"
    "Copy the bridge result when asked for a search. Use bridge_results for multiple searches in the order asked. "
    "For an all-path ranking add bridge_gene_counts, sorted by decreasing bridge_count then increasing gene_id. "
    "For a combined-only bridge return combined, single_layer_bridge_counts, and cross_layer_only. For a claim "
    "about one bridge gene return gene_id, is_bridge_gene, and bridge_hop_count."
)

SYSTEM_PROMPT = "\n\n".join(PROMPT_PARAGRAPHS + ["\n".join(ANSWER_RULES), BRIDGE_RULES])

LAYER_SCOPE = {
    "type": "object",
    "properties": {
        "kind": {"type": "string", "enum": ["layers", "family", "all"]},
        "layer_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "layer_family": {"type": "string", "enum": ["ppi", "coexpression", "tf_target", "bulk_pen", "scpen", "other"]},
    },
    "required": ["kind"],
    "additionalProperties": False,
}
GENE_ID = {"type": "string", "pattern": "^ENSG[0-9]{11}$"}

PATH_TOOLS = [
    {"type": "function", "function": {
        "name": "shortest_path",
        "description": ("Find one shortest unweighted path from a source gene to a target gene within a layer scope, "
                        "following each layer's native direction."),
        "parameters": {"type": "object", "properties": {
            "multiplex_id": {"type": "string"},
            "gene_ids": {"type": "array", "items": GENE_ID, "minItems": 2, "maxItems": 2},
            "layer_scope": LAYER_SCOPE,
            "per_layer": {"type": "boolean"}},
            "required": ["multiplex_id", "gene_ids", "layer_scope", "per_layer"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_path_layer_counts",
        "description": ("List, for every hop of a path, the in-scope layers that record it in the direction walked, "
                        "and for every layer the hops it records."),
        "parameters": {"type": "object", "properties": {
            "multiplex_id": {"type": "string"},
            "path_gene_ids": {"type": "array", "items": GENE_ID, "minItems": 2},
            "layer_scope": LAYER_SCOPE},
            "required": ["multiplex_id", "path_gene_ids", "layer_scope"], "additionalProperties": False}}},
    {"type": "function", "function": {
        "name": "get_bridges",
        "description": "Find and page all minimum-hop paths from cluster A to cluster B in the requested layer scope.",
        "parameters": {"type": "object", "properties": {
            "multiplex_id": {"type": "string"},
            "cluster_gene_ids": {"type": "array", "minItems": 2, "maxItems": 2,
                                 "items": {"type": "array", "items": GENE_ID, "minItems": 1, "uniqueItems": True}},
            "layer_scope": LAYER_SCOPE,
            "cursor": {"type": ["string", "null"]}},
            "required": ["multiplex_id", "cluster_gene_ids", "layer_scope", "cursor"], "additionalProperties": False}}},
]


def tools():
    """The tool list every S3 row offers: reused S0-S2 tools first, then the path tools."""
    reused = [tool for tool in json.loads(S2_CONTRACT.read_text())["tools"]
              if tool["function"]["name"] in REUSED_TOOLS]
    if [tool["function"]["name"] for tool in reused] != list(REUSED_TOOLS):
        raise ValueError("S2 contract no longer offers the reused S3 tools in their fixed order")
    return reused + json.loads(json.dumps(PATH_TOOLS))
