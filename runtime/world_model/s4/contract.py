"""S4 walk tools and answer rules for rendered traces and fixture evaluation."""

CONTRACT_VERSION = "mentor-rl-s4-walks-v1"
ROW_SCHEMA = "mentor-rl-s4-corpus-row-v1"
GENE = {"type": "string", "pattern": "^ENSG[0-9]{11}$"}
GENES = {"type": "array", "items": GENE, "minItems": 1, "uniqueItems": True}
SCOPE = {"oneOf": [{"const": "all"}, {"type": "array", "items": {"type": "string"},
                                      "minItems": 1, "uniqueItems": True}]}
POSITIVE = {"type": "integer", "minimum": 1}


def tool(name, description, properties, required, **constraints):
    return {"type": "function", "function": {"name": name, "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required,
                           "additionalProperties": False, **constraints}}}


COMMON = {"multiplex_id": {"type": "string", "minLength": 1}, "layer_scope": SCOPE}
TOOLS = [
    tool("rwr", "Read a derived undirected random walk. Select query genes, reachable top k, or the complete "
         "elbow neighborhood up to a limit. Returns the runtime cutoff and coverage.",
         {**COMMON, "seed_gene_ids": GENES, "query_gene_ids": GENES, "top_k": POSITIVE,
          "neighborhood_limit": POSITIVE}, [*COMMON, "seed_gene_ids"],
         oneOf=[{"required": [field]} for field in ("query_gene_ids", "top_k", "neighborhood_limit")]),
    tool("rwr_loe", "Rank each member in the walk seeded by the other members. Each rank has its own cutoff.",
         {**COMMON, "member_gene_ids": {**GENES, "minItems": 2}}, [*COMMON, "member_gene_ids"]),
    tool("compare_rank_vectors", "Spearman distance between single-gene walk vectors in all layers. Lower is "
         "closer. Select a pair or top k other genes. Pair queries can return a context percentile.",
         {"multiplex_id": COMMON["multiplex_id"], "metric": {"const": "spearman_distance"},
          "gene_ids": {**GENES, "minItems": 2, "maxItems": 2}, "anchor_gene_id": GENE,
          "top_k": POSITIVE, "include_context_percentile": {"type": "boolean"}},
         ["multiplex_id", "metric"], oneOf=[{"required": ["gene_ids"], "not": {"required": ["top_k"]}},
                                          {"required": ["anchor_gene_id", "top_k"],
                                           "not": {"required": ["gene_ids"]}}]),
    tool("rwr_perturbation", "Compare the original walk with one removed layer or node. A seed-removal batch "
         "compares each removal independently with the original seed set. Node ranks exclude the removed "
         "gene in both walks. Seed overlap excludes that seed from both neighborhoods.",
         {**COMMON, "seed_gene_ids": GENES, "target_gene_id": GENE,
          "removal": {"oneOf": [
              {"type": "object", "properties": {"kind": {"const": "layer"}, "id": {"type": "string"}},
               "required": ["kind", "id"], "additionalProperties": False},
              {"type": "object", "properties": {"kind": {"const": "node"}, "id": GENE},
               "required": ["kind", "id"], "additionalProperties": False},
              {"type": "object", "properties": {"kind": {"const": "seed"}, "gene_ids": GENES},
               "required": ["kind", "gene_ids"], "additionalProperties": False}]}},
         [*COMMON, "seed_gene_ids", "removal"]),
]


def system_prompt(rules):
    low, high = rules["percentile_classes"]
    first, second = rules["band_multiples"]
    return (
        "Answer random-walk questions about the lattice multiplex in the harness. The harness lists each graph "
        "version, every native layer and its direction, earlier observations, and walk parameters. Walks use the "
        "derived undirected view of the requested layers. Ensembl IDs are canonical.\n\n"
        "rwr ranks present non-seed genes by descending score, starting at 1. Ties share the smallest rank and "
        "follow gene-ID order. A present ranked gene with score 0 is unreachable. A seed or target outside the "
        "context universe produces an unevaluated not_found response, with no invented ranks or scores. The "
        "ranked count includes zero-score genes. Top-k retrieval includes positive-score genes and excludes "
        "seeds. If fewer than k are reachable, that full shorter list is complete. Query results are in query "
        "order. Neighborhood retrieval returns gene IDs with rank below the runtime cutoff, plus a complete "
        "flag. Only complete lists establish exact overlap.\n\n"
        f"Read the cutoff c from the tool. Inside means rank < c. Outside bands are just_beyond for c <= rank < "
        f"{first}c, moderately_beyond for {first}c <= rank < {second}c, and far_beyond for rank >= {second}c. "
        "Compare two genes by rank only when both scores are positive, otherwise report reachability and "
        "closer_gene null. Spearman distances use lower_is_closer true. Its percentile is the percentage of "
        f"distinct unordered context gene pairs with a strictly smaller distance. Classify close below {low}, "
        f"far above {high}, and typical at or between those boundaries.\n\n"
        "rwr_loe holds each member out of its own seed set and reports that member's rank and cutoff. Supported "
        f"means rank < that cutoff. A module needs supported share >= {rules['module_min_supported_share']}. "
        "The least-supported member has the largest leave-one-out rank. Drop every member whose rank is at "
        "or above its own cutoff. Use the per-member evidence, including when every member passes.\n\n"
        f"For layer and node removals, unchanged means before/{rules['proximity_tolerance']} <= after <= "
        f"before*{rules['proximity_tolerance']}, inclusive. A smaller rank beyond this interval is closer and "
        "a larger one is farther. A signed rank shift is after minus before. Node comparisons use ranks that "
        "exclude the removed node in both walks. For seed removal compare each reduced walk to the original "
        "walk, with the removed seed excluded from both neighborhoods. The smallest Jaccard overlap marks "
        "the largest change. Jaccard is shared size divided by union size.\n\n"
        "Reuse saved evidence only when its graph version, context, seed set, scope and requested target match. "
        "Consistency questions compare context, scope and seed set and return differs_in as context, scope, "
        "seed_set or null. Different targets in one walk can have different ranks.\n\n"
        "Return status, provenance, result, continuation_decision, blocked_reason, summary in that order. "
        "Provenance retains the original evidence records used. Copy requested ranks, scores and distances "
        "exactly. Use genes for queried entries, ranked for ordered candidates, top for reachable retrieval, "
        "closest for vector retrieval, retained/excluded for partitions, sizes/shared/jaccard for overlap, "
        "ranks/drop for support checks, and before_rank/after_rank/change for rank perturbations. Add "
        "rank_shift for node removal. Use least_supported_gene/rank for the support maximum, "
        "module/supported_count/member_count for module decisions, most_changed_seed/overlaps for seed "
        "removal, and value/percentile/class for calibration. A completed direct answer stops. An "
        "unevaluated outside-universe query defers with a nonempty blocked_reason. Summary is a concise "
        "description of the supported answer. Its wording is free prose."
    )
