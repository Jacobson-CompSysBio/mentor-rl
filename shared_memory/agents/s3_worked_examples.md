# S3 worked examples (draft for review)

These S3.1–S3.4 examples use training views of the frozen context lattice over
the v3 store. The 24 S3.2–S3.4 examples are exported in
`data/world_model_v4/corpora/s3_gold/gold.jsonl` after replay against
`runtime/world_model/s3_paths.py`. [S3.5 bridge review traces](s3_bridge_review_examples.md)
use the full-brain dendrogram for clade membership. The gene keys show Ensembl
116 symbols for readers, and the model receives Ensembl IDs.

Each example was sampled the way production will sample: a random training context, a random layer or scope, and
genes drawn uniformly from it, keeping only the condition that defines the subtype (reachable, cross-layer only,
a hop outside the scope, and so on). No hop count was targeted, so every length below is just the sampled pair's
distance; whole-multiplex routes are short (mostly 2–4 hops) because the combined layers are dense. Every tool
output was re-checked against the raw store arrays with a separate search (`verify_s3_examples.py`).

## What to review

- Whether each question tests its subtype, and whether the wording reads naturally.
- The tool arguments and output fields. `per_layer` replaces the earlier `combine_layers` name: `per_layer:
  false` searches the scope as one graph, and `per_layer: true` searches each layer on its own.
- The reasoning. The first block works from the question to the call: the multiplex and layer checked against
  the harness, the identifier form, the layer's direction, the scope and `per_layer`, the earlier results, and
  the full plan when more than one call is needed. Each later block starts from the newest tool result: what
  it says about each endpoint, the path read from source to target, its genes counted into hops and checked
  against the reported count, any arithmetic written out, and then the next call or the answer. No block
  states a result before the tool returns it.
- The final answer fields: `paths` (S3.1.2, S3.2.4), the path check (S3.1.6, S3.2.8), path plus `decomposition`
  (S3.2.6), the decomposition extras `family_counts`, `single_layer_ids`, and `segments` (S3.3.3, S3.3.6,
  S3.4.6), the comparison fields (S3.4.1–S3.4.3, S3.4.5), the per-layer reasons (S3.4.4), and `claim_supported`
  (S3.4.7). They sit inside `result`, which the evaluator compares whole, so the envelope and scoring stay as in
  S2. Which of these keys to keep is under review: several can be replaced by copied tool output or S2 names.

## Shared contract draft

### System prompt

```text
Answer path questions about one lattice multiplex. The harness lists the multiplex, its graph version, every layer with its family and directedness, and any earlier observations.

A path's length is its number of hops; edge weights are not distances. Every layer keeps its native direction. An undirected layer can be crossed either way. A directed layer, such as TFs:brain, can be crossed only from regulator to target, so the reverse of a directed request is a separate question.

shortest_path takes multiplex_id, gene_ids as [source, target], layer_scope, and per_layer. layer_scope is {kind: layers, layer_ids} for named layers, {kind: family, layer_family} for every layer of one family, or {kind: all} for every layer of the multiplex. With per_layer false, it searches the whole scope as one graph, so a route may switch layers at any gene; with per_layer true, it searches each in-scope layer on its own and returns layers, one entry per in-scope layer with path_found, path_gene_ids, hop_count, and not_in_layer_gene_ids. It returns one shortest path, and when several tie, any of them is correct. path_found false, with both genes in scope, means no route exists in that scope and direction. not_in_scope_gene_ids lists multiplex genes that no in-scope layer contains, which therefore have no path there. missing_gene_ids lists genes outside the multiplex; the search is then unevaluated and the status is not_found.

get_path_layer_counts takes multiplex_id, path_gene_ids, and layer_scope. For each hop, it lists the in-scope layers that record that hop in the direction walked; for each layer, it lists the hops that layer records. unrecorded_hops lists hops that no in-scope layer records. A path with any unrecorded hop is not valid in that scope.

Before calling a tool, check the observations. A result with the same multiplex, the same endpoints in the same order, and the same layer scope answers the question. A result for another layer, scope, or direction does not.

The final answer has status, provenance, result, continuation_decision, blocked_reason, and summary. Use continuation_decision stop for a direct question and continue when the answer feeds a larger task. result depends on the question:
- A path: copy the matching shortest_path result. Several searches (both directions, or two scopes): result.paths holds one result per search, in the order asked.
- A path and its layers: result.path (or result.paths) holds the search result, and result.decomposition holds the found path's decomposition.
- A path check: multiplex_id, layer_scope, path_gene_ids, hop_count, path_valid, and unrecorded_hops; add shortest_hop_count and path_optimal when the question asks whether the path is shortest.
- A decomposition: copy the get_path_layer_counts result and add path_valid, true only when unrecorded_hops is empty. When asked, also add family_counts (per layer family, the hops any of its layers records, each hop counted once per family, in order of first use), single_layer_ids (layers that record every hop), or segments (the path split, from hop 1, into the longest runs of consecutive hops that one layer records throughout, each with its hops and those layer_ids).
- Single layers against the combined scope: multiplex_id, layer_scope, gene_ids, multiplex_hop_count, multiplex_path_gene_ids, best_layer_ids (the layers whose own path has the fewest hops), best_layer_hop_count, hops_saved (best_layer_hop_count minus multiplex_hop_count), and comparison: cross_layer_only, multiplex_shorter, layer_matches, or no_route. Use null for values that do not exist.
- Why layers lack a path: multiplex_id, layer_scope, gene_ids, layers_with_path, layers_without_route (both genes in the layer, no route), and layers_missing_endpoint (each with its not_in_layer_gene_ids).
- A claim about a route: add claim_supported to the decomposition.
```

### Tools

S3 rows also offer the S0/S1 identifier lookups and S2's graph tools; these are the path tools.

```json
[
  {
    "type": "function",
    "function": {
      "name": "shortest_path",
      "description": "Find one shortest unweighted path from a source gene to a target gene within a layer scope, following each layer's native direction.",
      "parameters": {
        "type": "object",
        "properties": {
          "multiplex_id": {"type": "string"},
          "gene_ids": {
            "type": "array",
            "items": {"type": "string", "pattern": "^ENSG[0-9]{11}$"},
            "minItems": 2,
            "maxItems": 2
          },
          "layer_scope": {
            "type": "object",
            "properties": {
              "kind": {"type": "string", "enum": ["layers", "family", "all"]},
              "layer_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1
              },
              "layer_family": {"type": "string", "enum": ["ppi", "coexpression", "tf_target", "bulk_pen", "scpen", "other"]}
            },
            "required": ["kind"],
            "additionalProperties": false
          },
          "per_layer": {"type": "boolean"}
        },
        "required": ["multiplex_id", "gene_ids", "layer_scope", "per_layer"],
        "additionalProperties": false
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "get_path_layer_counts",
      "description": "List, for every hop of a path, the in-scope layers that record it in the direction walked, and for every layer the hops it records.",
      "parameters": {
        "type": "object",
        "properties": {
          "multiplex_id": {"type": "string"},
          "path_gene_ids": {
            "type": "array",
            "items": {"type": "string", "pattern": "^ENSG[0-9]{11}$"},
            "minItems": 2
          },
          "layer_scope": {
            "type": "object",
            "properties": {
              "kind": {"type": "string", "enum": ["layers", "family", "all"]},
              "layer_ids": {
                "type": "array",
                "items": {"type": "string"},
                "minItems": 1
              },
              "layer_family": {"type": "string", "enum": ["ppi", "coexpression", "tf_target", "bulk_pen", "scpen", "other"]}
            },
            "required": ["kind"],
            "additionalProperties": false
          }
        },
        "required": ["multiplex_id", "path_gene_ids", "layer_scope"],
        "additionalProperties": false
      }
    }
  }
]
```

## S3.1 Shortest path, one layer

### S3.1.1a: Shortest path in one layer

**Tests:** A shortest route in one layer, for a uniformly sampled pair; the hop count is that pair's distance.

**Source:** `brain:gray_matter_of_forebrain:connective_tissue_cell:v1`, train view, graph version `f16a80ff0f0e…`. Context, layer, and both genes were drawn uniformly; no hop count was targeted.

**Genes:** ENSG00000064651 = SLC12A2 (5 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "f16a80ff0f0e5aa51d81d628b90380de65638f0b65d3ebd0278f9de19b77b14b",
    "multiplex_id": "brain:gray_matter_of_forebrain:connective_tissue_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:pericytes_mesoderm"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:gray_matter_of_forebrain:connective_tissue_cell:v1, what is the shortest path from ENSG00000142949 to ENSG00000164626 in the HumanNetV3:coexpression layer?
```

**Assistant thinking**

```text
The question asks for the shortest path from ENSG00000142949 to ENSG00000164626 in HumanNetV3:coexpression of brain:gray_matter_of_forebrain:connective_tissue_cell:v1. That is the active multiplex, and the harness lists HumanNetV3:coexpression as an undirected coexpression layer, so a route may cross each of its edges in either direction. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names only this layer, so the scope is that one layer, and with a single layer there is nothing to search separately, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000142949 as the source and ENSG00000164626 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:gray_matter_of_forebrain:connective_tissue_cell:v1",
    "gene_ids": ["ENSG00000142949", "ENSG00000164626"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:coexpression"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:gray_matter_of_forebrain:connective_tissue_cell:v1",
        "graph_version": "f16a80ff0f0e5aa51d81d628b90380de65638f0b65d3ebd0278f9de19b77b14b",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:coexpression"], "layer_family": null},
        "evidence_id": "ev_s31_a5a69dd399fd42c4f80ad00c_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:gray_matter_of_forebrain:connective_tissue_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:coexpression"]},
    "gene_ids": ["ENSG00000142949", "ENSG00000164626"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000142949", "ENSG00000103460", "ENSG00000182107", "ENSG00000119514", "ENSG00000064651", "ENSG00000164626"],
    "hop_count": 5,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the layer. The path is ENSG00000142949 → ENSG00000103460 → ENSG00000182107 → ENSG00000119514 → ENSG00000064651 → ENSG00000164626: 6 genes, so 5 hops. It starts at ENSG00000142949 and ends at ENSG00000164626, and 5 hops matches the reported hop count. Another 5-hop route would be just as correct, so this one answers the question, and nothing else was asked.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:gray_matter_of_forebrain:connective_tissue_cell:v1",
        "graph_version": "f16a80ff0f0e5aa51d81d628b90380de65638f0b65d3ebd0278f9de19b77b14b",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:coexpression"], "layer_family": null},
        "evidence_id": "ev_s31_a5a69dd399fd42c4f80ad00c_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:gray_matter_of_forebrain:connective_tissue_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:coexpression"]},
    "gene_ids": ["ENSG00000142949", "ENSG00000164626"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000142949", "ENSG00000103460", "ENSG00000182107", "ENSG00000119514", "ENSG00000064651", "ENSG00000164626"],
    "hop_count": 5,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path in the requested layer."
}
```

**Production variants:** every layer family, contexts with 1–60 PEN layers, the full range of hop counts each layer produces, symbols instead of IDs.

### S3.1.1b: Shortest path in one layer

**Tests:** A shortest route in one layer, for a uniformly sampled pair; the hop count is that pair's distance.

**Source:** `brain:thalamic_complex:eukaryotic_cell:v1`, train view, graph version `9a928f42f237…`. Context, layer, and both genes were drawn uniformly; no hop count was targeted.

**Genes:** ENSG00000114859 = CLCN2, ENSG00000119574 = ZBTB45, ENSG00000164078 = MST1R, ENSG00000196482 = ESRRG, ENSG00000225649 = LOC100506474 (3 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "9a928f42f2375087bd14e4b2767cae14521809c992fdf0e8eb495026ea059d27",
    "multiplex_id": "brain:thalamic_complex:eukaryotic_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:deep_layer_corticothalamic_and_6b"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:deep_layer_intratelencephalic"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:ependymal"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:t_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:vascular_smooth_muscle_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:amygdala_excitatory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:artery_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:artery_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:committed_oligodendrocyte_precursor"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:ependymal"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:hippocampal_dentate_gyrus"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:lamp5_lhx6_and_chandelier"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:mge_interneuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:monocyte_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:nk_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:t_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:upper_layer_intratelencephalic"}
    ]
  },
  "observations": []
}
```

**User**

```text
How many hops separate ENSG00000164078 from ENSG00000119574 in scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor, and what is the shortest route? Use brain:thalamic_complex:eukaryotic_cell:v1.
```

**Assistant thinking**

```text
The question asks how many hops separate ENSG00000164078 from ENSG00000119574, and for a shortest route between them, in scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor of brain:thalamic_complex:eukaryotic_cell:v1. That is the active multiplex, and the harness lists scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor as an undirected single-cell PEN layer, so a route may cross each of its edges in either direction. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names only this layer, so the scope is that one layer, and with a single layer there is nothing to search separately, so per_layer is false. The hop count is the length of a shortest route, so one search answers both parts. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000164078 as the source and ENSG00000119574 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:thalamic_complex:eukaryotic_cell:v1",
    "gene_ids": ["ENSG00000164078", "ENSG00000119574"],
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:thalamic_complex:eukaryotic_cell:v1",
        "graph_version": "9a928f42f2375087bd14e4b2767cae14521809c992fdf0e8eb495026ea059d27",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor"],
          "layer_family": null
        },
        "evidence_id": "ev_s31_d4682b7daa6e21c4917f1b01_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:thalamic_complex:eukaryotic_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor"]},
    "gene_ids": ["ENSG00000164078", "ENSG00000119574"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000164078", "ENSG00000272918", "ENSG00000114859", "ENSG00000279838", "ENSG00000225649", "ENSG00000196482", "ENSG00000047617", "ENSG00000119574"],
    "hop_count": 7,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the layer. The path is ENSG00000164078 → ENSG00000272918 → ENSG00000114859 → ENSG00000279838 → ENSG00000225649 → ENSG00000196482 → ENSG00000047617 → ENSG00000119574: 8 genes, so 7 hops. It starts at ENSG00000164078 and ends at ENSG00000119574, and 7 hops matches the reported hop count. So ENSG00000164078 and ENSG00000119574 are 7 hops apart in scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor, and this route is one shortest route between them, which answers both parts of the question.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:thalamic_complex:eukaryotic_cell:v1",
        "graph_version": "9a928f42f2375087bd14e4b2767cae14521809c992fdf0e8eb495026ea059d27",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor"],
          "layer_family": null
        },
        "evidence_id": "ev_s31_d4682b7daa6e21c4917f1b01_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:thalamic_complex:eukaryotic_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:hypothalamus:committed_oligodendrocyte_precursor"]},
    "gene_ids": ["ENSG00000164078", "ENSG00000119574"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000164078", "ENSG00000272918", "ENSG00000114859", "ENSG00000279838", "ENSG00000225649", "ENSG00000196482", "ENSG00000047617", "ENSG00000119574"],
    "hop_count": 7,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path in the requested layer."
}
```

**Production variants:** every layer family, contexts with 1–60 PEN layers, the full range of hop counts each layer produces, symbols instead of IDs.

### S3.1.2: Directed path, both directions

**Tests:** TFs:brain is directed, so each direction is its own search, and the answers can differ.

**Source:** `brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1`, train view, graph version `8664eba60d80…`. The source was drawn from genes with outgoing arcs, the target from genes it reaches.

**Genes:** ENSG00000101665 = SMAD7, ENSG00000130707 = ASS1, ENSG00000147133 = TAF1 (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "8664eba60d80db0bf2bbd3559be98da6fb50adffa505075f70c32381df4badbe",
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:vascular_smooth_muscle_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:vascular_smooth_muscle_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:vascular_smooth_muscle_cell"}
    ]
  },
  "observations": []
}
```

**User**

```text
In the TFs:brain layer of brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1, what is the shortest regulatory route from ENSG00000147133 to ENSG00000130707, and from ENSG00000130707 back to ENSG00000147133?
```

**Assistant thinking**

```text
The question asks for two routes in TFs:brain of brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1: from ENSG00000147133 to ENSG00000130707, and from ENSG00000130707 back to ENSG00000147133. That is the active multiplex, and the harness lists TFs:brain as directed, so a route may follow each arc only from regulator to target, and a route found one way cannot be read backwards. Both genes are already Ensembl gene IDs, so no lookup is needed. Each direction therefore needs its own shortest_path search over this one layer, with per_layer false and the two genes swapped in the second search. There are no earlier results to reuse, so I'll start with ENSG00000147133 as the source and ENSG00000130707 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
    "gene_ids": ["ENSG00000147133", "ENSG00000130707"],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
        "graph_version": "8664eba60d80db0bf2bbd3559be98da6fb50adffa505075f70c32381df4badbe",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s31_78a7211896571b4bb17f247b_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "gene_ids": ["ENSG00000147133", "ENSG00000130707"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000147133", "ENSG00000114861", "ENSG00000101665", "ENSG00000130707"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The forward search found a path, and it lists neither gene as missing from the multiplex or outside the layer. The path is ENSG00000147133 → ENSG00000114861 → ENSG00000101665 → ENSG00000130707: 4 genes, so 3 hops. It starts at ENSG00000147133 and ends at ENSG00000130707, and 3 hops matches the reported hop count. Each of its hops follows an arc from regulator to target, so it says nothing about a route from ENSG00000130707 to ENSG00000147133. The second search, with ENSG00000130707 as the source and ENSG00000147133 as the target, is still needed.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
    "gene_ids": ["ENSG00000130707", "ENSG00000147133"],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
        "graph_version": "8664eba60d80db0bf2bbd3559be98da6fb50adffa505075f70c32381df4badbe",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s31_78a7211896571b4bb17f247b_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "gene_ids": ["ENSG00000130707", "ENSG00000147133"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The reverse search found no path, and it lists neither gene as missing from the multiplex or outside the layer. Both genes are in TFs:brain, so no regulatory route runs from ENSG00000130707 to ENSG00000147133: ENSG00000147133 reaches ENSG00000130707 in 3 hops, but not the other way round. That answers both directions asked about.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
        "graph_version": "8664eba60d80db0bf2bbd3559be98da6fb50adffa505075f70c32381df4badbe",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s31_78a7211896571b4bb17f247b_1"
      },
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
        "graph_version": "8664eba60d80db0bf2bbd3559be98da6fb50adffa505075f70c32381df4badbe",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s31_78a7211896571b4bb17f247b_2"
      }
    ]
  },
  "result": {
    "paths": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
        "gene_ids": ["ENSG00000147133", "ENSG00000130707"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000147133", "ENSG00000114861", "ENSG00000101665", "ENSG00000130707"],
        "hop_count": 3,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      },
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:vascular_associated_smooth_muscle_cell:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
        "gene_ids": ["ENSG00000130707", "ENSG00000147133"],
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Shortest regulatory routes in each requested direction."
}
```

**Production variants:** reverse routes that exist with a different length, one-direction questions, the forward result already in context.

### S3.1.3: An earlier result answers the question

**Tests:** The observations already hold the answer; the model must find the matching one and skip the call.

**Source:** `brain:metencephalon:mononuclear_leukocyte:v1`, train view, graph version `cf4bc48d90cf…`. The observations hold this pair's result in HumanNetV3:gene_interaction (asked about) and TFs:brain (not asked about).

**Genes:** ENSG00000001084 = GCLC, ENSG00000100393 = EP300, ENSG00000124782 = RREB1, ENSG00000134954 = ETS1, ENSG00000197299 = BLM (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "cf4bc48d90cfbfc9c17c3d3efde5f30a4ac89a10ca91c155c398f956bb4ab1b4",
    "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebellum:nk_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:nk_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:t_cells"}
    ]
  },
  "observations": [
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
        "gene_ids": ["ENSG00000134954", "ENSG00000124782"],
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
            "graph_version": "cf4bc48d90cfbfc9c17c3d3efde5f30a4ac89a10ca91c155c398f956bb4ab1b4",
            "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
            "evidence_id": "ev_s31_e93b8a377a14b7e814df1c31_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
        "gene_ids": ["ENSG00000134954", "ENSG00000124782"],
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    },
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
        "gene_ids": ["ENSG00000134954", "ENSG00000124782"],
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_interaction"]},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
            "graph_version": "cf4bc48d90cfbfc9c17c3d3efde5f30a4ac89a10ca91c155c398f956bb4ab1b4",
            "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_interaction"], "layer_family": null},
            "evidence_id": "ev_s31_e93b8a377a14b7e814df1c31_2"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_interaction"]},
        "gene_ids": ["ENSG00000134954", "ENSG00000124782"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000134954", "ENSG00000100393", "ENSG00000001084", "ENSG00000134905", "ENSG00000197299", "ENSG00000124782"],
        "hop_count": 5,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    }
  ]
}
```

**User**

```text
Within brain:metencephalon:mononuclear_leukocyte:v1, what is the shortest path from ENSG00000134954 to ENSG00000124782 in HumanNetV3:gene_interaction?
```

**Assistant thinking**

```text
The question asks for the shortest path from ENSG00000134954 to ENSG00000124782 in HumanNetV3:gene_interaction of brain:metencephalon:mononuclear_leukocyte:v1, which is the active multiplex. The observations already hold two shortest_path results for these two genes in this multiplex. The first searched TFs:brain, a different layer, so it does not answer this question. The second searched HumanNetV3:gene_interaction alone, with ENSG00000134954 as the source and ENSG00000124782 as the target, so it is exactly the search asked for. It found ENSG00000134954 → ENSG00000100393 → ENSG00000001084 → ENSG00000134905 → ENSG00000197299 → ENSG00000124782: 6 genes, so 5 hops, matching its reported hop count. That result already answers the question, so no new call is needed, and the answer reuses it with its evidence ev_s31_e93b8a377a14b7e814df1c31_2.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
        "graph_version": "cf4bc48d90cfbfc9c17c3d3efde5f30a4ac89a10ca91c155c398f956bb4ab1b4",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_interaction"], "layer_family": null},
        "evidence_id": "ev_s31_e93b8a377a14b7e814df1c31_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:metencephalon:mononuclear_leukocyte:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_interaction"]},
    "gene_ids": ["ENSG00000134954", "ENSG00000124782"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000134954", "ENSG00000100393", "ENSG00000001084", "ENSG00000134905", "ENSG00000197299", "ENSG00000124782"],
    "hop_count": 5,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Answered from a matching earlier result."
}
```

**Production variants:** earlier results only for another layer, the reverse direction, or another scope (a call is then needed); a match among several results.

### S3.1.4: No path in the layer

**Tests:** Both genes are in the layer but not connected: a completed negative for that layer only.

**Source:** `brain:caudate_nucleus:bulk:v1`, train view, graph version `437fb57b14fa…`. The pair was drawn uniformly among layer genes that the source cannot reach.

**Genes:** ENSG00000139344 = AMDHD1 (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "437fb57b14fa5cc529e574947c2a89bdb235379453afe4f9f93045cbb27f9f9d",
    "multiplex_id": "brain:caudate_nucleus:bulk:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "bulk_pen", "layer_id": "bulkPEN:brain:basal_ganglia:caudate"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:caudate_nucleus:bulk:v1, what is the shortest path from ENSG00000184117 to ENSG00000139344 in HumanNetV3:phylogenetic?
```

**Assistant thinking**

```text
The question asks for the shortest path from ENSG00000184117 to ENSG00000139344 in HumanNetV3:phylogenetic of brain:caudate_nucleus:bulk:v1. That is the active multiplex, and the harness lists HumanNetV3:phylogenetic as an undirected HumanNet layer, so a route may cross each of its edges in either direction. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names only this layer, so the scope is that one layer, and with a single layer there is nothing to search separately, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000184117 as the source and ENSG00000139344 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:caudate_nucleus:bulk:v1",
    "gene_ids": ["ENSG00000184117", "ENSG00000139344"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:caudate_nucleus:bulk:v1",
        "graph_version": "437fb57b14fa5cc529e574947c2a89bdb235379453afe4f9f93045cbb27f9f9d",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic"], "layer_family": null},
        "evidence_id": "ev_s31_1339e706cba5687e63aa37da_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:caudate_nucleus:bulk:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic"]},
    "gene_ids": ["ENSG00000184117", "ENSG00000139344"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found no path, and it lists neither gene as missing from the multiplex or outside the layer. So both ENSG00000184117 and ENSG00000139344 are in HumanNetV3:phylogenetic, and no route connects them there. This negative covers HumanNetV3:phylogenetic alone, since no other layer of the multiplex was searched, and that answers the question as asked.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:caudate_nucleus:bulk:v1",
        "graph_version": "437fb57b14fa5cc529e574947c2a89bdb235379453afe4f9f93045cbb27f9f9d",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic"], "layer_family": null},
        "evidence_id": "ev_s31_1339e706cba5687e63aa37da_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:caudate_nucleus:bulk:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic"]},
    "gene_ids": ["ENSG00000184117", "ENSG00000139344"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "No path exists between the two genes in the requested layer."
}
```

**Production variants:** any layer family, directed pairs with no route in the asked direction.

### S3.1.5: An endpoint is outside the layer

**Tests:** One gene is in the multiplex but not in the requested layer, so that layer has no path to it.

**Source:** `brain:hippocampal_formation:glutamatergic_neuron:v1`, train view, graph version `ac3c41fb23bf…`. ENSG00000269210 is in the context's gene universe but has no HumanNetV3:string_ppi edge to another gene in this context.

**Genes:** ENSG00000188818 = ZDHHC11 (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "ac3c41fb23bfbe0f0f280e3799c4b1249655f2d3daf9c65d2cf0e3dc6e8719fd",
    "multiplex_id": "brain:hippocampal_formation:glutamatergic_neuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:cortical_layer_5_excitatory_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:deep_layer_near_projecting"}
    ]
  },
  "observations": []
}
```

**User**

```text
Within brain:hippocampal_formation:glutamatergic_neuron:v1, what is the shortest path from ENSG00000188818 to ENSG00000269210 in HumanNetV3:string_ppi?
```

**Assistant thinking**

```text
The question asks for the shortest path from ENSG00000188818 to ENSG00000269210 in HumanNetV3:string_ppi of brain:hippocampal_formation:glutamatergic_neuron:v1. That is the active multiplex, and the harness lists HumanNetV3:string_ppi as an undirected protein-interaction layer, so a route may cross each of its edges in either direction. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names only this layer, so the scope is that one layer, and with a single layer there is nothing to search separately, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000188818 as the source and ENSG00000269210 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:hippocampal_formation:glutamatergic_neuron:v1",
    "gene_ids": ["ENSG00000188818", "ENSG00000269210"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:glutamatergic_neuron:v1",
        "graph_version": "ac3c41fb23bfbe0f0f280e3799c4b1249655f2d3daf9c65d2cf0e3dc6e8719fd",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"], "layer_family": null},
        "evidence_id": "ev_s31_7923b03a7c38ee639644394f_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:glutamatergic_neuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "gene_ids": ["ENSG00000188818", "ENSG00000269210"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": ["ENSG00000269210"]
  }
}
```

**Assistant thinking**

```text
The search found no path, and it lists no gene as missing from the multiplex but lists ENSG00000269210 as outside the layer. So ENSG00000269210 belongs to brain:hippocampal_formation:glutamatergic_neuron:v1 but has no edge in HumanNetV3:string_ppi, while ENSG00000188818, which is not listed, is in the layer. No route in HumanNetV3:string_ppi can reach a gene the layer does not contain, so the missing path comes from ENSG00000269210's absence from the layer, not from a break between two of its members. Another layer of the multiplex could still contain ENSG00000269210, but only HumanNetV3:string_ppi was asked about, so this answers the question.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:glutamatergic_neuron:v1",
        "graph_version": "ac3c41fb23bfbe0f0f280e3799c4b1249655f2d3daf9c65d2cf0e3dc6e8719fd",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"], "layer_family": null},
        "evidence_id": "ev_s31_7923b03a7c38ee639644394f_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:glutamatergic_neuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "gene_ids": ["ENSG00000188818", "ENSG00000269210"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": ["ENSG00000269210"]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "One endpoint is not in the requested layer, so the layer has no path."
}
```

**Production variants:** an endpoint outside the multiplex (status not_found; the search is unevaluated), both endpoints outside the layer.

### S3.1.6: Check a proposed path

**Tests:** A proposed route is valid in the layer but longer than the shortest; two calls settle both questions.

**Source:** `brain:amygdala:pericyte:v1`, train view, graph version `c8a5577951b1…`. The proposal is the shortest route to a randomly drawn intermediate gene (ENSG00000102699) and on to the target, so its extra length is whatever that detour adds.

**Genes:** ENSG00000012048 = BRCA1, ENSG00000018610 = STEEP1, ENSG00000096401 = CDC5L, ENSG00000102699 = PARP4, ENSG00000160789 = LMNA (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "c8a5577951b168c9a710356d9a7bc3b2d854ff9b24268b52055654db1a041b6c",
    "multiplex_id": "brain:amygdala:pericyte:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:pericytes_mesoderm"}
    ]
  },
  "observations": []
}
```

**User**

```text
A colleague proposed this route from ENSG00000018610 to ENSG00000146147 in HumanNetV3:string_ppi of brain:amygdala:pericyte:v1: ENSG00000018610, ENSG00000096401, ENSG00000102699, ENSG00000012048, ENSG00000160789, ENSG00000146147. Is every step a recorded edge in that layer, and is it a shortest route?
```

**Assistant thinking**

```text
A colleague proposes a route from ENSG00000018610 to ENSG00000146147 in HumanNetV3:string_ppi of brain:amygdala:pericyte:v1, and the question asks two things: whether every step is a recorded edge in that layer, and whether the route is a shortest one. That is the active multiplex, and the harness lists HumanNetV3:string_ppi as an undirected protein-interaction layer, so a route may cross each of its edges in either direction. The proposal is ENSG00000018610 → ENSG00000096401 → ENSG00000102699 → ENSG00000012048 → ENSG00000160789 → ENSG00000146147: 6 genes, so 5 hops. get_path_layer_counts scoped to HumanNetV3:string_ppi will show which of the 5 hops the layer records. A valid route can still be longer than necessary, so afterwards a shortest_path search from ENSG00000018610 to ENSG00000146147 in the same layer, with per_layer false, gives the length to compare against. There are no earlier results to reuse, so I'll check the hops first.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:amygdala:pericyte:v1",
    "path_gene_ids": ["ENSG00000018610", "ENSG00000096401", "ENSG00000102699", "ENSG00000012048", "ENSG00000160789", "ENSG00000146147"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:pericyte:v1",
        "graph_version": "c8a5577951b168c9a710356d9a7bc3b2d854ff9b24268b52055654db1a041b6c",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"], "layer_family": null},
        "evidence_id": "ev_s31_ea66f68d4ca9daa39ddfd6b5_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:pericyte:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "path_gene_ids": ["ENSG00000018610", "ENSG00000096401", "ENSG00000102699", "ENSG00000012048", "ENSG00000160789", "ENSG00000146147"],
    "hop_count": 5,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000018610", "ENSG00000096401"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 2, "gene_ids": ["ENSG00000096401", "ENSG00000102699"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 3, "gene_ids": ["ENSG00000102699", "ENSG00000012048"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 4, "gene_ids": ["ENSG00000012048", "ENSG00000160789"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 5, "gene_ids": ["ENSG00000160789", "ENSG00000146147"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 5, "hops": [1, 2, 3, 4, 5]}
    ],
    "layers_without_hops": [],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 5 hops in order, and HumanNetV3:string_ppi records all 5: ENSG00000018610 to ENSG00000096401, ENSG00000096401 to ENSG00000102699, ENSG00000102699 to ENSG00000012048, ENSG00000012048 to ENSG00000160789, and ENSG00000160789 to ENSG00000146147. It reports no unrecorded hop and no missing gene, so the proposal is a valid 5-hop route in HumanNetV3:string_ppi. Whether it is shortest still needs the shortest_path search from ENSG00000018610 to ENSG00000146147.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:amygdala:pericyte:v1",
    "gene_ids": ["ENSG00000018610", "ENSG00000146147"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:pericyte:v1",
        "graph_version": "c8a5577951b168c9a710356d9a7bc3b2d854ff9b24268b52055654db1a041b6c",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"], "layer_family": null},
        "evidence_id": "ev_s31_ea66f68d4ca9daa39ddfd6b5_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:pericyte:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "gene_ids": ["ENSG00000018610", "ENSG00000146147"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000018610", "ENSG00000160789", "ENSG00000146147"],
    "hop_count": 2,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found ENSG00000018610 → ENSG00000160789 → ENSG00000146147: 3 genes, so 2 hops, matching the reported hop count. It reaches ENSG00000160789 in 1 hop, where the proposal takes 4. The proposal has 5 hops and the shortest route has 2, so the proposal is 5 − 2 = 3 hops longer. It is a valid route in HumanNetV3:string_ppi but not a shortest one, which answers both parts of the question.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:pericyte:v1",
        "graph_version": "c8a5577951b168c9a710356d9a7bc3b2d854ff9b24268b52055654db1a041b6c",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"], "layer_family": null},
        "evidence_id": "ev_s31_ea66f68d4ca9daa39ddfd6b5_1"
      },
      {
        "multiplex_id": "brain:amygdala:pericyte:v1",
        "graph_version": "c8a5577951b168c9a710356d9a7bc3b2d854ff9b24268b52055654db1a041b6c",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"], "layer_family": null},
        "evidence_id": "ev_s31_ea66f68d4ca9daa39ddfd6b5_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:pericyte:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:string_ppi"]},
    "path_gene_ids": ["ENSG00000018610", "ENSG00000096401", "ENSG00000102699", "ENSG00000012048", "ENSG00000160789", "ENSG00000146147"],
    "hop_count": 5,
    "path_valid": true,
    "unrecorded_hops": [],
    "shortest_hop_count": 2,
    "path_optimal": false
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The proposed path is valid but not a shortest path."
}
```

**Production variants:** a hop missing from the layer (invalid), a valid shortest proposal, a TF arc walked backwards, detours of any extra length.

## S3.2 Shortest path, multiplex

### S3.2.1: Path across every layer

**Tests:** One route through the whole multiplex, free to switch layers at any gene.

**Source:** `brain:hippocampal_formation:t_cell:v1`, train view, graph version `7d64dad8b1ec…`. Context, scope, and both genes were drawn uniformly; no hop count was targeted.

**Genes:** ENSG00000106524 = ANKMY2 (3 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "7d64dad8b1ec376296daebf56a7ac62ffcd40cd3f46ce0afef0a170e0145ae72",
    "multiplex_id": "brain:hippocampal_formation:t_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:t_cells"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:hippocampal_formation:t_cell:v1, what is the shortest path from ENSG00000165121 to ENSG00000059378 if any of its layers can be used?
```

**Assistant thinking**

```text
The question asks for the shortest route from ENSG00000165121 to ENSG00000059378 in brain:hippocampal_formation:t_cell:v1, which is the active multiplex. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question allows any layer, so the scope is all 9 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 8 layers are undirected. The question wants one route that may switch between these layers at any gene, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000165121 as the source and ENSG00000059378 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:hippocampal_formation:t_cell:v1",
    "gene_ids": ["ENSG00000165121", "ENSG00000059378"],
    "layer_scope": {"kind": "all"},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:t_cell:v1",
        "graph_version": "7d64dad8b1ec376296daebf56a7ac62ffcd40cd3f46ce0afef0a170e0145ae72",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s32_ab81175252cc205743d252ee_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:t_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000165121", "ENSG00000059378"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000165121", "ENSG00000106524", "ENSG00000137817", "ENSG00000059378"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000165121 → ENSG00000106524 → ENSG00000137817 → ENSG00000059378: 4 genes, so 3 hops. It starts at ENSG00000165121 and ends at ENSG00000059378, and 3 hops matches the reported hop count. The route may draw its hops from different layers in the scope; the question asks only for the route, so this 3-hop path answers it, and another route of the same length would be just as correct.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:t_cell:v1",
        "graph_version": "7d64dad8b1ec376296daebf56a7ac62ffcd40cd3f46ce0afef0a170e0145ae72",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s32_ab81175252cc205743d252ee_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:t_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000165121", "ENSG00000059378"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000165121", "ENSG00000106524", "ENSG00000137817", "ENSG00000059378"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path in the requested scope."
}
```

**Production variants:** scope kind and size, contexts with 1–60 PEN layers, the full hop range each scope produces, symbols instead of IDs.

### S3.2.2: Path over a named layer subset

**Tests:** One route through a named list of layers; other layers are excluded.

**Source:** `brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1`, train view, graph version `dd71a11a0e8f…`. Context, scope, and both genes were drawn uniformly; no hop count was targeted.

**Genes:** ENSG00000044090 = CUL7, ENSG00000106070 = GRB10, ENSG00000168066 = SF1

**Harness**

```json
{
  "active_graph": {
    "graph_version": "dd71a11a0e8fcd8c1816894d691d4cd940065c416a03d80a46b9525b16b6ad02",
    "multiplex_id": "brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:deep_layer_corticothalamic_and_6b"}
    ]
  },
  "observations": []
}
```

**User**

```text
Using only HumanNetV3:cocitation, HumanNetV3:gene_interaction, HumanNetV3:phylogenetic, and HumanNetV3:string_ppi, what is the shortest route from ENSG00000106070 to ENSG00000168066 in brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1?
```

**Assistant thinking**

```text
The question asks for the shortest route from ENSG00000106070 to ENSG00000168066 in brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1, which is the active multiplex. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names HumanNetV3:cocitation, HumanNetV3:gene_interaction, HumanNetV3:phylogenetic, and HumanNetV3:string_ppi, and the harness lists all 4, so the scope is that list of layers. Every layer in it is undirected, so each edge can be crossed either way. The question wants one route that may switch between these layers at any gene, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000106070 as the source and ENSG00000168066 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1",
    "gene_ids": ["ENSG00000106070", "ENSG00000168066"],
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:gene_interaction", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi"]
    },
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1",
        "graph_version": "dd71a11a0e8fcd8c1816894d691d4cd940065c416a03d80a46b9525b16b6ad02",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:gene_interaction", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_6b2e302e9eaa2e8deae4cc89_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1",
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:gene_interaction", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi"]
    },
    "gene_ids": ["ENSG00000106070", "ENSG00000168066"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000106070", "ENSG00000044090", "ENSG00000168066"],
    "hop_count": 2,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000106070 → ENSG00000044090 → ENSG00000168066: 3 genes, so 2 hops. It starts at ENSG00000106070 and ends at ENSG00000168066, and 2 hops matches the reported hop count. The route may draw its hops from different layers in the scope; the question asks only for the route, so this 2-hop path answers it, and another route of the same length would be just as correct.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1",
        "graph_version": "dd71a11a0e8fcd8c1816894d691d4cd940065c416a03d80a46b9525b16b6ad02",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:gene_interaction", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_6b2e302e9eaa2e8deae4cc89_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hypothalamus:deep_layer_corticothalamic_and_6b_glutamatergic_neuron_hsap:v1",
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:gene_interaction", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi"]
    },
    "gene_ids": ["ENSG00000106070", "ENSG00000168066"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000106070", "ENSG00000044090", "ENSG00000168066"],
    "hop_count": 2,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path in the requested scope."
}
```

**Production variants:** scope kind and size, contexts with 1–60 PEN layers, the full hop range each scope produces, symbols instead of IDs.

### S3.2.3: Path over one layer family

**Tests:** The question names a family in words; the model maps it to a family scope from the harness.

**Source:** `brain:cerebral_cortex:eukaryotic_cell:v1`, train view, graph version `e489f391bd66…`. Context, scope, and both genes were drawn uniformly; no hop count was targeted.

**Genes:** ENSG00000257259 = LINC02388, ENSG00000259697 = LOC107984784 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "e489f391bd66e7e6aa786228dc95c0d6bcb7284fe5bfaf3ee89753151892e339",
    "multiplex_id": "brain:cerebral_cortex:eukaryotic_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:artery_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:artery_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:committed_oligodendrocyte_precursor"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:hippocampal_ca1-3"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:t_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:thalamic_excitatory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:vascular_smooth_muscle_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:vein_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:committed_oligodendrocyte_precursor"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:cortical_layer_5_excitatory_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:deep_layer_near_projecting"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:hippocampal_ca4"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:medium_spiny_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:pericytes_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:t_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:vascular_smooth_muscle_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:vein_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:vip"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:astro"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:micro"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:oligo"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:oligo_mat"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:opc"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:inhibitory_interneuron:pv"}
    ]
  },
  "observations": []
}
```

**User**

```text
Within brain:cerebral_cortex:eukaryotic_cell:v1, what is the shortest route from ENSG00000087253 to ENSG00000259697 through the single-cell PEN layers only?
```

**Assistant thinking**

```text
The question asks for the shortest route from ENSG00000087253 to ENSG00000259697 in brain:cerebral_cortex:eukaryotic_cell:v1, which is the active multiplex. Both endpoints are already Ensembl gene IDs, so no lookup is needed. Single-cell pen layers are the scpen family, and the harness marks 32 of the 40 layers with it, so a family scope of scpen covers exactly those. Every layer in it is undirected, so each edge can be crossed either way. The question wants one route that may switch between these layers at any gene, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000087253 as the source and ENSG00000259697 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:cerebral_cortex:eukaryotic_cell:v1",
    "gene_ids": ["ENSG00000087253", "ENSG00000259697"],
    "layer_scope": {"kind": "family", "layer_family": "scpen"},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_cortex:eukaryotic_cell:v1",
        "graph_version": "e489f391bd66e7e6aa786228dc95c0d6bcb7284fe5bfaf3ee89753151892e339",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "scpen"},
        "evidence_id": "ev_s32_9927f4130f1b81df84436b85_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_cortex:eukaryotic_cell:v1",
    "layer_scope": {"kind": "family", "layer_family": "scpen"},
    "gene_ids": ["ENSG00000087253", "ENSG00000259697"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000087253", "ENSG00000005810", "ENSG00000257259", "ENSG00000259697"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000087253 → ENSG00000005810 → ENSG00000257259 → ENSG00000259697: 4 genes, so 3 hops. It starts at ENSG00000087253 and ends at ENSG00000259697, and 3 hops matches the reported hop count. The route may draw its hops from different layers in the scope; the question asks only for the route, so this 3-hop path answers it, and another route of the same length would be just as correct.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_cortex:eukaryotic_cell:v1",
        "graph_version": "e489f391bd66e7e6aa786228dc95c0d6bcb7284fe5bfaf3ee89753151892e339",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "scpen"},
        "evidence_id": "ev_s32_9927f4130f1b81df84436b85_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_cortex:eukaryotic_cell:v1",
    "layer_scope": {"kind": "family", "layer_family": "scpen"},
    "gene_ids": ["ENSG00000087253", "ENSG00000259697"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000087253", "ENSG00000005810", "ENSG00000257259", "ENSG00000259697"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path in the requested scope."
}
```

**Production variants:** scope kind and size, contexts with 1–60 PEN layers, the full hop range each scope produces, symbols instead of IDs.

### S3.2.4: TF arcs make the directions differ

**Tests:** A scope with TFs:brain: each direction is its own search, and the lengths differ.

**Source:** `brain:organ_part:inhibitory_interneuron:v1`, train view, graph version `bdbc55add8aa…`. The scope always contains TFs:brain; the source was drawn from genes with outgoing TF arcs, and the pair was kept when the two directions differ in length.

**Genes:** ENSG00000005102 = MEOX1, ENSG00000060642 = PIGV, ENSG00000068097 = HEATR6, ENSG00000084676 = NCOA1, ENSG00000205090 = TMEM240 (4 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "bdbc55add8aae151a3f1912f9b5453a9a138880b35fd1b3d4c9251d604bc18b8",
    "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:myelencephalon:cerebellar_inhibitory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:vip"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:inhibitory_interneuron:pv"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:organ_part:inhibitory_interneuron:v1, using TFs:brain and scPEN:brain:pfc:inhibitory_interneuron:pv, what is the shortest route from ENSG00000187559 to ENSG00000228528, and from ENSG00000228528 back to ENSG00000187559?
```

**Assistant thinking**

```text
The question asks for two routes in brain:organ_part:inhibitory_interneuron:v1, the active multiplex: from ENSG00000187559 to ENSG00000228528, and from ENSG00000228528 back to ENSG00000187559. Both genes are already Ensembl gene IDs, so no lookup is needed. The question names TFs:brain and scPEN:brain:pfc:inhibitory_interneuron:pv, and the harness lists both, so the scope is that list of layers. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other layer is undirected. Because a TF arc can be walked only one way, a route found from ENSG00000187559 to ENSG00000228528 cannot simply be reversed, so each direction needs its own shortest_path search over this scope, with per_layer false so the route may switch layers. There are no earlier results to reuse, so I'll start with ENSG00000187559 as the source and ENSG00000228528 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
    "gene_ids": ["ENSG00000187559", "ENSG00000228528"],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
        "graph_version": "bdbc55add8aae151a3f1912f9b5453a9a138880b35fd1b3d4c9251d604bc18b8",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_d65dbc0ec7eda9b9f0b59838_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"]},
    "gene_ids": ["ENSG00000187559", "ENSG00000228528"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000187559", "ENSG00000084676", "ENSG00000205090", "ENSG00000267194", "ENSG00000228528"],
    "hop_count": 4,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The forward search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000187559 → ENSG00000084676 → ENSG00000205090 → ENSG00000267194 → ENSG00000228528: 5 genes, so 4 hops. It starts at ENSG00000187559 and ends at ENSG00000228528, and 4 hops matches the reported hop count. Some of its hops may be TF arcs, which do not run backwards, so the search from ENSG00000228528 to ENSG00000187559 is still needed.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
    "gene_ids": ["ENSG00000228528", "ENSG00000187559"],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
        "graph_version": "bdbc55add8aae151a3f1912f9b5453a9a138880b35fd1b3d4c9251d604bc18b8",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_d65dbc0ec7eda9b9f0b59838_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"]},
    "gene_ids": ["ENSG00000228528", "ENSG00000187559"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000228528", "ENSG00000005102", "ENSG00000068097", "ENSG00000060642", "ENSG00000160113", "ENSG00000187559"],
    "hop_count": 5,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The reverse search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000228528 → ENSG00000005102 → ENSG00000068097 → ENSG00000060642 → ENSG00000160113 → ENSG00000187559: 6 genes, so 5 hops. It starts at ENSG00000228528 and ends at ENSG00000187559, and 5 hops matches the reported hop count. The two directions differ, 4 hops forward and 5 back, a difference of 5 − 4 = 1. In a scope of undirected layers alone, the forward route reversed would also be a route back, so the difference comes from TF arcs that can be walked only one way. That answers both directions asked about.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
        "graph_version": "bdbc55add8aae151a3f1912f9b5453a9a138880b35fd1b3d4c9251d604bc18b8",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_d65dbc0ec7eda9b9f0b59838_1"
      },
      {
        "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
        "graph_version": "bdbc55add8aae151a3f1912f9b5453a9a138880b35fd1b3d4c9251d604bc18b8",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_d65dbc0ec7eda9b9f0b59838_2"
      }
    ]
  },
  "result": {
    "paths": [
      {
        "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"]},
        "gene_ids": ["ENSG00000187559", "ENSG00000228528"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000187559", "ENSG00000084676", "ENSG00000205090", "ENSG00000267194", "ENSG00000228528"],
        "hop_count": 4,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      },
      {
        "multiplex_id": "brain:organ_part:inhibitory_interneuron:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:pfc:inhibitory_interneuron:pv"]},
        "gene_ids": ["ENSG00000228528", "ENSG00000187559"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000228528", "ENSG00000005102", "ENSG00000068097", "ENSG00000060642", "ENSG00000160113", "ENSG00000187559"],
        "hop_count": 5,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Shortest routes in each requested direction."
}
```

**Production variants:** reverse routes that do not exist, whole-context and family scopes with TFs:brain, one-direction questions.

### S3.2.5: A wider scope gives a different length

**Tests:** An earlier whole-multiplex result for the same pair is in context; the narrower scope needs its own search.

**Source:** `brain:lateral_structure:mononuclear_leukocyte:v1`, train view, graph version `71ec8ffbed4e…`. The pair was kept when the named scope gives a longer route than the whole multiplex.

**Genes:** ENSG00000130956 = HABP4, ENSG00000138796 = HADH, ENSG00000140988 = RPS2, ENSG00000204628 = RACK1, ENSG00000243295 = CFAP20DC-DT (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "71ec8ffbed4e148307759b1e00fe714ca736e60e8d65f908f91c17f9cb52cc8a",
    "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:t_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:t_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:micro"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:monocyte_mesoderm"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:nk_cells"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:t_cells"}
    ]
  },
  "observations": [
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
        "gene_ids": ["ENSG00000243295", "ENSG00000204628"],
        "layer_scope": {"kind": "all"},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
            "graph_version": "71ec8ffbed4e148307759b1e00fe714ca736e60e8d65f908f91c17f9cb52cc8a",
            "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
            "evidence_id": "ev_s32_d57a3b31e99b00f4e297e159_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
        "layer_scope": {"kind": "all"},
        "gene_ids": ["ENSG00000243295", "ENSG00000204628"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000243295", "ENSG00000130956", "ENSG00000204628"],
        "hop_count": 2,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    }
  ]
}
```

**User**

```text
The earlier search connected ENSG00000243295 and ENSG00000204628 across the whole multiplex. In brain:lateral_structure:mononuclear_leukocyte:v1, what is the shortest route between them if only HumanNetV3:phylogenetic and scPEN:brain:hippocampus:t_cells are used?
```

**Assistant thinking**

```text
The question asks for the shortest route from ENSG00000243295 to ENSG00000204628 in brain:lateral_structure:mononuclear_leukocyte:v1, the active multiplex, using only HumanNetV3:phylogenetic and scPEN:brain:hippocampus:t_cells. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names HumanNetV3:phylogenetic and scPEN:brain:hippocampus:t_cells, and the harness lists both, so the scope is that list of layers. Every layer in it is undirected, so each edge can be crossed either way. The question wants one route that may switch between these layers at any gene, so per_layer is false. The observations hold one shortest_path result for ENSG00000243295 to ENSG00000204628, a 2-hop route, but its scope is every layer of the multiplex, not this list, so it does not answer the question. I'll run shortest_path over the named layers with ENSG00000243295 as the source and ENSG00000204628 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
    "gene_ids": ["ENSG00000243295", "ENSG00000204628"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic", "scPEN:brain:hippocampus:t_cells"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
        "graph_version": "71ec8ffbed4e148307759b1e00fe714ca736e60e8d65f908f91c17f9cb52cc8a",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:phylogenetic", "scPEN:brain:hippocampus:t_cells"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_d57a3b31e99b00f4e297e159_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic", "scPEN:brain:hippocampus:t_cells"]},
    "gene_ids": ["ENSG00000243295", "ENSG00000204628"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000243295", "ENSG00000198721", "ENSG00000138796", "ENSG00000140988", "ENSG00000204628"],
    "hop_count": 4,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000243295 → ENSG00000198721 → ENSG00000138796 → ENSG00000140988 → ENSG00000204628: 5 genes, so 4 hops. It starts at ENSG00000243295 and ends at ENSG00000204628, and 4 hops matches the reported hop count. Removing layers can only remove hops, so a route in this scope is never shorter than the whole-multiplex one; here it is 4 − 2 = 2 hops longer. The 4-hop route is the answer for the scope asked.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
        "graph_version": "71ec8ffbed4e148307759b1e00fe714ca736e60e8d65f908f91c17f9cb52cc8a",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:phylogenetic", "scPEN:brain:hippocampus:t_cells"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_d57a3b31e99b00f4e297e159_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:lateral_structure:mononuclear_leukocyte:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:phylogenetic", "scPEN:brain:hippocampus:t_cells"]},
    "gene_ids": ["ENSG00000243295", "ENSG00000204628"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000243295", "ENSG00000198721", "ENSG00000138796", "ENSG00000140988", "ENSG00000204628"],
    "hop_count": 4,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path in the narrower requested scope."
}
```

**Production variants:** the narrow result already in context and the wide one asked, family against single layer, a narrow scope with no route.

### S3.2.6: Path plus its layers

**Tests:** Two calls: the route, then which in-scope layers record each of its hops.

**Source:** `brain:basal_forebrain:neuron_associated_cell:v1`, train view, graph version `b825e82694e4…`. Context, scope, and both genes were drawn uniformly.

**Genes:** ENSG00000020426 = MNAT1, ENSG00000060069 = CTDP1, ENSG00000138764 = CCNG2 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "b825e82694e48543a220ebcf33d872da390c80ee57744e3c0c866428b491bebb",
    "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:ependymal"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:committed_oligodendrocyte_precursor"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:ependymal"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:basal_forebrain:neuron_associated_cell:v1, what is the shortest route from ENSG00000285830 to ENSG00000103502 through HumanNetV3:cocitation, HumanNetV3:string_ppi, scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed, and scPEN:brain:basal-nuclei:ependymal, and which of those layers records each hop?
```

**Assistant thinking**

```text
The question asks for the shortest route from ENSG00000285830 to ENSG00000103502 in brain:basal_forebrain:neuron_associated_cell:v1, the active multiplex, and for the layers behind each of its hops. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names HumanNetV3:cocitation, HumanNetV3:string_ppi, scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed, and scPEN:brain:basal-nuclei:ependymal, and the harness lists all 4, so the scope is that list of layers. Every layer in it is undirected, so each edge can be crossed either way. The question wants one route that may switch between these layers at any gene, so per_layer is false. The plan takes two calls: shortest_path to find the route, then get_path_layer_counts on that route with the same scope. There are no earlier results to reuse, so I'll start with the search, ENSG00000285830 as the source and ENSG00000103502 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
    "gene_ids": ["ENSG00000285830", "ENSG00000103502"],
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"]
    },
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
        "graph_version": "b825e82694e48543a220ebcf33d872da390c80ee57744e3c0c866428b491bebb",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_319e3d83bd716abd4d0acd97_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"]
    },
    "gene_ids": ["ENSG00000285830", "ENSG00000103502"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000285830", "ENSG00000138764", "ENSG00000020426", "ENSG00000060069", "ENSG00000103502"],
    "hop_count": 4,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000285830 → ENSG00000138764 → ENSG00000020426 → ENSG00000060069 → ENSG00000103502: 5 genes, so 4 hops. It starts at ENSG00000285830 and ends at ENSG00000103502, and 4 hops matches the reported hop count. Which layers record its hops is still unknown, so I'll pass this path to get_path_layer_counts over the same scope.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
    "path_gene_ids": ["ENSG00000285830", "ENSG00000138764", "ENSG00000020426", "ENSG00000060069", "ENSG00000103502"],
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"]
    }
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
        "graph_version": "b825e82694e48543a220ebcf33d872da390c80ee57744e3c0c866428b491bebb",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_319e3d83bd716abd4d0acd97_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"]
    },
    "path_gene_ids": ["ENSG00000285830", "ENSG00000138764", "ENSG00000020426", "ENSG00000060069", "ENSG00000103502"],
    "hop_count": 4,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000285830", "ENSG00000138764"],
        "layer_ids": ["scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000138764", "ENSG00000020426"], "layer_ids": ["HumanNetV3:cocitation"]},
      {"hop": 3, "gene_ids": ["ENSG00000020426", "ENSG00000060069"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 4, "gene_ids": ["ENSG00000060069", "ENSG00000103502"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [3, 4]},
      {"layer_id": "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["scPEN:brain:basal-nuclei:ependymal"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 4 hops in order: hop 1, ENSG00000285830 to ENSG00000138764, is recorded by scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed; hop 2, ENSG00000138764 to ENSG00000020426, is recorded by HumanNetV3:cocitation; hop 3, ENSG00000020426 to ENSG00000060069, is recorded by HumanNetV3:string_ppi; hop 4, ENSG00000060069 to ENSG00000103502, is recorded by HumanNetV3:string_ppi. So the per-layer counts are HumanNetV3:cocitation 1 (hop 2), HumanNetV3:string_ppi 2 (hops 3 and 4), and scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed 1 (hop 1). These add up to 4, the route's hop count, since each hop has exactly one layer. Every hop has an in-scope layer, so the route can be re-traced layer by layer, which answers both parts of the question.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
        "graph_version": "b825e82694e48543a220ebcf33d872da390c80ee57744e3c0c866428b491bebb",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_319e3d83bd716abd4d0acd97_1"
      },
      {
        "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
        "graph_version": "b825e82694e48543a220ebcf33d872da390c80ee57744e3c0c866428b491bebb",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"],
          "layer_family": null
        },
        "evidence_id": "ev_s32_319e3d83bd716abd4d0acd97_2"
      }
    ]
  },
  "result": {
    "path": {
      "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
      "layer_scope": {
        "kind": "layers",
        "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"]
      },
      "gene_ids": ["ENSG00000285830", "ENSG00000103502"],
      "path_found": true,
      "path_gene_ids": ["ENSG00000285830", "ENSG00000138764", "ENSG00000020426", "ENSG00000060069", "ENSG00000103502"],
      "hop_count": 4,
      "missing_gene_ids": [],
      "not_in_scope_gene_ids": []
    },
    "decomposition": {
      "multiplex_id": "brain:basal_forebrain:neuron_associated_cell:v1",
      "layer_scope": {
        "kind": "layers",
        "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi", "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "scPEN:brain:basal-nuclei:ependymal"]
      },
      "path_gene_ids": ["ENSG00000285830", "ENSG00000138764", "ENSG00000020426", "ENSG00000060069", "ENSG00000103502"],
      "hop_count": 4,
      "hops": [
        {
          "hop": 1,
          "gene_ids": ["ENSG00000285830", "ENSG00000138764"],
          "layer_ids": ["scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed"]
        },
        {"hop": 2, "gene_ids": ["ENSG00000138764", "ENSG00000020426"], "layer_ids": ["HumanNetV3:cocitation"]},
        {"hop": 3, "gene_ids": ["ENSG00000020426", "ENSG00000060069"], "layer_ids": ["HumanNetV3:string_ppi"]},
        {"hop": 4, "gene_ids": ["ENSG00000060069", "ENSG00000103502"], "layer_ids": ["HumanNetV3:string_ppi"]}
      ],
      "layer_counts": [
        {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
        {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [3, 4]},
        {"layer_id": "scPEN:brain:basal-forebrain:oligodendrocyte_precursor_committed", "hop_count": 1, "hops": [1]}
      ],
      "layers_without_hops": ["scPEN:brain:basal-nuclei:ependymal"],
      "unrecorded_hops": [],
      "missing_gene_ids": [],
      "path_valid": true
    }
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path and the layers that record each of its hops."
}
```

**Production variants:** any scope kind, routes whose hops each have several layers, the path already in context (one call).

### S3.2.7: No route in the scope

**Tests:** Both genes are in scope, but the layers together do not connect them.

**Source:** `brain:all:fibroblast:v1`, train view, graph version `a9a349209344…`. The pair was drawn uniformly among scope genes the source cannot reach.

**Genes:** ENSG00000139146 = SINHCAF (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "a9a349209344934af98e020dbb46f70418494ab9a81d0e1e36c89a4fa45ff983",
    "multiplex_id": "brain:all:fibroblast:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebellum:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:myelencephalon:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:spinal-cord:fibroblast"}
    ]
  },
  "observations": []
}
```

**User**

```text
Using only TFs:brain and scPEN:brain:basal-forebrain:fibroblast, what is the shortest path from ENSG00000139146 to ENSG00000288044 in brain:all:fibroblast:v1?
```

**Assistant thinking**

```text
The question asks for the shortest path from ENSG00000139146 to ENSG00000288044 in brain:all:fibroblast:v1, the active multiplex, using only TFs:brain and scPEN:brain:basal-forebrain:fibroblast. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question names TFs:brain and scPEN:brain:basal-forebrain:fibroblast, and the harness lists both, so the scope is that list of layers. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other layer is undirected. The question wants one route that may switch between these layers at any gene, so per_layer is false. There are no earlier results to reuse, so I'll run shortest_path with ENSG00000139146 as the source and ENSG00000288044 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:all:fibroblast:v1",
    "gene_ids": ["ENSG00000139146", "ENSG00000288044"],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:basal-forebrain:fibroblast"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:all:fibroblast:v1",
        "graph_version": "a9a349209344934af98e020dbb46f70418494ab9a81d0e1e36c89a4fa45ff983",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:basal-forebrain:fibroblast"], "layer_family": null},
        "evidence_id": "ev_s32_28ac0a4bb0cc8d89597a03f8_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:all:fibroblast:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:basal-forebrain:fibroblast"]},
    "gene_ids": ["ENSG00000139146", "ENSG00000288044"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found no path, and it lists neither gene as missing from the multiplex or outside the scope. So both genes are in at least one in-scope layer, and even with hops from either layer, following TF arcs only from regulator to target, no route runs from ENSG00000139146 to ENSG00000288044. This negative holds for this scope and direction only; other layers, or the reverse direction, were not searched.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:all:fibroblast:v1",
        "graph_version": "a9a349209344934af98e020dbb46f70418494ab9a81d0e1e36c89a4fa45ff983",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:basal-forebrain:fibroblast"], "layer_family": null},
        "evidence_id": "ev_s32_28ac0a4bb0cc8d89597a03f8_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:all:fibroblast:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain", "scPEN:brain:basal-forebrain:fibroblast"]},
    "gene_ids": ["ENSG00000139146", "ENSG00000288044"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "No route connects the two genes in the requested scope."
}
```

**Production variants:** an endpoint outside every in-scope layer, family scopes, undirected scopes.

### S3.2.8: Check a proposed path in a narrower scope

**Tests:** The route is a real whole-multiplex shortest route, but some of its hops exist only outside the asked family.

**Source:** `brain:lateral_structure:glial_cell:v1`, train view, graph version `419b9601bf30…`. The route was the whole-multiplex shortest route for a uniformly drawn pair, kept when some hop has no layer of the asked family.

**Genes:** ENSG00000005156 = LIG3, ENSG00000080031 = PTPRH, ENSG00000197275 = RAD54B (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "419b9601bf303ab17369f48ca5be1d60ac756ac3235677df982d4c13719af041",
    "multiplex_id": "brain:lateral_structure:glial_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:ependymal"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:astro"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:micro"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:oligo"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:oligo_mat"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:opc"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:ependymal"}
    ]
  },
  "observations": []
}
```

**User**

```text
Here is a route from ENSG00000080031 to ENSG00000230839 in brain:lateral_structure:glial_cell:v1: ENSG00000080031, ENSG00000005156, ENSG00000197275, ENSG00000230839. Is every step usable if only the single-cell PEN layers are allowed?
```

**Assistant thinking**

```text
The question gives a route from ENSG00000080031 to ENSG00000230839 in brain:lateral_structure:glial_cell:v1, the active multiplex, and asks whether every step is usable with only the single-cell PEN layers. The route is ENSG00000080031 → ENSG00000005156 → ENSG00000197275 → ENSG00000230839: 4 genes, so 3 hops. All genes on the route are already Ensembl gene IDs, so no lookup is needed. Single-cell pen layers are the scpen family, and the harness marks 7 of the 15 layers with it, so a family scope of scpen covers exactly those. Every layer in it is undirected, so each edge can be crossed either way. A step is usable only if some layer in that family records it in the direction walked, and get_path_layer_counts reports exactly that for each hop. There are no earlier results to reuse, so I'll check the route over the scpen family.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:lateral_structure:glial_cell:v1",
    "path_gene_ids": ["ENSG00000080031", "ENSG00000005156", "ENSG00000197275", "ENSG00000230839"],
    "layer_scope": {"kind": "family", "layer_family": "scpen"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:lateral_structure:glial_cell:v1",
        "graph_version": "419b9601bf303ab17369f48ca5be1d60ac756ac3235677df982d4c13719af041",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "scpen"},
        "evidence_id": "ev_s32_adde32ff72496de5d740de87_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:lateral_structure:glial_cell:v1",
    "layer_scope": {"kind": "family", "layer_family": "scpen"},
    "path_gene_ids": ["ENSG00000080031", "ENSG00000005156", "ENSG00000197275", "ENSG00000230839"],
    "hop_count": 3,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000080031", "ENSG00000005156"], "layer_ids": []},
      {"hop": 2, "gene_ids": ["ENSG00000005156", "ENSG00000197275"], "layer_ids": []},
      {
        "hop": 3,
        "gene_ids": ["ENSG00000197275", "ENSG00000230839"],
        "layer_ids": ["scPEN:brain:pfc:glial_non-neuron:astro"]
      }
    ],
    "layer_counts": [
      {"layer_id": "scPEN:brain:pfc:glial_non-neuron:astro", "hop_count": 1, "hops": [3]}
    ],
    "layers_without_hops": ["scPEN:brain:amygdaloid-complex:ependymal", "scPEN:brain:pfc:glial_non-neuron:micro", "scPEN:brain:pfc:glial_non-neuron:oligo", "scPEN:brain:pfc:glial_non-neuron:oligo_mat", "scPEN:brain:pfc:glial_non-neuron:opc", "scPEN:brain:thalamus:ependymal"],
    "unrecorded_hops": [1, 2],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 3 hops: hop 1, ENSG00000080031 to ENSG00000005156, is recorded by no in-scope layer; hop 2, ENSG00000005156 to ENSG00000197275, is recorded by no in-scope layer; hop 3, ENSG00000197275 to ENSG00000230839, is recorded by scPEN:brain:pfc:glial_non-neuron:astro. Hops 1 and 2 have no scpen layer, so the route cannot be walked with only these layers: it is not valid in this scope, and hops 1 and 2 are the steps that fail.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:lateral_structure:glial_cell:v1",
        "graph_version": "419b9601bf303ab17369f48ca5be1d60ac756ac3235677df982d4c13719af041",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "scpen"},
        "evidence_id": "ev_s32_adde32ff72496de5d740de87_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:lateral_structure:glial_cell:v1",
    "layer_scope": {"kind": "family", "layer_family": "scpen"},
    "path_gene_ids": ["ENSG00000080031", "ENSG00000005156", "ENSG00000197275", "ENSG00000230839"],
    "hop_count": 3,
    "path_valid": false,
    "unrecorded_hops": [1, 2]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The route is not valid within the requested family."
}
```

**Production variants:** a TF arc walked backwards, a valid route, the question also asking whether it is shortest.

## S3.3 Path layer decomposition

### S3.3.1: One layer per hop

**Tests:** Each hop has exactly one layer, so the per-layer counts add up to the hop count.

**Source:** `brain:nuclear_complex_of_neuraxis:fibroblast:v1`, train view, graph version `0a677250298e…`. The route is an earlier whole-multiplex result in context; the pair was kept when every hop has exactly one layer.

**Genes:** ENSG00000071246 = VASH1, ENSG00000100105 = PATZ1, ENSG00000153714 = LURAP1L

**Harness**

```json
{
  "active_graph": {
    "graph_version": "0a677250298e9149d8cd0155a80fb5e8e0ea5bdb417dbed6abe8bbd0cc5221d7",
    "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:fibroblast"}
    ]
  },
  "observations": [
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
        "gene_ids": ["ENSG00000153714", "ENSG00000071246"],
        "layer_scope": {"kind": "all"},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
            "graph_version": "0a677250298e9149d8cd0155a80fb5e8e0ea5bdb417dbed6abe8bbd0cc5221d7",
            "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
            "evidence_id": "ev_s33_ad0a1c1004214148bb374647_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
        "layer_scope": {"kind": "all"},
        "gene_ids": ["ENSG00000153714", "ENSG00000071246"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000153714", "ENSG00000100105", "ENSG00000071246"],
        "hop_count": 2,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    }
  ]
}
```

**User**

```text
Which layer records each hop of the route found earlier from ENSG00000153714 to ENSG00000071246, and how many hops does each layer contribute?
```

**Assistant thinking**

```text
The question asks which layer records each hop of the route found earlier from ENSG00000153714 to ENSG00000071246 in brain:nuclear_complex_of_neuraxis:fibroblast:v1, the active multiplex, and how many hops each layer contributes. The observations hold that result: a shortest_path search over every layer, which found ENSG00000153714 → ENSG00000100105 → ENSG00000071246: 3 genes, so 2 hops. It gives the route but not the layers behind its hops, so I'll pass that path to get_path_layer_counts with the same scope, all 12 layers the harness lists.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
    "path_gene_ids": ["ENSG00000153714", "ENSG00000100105", "ENSG00000071246"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
        "graph_version": "0a677250298e9149d8cd0155a80fb5e8e0ea5bdb417dbed6abe8bbd0cc5221d7",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_ad0a1c1004214148bb374647_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000153714", "ENSG00000100105", "ENSG00000071246"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000153714", "ENSG00000100105"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 2, "gene_ids": ["ENSG00000100105", "ENSG00000071246"], "layer_ids": ["TFs:brain"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 1, "hops": [1]},
      {"layer_id": "TFs:brain", "hop_count": 1, "hops": [2]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:amygdaloid-complex:fibroblast", "scPEN:brain:basal-nuclei:fibroblast", "scPEN:brain:claustrum:fibroblast", "scPEN:brain:hypothalamus:fibroblast"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 2 hops in order: hop 1, ENSG00000153714 to ENSG00000100105, is recorded by HumanNetV3:string_ppi; hop 2, ENSG00000100105 to ENSG00000071246, is recorded by TFs:brain. So the per-layer counts are HumanNetV3:string_ppi 1 (hop 1) and TFs:brain 1 (hop 2). These add up to 2, the route's hop count, since each hop has exactly one layer. No hop is unrecorded, so the route re-traces layer by layer, one layer per hop.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
        "graph_version": "0a677250298e9149d8cd0155a80fb5e8e0ea5bdb417dbed6abe8bbd0cc5221d7",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_ad0a1c1004214148bb374647_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:nuclear_complex_of_neuraxis:fibroblast:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000153714", "ENSG00000100105", "ENSG00000071246"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000153714", "ENSG00000100105"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 2, "gene_ids": ["ENSG00000100105", "ENSG00000071246"], "layer_ids": ["TFs:brain"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 1, "hops": [1]},
      {"layer_id": "TFs:brain", "hop_count": 1, "hops": [2]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:amygdaloid-complex:fibroblast", "scPEN:brain:basal-nuclei:fibroblast", "scPEN:brain:claustrum:fibroblast", "scPEN:brain:hypothalamus:fibroblast"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The layers that record each hop of the earlier route."
}
```

**Production variants:** routes given in the question, routes of any length, named and family scopes.

### S3.3.2: Hops recorded by several layers

**Tests:** A hop counts under each layer that records it, so the counts can exceed the hop count.

**Source:** `brain:dorsal_plus_ventral_thalamus:neural_cell:v1`, train view, graph version `83b23f397d95…`. The route is a whole-multiplex shortest route for a uniformly drawn pair, kept when some hop has two or more layers.

**Genes:** ENSG00000166851 = PLK1 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "83b23f397d95225be79bfccb182cd7ecad6342b9dcfbd343d16cccb484b66ff6",
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:neural_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:amygdala_excitatory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:committed_oligodendrocyte_precursor"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:ependymal"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:hippocampal_dentate_gyrus"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:lamp5_lhx6_and_chandelier"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:mge_interneuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:upper_layer_intratelencephalic"}
    ]
  },
  "observations": []
}
```

**User**

```text
For the route ENSG00000057294, ENSG00000011426, ENSG00000166851 in brain:dorsal_plus_ventral_thalamus:neural_cell:v1, which layers record each hop, and how many hops does each layer record?
```

**Assistant thinking**

```text
The question gives a route in brain:dorsal_plus_ventral_thalamus:neural_cell:v1, the active multiplex: ENSG00000057294 → ENSG00000011426 → ENSG00000166851: 3 genes, so 2 hops. It asks which layers record each hop and how many hops each layer records. All genes on the route are already Ensembl gene IDs, so no lookup is needed. Any layer of the multiplex may record a hop, so the scope is all 15 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 14 layers are undirected. A hop counts under every layer that records it in the direction walked, and get_path_layer_counts lists those layers per hop. There are no earlier results to reuse, so I'll call it on this route over all layers.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:neural_cell:v1",
    "path_gene_ids": ["ENSG00000057294", "ENSG00000011426", "ENSG00000166851"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:neural_cell:v1",
        "graph_version": "83b23f397d95225be79bfccb182cd7ecad6342b9dcfbd343d16cccb484b66ff6",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_28c52f7b0167aec971036da1_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:neural_cell:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000057294", "ENSG00000011426", "ENSG00000166851"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000057294", "ENSG00000011426"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {
        "hop": 2,
        "gene_ids": ["ENSG00000011426", "ENSG00000166851"],
        "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:coexpression"]
      }
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:coexpression", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:thalamus:amygdala_excitatory", "scPEN:brain:thalamus:committed_oligodendrocyte_precursor", "scPEN:brain:thalamus:ependymal", "scPEN:brain:thalamus:hippocampal_dentate_gyrus", "scPEN:brain:thalamus:lamp5_lhx6_and_chandelier", "scPEN:brain:thalamus:mge_interneuron", "scPEN:brain:thalamus:upper_layer_intratelencephalic"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 2 hops in order: hop 1, ENSG00000057294 to ENSG00000011426, is recorded by HumanNetV3:string_ppi; hop 2, ENSG00000011426 to ENSG00000166851, is recorded by HumanNetV3:cocitation and HumanNetV3:coexpression. So the per-layer counts are HumanNetV3:cocitation 1 (hop 2), HumanNetV3:coexpression 1 (hop 2), and HumanNetV3:string_ppi 1 (hop 1). These add up to 3, more than the 2 hops, because hop 2 counts under more than one layer. No hop is unrecorded, so the route is valid across the multiplex.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:neural_cell:v1",
        "graph_version": "83b23f397d95225be79bfccb182cd7ecad6342b9dcfbd343d16cccb484b66ff6",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_28c52f7b0167aec971036da1_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:neural_cell:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000057294", "ENSG00000011426", "ENSG00000166851"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000057294", "ENSG00000011426"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {
        "hop": 2,
        "gene_ids": ["ENSG00000011426", "ENSG00000166851"],
        "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:coexpression"]
      }
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:coexpression", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:thalamus:amygdala_excitatory", "scPEN:brain:thalamus:committed_oligodendrocyte_precursor", "scPEN:brain:thalamus:ependymal", "scPEN:brain:thalamus:hippocampal_dentate_gyrus", "scPEN:brain:thalamus:lamp5_lhx6_and_chandelier", "scPEN:brain:thalamus:mge_interneuron", "scPEN:brain:thalamus:upper_layer_intratelencephalic"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The layers behind each hop, with per-layer counts."
}
```

**Production variants:** the route from an earlier result, named scopes, more layers per hop.

### S3.3.3: Family totals

**Tests:** A hop recorded by two layers of one family counts once for that family.

**Source:** `brain:cerebral_hemisphere_gray_matter:secretory_cell:v1`, train view, graph version `52ac24beb6f8…`. The route is a whole-multiplex shortest route, kept when some hop has two layers of the same family.

**Genes:** ENSG00000085365 = SCAMP1, ENSG00000169118 = CSNK1G1 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "52ac24beb6f8d6f6842f23ae9fa1cf70950b4b7d2a7378f3afa2b46dba236eeb",
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:secretory_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:thalamic_excitatory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:deep_layer_corticothalamic_and_6b"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:deep_layer_intratelencephalic"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:deep_layer_near_projecting"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:eccentric_medium_spiny_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:cortical_layer_5_excitatory_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:deep_layer_near_projecting"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:medium_spiny_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:vip"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis"}
    ]
  },
  "observations": []
}
```

**User**

```text
For the route ENSG00000270143, ENSG00000085365, ENSG00000169118, ENSG00000205037 in brain:cerebral_hemisphere_gray_matter:secretory_cell:v1, how many of its hops does each layer family account for?
```

**Assistant thinking**

```text
The question gives a route in brain:cerebral_hemisphere_gray_matter:secretory_cell:v1, the active multiplex: ENSG00000270143 → ENSG00000085365 → ENSG00000169118 → ENSG00000205037: 4 genes, so 3 hops. It asks how many of those hops each layer family accounts for. All genes on the route are already Ensembl gene IDs, so no lookup is needed. Any layer of the multiplex may record a hop, so the scope is all 21 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 20 layers are undirected. get_path_layer_counts gives the layers behind each hop; the harness gives each layer's family, and a hop counts once for a family however many of that family's layers record it. There are no earlier results to reuse, so I'll call get_path_layer_counts on this route over all layers.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:secretory_cell:v1",
    "path_gene_ids": ["ENSG00000270143", "ENSG00000085365", "ENSG00000169118", "ENSG00000205037"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:secretory_cell:v1",
        "graph_version": "52ac24beb6f8d6f6842f23ae9fa1cf70950b4b7d2a7378f3afa2b46dba236eeb",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_9750269056d712d5fa296bab_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:secretory_cell:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000270143", "ENSG00000085365", "ENSG00000169118", "ENSG00000205037"],
    "hop_count": 3,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000270143", "ENSG00000085365"],
        "layer_ids": ["scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000085365", "ENSG00000169118"], "layer_ids": ["HumanNetV3:cocitation"]},
      {
        "hop": 3,
        "gene_ids": ["ENSG00000169118", "ENSG00000205037"],
        "layer_ids": ["scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1", "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis"]
      }
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1", "hop_count": 1, "hops": [3]},
      {"layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2", "hop_count": 1, "hops": [1]},
      {"layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis", "hop_count": 1, "hops": [3]}
    ],
    "layers_without_hops": ["HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi", "TFs:brain", "scPEN:brain:cerebral-cortex:thalamic_excitatory", "scPEN:brain:claustrum:deep_layer_corticothalamic_and_6b", "scPEN:brain:claustrum:deep_layer_intratelencephalic", "scPEN:brain:claustrum:deep_layer_near_projecting", "scPEN:brain:claustrum:eccentric_medium_spiny_neuron", "scPEN:brain:hippocampus:cortical_layer_5_excitatory_neuron", "scPEN:brain:hippocampus:deep_layer_near_projecting", "scPEN:brain:hippocampus:medium_spiny_neuron", "scPEN:brain:pfc:cge_inhibitory_interneurons:vip", "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 3 hops in order: hop 1, ENSG00000270143 to ENSG00000085365, is recorded by scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2; hop 2, ENSG00000085365 to ENSG00000169118, is recorded by HumanNetV3:cocitation; hop 3, ENSG00000169118 to ENSG00000205037, is recorded by scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1 and scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis. So the per-layer counts are HumanNetV3:cocitation 1 (hop 2), scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1 1 (hop 3), scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2 1 (hop 1), and scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis 1 (hop 3). These add up to 4, more than the 3 hops, because hop 3 counts under more than one layer. By the harness families, hop 1's layer belongs to family scpen; hop 2's layer belongs to family other; hop 3's two layers both belong to family scpen. Counting each hop once per family: scpen records hops 1 and 3, so 2; other records hop 2, so 1.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:secretory_cell:v1",
        "graph_version": "52ac24beb6f8d6f6842f23ae9fa1cf70950b4b7d2a7378f3afa2b46dba236eeb",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_9750269056d712d5fa296bab_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:secretory_cell:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000270143", "ENSG00000085365", "ENSG00000169118", "ENSG00000205037"],
    "hop_count": 3,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000270143", "ENSG00000085365"],
        "layer_ids": ["scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000085365", "ENSG00000169118"], "layer_ids": ["HumanNetV3:cocitation"]},
      {
        "hop": 3,
        "gene_ids": ["ENSG00000169118", "ENSG00000205037"],
        "layer_ids": ["scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1", "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis"]
      }
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1", "hop_count": 1, "hops": [3]},
      {"layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2", "hop_count": 1, "hops": [1]},
      {"layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis", "hop_count": 1, "hops": [3]}
    ],
    "layers_without_hops": ["HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "HumanNetV3:string_ppi", "TFs:brain", "scPEN:brain:cerebral-cortex:thalamic_excitatory", "scPEN:brain:claustrum:deep_layer_corticothalamic_and_6b", "scPEN:brain:claustrum:deep_layer_intratelencephalic", "scPEN:brain:claustrum:deep_layer_near_projecting", "scPEN:brain:claustrum:eccentric_medium_spiny_neuron", "scPEN:brain:hippocampus:cortical_layer_5_excitatory_neuron", "scPEN:brain:hippocampus:deep_layer_near_projecting", "scPEN:brain:hippocampus:medium_spiny_neuron", "scPEN:brain:pfc:cge_inhibitory_interneurons:vip", "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true,
    "family_counts": [
      {"layer_family": "scpen", "hop_count": 2, "hops": [1, 3]},
      {"layer_family": "other", "hop_count": 1, "hops": [2]}
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Hops per layer family, each hop counted once per family."
}
```

**Production variants:** families split across bulk and single-cell PEN, named scopes, the route from an earlier result.

### S3.3.4: A requested layer with no hops

**Tests:** Zero hops for a requested layer is a measured count, reported as 0.

**Source:** `brain:hippocampal_formation:medium_spiny_neuron:v1`, train view, graph version `9161a12b4349…`. The route lies in two of the named layers; the third (TFs:brain) was drawn among layers that record none of its hops.

**Genes:** ENSG00000131149 = GSE1 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc",
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:medium_spiny_neuron"}
    ]
  },
  "observations": []
}
```

**User**

```text
For the route ENSG00000138382, ENSG00000100601, ENSG00000131149 in brain:hippocampal_formation:medium_spiny_neuron:v1, how many of its hops do HumanNetV3:cocitation, HumanNetV3:database, and TFs:brain each record?
```

**Assistant thinking**

```text
The question gives a route in brain:hippocampal_formation:medium_spiny_neuron:v1, the active multiplex: ENSG00000138382 → ENSG00000100601 → ENSG00000131149: 3 genes, so 2 hops. It asks how many of those hops HumanNetV3:cocitation, HumanNetV3:database, and TFs:brain each record. All genes on the route are already Ensembl gene IDs, so no lookup is needed. The question names HumanNetV3:cocitation, HumanNetV3:database, and TFs:brain, and the harness lists all 3, so the scope is that list of layers. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 2 layers are undirected. A directed layer counts a hop only when it has an arc in the direction walked. There are no earlier results to reuse, so I'll call get_path_layer_counts on this route with these three layers as the scope.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "path_gene_ids": ["ENSG00000138382", "ENSG00000100601", "ENSG00000131149"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:database", "TFs:brain"]}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "graph_version": "9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:database", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s33_04e15d5fff243bc65931ffc7_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:database", "TFs:brain"]},
    "path_gene_ids": ["ENSG00000138382", "ENSG00000100601", "ENSG00000131149"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000138382", "ENSG00000100601"], "layer_ids": ["HumanNetV3:cocitation"]},
      {"hop": 2, "gene_ids": ["ENSG00000100601", "ENSG00000131149"], "layer_ids": ["HumanNetV3:cocitation"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 2, "hops": [1, 2]}
    ],
    "layers_without_hops": ["HumanNetV3:database", "TFs:brain"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 2 hops in order: hop 1, ENSG00000138382 to ENSG00000100601, is recorded by HumanNetV3:cocitation; hop 2, ENSG00000100601 to ENSG00000131149, is recorded by HumanNetV3:cocitation. So the per-layer counts are HumanNetV3:cocitation 2 (hops 1 and 2). These add up to 2, the route's hop count, since each hop has exactly one layer. The result lists HumanNetV3:database and TFs:brain among the in-scope layers that record no hop, so their counts are 0. That zero is a completed count: the layers were checked against every hop. A layer outside the scope would have no count at all.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "graph_version": "9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:database", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s33_04e15d5fff243bc65931ffc7_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:database", "TFs:brain"]},
    "path_gene_ids": ["ENSG00000138382", "ENSG00000100601", "ENSG00000131149"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000138382", "ENSG00000100601"], "layer_ids": ["HumanNetV3:cocitation"]},
      {"hop": 2, "gene_ids": ["ENSG00000100601", "ENSG00000131149"], "layer_ids": ["HumanNetV3:cocitation"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 2, "hops": [1, 2]}
    ],
    "layers_without_hops": ["HumanNetV3:database", "TFs:brain"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Per-layer hop counts, including layers that record none."
}
```

**Production variants:** the empty layer named first or alone, a family scope with an empty layer.

### S3.3.5: A hop against a TF arc

**Tests:** A TF arc counts only in its own direction; an undirected layer can still record the same pair.

**Source:** `brain:myelencephalon:pericyte:v1`, train view, graph version `4a985eb32bf0…`. The TF arc was drawn uniformly among arcs whose pair an undirected layer also records and whose reverse is not a TF arc; the route is a whole-multiplex shortest route to the arc's target, then the hop back to its regulator.

**Genes:** ENSG00000091831 = ESR1, ENSG00000105880 = DLX5, ENSG00000154898 = CCDC144CP, ENSG00000177606 = JUN (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "4a985eb32bf0e915850126e56bc503e93734f1c4ff093122fe55fb4977a15127",
    "multiplex_id": "brain:myelencephalon:pericyte:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:myelencephalon:pericytes_mesoderm"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:myelencephalon:pericyte:v1, the route ENSG00000154898, ENSG00000066422, ENSG00000091831, ENSG00000177606, ENSG00000105880 walks from ENSG00000177606 to ENSG00000105880 at hop 4, and TFs:brain has an arc from ENSG00000105880 to ENSG00000177606. Which layers record each hop in the direction walked, and does TFs:brain count for hop 4?
```

**Assistant thinking**

```text
The question gives a route in brain:myelencephalon:pericyte:v1, the active multiplex: ENSG00000154898 → ENSG00000066422 → ENSG00000091831 → ENSG00000177606 → ENSG00000105880: 5 genes, so 4 hops. Its hop 4 walks from ENSG00000177606 to ENSG00000105880, while TFs:brain has an arc from ENSG00000105880 to ENSG00000177606. It asks which layers record each hop in the direction walked, and whether TFs:brain counts for hop 4. All genes on the route are already Ensembl gene IDs, so no lookup is needed. Any layer of the multiplex may record a hop, so the scope is all 9 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 8 layers are undirected. get_path_layer_counts lists, for each hop, only the layers that record it in the direction walked. There are no earlier results to reuse, so I'll call it on this route over all layers.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:myelencephalon:pericyte:v1",
    "path_gene_ids": ["ENSG00000154898", "ENSG00000066422", "ENSG00000091831", "ENSG00000177606", "ENSG00000105880"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:myelencephalon:pericyte:v1",
        "graph_version": "4a985eb32bf0e915850126e56bc503e93734f1c4ff093122fe55fb4977a15127",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_384f076760e6e2109884ecc1_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:myelencephalon:pericyte:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000154898", "ENSG00000066422", "ENSG00000091831", "ENSG00000177606", "ENSG00000105880"],
    "hop_count": 4,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000154898", "ENSG00000066422"],
        "layer_ids": ["scPEN:brain:myelencephalon:pericytes_mesoderm"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000066422", "ENSG00000091831"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 3, "gene_ids": ["ENSG00000091831", "ENSG00000177606"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 4, "gene_ids": ["ENSG00000177606", "ENSG00000105880"], "layer_ids": ["HumanNetV3:cocitation"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [4]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [2, 3]},
      {"layer_id": "scPEN:brain:myelencephalon:pericytes_mesoderm", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 4 hops in order: hop 1, ENSG00000154898 to ENSG00000066422, is recorded by scPEN:brain:myelencephalon:pericytes_mesoderm; hop 2, ENSG00000066422 to ENSG00000091831, is recorded by HumanNetV3:string_ppi; hop 3, ENSG00000091831 to ENSG00000177606, is recorded by HumanNetV3:string_ppi; hop 4, ENSG00000177606 to ENSG00000105880, is recorded by HumanNetV3:cocitation. So the per-layer counts are HumanNetV3:cocitation 1 (hop 4), HumanNetV3:string_ppi 2 (hops 2 and 3), and scPEN:brain:myelencephalon:pericytes_mesoderm 1 (hop 1). These add up to 4, the route's hop count, since each hop has exactly one layer. Hop 4, ENSG00000177606 to ENSG00000105880, is recorded by HumanNetV3:cocitation but not by TFs:brain. TFs:brain's arc runs from ENSG00000105880 to ENSG00000177606, against the walk, so it does not count for that hop, and TFs:brain records none of the route's hops. HumanNetV3:cocitation is undirected and records the pair either way, so the hop still counts there.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:myelencephalon:pericyte:v1",
        "graph_version": "4a985eb32bf0e915850126e56bc503e93734f1c4ff093122fe55fb4977a15127",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_384f076760e6e2109884ecc1_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:myelencephalon:pericyte:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000154898", "ENSG00000066422", "ENSG00000091831", "ENSG00000177606", "ENSG00000105880"],
    "hop_count": 4,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000154898", "ENSG00000066422"],
        "layer_ids": ["scPEN:brain:myelencephalon:pericytes_mesoderm"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000066422", "ENSG00000091831"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 3, "gene_ids": ["ENSG00000091831", "ENSG00000177606"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 4, "gene_ids": ["ENSG00000177606", "ENSG00000105880"], "layer_ids": ["HumanNetV3:cocitation"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [4]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [2, 3]},
      {"layer_id": "scPEN:brain:myelencephalon:pericytes_mesoderm", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Layers per hop in the direction walked; the TF arc runs against the walk."
}
```

**Production variants:** the arc fact left out of the question, a hop no undirected layer records (unrecorded), a scope without undirected layers.

### S3.3.6: Single-layer coverage

**Tests:** Whether one layer records every hop, read from the per-layer counts.

**Source:** `brain:cerebral_cortex:central_nervous_system_neuron:v1`, train view, graph version `dbdffcad72e4…`. The route is a whole-multiplex shortest route for a uniformly drawn pair; the question needs at least two hops.

**Genes:** ENSG00000123136 = DDX39A (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "dbdffcad72e498c84a715d54647b6ecaf6c1fbdd1ce4f09ab79442c92c076aac",
    "multiplex_id": "brain:cerebral_cortex:central_nervous_system_neuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:hippocampal_ca1-3"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:thalamic_excitatory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:deep_layer_near_projecting"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:hippocampal_ca4"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:medium_spiny_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:cge_inhibitory_interneurons:vip"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:inhibitory_interneuron:pv"}
    ]
  },
  "observations": []
}
```

**User**

```text
Does any single layer of brain:cerebral_cortex:central_nervous_system_neuron:v1 record every hop of the route ENSG00000154099, ENSG00000123136, ENSG00000110906?
```

**Assistant thinking**

```text
The question asks whether any single layer of brain:cerebral_cortex:central_nervous_system_neuron:v1, the active multiplex, records every hop of the route ENSG00000154099 → ENSG00000123136 → ENSG00000110906: 3 genes, so 2 hops. All genes on the route are already Ensembl gene IDs, so no lookup is needed. Any layer of the multiplex may record a hop, so the scope is all 16 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 15 layers are undirected. A layer covers the route only if it records both hops in the direction walked, which get_path_layer_counts shows through its per-layer counts. There are no earlier results to reuse, so I'll call it on this route over all layers.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:cerebral_cortex:central_nervous_system_neuron:v1",
    "path_gene_ids": ["ENSG00000154099", "ENSG00000123136", "ENSG00000110906"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_cortex:central_nervous_system_neuron:v1",
        "graph_version": "dbdffcad72e498c84a715d54647b6ecaf6c1fbdd1ce4f09ab79442c92c076aac",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_d93e20da2fea4f1a174b964b_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_cortex:central_nervous_system_neuron:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000154099", "ENSG00000123136", "ENSG00000110906"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000154099", "ENSG00000123136"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 2, "gene_ids": ["ENSG00000123136", "ENSG00000110906"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [1, 2]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:cerebral-cortex:hippocampal_ca1-3", "scPEN:brain:cerebral-cortex:thalamic_excitatory", "scPEN:brain:hippocampus:deep_layer_near_projecting", "scPEN:brain:hippocampus:hippocampal_ca4", "scPEN:brain:hippocampus:medium_spiny_neuron", "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1", "scPEN:brain:pfc:cge_inhibitory_interneurons:vip", "scPEN:brain:pfc:inhibitory_interneuron:pv"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 2 hops in order: hop 1, ENSG00000154099 to ENSG00000123136, is recorded by HumanNetV3:string_ppi; hop 2, ENSG00000123136 to ENSG00000110906, is recorded by HumanNetV3:string_ppi. So the per-layer counts are HumanNetV3:string_ppi 2 (hops 1 and 2). These add up to 2, the route's hop count, since each hop has exactly one layer. A layer covers the route only if its count equals the 2 hops. HumanNetV3:string_ppi records both, so that layer alone covers the route.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_cortex:central_nervous_system_neuron:v1",
        "graph_version": "dbdffcad72e498c84a715d54647b6ecaf6c1fbdd1ce4f09ab79442c92c076aac",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_d93e20da2fea4f1a174b964b_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_cortex:central_nervous_system_neuron:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000154099", "ENSG00000123136", "ENSG00000110906"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000154099", "ENSG00000123136"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 2, "gene_ids": ["ENSG00000123136", "ENSG00000110906"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [1, 2]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:cerebral-cortex:hippocampal_ca1-3", "scPEN:brain:cerebral-cortex:thalamic_excitatory", "scPEN:brain:hippocampus:deep_layer_near_projecting", "scPEN:brain:hippocampus:hippocampal_ca4", "scPEN:brain:hippocampus:medium_spiny_neuron", "scPEN:brain:pfc:cge_inhibitory_interneurons:lamp5-nos1", "scPEN:brain:pfc:cge_inhibitory_interneurons:vip", "scPEN:brain:pfc:inhibitory_interneuron:pv"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true,
    "single_layer_ids": ["HumanNetV3:string_ppi"]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Layers that record every hop of the route."
}
```

**Production variants:** routes no single layer covers, named scopes, longer routes.

### S3.3.7: An unrecorded hop

**Tests:** Hops with no in-scope layer make the route invalid there; they are reported, not skipped.

**Source:** `brain:metencephalon:t_cell:v1`, train view, graph version `28c5a99c7c55…`. The route is a whole-multiplex shortest route; the named layers were kept when they record some of its hops but not all.

**Genes:** ENSG00000025039 = RRAGD, ENSG00000164576 = SAP30L, ENSG00000230872 = MFSD13B (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "28c5a99c7c55d1a4719555936221d5a3f278c5569c7d5a4c2c5b0725693175b9",
    "multiplex_id": "brain:metencephalon:t_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:t_cells"}
    ]
  },
  "observations": []
}
```

**User**

```text
For the route ENSG00000230872, ENSG00000025039, ENSG00000171055, ENSG00000164576 in brain:metencephalon:t_cell:v1, how many of its hops do HumanNetV3:gene_neighbor, HumanNetV3:phylogenetic, and scPEN:brain:pons:t_cells each record?
```

**Assistant thinking**

```text
The question gives a route in brain:metencephalon:t_cell:v1, the active multiplex: ENSG00000230872 → ENSG00000025039 → ENSG00000171055 → ENSG00000164576: 4 genes, so 3 hops. It asks how many of those hops HumanNetV3:gene_neighbor, HumanNetV3:phylogenetic, and scPEN:brain:pons:t_cells each record. All genes on the route are already Ensembl gene IDs, so no lookup is needed. The question names HumanNetV3:gene_neighbor, HumanNetV3:phylogenetic, and scPEN:brain:pons:t_cells, and the harness lists all 3, so the scope is that list of layers. Every layer in it is undirected, so each edge can be crossed either way. There are no earlier results to reuse, so I'll call get_path_layer_counts on this route with these layers as the scope.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:metencephalon:t_cell:v1",
    "path_gene_ids": ["ENSG00000230872", "ENSG00000025039", "ENSG00000171055", "ENSG00000164576"],
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:pons:t_cells"]
    }
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:metencephalon:t_cell:v1",
        "graph_version": "28c5a99c7c55d1a4719555936221d5a3f278c5569c7d5a4c2c5b0725693175b9",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:pons:t_cells"],
          "layer_family": null
        },
        "evidence_id": "ev_s33_8269327b886161a7a7885880_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:metencephalon:t_cell:v1",
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:pons:t_cells"]
    },
    "path_gene_ids": ["ENSG00000230872", "ENSG00000025039", "ENSG00000171055", "ENSG00000164576"],
    "hop_count": 3,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000230872", "ENSG00000025039"], "layer_ids": ["scPEN:brain:pons:t_cells"]},
      {"hop": 2, "gene_ids": ["ENSG00000025039", "ENSG00000171055"], "layer_ids": []},
      {"hop": 3, "gene_ids": ["ENSG00000171055", "ENSG00000164576"], "layer_ids": []}
    ],
    "layer_counts": [
      {"layer_id": "scPEN:brain:pons:t_cells", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic"],
    "unrecorded_hops": [2, 3],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 3 hops in order: hop 1, ENSG00000230872 to ENSG00000025039, is recorded by scPEN:brain:pons:t_cells; hop 2, ENSG00000025039 to ENSG00000171055, is recorded by no in-scope layer; hop 3, ENSG00000171055 to ENSG00000164576, is recorded by no in-scope layer. So the per-layer counts are scPEN:brain:pons:t_cells 1 (hop 1). These cover 1 of the 3 hops, because hops 2 and 3 have no in-scope layer. HumanNetV3:gene_neighbor and HumanNetV3:phylogenetic record none, so their counts are 0. With hops 2 and 3 unrecorded, the route cannot be traced within these layers and is not valid here, so hops 2 and 3 are reported as unrecorded rather than counted around.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:metencephalon:t_cell:v1",
        "graph_version": "28c5a99c7c55d1a4719555936221d5a3f278c5569c7d5a4c2c5b0725693175b9",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:pons:t_cells"],
          "layer_family": null
        },
        "evidence_id": "ev_s33_8269327b886161a7a7885880_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:metencephalon:t_cell:v1",
    "layer_scope": {
      "kind": "layers",
      "layer_ids": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "scPEN:brain:pons:t_cells"]
    },
    "path_gene_ids": ["ENSG00000230872", "ENSG00000025039", "ENSG00000171055", "ENSG00000164576"],
    "hop_count": 3,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000230872", "ENSG00000025039"], "layer_ids": ["scPEN:brain:pons:t_cells"]},
      {"hop": 2, "gene_ids": ["ENSG00000025039", "ENSG00000171055"], "layer_ids": []},
      {"hop": 3, "gene_ids": ["ENSG00000171055", "ENSG00000164576"], "layer_ids": []}
    ],
    "layer_counts": [
      {"layer_id": "scPEN:brain:pons:t_cells", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic"],
    "unrecorded_hops": [2, 3],
    "missing_gene_ids": [],
    "path_valid": false
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Per-layer counts; some hops have no in-scope layer, so the route is not valid in this scope."
}
```

**Production variants:** a single unrecorded hop, family scopes, the question asking for validity directly.

### S3.3.8: Find the path, then decompose it

**Tests:** Two calls: a whole-multiplex route, then how many of its hops each layer records.

**Source:** `brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1`, train view, graph version `6de39a3eca86…`. Context, scope, and both genes were drawn uniformly.

**Genes:** ENSG00000028528 = SNX1, ENSG00000047056 = WDR37, ENSG00000105559 = PLEKHA4

**Harness**

```json
{
  "active_graph": {
    "graph_version": "6de39a3eca866df3f3e3d51b3daa8cb4c9e6f8ec53b46ef27b20392ae08726e8",
    "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:spinal-cord:fibroblast"}
    ]
  },
  "observations": []
}
```

**User**

```text
What is the shortest route from ENSG00000047056 to ENSG00000028528 across all layers of brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1, and how many of its hops does each layer record?
```

**Assistant thinking**

```text
The question asks for the shortest route from ENSG00000047056 to ENSG00000028528 in brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1, the active multiplex, and for the layers behind each of its hops. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question allows any layer, so the scope is all 10 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 9 layers are undirected. The question wants one route that may switch between these layers at any gene, so per_layer is false. The plan takes two calls: shortest_path to find the route, then get_path_layer_counts on that route with the same scope. There are no earlier results to reuse, so I'll start with the search, ENSG00000047056 as the source and ENSG00000028528 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
    "gene_ids": ["ENSG00000047056", "ENSG00000028528"],
    "layer_scope": {"kind": "all"},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
        "graph_version": "6de39a3eca866df3f3e3d51b3daa8cb4c9e6f8ec53b46ef27b20392ae08726e8",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_a6e63ad4dbd32386876ee3da_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000047056", "ENSG00000028528"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000047056", "ENSG00000105559", "ENSG00000028528"],
    "hop_count": 2,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000047056 → ENSG00000105559 → ENSG00000028528: 3 genes, so 2 hops. It starts at ENSG00000047056 and ends at ENSG00000028528, and 2 hops matches the reported hop count. Which layers record its hops is still unknown, so I'll pass this path to get_path_layer_counts over the same scope.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
    "path_gene_ids": ["ENSG00000047056", "ENSG00000105559", "ENSG00000028528"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
        "graph_version": "6de39a3eca866df3f3e3d51b3daa8cb4c9e6f8ec53b46ef27b20392ae08726e8",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_a6e63ad4dbd32386876ee3da_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000047056", "ENSG00000105559", "ENSG00000028528"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000047056", "ENSG00000105559"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 2, "gene_ids": ["ENSG00000105559", "ENSG00000028528"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [1, 2]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:hypothalamus:fibroblast", "scPEN:brain:spinal-cord:fibroblast"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 2 hops in order: hop 1, ENSG00000047056 to ENSG00000105559, is recorded by HumanNetV3:string_ppi; hop 2, ENSG00000105559 to ENSG00000028528, is recorded by HumanNetV3:string_ppi. So the per-layer counts are HumanNetV3:string_ppi 2 (hops 1 and 2). These add up to 2, the route's hop count, since each hop has exactly one layer. Every hop has an in-scope layer, so the route can be re-traced layer by layer, which answers both parts of the question.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
        "graph_version": "6de39a3eca866df3f3e3d51b3daa8cb4c9e6f8ec53b46ef27b20392ae08726e8",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_a6e63ad4dbd32386876ee3da_1"
      },
      {
        "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
        "graph_version": "6de39a3eca866df3f3e3d51b3daa8cb4c9e6f8ec53b46ef27b20392ae08726e8",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s33_a6e63ad4dbd32386876ee3da_2"
      }
    ]
  },
  "result": {
    "path": {
      "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
      "layer_scope": {"kind": "all"},
      "gene_ids": ["ENSG00000047056", "ENSG00000028528"],
      "path_found": true,
      "path_gene_ids": ["ENSG00000047056", "ENSG00000105559", "ENSG00000028528"],
      "hop_count": 2,
      "missing_gene_ids": [],
      "not_in_scope_gene_ids": []
    },
    "decomposition": {
      "multiplex_id": "brain:structure_with_developmental_contribution_from_neural_crest:fibroblast:v1",
      "layer_scope": {"kind": "all"},
      "path_gene_ids": ["ENSG00000047056", "ENSG00000105559", "ENSG00000028528"],
      "hop_count": 2,
      "hops": [
        {"hop": 1, "gene_ids": ["ENSG00000047056", "ENSG00000105559"], "layer_ids": ["HumanNetV3:string_ppi"]},
        {"hop": 2, "gene_ids": ["ENSG00000105559", "ENSG00000028528"], "layer_ids": ["HumanNetV3:string_ppi"]}
      ],
      "layer_counts": [
        {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [1, 2]}
      ],
      "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:hypothalamus:fibroblast", "scPEN:brain:spinal-cord:fibroblast"],
      "unrecorded_hops": [],
      "missing_gene_ids": [],
      "path_valid": true
    }
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A shortest path and the layers that record each of its hops."
}
```

**Production variants:** any scope kind, routes whose hops each have several layers, the path already in context (one call).

## S3.4 Compare monoplex and multiplex paths

### S3.4.1: Cross-layer only

**Tests:** No single layer connects the pair; the combined layers do.

**Source:** `brain:pons:glial_cell:v1`, train view, graph version `29155adeea5d…`. The pair was drawn uniformly among connected pairs of a random context and kept for this outcome.

**Genes:** ENSG00000028528 = SNX1, ENSG00000115255 = REEP6, ENSG00000231689 = LINC01090 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "29155adeea5da894e3007a7fc41ea2ca480c39cf89c6a0f77f5f2feb56aadeaf",
    "multiplex_id": "brain:pons:glial_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:bergmann_glia"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:ependymal"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:pons:glial_cell:v1, can a single layer connect ENSG00000231689 to ENSG00000120215, or does that take the layers combined?
```

**Assistant thinking**

```text
The question compares single layers of brain:pons:glial_cell:v1, the active multiplex, with all of them combined, for a route from ENSG00000231689 to ENSG00000120215. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question allows any layer, so the scope is all 10 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 9 layers are undirected. The comparison needs two searches over all layers: one with per_layer false for the combined route, and one with per_layer true for each layer's own route. There are no earlier results to reuse, so I'll start with the combined search, ENSG00000231689 as the source and ENSG00000120215 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:pons:glial_cell:v1",
    "gene_ids": ["ENSG00000231689", "ENSG00000120215"],
    "layer_scope": {"kind": "all"},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:pons:glial_cell:v1",
        "graph_version": "29155adeea5da894e3007a7fc41ea2ca480c39cf89c6a0f77f5f2feb56aadeaf",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_539c605b815618da58a3416d_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:pons:glial_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000231689", "ENSG00000120215"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000231689", "ENSG00000183346", "ENSG00000028528", "ENSG00000115255", "ENSG00000120215"],
    "hop_count": 4,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The combined search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000231689 → ENSG00000183346 → ENSG00000028528 → ENSG00000115255 → ENSG00000120215: 5 genes, so 4 hops. It starts at ENSG00000231689 and ends at ENSG00000120215, and 4 hops matches the reported hop count. A combined route may switch layers, so this alone does not show whether one layer could do as well; I'll search each layer on its own.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:pons:glial_cell:v1",
    "gene_ids": ["ENSG00000231689", "ENSG00000120215"],
    "layer_scope": {"kind": "all"},
    "per_layer": true
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:pons:glial_cell:v1",
        "graph_version": "29155adeea5da894e3007a7fc41ea2ca480c39cf89c6a0f77f5f2feb56aadeaf",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_539c605b815618da58a3416d_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:pons:glial_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000231689", "ENSG00000120215"],
    "missing_gene_ids": [],
    "layers": [
      {
        "layer_id": "HumanNetV3:cocitation",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000231689"]
      },
      {
        "layer_id": "HumanNetV3:coexpression",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000231689"]
      },
      {
        "layer_id": "HumanNetV3:database",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000120215", "ENSG00000231689"]
      },
      {
        "layer_id": "HumanNetV3:gene_interaction",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000120215", "ENSG00000231689"]
      },
      {
        "layer_id": "HumanNetV3:gene_neighbor",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000120215", "ENSG00000231689"]
      },
      {
        "layer_id": "HumanNetV3:phylogenetic",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000120215", "ENSG00000231689"]
      },
      {
        "layer_id": "HumanNetV3:string_ppi",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000231689"]
      },
      {
        "layer_id": "TFs:brain",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000120215", "ENSG00000231689"]
      },
      {
        "layer_id": "scPEN:brain:pons:bergmann_glia",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000231689"]
      },
      {
        "layer_id": "scPEN:brain:pons:ependymal",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000120215"]
      }
    ]
  }
}
```

**Assistant thinking**

```text
None of the 10 layers holds both genes: ENSG00000231689 is absent from 9 and ENSG00000120215 is absent from 6. No single layer has a path, while the combined search found a 4-hop route, so this route exists only by combining layers.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:pons:glial_cell:v1",
        "graph_version": "29155adeea5da894e3007a7fc41ea2ca480c39cf89c6a0f77f5f2feb56aadeaf",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_539c605b815618da58a3416d_1"
      },
      {
        "multiplex_id": "brain:pons:glial_cell:v1",
        "graph_version": "29155adeea5da894e3007a7fc41ea2ca480c39cf89c6a0f77f5f2feb56aadeaf",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_539c605b815618da58a3416d_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:pons:glial_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000231689", "ENSG00000120215"],
    "multiplex_hop_count": 4,
    "multiplex_path_gene_ids": ["ENSG00000231689", "ENSG00000183346", "ENSG00000028528", "ENSG00000115255", "ENSG00000120215"],
    "best_layer_ids": [],
    "best_layer_hop_count": null,
    "hops_saved": null,
    "comparison": "cross_layer_only"
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Single layers against the combined scope."
}
```

**Production variants:** named and family scopes, the per-layer search first, both results already in context.

### S3.4.2: The multiplex is shorter

**Tests:** Single layers connect the pair, but the combined route is shorter.

**Source:** `brain:prefrontal_cortex:microglial_cell:v1`, train view, graph version `4c9e89fed6c1…`. The pair was drawn uniformly among connected pairs of a random context and kept for this outcome.

**Genes:** ENSG00000100379 = KCTD17, ENSG00000164924 = YWHAZ, ENSG00000229807 = XIST (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "4c9e89fed6c1f9e137a9c9ea9b8aae7f4933ccdb7647d5fba22d00a5d84b41b9",
    "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:glial_non-neuron:micro"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:prefrontal_cortex:microglial_cell:v1, how does the shortest route from ENSG00000100379 to ENSG00000229807 across all layers compare with the best route inside any single layer?
```

**Assistant thinking**

```text
The question compares single layers of brain:prefrontal_cortex:microglial_cell:v1, the active multiplex, with all of them combined, for a route from ENSG00000100379 to ENSG00000229807. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question allows any layer, so the scope is all 9 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 8 layers are undirected. The comparison needs two searches over all layers: one with per_layer false for the combined route, and one with per_layer true for each layer's own route. There are no earlier results to reuse, so I'll start with the combined search, ENSG00000100379 as the source and ENSG00000229807 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
    "gene_ids": ["ENSG00000100379", "ENSG00000229807"],
    "layer_scope": {"kind": "all"},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
        "graph_version": "4c9e89fed6c1f9e137a9c9ea9b8aae7f4933ccdb7647d5fba22d00a5d84b41b9",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_becc9be241c59462069be57b_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000100379", "ENSG00000229807"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000100379", "ENSG00000007047", "ENSG00000164924", "ENSG00000229807"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The combined search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000100379 → ENSG00000007047 → ENSG00000164924 → ENSG00000229807: 4 genes, so 3 hops. It starts at ENSG00000100379 and ends at ENSG00000229807, and 3 hops matches the reported hop count. A combined route may switch layers, so this alone does not show whether one layer could do as well; I'll search each layer on its own.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
    "gene_ids": ["ENSG00000100379", "ENSG00000229807"],
    "layer_scope": {"kind": "all"},
    "per_layer": true
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
        "graph_version": "4c9e89fed6c1f9e137a9c9ea9b8aae7f4933ccdb7647d5fba22d00a5d84b41b9",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_becc9be241c59462069be57b_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000100379", "ENSG00000229807"],
    "missing_gene_ids": [],
    "layers": [
      {
        "layer_id": "HumanNetV3:cocitation",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000229807"]
      },
      {
        "layer_id": "HumanNetV3:coexpression",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000100379", "ENSG00000229807"]
      },
      {
        "layer_id": "HumanNetV3:database",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000100379", "ENSG00000229807"]
      },
      {
        "layer_id": "HumanNetV3:gene_interaction",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000100379", "ENSG00000229807"]
      },
      {
        "layer_id": "HumanNetV3:gene_neighbor",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000100379", "ENSG00000229807"]
      },
      {
        "layer_id": "HumanNetV3:phylogenetic",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000100379", "ENSG00000229807"]
      },
      {
        "layer_id": "HumanNetV3:string_ppi",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000229807"]
      },
      {
        "layer_id": "TFs:brain",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000229807"]
      },
      {
        "layer_id": "scPEN:brain:pfc:glial_non-neuron:micro",
        "path_found": true,
        "path_gene_ids": ["ENSG00000100379", "ENSG00000099800", "ENSG00000099977", "ENSG00000148362", "ENSG00000150316", "ENSG00000221923", "ENSG00000270604", "ENSG00000256150", "ENSG00000229807"],
        "hop_count": 8,
        "not_in_layer_gene_ids": []
      }
    ]
  }
}
```

**Assistant thinking**

```text
Of the 9 layers, scPEN:brain:pfc:glial_non-neuron:micro has a path of 8 hops; the other 8 layers lack at least one gene (ENSG00000100379 is absent from 5 and ENSG00000229807 is absent from 8). The best single layer is scPEN:brain:pfc:glial_non-neuron:micro, with 8 hops, against 3 for the combined route, so combining layers saves 8 − 3 = 5 hops.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
        "graph_version": "4c9e89fed6c1f9e137a9c9ea9b8aae7f4933ccdb7647d5fba22d00a5d84b41b9",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_becc9be241c59462069be57b_1"
      },
      {
        "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
        "graph_version": "4c9e89fed6c1f9e137a9c9ea9b8aae7f4933ccdb7647d5fba22d00a5d84b41b9",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_becc9be241c59462069be57b_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:prefrontal_cortex:microglial_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000100379", "ENSG00000229807"],
    "multiplex_hop_count": 3,
    "multiplex_path_gene_ids": ["ENSG00000100379", "ENSG00000007047", "ENSG00000164924", "ENSG00000229807"],
    "best_layer_ids": ["scPEN:brain:pfc:glial_non-neuron:micro"],
    "best_layer_hop_count": 8,
    "hops_saved": 5,
    "comparison": "multiplex_shorter"
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Single layers against the combined scope."
}
```

**Production variants:** named and family scopes, the per-layer search first, both results already in context.

### S3.4.3: One layer matches

**Tests:** A single layer already gives the combined route's length.

**Source:** `brain:basal_forebrain:ependymal_cell:v1`, train view, graph version `4e9c3d73e25f…`. The pair was drawn uniformly among connected pairs of a random context and kept for this outcome.

**Genes:** ENSG00000103742 = IGDCC4, ENSG00000104112 = SCG3, ENSG00000125037 = EMC3 (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "4e9c3d73e25f4fae391d4a7c8e97a426e22e7412d46d95cb7ef5f87329e9384f",
    "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:ependymal"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-nuclei:ependymal"}
    ]
  },
  "observations": []
}
```

**User**

```text
Does combining the layers of brain:basal_forebrain:ependymal_cell:v1 shorten the route from ENSG00000125037 to ENSG00000104112, compared with the best single layer?
```

**Assistant thinking**

```text
The question compares single layers of brain:basal_forebrain:ependymal_cell:v1, the active multiplex, with all of them combined, for a route from ENSG00000125037 to ENSG00000104112. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question allows any layer, so the scope is all 10 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 9 layers are undirected. The comparison needs two searches over all layers: one with per_layer false for the combined route, and one with per_layer true for each layer's own route. There are no earlier results to reuse, so I'll start with the combined search, ENSG00000125037 as the source and ENSG00000104112 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
    "gene_ids": ["ENSG00000125037", "ENSG00000104112"],
    "layer_scope": {"kind": "all"},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
        "graph_version": "4e9c3d73e25f4fae391d4a7c8e97a426e22e7412d46d95cb7ef5f87329e9384f",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_87d341fd9e3a046f77046def_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000125037", "ENSG00000104112"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000125037", "ENSG00000004866", "ENSG00000103742", "ENSG00000104112"],
    "hop_count": 3,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The combined search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000125037 → ENSG00000004866 → ENSG00000103742 → ENSG00000104112: 4 genes, so 3 hops. It starts at ENSG00000125037 and ends at ENSG00000104112, and 3 hops matches the reported hop count. A combined route may switch layers, so this alone does not show whether one layer could do as well; I'll search each layer on its own.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
    "gene_ids": ["ENSG00000125037", "ENSG00000104112"],
    "layer_scope": {"kind": "all"},
    "per_layer": true
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
        "graph_version": "4e9c3d73e25f4fae391d4a7c8e97a426e22e7412d46d95cb7ef5f87329e9384f",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_87d341fd9e3a046f77046def_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000125037", "ENSG00000104112"],
    "missing_gene_ids": [],
    "layers": [
      {
        "layer_id": "HumanNetV3:cocitation",
        "path_found": true,
        "path_gene_ids": ["ENSG00000125037", "ENSG00000010292", "ENSG00000156802", "ENSG00000104112"],
        "hop_count": 3,
        "not_in_layer_gene_ids": []
      },
      {
        "layer_id": "HumanNetV3:coexpression",
        "path_found": true,
        "path_gene_ids": ["ENSG00000125037", "ENSG00000100225", "ENSG00000066926", "ENSG00000184792", "ENSG00000151474", "ENSG00000104112"],
        "hop_count": 5,
        "not_in_layer_gene_ids": []
      },
      {
        "layer_id": "HumanNetV3:database",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000104112", "ENSG00000125037"]
      },
      {
        "layer_id": "HumanNetV3:gene_interaction",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000104112"]
      },
      {
        "layer_id": "HumanNetV3:gene_neighbor",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000104112", "ENSG00000125037"]
      },
      {
        "layer_id": "HumanNetV3:phylogenetic",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000104112", "ENSG00000125037"]
      },
      {
        "layer_id": "HumanNetV3:string_ppi",
        "path_found": true,
        "path_gene_ids": ["ENSG00000125037", "ENSG00000046651", "ENSG00000020922", "ENSG00000104112"],
        "hop_count": 3,
        "not_in_layer_gene_ids": []
      },
      {
        "layer_id": "TFs:brain",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": []
      },
      {
        "layer_id": "scPEN:brain:basal-forebrain:ependymal",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000125037"]
      },
      {
        "layer_id": "scPEN:brain:basal-nuclei:ependymal",
        "path_found": true,
        "path_gene_ids": ["ENSG00000125037", "ENSG00000170917", "ENSG00000111218", "ENSG00000124098", "ENSG00000188372", "ENSG00000274180", "ENSG00000145194", "ENSG00000120616", "ENSG00000104112"],
        "hop_count": 8,
        "not_in_layer_gene_ids": []
      }
    ]
  }
}
```

**Assistant thinking**

```text
Of the 10 layers, 4 have a path: HumanNetV3:cocitation (3 hops), HumanNetV3:coexpression (5 hops), HumanNetV3:string_ppi (3 hops), and scPEN:brain:basal-nuclei:ependymal (8 hops); TFs:brain holds both genes but has no route between them; the other 5 layers lack at least one gene (ENSG00000125037 is absent from 4 and ENSG00000104112 is absent from 4). The best single layers are HumanNetV3:cocitation and HumanNetV3:string_ppi, with 3 hops each, the same as the 3-hop combined route, so combining layers saves 3 − 3 = 0 hops: a single layer already matches it.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
        "graph_version": "4e9c3d73e25f4fae391d4a7c8e97a426e22e7412d46d95cb7ef5f87329e9384f",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_87d341fd9e3a046f77046def_1"
      },
      {
        "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
        "graph_version": "4e9c3d73e25f4fae391d4a7c8e97a426e22e7412d46d95cb7ef5f87329e9384f",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_87d341fd9e3a046f77046def_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:basal_forebrain:ependymal_cell:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000125037", "ENSG00000104112"],
    "multiplex_hop_count": 3,
    "multiplex_path_gene_ids": ["ENSG00000125037", "ENSG00000004866", "ENSG00000103742", "ENSG00000104112"],
    "best_layer_ids": ["HumanNetV3:cocitation", "HumanNetV3:string_ppi"],
    "best_layer_hop_count": 3,
    "hops_saved": 0,
    "comparison": "layer_matches"
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Single layers against the combined scope."
}
```

**Production variants:** named and family scopes, the per-layer search first, both results already in context.

### S3.4.4: Missing endpoint against no route

**Tests:** A layer without an endpoint has no path for a different reason than a layer that holds both genes.

**Source:** `brain:brodmann_1909_area_24:bulk:v1`, train view, graph version `2efc8942125d…`. The pair was drawn uniformly from the multiplex and kept when both reasons occur among its layers.

**Genes:** none with a registry symbol (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "2efc8942125df76058d401e13d2dc2c9878f6c6c842143cc74d0905e8852e45b",
    "multiplex_id": "brain:brodmann_1909_area_24:bulk:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "bulk_pen", "layer_id": "bulkPEN:brain:anterior_cingulate_cortex_ba24"}
    ]
  },
  "observations": []
}
```

**User**

```text
In which layers of brain:brodmann_1909_area_24:bulk:v1 is there no path from ENSG00000266200 to ENSG00000224232, and for each, is that because a gene is missing from the layer or because the layer does not connect them?
```

**Assistant thinking**

```text
The question asks in which layers of brain:brodmann_1909_area_24:bulk:v1, the active multiplex, no path runs from ENSG00000266200 to ENSG00000224232, and for each such layer whether a gene is missing from it or the layer does not connect them. Both endpoints are already Ensembl gene IDs, so no lookup is needed. The question allows any layer, so the scope is all 9 layers the harness lists. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 8 layers are undirected. One search with per_layer true gives each layer's own result, including the genes it lacks. There are no earlier results to reuse, so I'll run it with ENSG00000266200 as the source and ENSG00000224232 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:brodmann_1909_area_24:bulk:v1",
    "gene_ids": ["ENSG00000266200", "ENSG00000224232"],
    "layer_scope": {"kind": "all"},
    "per_layer": true
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:brodmann_1909_area_24:bulk:v1",
        "graph_version": "2efc8942125df76058d401e13d2dc2c9878f6c6c842143cc74d0905e8852e45b",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_9e68ecfe1ecd0feb0f4aadb4_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:brodmann_1909_area_24:bulk:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000266200", "ENSG00000224232"],
    "missing_gene_ids": [],
    "layers": [
      {
        "layer_id": "HumanNetV3:cocitation",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "HumanNetV3:coexpression",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "HumanNetV3:database",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "HumanNetV3:gene_interaction",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "HumanNetV3:gene_neighbor",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "HumanNetV3:phylogenetic",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "HumanNetV3:string_ppi",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "TFs:brain",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]
      },
      {
        "layer_id": "bulkPEN:brain:anterior_cingulate_cortex_ba24",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": []
      }
    ]
  }
}
```

**Assistant thinking**

```text
The search lists no gene as missing from the multiplex. Of the 9 layers, bulkPEN:brain:anterior_cingulate_cortex_ba24 holds both genes but has no route between them; HumanNetV3:cocitation, HumanNetV3:coexpression, HumanNetV3:database, HumanNetV3:gene_interaction, HumanNetV3:gene_neighbor, HumanNetV3:phylogenetic, HumanNetV3:string_ppi, and TFs:brain each lack both genes. So bulkPEN:brain:anterior_cingulate_cortex_ba24 is the layer where both genes are present and still unconnected. In the other 8 layers, the path is undefined because an endpoint is not in the layer at all.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:brodmann_1909_area_24:bulk:v1",
        "graph_version": "2efc8942125df76058d401e13d2dc2c9878f6c6c842143cc74d0905e8852e45b",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_9e68ecfe1ecd0feb0f4aadb4_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:brodmann_1909_area_24:bulk:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000266200", "ENSG00000224232"],
    "layers_with_path": [],
    "layers_without_route": ["bulkPEN:brain:anterior_cingulate_cortex_ba24"],
    "layers_missing_endpoint": [
      {"layer_id": "HumanNetV3:cocitation", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "HumanNetV3:coexpression", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "HumanNetV3:database", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "HumanNetV3:gene_interaction", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "HumanNetV3:gene_neighbor", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "HumanNetV3:phylogenetic", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "HumanNetV3:string_ppi", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]},
      {"layer_id": "TFs:brain", "not_in_layer_gene_ids": ["ENSG00000224232", "ENSG00000266200"]}
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Layers without a path, split by reason."
}
```

**Production variants:** named scopes, one endpoint missing from some layers, layers that do connect the pair.

### S3.4.5: The combined result alone is not enough

**Tests:** Only the combined result is in context; whether a single layer suffices needs the per-layer search.

**Source:** `brain:prefrontal_cortex:glutamatergic_neuron:v1`, train view, graph version `c0b7e7dd5d22…`. The pair was drawn uniformly; the outcome (multiplex_shorter) was not chosen.

**Genes:** ENSG00000115252 = PDE1A (3 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "c0b7e7dd5d223f12091c5ea2a16bb4e50f34b672dba5d464872673a027ef2fc5",
    "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis"}
    ]
  },
  "observations": [
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
        "gene_ids": ["ENSG00000176953", "ENSG00000233997"],
        "layer_scope": {"kind": "all"},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
            "graph_version": "c0b7e7dd5d223f12091c5ea2a16bb4e50f34b672dba5d464872673a027ef2fc5",
            "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
            "evidence_id": "ev_s34_04227b2e1fdb684ad979d5e0_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
        "layer_scope": {"kind": "all"},
        "gene_ids": ["ENSG00000176953", "ENSG00000233997"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000176953", "ENSG00000072736", "ENSG00000115252", "ENSG00000233997"],
        "hop_count": 3,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    }
  ]
}
```

**User**

```text
The earlier search found a 3-hop route from ENSG00000176953 to ENSG00000233997 across brain:prefrontal_cortex:glutamatergic_neuron:v1. Is that route possible only by combining layers?
```

**Assistant thinking**

```text
The question asks whether the earlier 3-hop route from ENSG00000176953 to ENSG00000233997 in brain:prefrontal_cortex:glutamatergic_neuron:v1, the active multiplex, is possible only by combining layers. The observations hold that result: a shortest_path search over every layer with per_layer false, which found ENSG00000176953 → ENSG00000072736 → ENSG00000115252 → ENSG00000233997: 4 genes, so 3 hops. A combined route may switch layers at any gene, so it cannot show whether a single layer also connects the pair. That needs each layer searched on its own, so I'll run shortest_path over all 11 layers with per_layer true, ENSG00000176953 as the source and ENSG00000233997 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
    "gene_ids": ["ENSG00000176953", "ENSG00000233997"],
    "layer_scope": {"kind": "all"},
    "per_layer": true
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
        "graph_version": "c0b7e7dd5d223f12091c5ea2a16bb4e50f34b672dba5d464872673a027ef2fc5",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_04227b2e1fdb684ad979d5e0_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000176953", "ENSG00000233997"],
    "missing_gene_ids": [],
    "layers": [
      {
        "layer_id": "HumanNetV3:cocitation",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000233997"]
      },
      {
        "layer_id": "HumanNetV3:coexpression",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000233997"]
      },
      {
        "layer_id": "HumanNetV3:database",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000176953", "ENSG00000233997"]
      },
      {
        "layer_id": "HumanNetV3:gene_interaction",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000176953", "ENSG00000233997"]
      },
      {
        "layer_id": "HumanNetV3:gene_neighbor",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000176953", "ENSG00000233997"]
      },
      {
        "layer_id": "HumanNetV3:phylogenetic",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000176953", "ENSG00000233997"]
      },
      {
        "layer_id": "HumanNetV3:string_ppi",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000233997"]
      },
      {
        "layer_id": "TFs:brain",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000176953", "ENSG00000233997"]
      },
      {
        "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2",
        "path_found": true,
        "path_gene_ids": ["ENSG00000176953", "ENSG00000073969", "ENSG00000066422", "ENSG00000170606", "ENSG00000103342", "ENSG00000160131", "ENSG00000183473", "ENSG00000186918", "ENSG00000233997"],
        "hop_count": 8,
        "not_in_layer_gene_ids": []
      },
      {
        "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb",
        "path_found": true,
        "path_gene_ids": ["ENSG00000176953", "ENSG00000112640", "ENSG00000134684", "ENSG00000099284", "ENSG00000204396", "ENSG00000214113", "ENSG00000234771", "ENSG00000231980", "ENSG00000233997"],
        "hop_count": 8,
        "not_in_layer_gene_ids": []
      },
      {
        "layer_id": "scPEN:brain:pfc:excitatory_principal_neurons:l5-6-themis",
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "not_in_layer_gene_ids": ["ENSG00000233997"]
      }
    ]
  }
}
```

**Assistant thinking**

```text
Of the 11 layers, 2 have a path: scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2 (8 hops) and scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb (8 hops); the other 9 layers lack at least one gene (ENSG00000176953 is absent from 5 and ENSG00000233997 is absent from 9). The best single layers are scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2 and scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb, with 8 hops each, against 3 for the combined route, so combining layers saves 8 − 3 = 5 hops. So the route is not possible only by combining layers.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
        "graph_version": "c0b7e7dd5d223f12091c5ea2a16bb4e50f34b672dba5d464872673a027ef2fc5",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_04227b2e1fdb684ad979d5e0_1"
      },
      {
        "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
        "graph_version": "c0b7e7dd5d223f12091c5ea2a16bb4e50f34b672dba5d464872673a027ef2fc5",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_04227b2e1fdb684ad979d5e0_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:prefrontal_cortex:glutamatergic_neuron:v1",
    "layer_scope": {"kind": "all"},
    "gene_ids": ["ENSG00000176953", "ENSG00000233997"],
    "multiplex_hop_count": 3,
    "multiplex_path_gene_ids": ["ENSG00000176953", "ENSG00000072736", "ENSG00000115252", "ENSG00000233997"],
    "best_layer_ids": ["scPEN:brain:pfc:excitatory_principal_neurons:l2-3-cux2", "scPEN:brain:pfc:excitatory_principal_neurons:l4-rorb"],
    "best_layer_hop_count": 8,
    "hops_saved": 5,
    "comparison": "multiplex_shorter"
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Single layers against the combined scope."
}
```

**Production variants:** every comparison outcome, the per-layer result already in context (no call needed).

### S3.4.6: Where a cross-layer route changes layers

**Tests:** Given a cross-layer-only result, the decomposition shows the layer behind each stretch of the route.

**Source:** `brain:organ_part:blood_vessel_endothelial_cell:v1`, train view, graph version `8c8fa4001388…`. The pair was kept when no single layer connects it; both earlier results are in context.

**Genes:** ENSG00000000938 = FGR, ENSG00000110711 = AIP, ENSG00000186642 = PDE2A, ENSG00000259236 = GOLGA8VP (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "8c8fa4001388c66a610972ae0f5f972878fc0d185fec4ae43711b62978dd78b5",
    "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:amygdala_excitatory"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebellum:artery_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebellum:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebellum:vein_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:artery_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:artery_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:vein_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hippocampus:vein_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:myelencephalon:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:myelencephalon:vein_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:artery_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:pons:vein_capillary_endothelial_cell"}
    ]
  },
  "observations": [
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
        "gene_ids": ["ENSG00000287338", "ENSG00000259236"],
        "layer_scope": {"kind": "all"},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
            "graph_version": "8c8fa4001388c66a610972ae0f5f972878fc0d185fec4ae43711b62978dd78b5",
            "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
            "evidence_id": "ev_s34_ed9cbdb1ad379198f1676ea0_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
        "layer_scope": {"kind": "all"},
        "gene_ids": ["ENSG00000287338", "ENSG00000259236"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000287338", "ENSG00000000938", "ENSG00000110711", "ENSG00000186642", "ENSG00000259236"],
        "hop_count": 4,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    },
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
        "gene_ids": ["ENSG00000287338", "ENSG00000259236"],
        "layer_scope": {"kind": "all"},
        "per_layer": true
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
            "graph_version": "8c8fa4001388c66a610972ae0f5f972878fc0d185fec4ae43711b62978dd78b5",
            "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
            "evidence_id": "ev_s34_ed9cbdb1ad379198f1676ea0_2"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
        "layer_scope": {"kind": "all"},
        "gene_ids": ["ENSG00000287338", "ENSG00000259236"],
        "missing_gene_ids": [],
        "layers": [
          {
            "layer_id": "HumanNetV3:cocitation",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "HumanNetV3:coexpression",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "HumanNetV3:database",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "HumanNetV3:gene_interaction",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "HumanNetV3:gene_neighbor",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "HumanNetV3:phylogenetic",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "HumanNetV3:string_ppi",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "TFs:brain",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "scPEN:brain:amygdaloid-complex:capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:basal-forebrain:amygdala_excitatory",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236", "ENSG00000287338"]
          },
          {
            "layer_id": "scPEN:brain:cerebellum:artery_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:cerebellum:capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:cerebellum:vein_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:cerebral-cortex:artery_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:cerebral-cortex:artery_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:cerebral-cortex:vein_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:hippocampus:capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:hippocampus:vein_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:myelencephalon:capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:myelencephalon:vein_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:pons:artery_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:pons:capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000259236"]
          },
          {
            "layer_id": "scPEN:brain:pons:vein_capillary_endothelial_cell",
            "path_found": false,
            "path_gene_ids": [],
            "hop_count": null,
            "not_in_layer_gene_ids": ["ENSG00000287338"]
          }
        ]
      }
    }
  ]
}
```

**User**

```text
The earlier results show that no single layer of brain:organ_part:blood_vessel_endothelial_cell:v1 connects ENSG00000287338 to ENSG00000259236, but the layers combined do. Which layers does that combined route use, and at which hops does it change layers?
```

**Assistant thinking**

```text
The question asks which layers the combined route from ENSG00000287338 to ENSG00000259236 in brain:organ_part:blood_vessel_endothelial_cell:v1, the active multiplex, uses, and at which hops it changes layers. The observations hold two shortest_path results over every layer. The combined one, with per_layer false, found ENSG00000287338 → ENSG00000000938 → ENSG00000110711 → ENSG00000186642 → ENSG00000259236: 5 genes, so 4 hops. The per-layer one has no layer with a path of its own. None of the 23 layers holds both genes: ENSG00000287338 is absent from 10 and ENSG00000259236 is absent from 22. Neither result says which layers record each hop, so I'll call get_path_layer_counts on the combined route over all layers.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
    "path_gene_ids": ["ENSG00000287338", "ENSG00000000938", "ENSG00000110711", "ENSG00000186642", "ENSG00000259236"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
        "graph_version": "8c8fa4001388c66a610972ae0f5f972878fc0d185fec4ae43711b62978dd78b5",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_ed9cbdb1ad379198f1676ea0_3"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000287338", "ENSG00000000938", "ENSG00000110711", "ENSG00000186642", "ENSG00000259236"],
    "hop_count": 4,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000287338", "ENSG00000000938"],
        "layer_ids": ["scPEN:brain:cerebellum:capillary_endothelial_cell"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000000938", "ENSG00000110711"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 3, "gene_ids": ["ENSG00000110711", "ENSG00000186642"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {
        "hop": 4,
        "gene_ids": ["ENSG00000186642", "ENSG00000259236"],
        "layer_ids": ["scPEN:brain:pons:vein_capillary_endothelial_cell"]
      }
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [2, 3]},
      {"layer_id": "scPEN:brain:cerebellum:capillary_endothelial_cell", "hop_count": 1, "hops": [1]},
      {"layer_id": "scPEN:brain:pons:vein_capillary_endothelial_cell", "hop_count": 1, "hops": [4]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:amygdaloid-complex:capillary_endothelial_cell", "scPEN:brain:basal-forebrain:amygdala_excitatory", "scPEN:brain:cerebellum:artery_capillary_endothelial_cell", "scPEN:brain:cerebellum:vein_capillary_endothelial_cell", "scPEN:brain:cerebral-cortex:artery_capillary_endothelial_cell", "scPEN:brain:cerebral-cortex:artery_endothelial_cell", "scPEN:brain:cerebral-cortex:vein_capillary_endothelial_cell", "scPEN:brain:hippocampus:capillary_endothelial_cell", "scPEN:brain:hippocampus:vein_capillary_endothelial_cell", "scPEN:brain:myelencephalon:capillary_endothelial_cell", "scPEN:brain:myelencephalon:vein_capillary_endothelial_cell", "scPEN:brain:pons:artery_capillary_endothelial_cell", "scPEN:brain:pons:capillary_endothelial_cell"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 4 hops in order: hop 1, ENSG00000287338 to ENSG00000000938, is recorded by scPEN:brain:cerebellum:capillary_endothelial_cell; hop 2, ENSG00000000938 to ENSG00000110711, is recorded by HumanNetV3:string_ppi; hop 3, ENSG00000110711 to ENSG00000186642, is recorded by HumanNetV3:string_ppi; hop 4, ENSG00000186642 to ENSG00000259236, is recorded by scPEN:brain:pons:vein_capillary_endothelial_cell. Taking them in order, hop 1 starts a stretch in scPEN:brain:cerebellum:capillary_endothelial_cell; hop 2 shares no layer with that stretch, so the route changes layers there; hop 3 shares HumanNetV3:string_ppi with that stretch, so it continues; hop 4 shares no layer with that stretch, so the route changes layers there. So the route runs in 3 stretches: hop 1 in scPEN:brain:cerebellum:capillary_endothelial_cell; hops 2 and 3 in HumanNetV3:string_ppi; hop 4 in scPEN:brain:pons:vein_capillary_endothelial_cell.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
        "graph_version": "8c8fa4001388c66a610972ae0f5f972878fc0d185fec4ae43711b62978dd78b5",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_ed9cbdb1ad379198f1676ea0_3"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:organ_part:blood_vessel_endothelial_cell:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000287338", "ENSG00000000938", "ENSG00000110711", "ENSG00000186642", "ENSG00000259236"],
    "hop_count": 4,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000287338", "ENSG00000000938"],
        "layer_ids": ["scPEN:brain:cerebellum:capillary_endothelial_cell"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000000938", "ENSG00000110711"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hop": 3, "gene_ids": ["ENSG00000110711", "ENSG00000186642"], "layer_ids": ["HumanNetV3:string_ppi"]},
      {
        "hop": 4,
        "gene_ids": ["ENSG00000186642", "ENSG00000259236"],
        "layer_ids": ["scPEN:brain:pons:vein_capillary_endothelial_cell"]
      }
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 2, "hops": [2, 3]},
      {"layer_id": "scPEN:brain:cerebellum:capillary_endothelial_cell", "hop_count": 1, "hops": [1]},
      {"layer_id": "scPEN:brain:pons:vein_capillary_endothelial_cell", "hop_count": 1, "hops": [4]}
    ],
    "layers_without_hops": ["HumanNetV3:cocitation", "HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:amygdaloid-complex:capillary_endothelial_cell", "scPEN:brain:basal-forebrain:amygdala_excitatory", "scPEN:brain:cerebellum:artery_capillary_endothelial_cell", "scPEN:brain:cerebellum:vein_capillary_endothelial_cell", "scPEN:brain:cerebral-cortex:artery_capillary_endothelial_cell", "scPEN:brain:cerebral-cortex:artery_endothelial_cell", "scPEN:brain:cerebral-cortex:vein_capillary_endothelial_cell", "scPEN:brain:hippocampus:capillary_endothelial_cell", "scPEN:brain:hippocampus:vein_capillary_endothelial_cell", "scPEN:brain:myelencephalon:capillary_endothelial_cell", "scPEN:brain:myelencephalon:vein_capillary_endothelial_cell", "scPEN:brain:pons:artery_capillary_endothelial_cell", "scPEN:brain:pons:capillary_endothelial_cell"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true,
    "segments": [
      {"hops": [1], "layer_ids": ["scPEN:brain:cerebellum:capillary_endothelial_cell"]},
      {"hops": [2, 3], "layer_ids": ["HumanNetV3:string_ppi"]},
      {"hops": [4], "layer_ids": ["scPEN:brain:pons:vein_capillary_endothelial_cell"]}
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The layers behind each stretch of the cross-layer route."
}
```

**Production variants:** stretches recorded by several layers, the earlier results absent (three calls), named scopes.

### S3.4.7: A mixed-evidence route is not a mechanism

**Tests:** A route joining different evidence families shows connection in scope, not a pathway or mechanism.

**Source:** `brain:hypothalamus:glutamatergic_neuron:v1`, train view, graph version `3e2cbca6c7db…`. The pair was drawn uniformly and kept when no single family records every hop of its whole-multiplex route.

**Genes:** ENSG00000015285 = WAS, ENSG00000132341 = RAN, ENSG00000132510 = KDM6B (1 other without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "3e2cbca6c7dbd9fda9726f6b0c51b0a16cf219a41c019a8f8c3c482061905dac",
    "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:deep_layer_corticothalamic_and_6b"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:hypothalamus:deep_layer_intratelencephalic"}
    ]
  },
  "observations": [
    {
      "operation": "shortest_path",
      "arguments": {
        "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
        "gene_ids": ["ENSG00000205740", "ENSG00000132510"],
        "layer_scope": {"kind": "all"},
        "per_layer": false
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
            "graph_version": "3e2cbca6c7dbd9fda9726f6b0c51b0a16cf219a41c019a8f8c3c482061905dac",
            "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
            "evidence_id": "ev_s34_16cebaa5af734c82cb89d349_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
        "layer_scope": {"kind": "all"},
        "gene_ids": ["ENSG00000205740", "ENSG00000132510"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000205740", "ENSG00000132341", "ENSG00000015285", "ENSG00000132510"],
        "hop_count": 3,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    }
  ]
}
```

**User**

```text
The earlier search found a route from ENSG00000205740 to ENSG00000132510 across brain:hypothalamus:glutamatergic_neuron:v1. A colleague says it shows a mechanism by which ENSG00000205740 acts on ENSG00000132510. What evidence does each hop rest on, and does the route support that claim?
```

**Assistant thinking**

```text
The question asks whether the earlier route from ENSG00000205740 to ENSG00000132510 in brain:hypothalamus:glutamatergic_neuron:v1, the active multiplex, shows a mechanism by which ENSG00000205740 acts on ENSG00000132510, and what evidence each hop rests on. The observations hold that result: a shortest_path search over every layer, which found ENSG00000205740 → ENSG00000132341 → ENSG00000015285 → ENSG00000132510: 4 genes, so 3 hops. It does not say which layers record each hop, and the claim depends on that, so I'll call get_path_layer_counts on the route over all layers.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
    "path_gene_ids": ["ENSG00000205740", "ENSG00000132341", "ENSG00000015285", "ENSG00000132510"],
    "layer_scope": {"kind": "all"}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
        "graph_version": "3e2cbca6c7dbd9fda9726f6b0c51b0a16cf219a41c019a8f8c3c482061905dac",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_16cebaa5af734c82cb89d349_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000205740", "ENSG00000132341", "ENSG00000015285", "ENSG00000132510"],
    "hop_count": 3,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000205740", "ENSG00000132341"],
        "layer_ids": ["scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000132341", "ENSG00000015285"], "layer_ids": ["HumanNetV3:cocitation"]},
      {"hop": 3, "gene_ids": ["ENSG00000015285", "ENSG00000132510"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 1, "hops": [3]},
      {"layer_id": "scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:hypothalamus:deep_layer_corticothalamic_and_6b", "scPEN:brain:hypothalamus:deep_layer_intratelencephalic"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 3 hops in order: hop 1, ENSG00000205740 to ENSG00000132341, is recorded by scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron; hop 2, ENSG00000132341 to ENSG00000015285, is recorded by HumanNetV3:cocitation; hop 3, ENSG00000015285 to ENSG00000132510, is recorded by HumanNetV3:string_ppi. So the per-layer counts are HumanNetV3:cocitation 1 (hop 2), HumanNetV3:string_ppi 1 (hop 3), and scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron 1 (hop 1). These add up to 3, the route's hop count, since each hop has exactly one layer. By the harness families, hop 1's layer belongs to family scpen; hop 2's layer belongs to family other; hop 3's layer belongs to family ppi. Counting each hop once per family: scpen records hop 1, so 1; other records hop 2, so 1; ppi records hop 3, so 1. No family records every hop, so the route joins different kinds of evidence. A chain of such links shows that the genes are connected in this multiplex, not that ENSG00000205740 acts on ENSG00000132510 through them, and its 3-hop length holds only for the whole-multiplex scope. The route does not support the claim.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
        "graph_version": "3e2cbca6c7dbd9fda9726f6b0c51b0a16cf219a41c019a8f8c3c482061905dac",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s34_16cebaa5af734c82cb89d349_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hypothalamus:glutamatergic_neuron:v1",
    "layer_scope": {"kind": "all"},
    "path_gene_ids": ["ENSG00000205740", "ENSG00000132341", "ENSG00000015285", "ENSG00000132510"],
    "hop_count": 3,
    "hops": [
      {
        "hop": 1,
        "gene_ids": ["ENSG00000205740", "ENSG00000132341"],
        "layer_ids": ["scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron"]
      },
      {"hop": 2, "gene_ids": ["ENSG00000132341", "ENSG00000015285"], "layer_ids": ["HumanNetV3:cocitation"]},
      {"hop": 3, "gene_ids": ["ENSG00000015285", "ENSG00000132510"], "layer_ids": ["HumanNetV3:string_ppi"]}
    ],
    "layer_counts": [
      {"layer_id": "HumanNetV3:cocitation", "hop_count": 1, "hops": [2]},
      {"layer_id": "HumanNetV3:string_ppi", "hop_count": 1, "hops": [3]},
      {"layer_id": "scPEN:brain:hypothalamus:cortical_layer_5_excitatory_neuron", "hop_count": 1, "hops": [1]}
    ],
    "layers_without_hops": ["HumanNetV3:coexpression", "HumanNetV3:database", "HumanNetV3:gene_interaction", "HumanNetV3:gene_neighbor", "HumanNetV3:phylogenetic", "TFs:brain", "scPEN:brain:hypothalamus:deep_layer_corticothalamic_and_6b", "scPEN:brain:hypothalamus:deep_layer_intratelencephalic"],
    "unrecorded_hops": [],
    "missing_gene_ids": [],
    "path_valid": true,
    "family_counts": [
      {"layer_family": "scpen", "hop_count": 1, "hops": [1]},
      {"layer_family": "other", "hop_count": 1, "hops": [2]},
      {"layer_family": "ppi", "hop_count": 1, "hops": [3]}
    ],
    "claim_supported": false
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The route joins different evidence families, so it does not show a mechanism."
}
```

**Production variants:** routes within one family (the claim is still not a mechanism), claims about pathway membership, named scopes.

### S3.4.8: A route one way only

**Tests:** A route exists from A to B but not back, because its hops need TF arcs.

**Source:** `brain:amygdala:connective_tissue_cell:v1`, train view, graph version `8db9e27d2836…`. The scope always contains TFs:brain; the source was drawn from genes with outgoing TF arcs, and the pair was kept when no route runs back.

**Genes:** ENSG00000116132 = PRRX1 (2 others without a registry symbol)

**Harness**

```json
{
  "active_graph": {
    "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:fibroblast"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:pericytes_mesoderm"}
    ]
  },
  "observations": []
}
```

**User**

```text
Using HumanNetV3:database, HumanNetV3:gene_interaction, and TFs:brain in brain:amygdala:connective_tissue_cell:v1, is there a route from ENSG00000116132 to ENSG00000186812, and one from ENSG00000186812 to ENSG00000116132? If only one exists, which hops make the difference?
```

**Assistant thinking**

```text
The question asks, for brain:amygdala:connective_tissue_cell:v1, the active multiplex, whether a route runs from ENSG00000116132 to ENSG00000186812 and whether one runs from ENSG00000186812 to ENSG00000116132, using HumanNetV3:database, HumanNetV3:gene_interaction, and TFs:brain, and if only one exists, which hops make the difference. Both genes are already Ensembl gene IDs, so no lookup is needed. The question names HumanNetV3:database, HumanNetV3:gene_interaction, and TFs:brain, and the harness lists all 3, so the scope is that list of layers. TFs:brain is directed, so its arcs can be followed only from regulator to target, while the other 2 layers are undirected. So the plan is two shortest_path searches, one per direction, with per_layer false; if only one finds a route, get_path_layer_counts on that route will show which of its hops rest on TF arcs. There are no earlier results to reuse, so I'll start with ENSG00000116132 as the source and ENSG00000186812 as the target.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "gene_ids": ["ENSG00000116132", "ENSG00000186812"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s34_9cf84d51375f3f10760e4069_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
    "gene_ids": ["ENSG00000116132", "ENSG00000186812"],
    "path_found": true,
    "path_gene_ids": ["ENSG00000116132", "ENSG00000030419", "ENSG00000186812"],
    "hop_count": 2,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The forward search found a path, and it lists neither gene as missing from the multiplex or outside the scope. The path is ENSG00000116132 → ENSG00000030419 → ENSG00000186812: 3 genes, so 2 hops. It starts at ENSG00000116132 and ends at ENSG00000186812, and 2 hops matches the reported hop count. Next is the search from ENSG00000186812 to ENSG00000116132.
```

**Assistant tool call**

```json
{
  "name": "shortest_path",
  "arguments": {
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "gene_ids": ["ENSG00000186812", "ENSG00000116132"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
    "per_layer": false
  }
}
```

**Tool (shortest_path)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s34_9cf84d51375f3f10760e4069_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
    "gene_ids": ["ENSG00000186812", "ENSG00000116132"],
    "path_found": false,
    "path_gene_ids": [],
    "hop_count": null,
    "missing_gene_ids": [],
    "not_in_scope_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The reverse search found no path, and it lists neither gene as missing from the multiplex or outside the scope. So both genes are in scope, a route runs from ENSG00000116132 to ENSG00000186812, and none runs back. To see which hops cause that, I'll pass the forward route to get_path_layer_counts over the same scope.
```

**Assistant tool call**

```json
{
  "name": "get_path_layer_counts",
  "arguments": {
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "path_gene_ids": ["ENSG00000116132", "ENSG00000030419", "ENSG00000186812"],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]}
  }
}
```

**Tool (get_path_layer_counts)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s34_9cf84d51375f3f10760e4069_3"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
    "path_gene_ids": ["ENSG00000116132", "ENSG00000030419", "ENSG00000186812"],
    "hop_count": 2,
    "hops": [
      {"hop": 1, "gene_ids": ["ENSG00000116132", "ENSG00000030419"], "layer_ids": ["TFs:brain"]},
      {"hop": 2, "gene_ids": ["ENSG00000030419", "ENSG00000186812"], "layer_ids": ["TFs:brain"]}
    ],
    "layer_counts": [
      {"layer_id": "TFs:brain", "hop_count": 2, "hops": [1, 2]}
    ],
    "layers_without_hops": ["HumanNetV3:database", "HumanNetV3:gene_interaction"],
    "unrecorded_hops": [],
    "missing_gene_ids": []
  }
}
```

**Assistant thinking**

```text
The result goes through the 2 hops in order: hop 1, ENSG00000116132 to ENSG00000030419, is recorded by TFs:brain; hop 2, ENSG00000030419 to ENSG00000186812, is recorded by TFs:brain. So the per-layer counts are TFs:brain 2 (hops 1 and 2). These add up to 2, the route's hop count, since each hop has exactly one layer. Hops 1 and 2 are recorded only by TFs:brain, as arcs from regulator to target, and neither undirected layer in the scope records them. One-way arcs cannot be walked back, and the reverse search found no other way round, so those hops make the difference.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s34_9cf84d51375f3f10760e4069_1"
      },
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s34_9cf84d51375f3f10760e4069_2"
      },
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "graph_version": "8db9e27d2836457727d9e1e7f859ea5d22eaa323ebd407aa85fd38f8d0467b1b",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"],
          "layer_family": null
        },
        "evidence_id": "ev_s34_9cf84d51375f3f10760e4069_3"
      }
    ]
  },
  "result": {
    "paths": [
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
        "gene_ids": ["ENSG00000116132", "ENSG00000186812"],
        "path_found": true,
        "path_gene_ids": ["ENSG00000116132", "ENSG00000030419", "ENSG00000186812"],
        "hop_count": 2,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      },
      {
        "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
        "gene_ids": ["ENSG00000186812", "ENSG00000116132"],
        "path_found": false,
        "path_gene_ids": [],
        "hop_count": null,
        "missing_gene_ids": [],
        "not_in_scope_gene_ids": []
      }
    ],
    "decomposition": {
      "multiplex_id": "brain:amygdala:connective_tissue_cell:v1",
      "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction", "TFs:brain"]},
      "path_gene_ids": ["ENSG00000116132", "ENSG00000030419", "ENSG00000186812"],
      "hop_count": 2,
      "hops": [
        {"hop": 1, "gene_ids": ["ENSG00000116132", "ENSG00000030419"], "layer_ids": ["TFs:brain"]},
        {"hop": 2, "gene_ids": ["ENSG00000030419", "ENSG00000186812"], "layer_ids": ["TFs:brain"]}
      ],
      "layer_counts": [
        {"layer_id": "TFs:brain", "hop_count": 2, "hops": [1, 2]}
      ],
      "layers_without_hops": ["HumanNetV3:database", "HumanNetV3:gene_interaction"],
      "unrecorded_hops": [],
      "missing_gene_ids": [],
      "path_valid": true
    }
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "A route runs one way only; its TF-only hops cannot be walked back."
}
```

**Production variants:** whole-multiplex scopes, a reverse route that exists but is longer (S3.2.4), the forward route already in context.
