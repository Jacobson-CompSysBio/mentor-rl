# S3.5 bridge traces for review

The eight traces use frozen training views for graph edges and the October 6, 2026 MENTOR-EV full-brain dendrogram for clade membership. The dendrogram includes held-out networks, so these traces are for review only. The node IDs record the two source clades, or three for the tie comparison. The displayed clusters contain the clade members in the context, except S3.5.7 retains the original members to exercise both kinds of exclusion. The checked JSONL and its manifest are in `data/world_model_v4/diagnostics/s3_bridge_review/`.

Candidate views were shuffled with seed 20261208 from training contexts with one to three PEN layers and 1,000 to 14,000 genes. The draws used disjoint small clades of two to six leaves and kept the first proposals that met each subtype's conditions and fit on one response page. These conditions favor readable review examples.

## Bridge contract

### System prompt

```text
Answer bridge questions about one lattice multiplex. The harness lists the active multiplex, its graph version, every layer with its family and directedness, and any earlier observations.

A bridge runs from a member of the first cluster to a member of the second cluster. The tool returns every gene path tied at the minimum hop count across the two clusters. There is no hop limit. A path can switch layers at a gene. An undirected edge can be crossed either way, and a directed edge can be crossed only in its native direction. Edge weights are not distances. Search the opposite direction with the clusters swapped.

Use get_bridges with the two ordered sets of canonical Ensembl IDs and the requested layer scope. Use layer_scope {kind: layers, layer_ids} for named layers, {kind: family, layer_family} for one family, or {kind: all} for the whole multiplex. Use cursor null for the first page. If a question requires every bridge, follow next_cursor until it is null. A matching earlier result can supply all or part of the evidence when the graph version, scope, and direction agree.

Each bridge shows its ordered path_gene_ids and the supporting layer_ids for each hop in order. bridge_gene_ids groups the genes on all minimum bridges by cluster_a, cluster_b, and outside. missing_gene_ids groups input genes absent from the multiplex. not_in_scope_gene_ids groups multiplex genes absent from all selected layers. An absent member cannot serve as an endpoint. An empty bridge list with both clusters represented in scope means no in-scope connecting path when total_bridge_count is zero.

The final answer has status, provenance, result, continuation_decision, blocked_reason, and summary. Use stop for a direct question and continue when the answer feeds a larger task. Copy the bridge result for a direct request. For two searches reported together, place the results in bridge_results in the order asked. For a ranking, add bridge_gene_counts ordered by decreasing bridge_count then ascending gene_id. Count each gene once per bridge. For a comparison against each layer, return combined, single_layer_bridge_counts, and cross_layer_only. For a claim about one gene, return gene_id, is_bridge_gene, and bridge_hop_count.

A bridge is a connection in the requested graph. It does not establish a causal mechanism.
```

### Tools

```json
[
  {
    "type": "function",
    "function": {
      "name": "get_bridges",
      "description": "Find and page all minimum-hop native paths from cluster A to cluster B in the requested layer scope.",
      "parameters": {
        "type": "object",
        "properties": {
          "multiplex_id": {"type": "string"},
          "cluster_gene_ids": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "string", "pattern": "^ENSG[0-9]{11}$"}, "minItems": 1, "uniqueItems": true},
            "minItems": 2,
            "maxItems": 2
          },
          "layer_scope": {
            "type": "object",
            "properties": {
              "kind": {"type": "string", "enum": ["layers", "family", "all"]},
              "layer_ids": {"type": "array", "items": {"type": "string"}, "minItems": 1, "uniqueItems": true},
              "layer_family": {"type": "string", "enum": ["ppi", "coexpression", "tf_target", "bulk_pen", "scpen", "other"]}
            },
            "required": ["kind"],
            "additionalProperties": false,
            "oneOf": [
              {"properties": {"kind": {"const": "layers"}}, "required": ["layer_ids"], "not": {"required": ["layer_family"]}},
              {"properties": {"kind": {"const": "family"}}, "required": ["layer_family"], "not": {"required": ["layer_ids"]}},
              {
                "properties": {"kind": {"const": "all"}},
                "not": {"anyOf": [{"required": ["layer_ids"]}, {"required": ["layer_family"]}]}
              }
            ]
          },
          "cursor": {"type": ["string", "null"]}
        },
        "required": ["multiplex_id", "cluster_gene_ids", "layer_scope", "cursor"],
        "additionalProperties": false
      }
    }
  }
]
```

## Worked traces

### S3.5.1: Shortest bridge and its genes

Find a minimum route across the full scope and identify its starting, ending, and outside genes.

**Source** `brain:amygdala:capillary_endothelial_cell:v1`, train graph view `e94aa9f540978f0d267c9cef20f20653e999a8235392581e143c5ecf11d09a5d`.

**Clade nodes:** 35140, 35040

**Harness**

```json
{
  "active_graph": {
    "graph_version": "e94aa9f540978f0d267c9cef20f20653e999a8235392581e143c5ecf11d09a5d",
    "multiplex_id": "brain:amygdala:capillary_endothelial_cell:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:amygdaloid-complex:capillary_endothelial_cell"}
    ]
  },
  "observations": []
}
```

**User**

```text
Across every layer of brain:amygdala:capillary_endothelial_cell:v1, what is the shortest bridge from cluster A (ENSG00000225727, ENSG00000285692) to cluster B (ENSG00000280878, ENSG00000287503)? List the bridge genes in A, in B, and outside both.
```

**Assistant thinking**

```text
The harness identifies brain:amygdala:capillary_endothelial_cell:v1 as the active multiplex. The two clusters are already expressed as Ensembl IDs. The question allows all 9 listed layers, including TFs:brain in the regulator-to-target direction and 8 undirected layers. I need the minimum from any member of A to any member of B, so I will send the two sets in that order to get_bridges over the whole multiplex.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:amygdala:capillary_endothelial_cell:v1",
    "cluster_gene_ids": [["ENSG00000225727", "ENSG00000285692"], ["ENSG00000280878", "ENSG00000287503"]],
    "layer_scope": {"kind": "all"},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:capillary_endothelial_cell:v1",
        "graph_version": "e94aa9f540978f0d267c9cef20f20653e999a8235392581e143c5ecf11d09a5d",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s35_307f9c00bdaffd9dc347_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:capillary_endothelial_cell:v1",
    "layer_scope": {"kind": "all"},
    "cluster_gene_ids": [["ENSG00000225727", "ENSG00000285692"], ["ENSG00000280878", "ENSG00000287503"]],
    "bridge_hop_count": 3,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000285692", "ENSG00000134697", "ENSG00000109534", "ENSG00000287503"],
        "layer_ids": [
          ["scPEN:brain:amygdaloid-complex:capillary_endothelial_cell"],
          ["HumanNetV3:database"],
          ["scPEN:brain:amygdaloid-complex:capillary_endothelial_cell"]
        ]
      }
    ],
    "bridge_gene_ids": {"cluster_a": ["ENSG00000285692"], "cluster_b": ["ENSG00000287503"], "outside": ["ENSG00000109534", "ENSG00000134697"]},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 1,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
The result shows both A members and both B members are in scope. It returns one shortest bridge and no next page. ENSG00000285692 → ENSG00000134697 → ENSG00000109534 → ENSG00000287503 has 4 genes and 3 hops, matching bridge_hop_count. The endpoints are the bridge genes in A and B. The two interior genes, ENSG00000134697 and ENSG00000109534, are outside both clusters.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:amygdala:capillary_endothelial_cell:v1",
        "graph_version": "e94aa9f540978f0d267c9cef20f20653e999a8235392581e143c5ecf11d09a5d",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s35_307f9c00bdaffd9dc347_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:amygdala:capillary_endothelial_cell:v1",
    "layer_scope": {"kind": "all"},
    "cluster_gene_ids": [["ENSG00000225727", "ENSG00000285692"], ["ENSG00000280878", "ENSG00000287503"]],
    "bridge_hop_count": 3,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000285692", "ENSG00000134697", "ENSG00000109534", "ENSG00000287503"],
        "layer_ids": [
          ["scPEN:brain:amygdaloid-complex:capillary_endothelial_cell"],
          ["HumanNetV3:database"],
          ["scPEN:brain:amygdaloid-complex:capillary_endothelial_cell"]
        ]
      }
    ],
    "bridge_gene_ids": {"cluster_a": ["ENSG00000285692"], "cluster_b": ["ENSG00000287503"], "outside": ["ENSG00000109534", "ENSG00000134697"]},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 1,
    "next_cursor": null
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "The unique shortest bridge uses three hops and two genes outside the clusters."
}
```

### S3.5.2: One shortest bridge and four tied bridges

Compare two clade pairs that share a starting cluster and the same minimum length but have different tie counts.

**Source** `brain:hippocampal_formation:medium_spiny_neuron:v1`, train graph view `9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc`.

**Clade nodes:** 42772, 32060, 32490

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
In brain:hippocampal_formation:medium_spiny_neuron:v1, compare shortest bridges through the “other” layer family from cluster A (ENSG00000090686, ENSG00000101557, ENSG00000124486) to cluster B (ENSG00000015592, ENSG00000171067) and to cluster C (ENSG00000166140, ENSG00000221923). How long is each minimum and how many bridges tie there?
```

**Assistant thinking**

```text
I need two searches in brain:hippocampal_formation:medium_spiny_neuron:v1, the active multiplex. The harness lists five layers in the other family, all undirected. All three sets use Ensembl IDs, and A is the source for both requests. I will search A to B first and then A to C under the same family scope.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "cluster_gene_ids": [["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"], ["ENSG00000015592", "ENSG00000171067"]],
    "layer_scope": {"kind": "family", "layer_family": "other"},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "graph_version": "9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "other"},
        "evidence_id": "ev_s35_d3c2ee1889e40db91559_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "layer_scope": {"kind": "family", "layer_family": "other"},
    "cluster_gene_ids": [["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"], ["ENSG00000015592", "ENSG00000171067"]],
    "bridge_hop_count": 2,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000124486", "ENSG00000165675", "ENSG00000171067"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:cocitation"]]
      }
    ],
    "bridge_gene_ids": {"cluster_a": ["ENSG00000124486"], "cluster_b": ["ENSG00000171067"], "outside": ["ENSG00000165675"]},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 1,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
A to B yields one bridge, ENSG00000124486 → ENSG00000165675 → ENSG00000171067. Three genes give 2 hops, and the response contains the whole result. That search used B as the target set, so I still need a search from A to C with the same family.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "cluster_gene_ids": [["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"], ["ENSG00000166140", "ENSG00000221923"]],
    "layer_scope": {"kind": "family", "layer_family": "other"},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "graph_version": "9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "other"},
        "evidence_id": "ev_s35_6ff0d722fc5c1ccc92d5_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
    "layer_scope": {"kind": "family", "layer_family": "other"},
    "cluster_gene_ids": [["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"], ["ENSG00000166140", "ENSG00000221923"]],
    "bridge_hop_count": 2,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000090686", "ENSG00000168883", "ENSG00000221923"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
      },
      {
        "path_gene_ids": ["ENSG00000101557", "ENSG00000013275", "ENSG00000221923"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
      },
      {
        "path_gene_ids": ["ENSG00000101557", "ENSG00000168883", "ENSG00000221923"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
      },
      {
        "path_gene_ids": ["ENSG00000124486", "ENSG00000168883", "ENSG00000221923"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
      }
    ],
    "bridge_gene_ids": {
      "cluster_a": ["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"],
      "cluster_b": ["ENSG00000221923"],
      "outside": ["ENSG00000013275", "ENSG00000168883"]
    },
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 4,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
The result gives four A-to-C bridges of 2 hops each, with no next page. All end at ENSG00000221923. ENSG00000090686 and ENSG00000124486 each start one route, and ENSG00000101557 starts two routes through different interior genes. That is 1 + 1 + 2 = 4 routes. Both cluster pairs have a 2-hop minimum, with one route for B and four for C.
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
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "other"},
        "evidence_id": "ev_s35_d3c2ee1889e40db91559_1"
      },
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "graph_version": "9161a12b4349dfda7fac741106182f19a8bb3aa033f390b5992bd35b7b8280cc",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "other"},
        "evidence_id": "ev_s35_6ff0d722fc5c1ccc92d5_2"
      }
    ]
  },
  "result": {
    "bridge_results": [
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "layer_scope": {"kind": "family", "layer_family": "other"},
        "cluster_gene_ids": [["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"], ["ENSG00000015592", "ENSG00000171067"]],
        "bridge_hop_count": 2,
        "bridges": [
          {
            "path_gene_ids": ["ENSG00000124486", "ENSG00000165675", "ENSG00000171067"],
            "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:cocitation"]]
          }
        ],
        "bridge_gene_ids": {"cluster_a": ["ENSG00000124486"], "cluster_b": ["ENSG00000171067"], "outside": ["ENSG00000165675"]},
        "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
        "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
        "total_bridge_count": 1,
        "next_cursor": null
      },
      {
        "multiplex_id": "brain:hippocampal_formation:medium_spiny_neuron:v1",
        "layer_scope": {"kind": "family", "layer_family": "other"},
        "cluster_gene_ids": [["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"], ["ENSG00000166140", "ENSG00000221923"]],
        "bridge_hop_count": 2,
        "bridges": [
          {
            "path_gene_ids": ["ENSG00000090686", "ENSG00000168883", "ENSG00000221923"],
            "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
          },
          {
            "path_gene_ids": ["ENSG00000101557", "ENSG00000013275", "ENSG00000221923"],
            "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
          },
          {
            "path_gene_ids": ["ENSG00000101557", "ENSG00000168883", "ENSG00000221923"],
            "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
          },
          {
            "path_gene_ids": ["ENSG00000124486", "ENSG00000168883", "ENSG00000221923"],
            "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:gene_interaction"]]
          }
        ],
        "bridge_gene_ids": {
          "cluster_a": ["ENSG00000090686", "ENSG00000101557", "ENSG00000124486"],
          "cluster_b": ["ENSG00000221923"],
          "outside": ["ENSG00000013275", "ENSG00000168883"]
        },
        "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
        "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
        "total_bridge_count": 4,
        "next_cursor": null
      }
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Both minima are two hops. A to B has one shortest bridge and A to C has four."
}
```

### S3.5.3: Rank genes by the number of shortest bridges

Count gene appearances across all shortest paths, with a deterministic order for tied genes.

**Source** `brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1`, train graph view `c901ca35687347b0ed0d35b90a4a0b679bf1ced4d3fe355c9bd627fa2a053cfc`.

**Clade nodes:** 34730, 20538

**Harness**

```json
{
  "active_graph": {
    "graph_version": "c901ca35687347b0ed0d35b90a4a0b679bf1ced4d3fe355c9bd627fa2a053cfc",
    "multiplex_id": "brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:lamp5_lhx6_and_chandelier"}
    ]
  },
  "observations": []
}
```

**User**

```text
As the first step in reviewing these two clusters in brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1, rank the genes by how many shortest bridges they lie on. Use all layers and search from cluster A (ENSG00000104915, ENSG00000165233, ENSG00000187531, ENSG00000198276) to cluster B (ENSG00000168243, ENSG00000186469).
```

**Assistant thinking**

```text
The active multiplex is brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1, and the cluster members are already Ensembl IDs. All 9 layers are in scope. TFs:brain arcs can be followed from regulator to target and undirected edges in the other 8 layers can be crossed either way. I need all shortest paths from A to B before counting gene appearances, so I will ask get_bridges for the first page and follow the cursor if there are more.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1",
    "cluster_gene_ids": [["ENSG00000104915", "ENSG00000165233", "ENSG00000187531", "ENSG00000198276"], ["ENSG00000168243", "ENSG00000186469"]],
    "layer_scope": {"kind": "all"},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1",
        "graph_version": "c901ca35687347b0ed0d35b90a4a0b679bf1ced4d3fe355c9bd627fa2a053cfc",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s35_e5c22b340fdbad3f8517_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1",
    "layer_scope": {"kind": "all"},
    "cluster_gene_ids": [["ENSG00000104915", "ENSG00000165233", "ENSG00000187531", "ENSG00000198276"], ["ENSG00000168243", "ENSG00000186469"]],
    "bridge_hop_count": 2,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000104915", "ENSG00000139679", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:string_ppi"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000104915", "ENSG00000144407", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:string_ppi"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000165233", "ENSG00000147246", "ENSG00000168243"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000165233", "ENSG00000147246", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000187531", "ENSG00000096433", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:string_ppi"], ["HumanNetV3:string_ppi"]]
      }
    ],
    "bridge_gene_ids": {
      "cluster_a": ["ENSG00000104915", "ENSG00000165233", "ENSG00000187531"],
      "cluster_b": ["ENSG00000168243", "ENSG00000186469"],
      "outside": ["ENSG00000096433", "ENSG00000139679", "ENSG00000144407", "ENSG00000147246"]
    },
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 5,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
The tool gives five 2-hop bridges and no next page. ENSG00000186469 ends paths 1, 2, 4, and 5, for 4 appearances. ENSG00000104915 starts paths 1 and 2, while ENSG00000165233 starts paths 3 and 4. Those same two paths share the interior gene ENSG00000147246, so each of those three genes appears twice. ENSG00000096433, ENSG00000139679, ENSG00000144407, ENSG00000168243, and ENSG00000187531 each appear once. The counts sum to 4 + 3 × 2 + 5 × 1 = 15, one count for each of the 3 genes on each of the 5 bridges. I will rank by count and order ties by gene ID for the next step of the review.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1",
        "graph_version": "c901ca35687347b0ed0d35b90a4a0b679bf1ced4d3fe355c9bd627fa2a053cfc",
        "layer_scope": {"kind": "all", "layer_ids": null, "layer_family": null},
        "evidence_id": "ev_s35_e5c22b340fdbad3f8517_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:thalamic_complex:lamp5_lhx6_and_chandelier_interneuron_hsap:v1",
    "layer_scope": {"kind": "all"},
    "cluster_gene_ids": [["ENSG00000104915", "ENSG00000165233", "ENSG00000187531", "ENSG00000198276"], ["ENSG00000168243", "ENSG00000186469"]],
    "bridge_hop_count": 2,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000104915", "ENSG00000139679", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:string_ppi"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000104915", "ENSG00000144407", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:string_ppi"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000165233", "ENSG00000147246", "ENSG00000168243"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000165233", "ENSG00000147246", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:cocitation"], ["HumanNetV3:string_ppi"]]
      },
      {
        "path_gene_ids": ["ENSG00000187531", "ENSG00000096433", "ENSG00000186469"],
        "layer_ids": [["HumanNetV3:string_ppi"], ["HumanNetV3:string_ppi"]]
      }
    ],
    "bridge_gene_ids": {
      "cluster_a": ["ENSG00000104915", "ENSG00000165233", "ENSG00000187531"],
      "cluster_b": ["ENSG00000168243", "ENSG00000186469"],
      "outside": ["ENSG00000096433", "ENSG00000139679", "ENSG00000144407", "ENSG00000147246"]
    },
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 5,
    "next_cursor": null,
    "bridge_gene_counts": [
      {"gene_id": "ENSG00000186469", "bridge_count": 4},
      {"gene_id": "ENSG00000104915", "bridge_count": 2},
      {"gene_id": "ENSG00000147246", "bridge_count": 2},
      {"gene_id": "ENSG00000165233", "bridge_count": 2},
      {"gene_id": "ENSG00000096433", "bridge_count": 1},
      {"gene_id": "ENSG00000139679", "bridge_count": 1},
      {"gene_id": "ENSG00000144407", "bridge_count": 1},
      {"gene_id": "ENSG00000168243", "bridge_count": 1},
      {"gene_id": "ENSG00000187531", "bridge_count": 1}
    ]
  },
  "continuation_decision": "continue",
  "blocked_reason": null,
  "summary": "ENSG00000186469 ranks first, appearing on four of the five shortest bridges."
}
```

### S3.5.4: A bridge requires two layers

Prove that the combined scope connects the clusters by checking each of its layers on its own.

**Source** `brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1`, train graph view `b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2`.

**Clade nodes:** 8394, 59087

**Harness**

```json
{
  "active_graph": {
    "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:mge_interneuron"}
    ]
  },
  "observations": []
}
```

**User**

```text
In brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1, can either HumanNetV3:gene_neighbor or scPEN:brain:thalamus:mge_interneuron connect cluster A (ENSG00000095059, ENSG00000116857, ENSG00000138018) to cluster B (ENSG00000234185, ENSG00000236986) on its own? If a bridge requires both layers, show where the shortest bridges switch.
```

**Assistant thinking**

```text
The harness lists HumanNetV3:gene_neighbor and scPEN:brain:thalamus:mge_interneuron as undirected layers in the active multiplex brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1. All the cluster members are Ensembl IDs. I need the combined shortest bridges and a separate bridge search in each layer to establish whether either layer can connect the two clusters alone. I will keep A first and B second for all three searches.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor", "scPEN:brain:thalamus:mge_interneuron"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
        "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:gene_neighbor", "scPEN:brain:thalamus:mge_interneuron"],
          "layer_family": null
        },
        "evidence_id": "ev_s35_00b6fd4f4654f4744b7f_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor", "scPEN:brain:thalamus:mge_interneuron"]},
    "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
    "bridge_hop_count": 4,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000095059", "ENSG00000067829", "ENSG00000103356", "ENSG00000243708", "ENSG00000234185"],
        "layer_ids": [
          ["HumanNetV3:gene_neighbor"],
          ["HumanNetV3:gene_neighbor"],
          ["scPEN:brain:thalamus:mge_interneuron"],
          ["scPEN:brain:thalamus:mge_interneuron"]
        ]
      },
      {
        "path_gene_ids": ["ENSG00000095059", "ENSG00000101365", "ENSG00000103356", "ENSG00000243708", "ENSG00000234185"],
        "layer_ids": [
          ["HumanNetV3:gene_neighbor"],
          ["HumanNetV3:gene_neighbor"],
          ["scPEN:brain:thalamus:mge_interneuron"],
          ["scPEN:brain:thalamus:mge_interneuron"]
        ]
      },
      {
        "path_gene_ids": ["ENSG00000095059", "ENSG00000166411", "ENSG00000103356", "ENSG00000243708", "ENSG00000234185"],
        "layer_ids": [
          ["HumanNetV3:gene_neighbor"],
          ["HumanNetV3:gene_neighbor"],
          ["scPEN:brain:thalamus:mge_interneuron"],
          ["scPEN:brain:thalamus:mge_interneuron"]
        ]
      }
    ],
    "bridge_gene_ids": {
      "cluster_a": ["ENSG00000095059"],
      "cluster_b": ["ENSG00000234185"],
      "outside": ["ENSG00000067829", "ENSG00000101365", "ENSG00000103356", "ENSG00000166411", "ENSG00000243708"]
    },
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 3,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
The combined search gives three bridges, all with 5 genes and therefore 4 hops. They differ at the first interior gene and all meet at ENSG00000103356. HumanNetV3:gene_neighbor records hops 1 and 2, then scPEN:brain:thalamus:mge_interneuron records hops 3 and 4, so every returned bridge switches at ENSG00000103356. I will check HumanNetV3:gene_neighbor alone for any connection between the same sets.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
        "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor"], "layer_family": null},
        "evidence_id": "ev_s35_a8dd378da6b5d3ced57a_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor"]},
    "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
    "bridge_hop_count": null,
    "bridges": [],
    "bridge_gene_ids": {"cluster_a": [], "cluster_b": [], "outside": []},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": ["ENSG00000116857", "ENSG00000138018"], "cluster_b": ["ENSG00000234185", "ENSG00000236986"]},
    "total_bridge_count": 0,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
HumanNetV3:gene_neighbor alone returns zero bridges. Both B genes are outside that layer even though the multiplex contains them. I still need to check whether scPEN:brain:thalamus:mge_interneuron can connect A to B by itself.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:thalamus:mge_interneuron"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
        "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
        "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:thalamus:mge_interneuron"], "layer_family": null},
        "evidence_id": "ev_s35_c6c8e0d739003a28ff95_3"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:thalamus:mge_interneuron"]},
    "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
    "bridge_hop_count": null,
    "bridges": [],
    "bridge_gene_ids": {"cluster_a": [], "cluster_b": [], "outside": []},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 0,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
scPEN:brain:thalamus:mge_interneuron alone also returns zero bridges. Its result lists no missing or out-of-scope cluster members, so it could search both clusters and found no route. The two layers together give three 4-hop bridges, and the separate searches establish that neither layer connects A to B alone.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
        "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
        "layer_scope": {
          "kind": "layers",
          "layer_ids": ["HumanNetV3:gene_neighbor", "scPEN:brain:thalamus:mge_interneuron"],
          "layer_family": null
        },
        "evidence_id": "ev_s35_00b6fd4f4654f4744b7f_1"
      },
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
        "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor"], "layer_family": null},
        "evidence_id": "ev_s35_a8dd378da6b5d3ced57a_2"
      },
      {
        "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
        "graph_version": "b72ce536c142493747a7bb435087c9f73ad759afdf824627c63d81824cf17af2",
        "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:thalamus:mge_interneuron"], "layer_family": null},
        "evidence_id": "ev_s35_c6c8e0d739003a28ff95_3"
      }
    ]
  },
  "result": {
    "combined": {
      "multiplex_id": "brain:dorsal_plus_ventral_thalamus:medial_ganglionic_eminence_derived_interneuron:v1",
      "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:gene_neighbor", "scPEN:brain:thalamus:mge_interneuron"]},
      "cluster_gene_ids": [["ENSG00000095059", "ENSG00000116857", "ENSG00000138018"], ["ENSG00000234185", "ENSG00000236986"]],
      "bridge_hop_count": 4,
      "bridges": [
        {
          "path_gene_ids": ["ENSG00000095059", "ENSG00000067829", "ENSG00000103356", "ENSG00000243708", "ENSG00000234185"],
          "layer_ids": [
            ["HumanNetV3:gene_neighbor"],
            ["HumanNetV3:gene_neighbor"],
            ["scPEN:brain:thalamus:mge_interneuron"],
            ["scPEN:brain:thalamus:mge_interneuron"]
          ]
        },
        {
          "path_gene_ids": ["ENSG00000095059", "ENSG00000101365", "ENSG00000103356", "ENSG00000243708", "ENSG00000234185"],
          "layer_ids": [
            ["HumanNetV3:gene_neighbor"],
            ["HumanNetV3:gene_neighbor"],
            ["scPEN:brain:thalamus:mge_interneuron"],
            ["scPEN:brain:thalamus:mge_interneuron"]
          ]
        },
        {
          "path_gene_ids": ["ENSG00000095059", "ENSG00000166411", "ENSG00000103356", "ENSG00000243708", "ENSG00000234185"],
          "layer_ids": [
            ["HumanNetV3:gene_neighbor"],
            ["HumanNetV3:gene_neighbor"],
            ["scPEN:brain:thalamus:mge_interneuron"],
            ["scPEN:brain:thalamus:mge_interneuron"]
          ]
        }
      ],
      "bridge_gene_ids": {
        "cluster_a": ["ENSG00000095059"],
        "cluster_b": ["ENSG00000234185"],
        "outside": ["ENSG00000067829", "ENSG00000101365", "ENSG00000103356", "ENSG00000166411", "ENSG00000243708"]
      },
      "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
      "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
      "total_bridge_count": 3,
      "next_cursor": null
    },
    "single_layer_bridge_counts": [{"layer_id": "HumanNetV3:gene_neighbor", "bridge_count": 0}, {"layer_id": "scPEN:brain:thalamus:mge_interneuron", "bridge_count": 0}],
    "cross_layer_only": true
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Three four-hop bridges require both layers. Every one switches at ENSG00000103356."
}
```

### S3.5.5: A directed bridge goes one way

Keep the native orientation of the TF arcs and execute a separate reverse search.

**Source** `brain:claustrum_of_brain:cerebral_cortex_neuron:v1`, train graph view `e90857eb33f3a3da274c3fc49ba6746df719dc0f9668733276e7256df337f7e6`.

**Clade nodes:** 4508, 37380

**Harness**

```json
{
  "active_graph": {
    "graph_version": "e90857eb33f3a3da274c3fc49ba6746df719dc0f9668733276e7256df337f7e6",
    "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:deep_layer_intratelencephalic"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:claustrum:deep_layer_near_projecting"}
    ]
  },
  "observations": []
}
```

**User**

```text
Using only TFs:brain in brain:claustrum_of_brain:cerebral_cortex_neuron:v1, can cluster A (ENSG00000100811, ENSG00000108424, ENSG00000147649, ENSG00000164091, ENSG00000168092, ENSG00000196419) reach cluster B (ENSG00000174939, ENSG00000197114)? Can B reach A in that same layer?
```

**Assistant thinking**

```text
TFs:brain is the only requested layer and the harness lists it as directed in brain:claustrum_of_brain:cerebral_cortex_neuron:v1. The sets already contain Ensembl IDs. A bridge may follow an arc from a regulator to its target, and reversing the cluster order requires its own search. I will use A as the start set first, then use B as the start set in the same layer.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
    "cluster_gene_ids": [
      ["ENSG00000100811", "ENSG00000108424", "ENSG00000147649", "ENSG00000164091", "ENSG00000168092", "ENSG00000196419"],
      ["ENSG00000174939", "ENSG00000197114"]
    ],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
        "graph_version": "e90857eb33f3a3da274c3fc49ba6746df719dc0f9668733276e7256df337f7e6",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s35_63fae213cb44f851108e_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "cluster_gene_ids": [
      ["ENSG00000100811", "ENSG00000108424", "ENSG00000147649", "ENSG00000164091", "ENSG00000168092", "ENSG00000196419"],
      ["ENSG00000174939", "ENSG00000197114"]
    ],
    "bridge_hop_count": 2,
    "bridges": [{"path_gene_ids": ["ENSG00000100811", "ENSG00000108788", "ENSG00000197114"], "layer_ids": [["TFs:brain"], ["TFs:brain"]]}],
    "bridge_gene_ids": {"cluster_a": ["ENSG00000100811"], "cluster_b": ["ENSG00000197114"], "outside": ["ENSG00000108788"]},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 1,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
A to B has one bridge, ENSG00000100811 → ENSG00000108788 → ENSG00000197114. The 3 genes give 2 hops, both forward TFs:brain arcs. All members were in scope. I will swap the two cluster sets to check whether B can reach A along any native TF route.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
    "cluster_gene_ids": [
      ["ENSG00000174939", "ENSG00000197114"],
      ["ENSG00000100811", "ENSG00000108424", "ENSG00000147649", "ENSG00000164091", "ENSG00000168092", "ENSG00000196419"]
    ],
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
        "graph_version": "e90857eb33f3a3da274c3fc49ba6746df719dc0f9668733276e7256df337f7e6",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s35_e22cee10566ab0109cf7_2"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
    "cluster_gene_ids": [
      ["ENSG00000174939", "ENSG00000197114"],
      ["ENSG00000100811", "ENSG00000108424", "ENSG00000147649", "ENSG00000164091", "ENSG00000168092", "ENSG00000196419"]
    ],
    "bridge_hop_count": null,
    "bridges": [],
    "bridge_gene_ids": {"cluster_a": [], "cluster_b": [], "outside": []},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 0,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
The B-to-A search found zero bridges even though all genes in both clusters are present in TFs:brain. The forward search returned a 2-hop bridge, while the swapped search establishes that there is no route back in this layer.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
        "graph_version": "e90857eb33f3a3da274c3fc49ba6746df719dc0f9668733276e7256df337f7e6",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s35_63fae213cb44f851108e_1"
      },
      {
        "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
        "graph_version": "e90857eb33f3a3da274c3fc49ba6746df719dc0f9668733276e7256df337f7e6",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": null},
        "evidence_id": "ev_s35_e22cee10566ab0109cf7_2"
      }
    ]
  },
  "result": {
    "bridge_results": [
      {
        "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
        "cluster_gene_ids": [
          ["ENSG00000100811", "ENSG00000108424", "ENSG00000147649", "ENSG00000164091", "ENSG00000168092", "ENSG00000196419"],
          ["ENSG00000174939", "ENSG00000197114"]
        ],
        "bridge_hop_count": 2,
        "bridges": [{"path_gene_ids": ["ENSG00000100811", "ENSG00000108788", "ENSG00000197114"], "layer_ids": [["TFs:brain"], ["TFs:brain"]]}],
        "bridge_gene_ids": {"cluster_a": ["ENSG00000100811"], "cluster_b": ["ENSG00000197114"], "outside": ["ENSG00000108788"]},
        "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
        "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
        "total_bridge_count": 1,
        "next_cursor": null
      },
      {
        "multiplex_id": "brain:claustrum_of_brain:cerebral_cortex_neuron:v1",
        "layer_scope": {"kind": "layers", "layer_ids": ["TFs:brain"]},
        "cluster_gene_ids": [
          ["ENSG00000174939", "ENSG00000197114"],
          ["ENSG00000100811", "ENSG00000108424", "ENSG00000147649", "ENSG00000164091", "ENSG00000168092", "ENSG00000196419"]
        ],
        "bridge_hop_count": null,
        "bridges": [],
        "bridge_gene_ids": {"cluster_a": [], "cluster_b": [], "outside": []},
        "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
        "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
        "total_bridge_count": 0,
        "next_cursor": null
      }
    ]
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "TFs:brain connects A to B in two hops. It has no B-to-A bridge."
}
```

### S3.5.6: Both clusters are present but disconnected

Distinguish disconnected clusters from clade members absent from the selected layer.

**Source** `brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1`, train graph view `0d4f7e21202ec95344f9ddbcd6057171341914dc48440c76fb503468996f5289`.

**Clade nodes:** 30947, 44018

**Harness**

```json
{
  "active_graph": {
    "graph_version": "0d4f7e21202ec95344f9ddbcd6057171341914dc48440c76fb503468996f5289",
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:cerebral-cortex:hippocampal_ca1-3"}
    ]
  },
  "observations": []
}
```

**User**

```text
Is there any bridge from cluster A (ENSG00000102595, ENSG00000196284) to cluster B (ENSG00000235944, ENSG00000255545) in the scPEN:brain:cerebral-cortex:hippocampal_ca1-3 layer of brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1?
```

**Assistant thinking**

```text
The question selects only scPEN:brain:cerebral-cortex:hippocampal_ca1-3, an undirected layer in the active multiplex brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1. The two sets already use Ensembl IDs. I will search from A to B in that layer, which allows either direction at each edge.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1",
    "cluster_gene_ids": [["ENSG00000102595", "ENSG00000196284"], ["ENSG00000235944", "ENSG00000255545"]],
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:cerebral-cortex:hippocampal_ca1-3"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1",
        "graph_version": "0d4f7e21202ec95344f9ddbcd6057171341914dc48440c76fb503468996f5289",
        "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:cerebral-cortex:hippocampal_ca1-3"], "layer_family": null},
        "evidence_id": "ev_s35_95cb16c2189541d4fcf2_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:cerebral-cortex:hippocampal_ca1-3"]},
    "cluster_gene_ids": [["ENSG00000102595", "ENSG00000196284"], ["ENSG00000235944", "ENSG00000255545"]],
    "bridge_hop_count": null,
    "bridges": [],
    "bridge_gene_ids": {"cluster_a": [], "cluster_b": [], "outside": []},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 0,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
Both clusters contribute 2 genes and neither has missing or out-of-scope members. The tool returns zero bridges and no minimum hop count. All four endpoints were eligible, so the selected layer has no route between the two sets.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1",
        "graph_version": "0d4f7e21202ec95344f9ddbcd6057171341914dc48440c76fb503468996f5289",
        "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:cerebral-cortex:hippocampal_ca1-3"], "layer_family": null},
        "evidence_id": "ev_s35_95cb16c2189541d4fcf2_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:cerebral_hemisphere_gray_matter:hippocampal_ca1_3_neuron_hsap:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["scPEN:brain:cerebral-cortex:hippocampal_ca1-3"]},
    "cluster_gene_ids": [["ENSG00000102595", "ENSG00000196284"], ["ENSG00000235944", "ENSG00000255545"]],
    "bridge_hop_count": null,
    "bridges": [],
    "bridge_gene_ids": {"cluster_a": [], "cluster_b": [], "outside": []},
    "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
    "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
    "total_bridge_count": 0,
    "next_cursor": null
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "Both clusters are represented in the selected layer, with no path connecting them."
}
```

### S3.5.7: Clade members missing from the multiplex or scope

Report two kinds of exclusion while finding the shortest bridge among eligible members.

**Source** `brain:thalamic_complex:blood_vessel_endothelial_cell:v1`, train graph view `5c3c2f7a11bd9df2e9dacc911f0095d5be887fd0a4f9b141490aefdfa0c1dffb`.

**Clade nodes:** 16770, 31377

**Harness**

```json
{
  "active_graph": {
    "graph_version": "5c3c2f7a11bd9df2e9dacc911f0095d5be887fd0a4f9b141490aefdfa0c1dffb",
    "multiplex_id": "brain:thalamic_complex:blood_vessel_endothelial_cell:v1",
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
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:artery_capillary_endothelial_cell"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:thalamus:artery_endothelial_cell"}
    ]
  },
  "observations": []
}
```

**User**

```text
Using HumanNetV3:database and HumanNetV3:gene_interaction in brain:thalamic_complex:blood_vessel_endothelial_cell:v1, find the shortest bridge from cluster A (ENSG00000065600, ENSG00000099194, ENSG00000101265, ENSG00000146122, ENSG00000165424) to cluster B (ENSG00000122678, ENSG00000142784, ENSG00000211815, ENSG00000223450, ENSG00000271109, ENSG00000285165). Which members are outside the multiplex, and which are in it but absent from both selected layers?
```

**Assistant thinking**

```text
I need a bridge and the membership report for each set. The harness lists HumanNetV3:database and HumanNetV3:gene_interaction as undirected layers in brain:thalamic_complex:blood_vessel_endothelial_cell:v1. The query supplies canonical Ensembl IDs for both sets. I will pass every listed member in the requested A-to-B order so the search can identify which members are eligible under this scope.
```

**Assistant tool call**

```json
{
  "name": "get_bridges",
  "arguments": {
    "multiplex_id": "brain:thalamic_complex:blood_vessel_endothelial_cell:v1",
    "cluster_gene_ids": [
      ["ENSG00000065600", "ENSG00000099194", "ENSG00000101265", "ENSG00000146122", "ENSG00000165424"],
      ["ENSG00000122678", "ENSG00000142784", "ENSG00000211815", "ENSG00000223450", "ENSG00000271109", "ENSG00000285165"]
    ],
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction"]},
    "cursor": null
  }
}
```

**Tool (get_bridges)**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:thalamic_complex:blood_vessel_endothelial_cell:v1",
        "graph_version": "5c3c2f7a11bd9df2e9dacc911f0095d5be887fd0a4f9b141490aefdfa0c1dffb",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction"], "layer_family": null},
        "evidence_id": "ev_s35_37c63eefbc6287f9d902_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:thalamic_complex:blood_vessel_endothelial_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction"]},
    "cluster_gene_ids": [
      ["ENSG00000065600", "ENSG00000099194", "ENSG00000101265", "ENSG00000146122", "ENSG00000165424"],
      ["ENSG00000122678", "ENSG00000142784", "ENSG00000211815", "ENSG00000223450", "ENSG00000271109", "ENSG00000285165"]
    ],
    "bridge_hop_count": 2,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000101265", "ENSG00000171862", "ENSG00000122678"],
        "layer_ids": [["HumanNetV3:gene_interaction"], ["HumanNetV3:gene_interaction"]]
      }
    ],
    "bridge_gene_ids": {"cluster_a": ["ENSG00000101265"], "cluster_b": ["ENSG00000122678"], "outside": ["ENSG00000171862"]},
    "missing_gene_ids": {
      "cluster_a": ["ENSG00000065600", "ENSG00000099194"],
      "cluster_b": ["ENSG00000211815", "ENSG00000223450", "ENSG00000285165"]
    },
    "not_in_scope_gene_ids": {"cluster_a": ["ENSG00000146122", "ENSG00000165424"], "cluster_b": ["ENSG00000271109"]},
    "total_bridge_count": 1,
    "next_cursor": null
  }
}
```

**Assistant thinking**

```text
The search lists five genes outside the multiplex. ENSG00000065600 and ENSG00000099194 are from A, and ENSG00000211815, ENSG00000223450, and ENSG00000285165 are from B. ENSG00000146122 and ENSG00000165424 from A and ENSG00000271109 from B are present in the multiplex but outside the two selected layers. That leaves one eligible member of A and two of B. The single shortest bridge is ENSG00000101265 → ENSG00000171862 → ENSG00000122678. It has 3 genes and 2 hops, both recorded by HumanNetV3:gene_interaction.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:thalamic_complex:blood_vessel_endothelial_cell:v1",
        "graph_version": "5c3c2f7a11bd9df2e9dacc911f0095d5be887fd0a4f9b141490aefdfa0c1dffb",
        "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction"], "layer_family": null},
        "evidence_id": "ev_s35_37c63eefbc6287f9d902_1"
      }
    ]
  },
  "result": {
    "multiplex_id": "brain:thalamic_complex:blood_vessel_endothelial_cell:v1",
    "layer_scope": {"kind": "layers", "layer_ids": ["HumanNetV3:database", "HumanNetV3:gene_interaction"]},
    "cluster_gene_ids": [
      ["ENSG00000065600", "ENSG00000099194", "ENSG00000101265", "ENSG00000146122", "ENSG00000165424"],
      ["ENSG00000122678", "ENSG00000142784", "ENSG00000211815", "ENSG00000223450", "ENSG00000271109", "ENSG00000285165"]
    ],
    "bridge_hop_count": 2,
    "bridges": [
      {
        "path_gene_ids": ["ENSG00000101265", "ENSG00000171862", "ENSG00000122678"],
        "layer_ids": [["HumanNetV3:gene_interaction"], ["HumanNetV3:gene_interaction"]]
      }
    ],
    "bridge_gene_ids": {"cluster_a": ["ENSG00000101265"], "cluster_b": ["ENSG00000122678"], "outside": ["ENSG00000171862"]},
    "missing_gene_ids": {
      "cluster_a": ["ENSG00000065600", "ENSG00000099194"],
      "cluster_b": ["ENSG00000211815", "ENSG00000223450", "ENSG00000285165"]
    },
    "not_in_scope_gene_ids": {"cluster_a": ["ENSG00000146122", "ENSG00000165424"], "cluster_b": ["ENSG00000271109"]},
    "total_bridge_count": 1,
    "next_cursor": null
  },
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "One two-hop bridge connects the eligible members. Five listed genes are outside the multiplex and three more are outside both selected layers."
}
```

### S3.5.8: Check a claimed bridge gene using earlier evidence

Reuse a complete matching observation and distinguish cluster membership from bridge membership.

**Source** `brain:basal_forebrain:pericyte:pericytes_mesoderm:v1`, train graph view `3b73790a22c5f30b26a82a7b52ee295a7e7e6f51f9d65bea30f20b0da2f4d30f`.

**Clade nodes:** 22525, 18304

**Harness**

```json
{
  "active_graph": {
    "graph_version": "3b73790a22c5f30b26a82a7b52ee295a7e7e6f51f9d65bea30f20b0da2f4d30f",
    "multiplex_id": "brain:basal_forebrain:pericyte:pericytes_mesoderm:v1",
    "layers": [
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:cocitation"},
      {"directed": false, "family": "coexpression", "layer_id": "HumanNetV3:coexpression"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:database"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_interaction"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:gene_neighbor"},
      {"directed": false, "family": "other", "layer_id": "HumanNetV3:phylogenetic"},
      {"directed": false, "family": "ppi", "layer_id": "HumanNetV3:string_ppi"},
      {"directed": true, "family": "tf_target", "layer_id": "TFs:brain"},
      {"directed": false, "family": "scpen", "layer_id": "scPEN:brain:basal-forebrain:pericytes_mesoderm"}
    ]
  },
  "observations": [
    {
      "operation": "get_bridges",
      "arguments": {
        "multiplex_id": "brain:basal_forebrain:pericyte:pericytes_mesoderm:v1",
        "cluster_gene_ids": [["ENSG00000027075", "ENSG00000054654"], ["ENSG00000135540", "ENSG00000168386"]],
        "layer_scope": {"kind": "family", "layer_family": "other"},
        "cursor": null
      },
      "status": "resolved",
      "provenance": {
        "registry": [],
        "graph": [
          {
            "multiplex_id": "brain:basal_forebrain:pericyte:pericytes_mesoderm:v1",
            "graph_version": "3b73790a22c5f30b26a82a7b52ee295a7e7e6f51f9d65bea30f20b0da2f4d30f",
            "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "other"},
            "evidence_id": "ev_s35_f7795dde679d5d94e384_1"
          }
        ]
      },
      "result": {
        "multiplex_id": "brain:basal_forebrain:pericyte:pericytes_mesoderm:v1",
        "layer_scope": {"kind": "family", "layer_family": "other"},
        "cluster_gene_ids": [["ENSG00000027075", "ENSG00000054654"], ["ENSG00000135540", "ENSG00000168386"]],
        "bridge_hop_count": 2,
        "bridges": [
          {
            "path_gene_ids": ["ENSG00000027075", "ENSG00000106799", "ENSG00000168386"],
            "layer_ids": [["HumanNetV3:phylogenetic"], ["HumanNetV3:cocitation"]]
          },
          {
            "path_gene_ids": ["ENSG00000027075", "ENSG00000197713", "ENSG00000168386"],
            "layer_ids": [["HumanNetV3:gene_neighbor"], ["HumanNetV3:cocitation"]]
          }
        ],
        "bridge_gene_ids": {"cluster_a": ["ENSG00000027075"], "cluster_b": ["ENSG00000168386"], "outside": ["ENSG00000106799", "ENSG00000197713"]},
        "missing_gene_ids": {"cluster_a": [], "cluster_b": []},
        "not_in_scope_gene_ids": {"cluster_a": [], "cluster_b": []},
        "total_bridge_count": 2,
        "next_cursor": null
      }
    }
  ]
}
```

**User**

```text
Does ENSG00000054654 lie on any of the shortest bridges from cluster A (ENSG00000027075, ENSG00000054654) to cluster B (ENSG00000135540, ENSG00000168386) through the “other” layer family in brain:basal_forebrain:pericyte:pericytes_mesoderm:v1? Use the earlier search if it answers this.
```

**Assistant thinking**

```text
The saved get_bridges observation matches the active multiplex brain:basal_forebrain:pericyte:pericytes_mesoderm:v1, the same ordered A and B members, and the other family. It has two 2-hop bridges and no next page. They both start at ENSG00000027075 and end at ENSG00000168386. Their interior genes are ENSG00000106799 and ENSG00000197713. ENSG00000054654 belongs to A but appears in neither route or bridge gene group. The complete observation answers the claim without another call.
```

**Assistant final answer**

```json
{
  "status": "resolved",
  "provenance": {
    "registry": [],
    "graph": [
      {
        "multiplex_id": "brain:basal_forebrain:pericyte:pericytes_mesoderm:v1",
        "graph_version": "3b73790a22c5f30b26a82a7b52ee295a7e7e6f51f9d65bea30f20b0da2f4d30f",
        "layer_scope": {"kind": "family", "layer_ids": null, "layer_family": "other"},
        "evidence_id": "ev_s35_f7795dde679d5d94e384_1"
      }
    ]
  },
  "result": {"gene_id": "ENSG00000054654", "is_bridge_gene": false, "bridge_hop_count": 2},
  "continuation_decision": "stop",
  "blocked_reason": null,
  "summary": "ENSG00000054654 is a member of cluster A and appears on neither shortest bridge."
}
```
