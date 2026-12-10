# S3 question classes: subtypes and runtime tools

This expands `shared_memory/human/S3 Question Classes.md` using the decisions
of 2026-12-08. [S3.1–S3.4 worked examples](s3_worked_examples.md) and
[S3.5 bridge review traces](s3_bridge_review_examples.md) give a trace for each
subtype. `runtime/world_model/s3/paths.py` implements the Python reference tools.
`scripts/build_world_model_s3_gold.py` replays and exports the 24 S3.2–S3.4 gold
traces and, with `--review-bridges`, the eight S3.5 traces. The export checks the
structured results with the existing replay scorer and measures token budgets.

## Decisions

1. **Native direction by default.** Every path follows each layer's native
   direction. Undirected layers are traversed both ways; `TFs:brain` arcs only
   from regulator to target. A reversed request is a separate question with its
   own answer. The store's aggregate is an undirected view, so S3 tools must walk
   per-layer arcs instead of the aggregate.
2. **One bridge concept, any length.** A bridge is a path that connects the two
   clusters, and the genes on it are bridge genes. "Connector" is a wording
   variant of the same thing. S3 does not separate boundary genes, outside
   linkers, and cut vertices, and it puts no cap on bridge length.
3. **Hops are counted per layer.** A hop counts under every in-scope layer that
   records it in the traversed direction, and the result lists which hops each
   layer records, so the path can be re-traced layer by layer. Per-layer counts
   can therefore add up to more than the hop count.
4. **Tools for reusable operations.** The context supplies the graph (multiplex,
   layers, directedness) and earlier observations. The model computes paths,
   decompositions, and bridges by calling tools with the right arguments, in the
   ReAct format S2 uses. It does not search supplied adjacency lists by hand.
5. **Clusters are MENTOR-EV clades.** S3.5 clusters are clades from the MENTOR-EV
   dendrogram, presented as plain gene sets. S5 and S6 add the hierarchy meaning.
6. **Real seed data only.** Every question comes from the lattice structure used
   in S1 and S2: contexts and frozen split views from
   `data/runtime/full_brain_context_lattice`, edges from
   `data/runtime/full_brain_multiplex_store`, identifiers from the Ensembl 116
   registry, and clades from the MENTOR-EV dendrogram. No synthetic graphs,
   genes, or clusters.
7. **Prior context varies.** What the conversation already holds varies from row
   to row, because a real session will not always have the same information. The
   model decides which calls are still needed from what is already known.

## Runtime tools

All three tools return the S2 envelope (`status`, `provenance` with
`layer_scope` and `evidence_id`, `result`). `layer_scope` is one of
`{kind: "layers", layer_ids: [...]}`, `{kind: "family", layer_family: ...}`, or
`{kind: "all"}` (every layer of the multiplex). Paths are unweighted hops; weights
are not distances. When several paths tie, the tool returns one. S3 evaluation
replays the recorded tool responses, so the model copies that path and exact
scoring works; accepting any valid path of optimal length matters only once
Stage 2 runs live tools.

### `shortest_path`

```text
shortest_path({
  multiplex_id: string,
  gene_ids: [source_gene_id, target_gene_id],
  layer_scope: {...},
  per_layer: false | true
})
```

With `per_layer: false`, a hop is usable when any in-scope layer records it in
the traversed direction. The result has `gene_ids`, `path_found`, `hop_count`,
`path_gene_ids`, `missing_gene_ids` (not in the multiplex), and
`not_in_scope_gene_ids` (in the multiplex but in no in-scope layer).

With `per_layer: true`, the result lists every in-scope layer with its own
`path_found`, `hop_count`, `path_gene_ids`, and `not_in_layer_gene_ids`. This is
the single call behind the monoplex-versus-multiplex comparison (S3.4).

This is S2.11's `shortest_path`, extended rather than replaced: the operation is
the same, and a one-layer scope does what S2.11's call did. Two arguments change.
`layer_id` becomes `layer_scope`, and `direction` is dropped because every layer
keeps its native direction. Keeping one tool under one name means the checkpoint
never holds two path tools. S2.11's replay rows are re-rendered to the new
arguments in the S3 mix (see Open items). The methods draft
(`shared_memory/human/mentor-rl-methods.tex`) still calls it `shortest_paths`.

### `get_path_layer_counts`

```text
get_path_layer_counts({
  multiplex_id: string,
  path_gene_ids: [g0, g1, ..., gk],
  layer_scope: {...}
})
```

The result has `hop_count`, and:

- `hops`: one entry per hop, `{hop, gene_ids: [from, to], layer_ids}`, with every
  in-scope layer that records that hop in that direction;
- `layer_counts`: `{layer_id, hop_count, hops}` for each in-scope layer that
  records at least one hop;
- `layers_without_hops`: in-scope layers that record none;
- `unrecorded_hops`: hops that no in-scope layer records. Any entry here makes
  the path invalid in that scope.

The same call checks a proposed path: unrecorded hops make it invalid, and
comparing its hop count with `shortest_path` shows whether it is optimal.

### `get_bridges`

```text
get_bridges({
  multiplex_id: string,
  cluster_gene_ids: [[cluster_a...], [cluster_b...]],
  layer_scope: {...},
  cursor: null | string
})
```

The tool returns the shortest bridges between the clusters, at whatever length
the scope requires: every path of the minimum hop count from a gene in cluster A
to a gene in cluster B. There is no hop cap. Returning every connecting path is
not possible, because their number is unbounded. A minimum-length bridge never
passes through another cluster gene, so its interior genes are outside both
clusters. The result lists `bridge_hop_count`, `bridges` (each with
`path_gene_ids` and per-hop `layer_ids`), the `bridge_gene_ids` grouped as
`cluster_a`, `cluster_b`, and `outside`, and the cluster genes that are missing
or out of scope. Bridges from B to A need a second call with the clusters
swapped. The result reports `total_bridge_count` and `next_cursor`. Bridge gene
groups cover the full tie set, and `bridges` contains the page requested. Start
with `cursor: null` and follow `next_cursor` for the remaining paths.

### Runtime work

- The Python reference implementation serves the three tools over
  `ContextLattice` views and verifies the worked traces against native edges.
- Contract entries in `runtime/world_model/contract.yaml` for the extended
  `shortest_path` and the new tools. The answer envelope does not change: S3
  keys sit inside `result`, which the evaluator compares as a whole
  (`final.result == target.result`), so no per-field scoring code is needed.
  S3 still gets its own evaluation launcher, as every stage does.
- C++ kernels that match the Python reference: lattice context views (a
  `multiplex_id` resolves to its PEN universe with induced backbone layers;
  `shortest_path` currently runs on the whole store), layer scope, a combined
  traversal that honors native direction, the per-layer mode, and the two new
  tools. S2's evaluator replays recorded tool responses, so the C++ tools are
  needed for the Stage 2 agent loop rather than for S3 training. They build on
  the directed-layer support committed in `680e717`.

S2's `get_edge`, `get_neighbors`, `induce_subgraph`, `check_multiplex_membership`,
and the S0/S1 lookup tools stay available.

## Real-data facts behind the subtypes

These are sampled BFS checks of 2026-12-08 on `data/runtime/full_brain_multiplex_store`
and the context lattice, not a full survey.

- Hop counts form a continuous, layer-dependent spectrum from 1 to 29; the
  per-family distribution is in "Path lengths come from the lattice" below.
- In PEN layers, tied shortest routes are rare, and the genes on any shortest
  route usually number 5–50. In PPI and HumanNet layers, ties are common.
- The sparsest scPEN layers leave about 80% of pairs unreachable.
- A whole lattice context is denser than any one layer, so combined-scope
  paths are shorter. Most training contexts have 1–5 PEN layers plus 8
  backbone layers; the largest have 48.
- Monoplex against multiplex, for reachable pairs:

  | Context | Cross-layer only | Multiplex shorter | One layer matches | No route |
  | --- | ---: | ---: | ---: | ---: |
  | 1 PEN + 8 backbone (hippocampal CA1–3 neuron) | 49.5% | 26.2% | 23.6% | 0.7% |
  | 5 PEN + 8 backbone (pallium glial cell) | 5.3% | 70.0% | 24.6% | 0.0% |

  Every comparison outcome occurs naturally; only "no route" needs targeted
  sampling.

## S3.1 Shortest path, one layer

`shortest_path` with a single-layer scope.

| Subtype | What it tests |
| --- | --- |
| S3.1.1 | Shortest path in one layer of any family; the pair is sampled from the layer, so the hop count is whatever the lattice gives |
| S3.1.2 | Directed TF path from regulator to target; the reverse request needs its own call and may differ in length or have no path |
| S3.1.3 | An earlier matching result answers without a call; one for another layer, pair, or direction does not |
| S3.1.4 | No path in the layer: a completed negative, limited to that layer and direction |
| S3.1.5 | Endpoint outside the layer (no layer path) versus outside the multiplex (not evaluated) |
| S3.1.6 | Check a proposed path: `get_path_layer_counts` finds unrecorded hops, and `shortest_path` shows whether, and by how many hops, it is longer than the shortest |

S3.1.4 and S3.1.5 repeat S2.11 lessons; keep them to a small share.

## S3.2 Shortest path, multiplex

`shortest_path` with `per_layer: false` over several layers.

| Subtype | What it tests |
| --- | --- |
| S3.2.1 | Path across every layer of the context |
| S3.2.2 | Path over a named layer subset |
| S3.2.3 | Path over one layer family ("PEN only"), using S1's family knowledge to set the scope |
| S3.2.4 | A TF hop is usable only from regulator to target; swapping the endpoints can change the path |
| S3.2.5 | The same pair under a wider and a narrower scope gives different lengths; a result for another scope does not answer |
| S3.2.6 | Path plus its layers: `shortest_path`, then `get_path_layer_counts` |
| S3.2.7 | No route in scope, or an endpoint outside every in-scope layer |
| S3.2.8 | Check a proposed multiplex path: a hop recorded only outside the scope, or a TF arc walked backwards |

## S3.3 Path layer decomposition

`get_path_layer_counts`, alone or after `shortest_path`.

| Subtype | What it tests |
| --- | --- |
| S3.3.1 | One layer per hop: the counts add up to the hop count, and the path re-traces layer by layer |
| S3.3.2 | Hops recorded by several layers count under each of them |
| S3.3.3 | Family totals: a hop recorded by two PEN layers counts once for the PEN family |
| S3.3.4 | A requested layer with no hops: zero is a completed count, unlike a layer outside the scope |
| S3.3.5 | A hop walked against a TF arc does not count for TF, though an undirected layer may still record it |
| S3.3.6 | Single-layer coverage: whether any one layer records every hop |
| S3.3.7 | An unrecorded hop makes the path invalid in scope; report the hop instead of counting around it |
| S3.3.8 | Find the path, then decompose it (two calls) |

## S3.4 Compare monoplex and multiplex paths

`shortest_path` with `per_layer: true` and `false`, and
`get_path_layer_counts` where the route's layers matter.

| Subtype | What it tests |
| --- | --- |
| S3.4.1 | Cross-layer only: no single layer connects the pair, but the multiplex does. The connection exists only when evidence types are combined |
| S3.4.2 | Multiplex shorter: report the best single layer, its length, and the hops saved |
| S3.4.3 | One layer already matches the multiplex length, so combining layers adds no shortcut |
| S3.4.4 | An endpoint outside a layer leaves that layer's path undefined, which differs from two present genes with no path |
| S3.4.5 | The combined result alone cannot show that a route is cross-layer only; the per-layer results are needed |
| S3.4.6 | Which layers the cross-layer route switches between (`get_path_layer_counts`) |
| S3.4.7 | A mixed-evidence route is not a pathway or mechanism, and its length belongs to the chosen scope |
| S3.4.8 | A route exists from A to B but not from B to A, because a hop needs a TF arc |

Predicting how paths change when a layer is added or removed stays in S4 and S8.

## S3.5 Bridges between two clusters

`get_bridges`, with `shortest_path` or `get_path_layer_counts` where needed.
Production clusters are pairs of whole MENTOR-EV clades from the row's own
split-specific context tree. The full-brain tree is used for the earlier review
examples, which are kept outside the production corpus.

| Subtype | What it tests |
| --- | --- |
| S3.5.1 | Shortest bridges at whatever length the clade pair needs: list the bridge genes in each cluster and outside both |
| S3.5.2 | One shortest bridge against many tied ones |
| S3.5.3 | Rank bridge genes by how many bridges they lie on |
| S3.5.4 | Bridges that exist only when layers are combined: a bridge whose hops come from different layers |
| S3.5.5 | Directed bridges: A to B along TF arcs, and B to A as a separate call |
| S3.5.6 | No bridge in scope: the clusters sit in separate components of that scope (single sparse scPEN layers are the likely source; unmeasured for clade pairs) |
| S3.5.7 | Clade genes outside the context or scope are reported, not treated as isolated |
| S3.5.8 | Check a claimed bridge gene against the tool result |

## Applied to every subtype

Each subtype is sampled across:

- a direct question, or one step of a larger task;
- canonical IDs, or symbols that need an S0/S1 lookup first;
- the prior context: nothing beyond the graph listing; symbol mappings already
  resolved; an earlier path for the same pair and scope, or for another scope,
  layer, or direction; per-layer results without the combined one, or the
  reverse; a path with no decomposition; part of a cluster's genes. The model
  calls only for what is still missing;
- scope kind (one layer, a layer list, a family, the whole context) and context
  size (1–60 PEN networks);
- layer family. Hop count is not chosen; it follows from the sampled pair (see
  below).

Failure, retry, unknown-layer, and missing-scope cases stay a small share, since
S2 trained them and S2 replay keeps them.

## Reasoning

Reasoning is plain natural language. It is as long as the computation needs and
has no sentence that carries no row-specific step. Each block chains through
concrete steps with no jumps:

- **Question to call** (first block): what is asked, with its endpoints in order;
  the multiplex checked against the active graph; each named layer checked
  against the harness, with what its direction means for a route; whether the
  genes need an identifier lookup; the scope and `per_layer`, with the reason;
  which earlier results match and which do not, and why; and the full plan
  when the question needs more than one call.
- **Tool result to next step** (later blocks): start from the newest result.
  Say what it reports about each endpoint (missing from the multiplex, outside
  the scope); read the path from source to target, count its genes into hops,
  and check that against the reported count. Write out any arithmetic, such as
  a difference in hops. Then name the next call the plan still needs, or the
  answer and why the question is now fully answered.
- No block states a result, gene, or count before the tool returns it.

## Path lengths come from the lattice

Hop count is never a subtype, a quota, or a target in a question template, and no
wording ties a length to a label such as "short" or "long". Each row samples its
subject from the lattice (a training view, a layer scope, then genes drawn from
that scope), and its hop count is whatever that subject's distance is. The same
holds for the extra length of a proposed path (S3.1.6), the hops a multiplex
saves (S3.4.2), and bridge length (S3.5.1). The model should see that path
lengths in a multiplex form a continuous spectrum that depends on the layer.

Measured 2026-12-08 on 60 random training views (every layer, 4 random sources
per layer, all targets in the layer), reachable pairs by hop count:

| Family | Unreachable pairs | Hop counts seen | Most pairs |
| --- | ---: | --- | --- |
| ppi | 0.4% | 1–6 | 2 (45%), 3 (53%) |
| other HumanNet | 7.4% | 1–13 | 2–5 (85%) |
| coexpression | 8.4% | 1–13 | 3–6 (89%) |
| bulk_pen | 9.7% | 1–24 | 5–10 (84%) |
| scpen | 9.8% | 1–29 | 4–9 (90%) |
| tf_target | 97.5% | 1–6 | 2–4 (86%) |

Two sampling consequences:

- **Flatten the peaks, keep the spectrum.** Uniform pairs concentrate on a few
  lengths per family; 1-hop pairs are at most about 2% in any family, and the
  long tail is rarer still. The
  sampling plan therefore reweights by hop count within each family so that
  every length the family produces appears, while each row's length still comes
  from a real pair. This is deliberate oversampling, and the corpus manifest
  records it with the realized length distribution against the measured one.
- **Directed sources.** Most TF-layer genes are targets with no outgoing arcs,
  so uniform pairs almost never connect. Path questions in a directed scope draw
  their source from genes with outgoing arcs; no-path questions keep uniform
  pairs.

## Seed sources to pin

- Store: `data/runtime/full_brain_multiplex_store` (v3, 213 layers, 39,947 genes).
- Lattice: `data/runtime/full_brain_context_lattice`, with its frozen train,
  validation, and test views.
- Registry: `data/runtime/alias_registry/mygene_query_cache.json` (Ensembl 116).
- Dendrogram: `/lustre/orion/syb111/proj-shared/Projects/mentor-ev/brain/20261006_enhanced_edge_sorted_full_brain/results/20261006_enhanced_edge_sorted_full_brain_all_genes_dendrogram.txt`
  (sha256 `db6c8a14…`, 39,947 leaves, built from the same flist as the store).
  The `mentor_ev` pin in `contract.yaml` still names an older 47,017-leaf
  dendrogram at a path that no longer exists, so it needs updating.

## Open items

- **S2.11 replay.** S2.11 rows call `shortest_path` with `layer_id`, `direction`,
  and a lexicographic tie rule. Recommended: do not retrain S2; re-render the
  S2.11 replay rows in the S3 mix with the extended arguments and recomputed
  outputs. Cases that depend on the old `direction` argument or the tie rule need
  rework or removal. Awaiting the user's approval.
- **Bridge result size.** Tied minimum-length bridges between clades in dense
  backbone scopes may be numerous; clade size and paging limits need a real-data
  check before sampling.
- **S3.2.6 and S3.3.8 overlap.** Both find a path and then decompose it with the same
  two calls; the worked examples differ only in scope (a named layer list against
  the whole multiplex) and wording. Merging them into S3.2.6 and making S3.3.8
  "decompose a path from an earlier result" would cover a distinct prior-context
  case. Awaiting the user's choice.
- **Keys inside `result`.** The envelope is S2's, and the evaluator compares
  `result` whole, so new keys need no evaluator change. The first draft still
  used more keys than needed. Proposed (2026-12-08, awaiting the user): copy the
  answering tool result where it already holds the answer; reuse S2 names
  (`layer_results`, `supporting_layer_ids`, `layers_without_gene`,
  `directionality`, `claim_cards` with `causal_effect`); and keep new keys only for
  verdicts and arithmetic no tool returns: `path_results`, `shortest_hop_count`,
  `path_optimal`, `family_counts`, `segments`, `comparison`, `best_layer_ids`,
  and `hops_saved`. Exact match makes list order part of the answer: layers in
  harness order, hops in path order.
- **Symbol coverage.** The Ensembl 116 registry gives a symbol for 13,850 of the
  store's 39,947 genes. Rows that phrase genes as symbols can use only those
  genes, so they cover a subset of the store. The sampling plan must either
  record that restriction or extend the registry first.

## Production build

The December 9 build uses `config/corpora/s3_v1.json`. The dendrogram launch
plan maps 1,445 frozen views (699 train, 353 validation, 393 test) to 1,261
distinct graph inputs. Views share a tree only when their complete effective
layer inventories match within the pinned store. RWR-HPC computes Spearman
distances over the derived undirected walk layers, and R `stats::hclust`
applies complete linkage as in MENTOR-EV. S3 path and bridge tools still follow
native direction. Each tree's leaf set is checked against the view's PEN gene
universe before the clade sampler uses it.

`scripts/build_context_dendrograms.py` plans, runs, and indexes the trees under
`data/runtime/full_brain_context_dendrograms/`. The config selects 128 training
traces, 32 validation traces, and 32 sealed test traces per subtype across
38 subtypes. `scripts/build_world_model_s3_corpus.py` generates and verifies
each case and assembles the corpus. The S3.2–S3.4 gold labels remain v1 review
fixtures, while production uses the consistent v2 path field names and a
bridge schema with a cursor. S3.3.8 keeps the two-call task from the gold
specification and S3.5.7 uses in-scope clades with layer-scope exclusions.
