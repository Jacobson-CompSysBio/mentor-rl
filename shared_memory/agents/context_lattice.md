# Full brain store and context lattice

Status on 2026-12-01: the store, the context catalog with frozen held-out networks, and the runtime context views are built and verified. No corpus uses them yet. S1 v11 and the S2 v5 rebuild are the first consumers.

## Store

- **Location:** `data/runtime/full_brain_multiplex_store`, format `mentor-rl-multiplex-store-v3`.
- **Build:** `python scripts/build_multiplex_store.py --config config/full_brain_multiplex_store.json`.
- **Source:** Ken Smith's flist of 2026-10-06, with 205 PEN and 8 non-PEN layers. `TFs:brain` comes from the raw directed TF-to-target file, because the flist's cleaned copy lost direction.
- **Contents:** 39,947 genes and 213 layers.
- **Format:**
  - Directed layers store arcs by source, arcs by target, and an undirected view. The undirected view keeps the larger weight of two reciprocal arcs, which is MENTOR-EV's cleaning rule.
  - Weights are exact float64.
  - Non-PEN layers are induced on the PEN gene universe.
- **Evidence:** `diagnostics/full_brain_store_v3/`. Every layer matches its source, and Ken's cleaned TF file equals the undirected view of the TF layer.
- **Old store:** the June 2026 store, whose source list is lost, is kept at `data/runtime/full_brain_multiplex_store_20260604` until the user approves deleting it. S1 v10, the S2 v5 full-source modules and the RWR-LOE rank cache were built on it.

## Lattice

- **Location:** `data/runtime/full_brain_context_lattice`.
- **Build:** `python -m scripts.build_context_lattice`, configured by `config/full_brain_context_lattice.json`. The rebuild is byte-identical.
- **Input:** Ethan Prates' registry (`Projects/mentor-ev/Network_Ontology_Mapping_for_DAG_Generation_beta_v1.0`). Only "ready" networks are placed: 179 of the 205 full-brain PEN layers. The user said to ignore the 26 others.
- **Contexts:** a context is a set of PEN networks. Contexts come from every UBERON, CL or PCL term above a placed network, keeping only its full-brain networks, and from every single network.
- **Files:**
  - `contexts.jsonl` lists each split's views: `multiplex_id`, `graph_version`, `pen_layers`, `within_s2_cap` (at most 60 networks), the terms and the held-out networks.
  - `ontology_terms.jsonl` holds the term DAG for S1.5 and S8.

## Splits

Splits are frozen for every stage, and AGENTS.md requires network-level holdouts.

| Split | Networks | How chosen |
| --- | ---: | --- |
| Test | 36 | The whole midbrain subtree (18) for flagship unseen-context tests, plus 18 stratified |
| Validation | 18 | Stratified by type and dataset, spread across regions and cell types |
| Train | 125 | The rest |

- Every non-midbrain region keeps at least half of its networks in training, and every cell type keeps at least one training network.
- **Views per split:**
  - train: a context's training networks only;
  - validation: its training and validation networks;
  - test: all its networks.
- **Overlap:** a held-out network's largest edge Jaccard with any training network has a median of 0.005 and a maximum of 0.10. Its gene Jaccard is 0.34–0.84. The full report is in `manifest.json` under `overlap`.

## Views

- **Module:** `runtime/world_model/context_lattice.py`. Use `ContextLattice().view(multiplex_id)`.
- **Rule:** a view's gene universe is its PEN genes, and backbone layers keep only edges inside it.
- **Interface:** views offer the `s2_sources.GraphView` interface (`layers`, `edges`, `nodes`, `multiplex_nodes`, `get_edge`) plus `neighbors(layer, gene, "out"|"in"|"undirected")`. Edges are read lazily from the store's memory-mapped arrays.
- **Evidence:** `diagnostics/context_lattice_v1/`. Nine contexts across splits and sizes, from 1 to 60 networks, match independent builds from the source files edge for edge.
- **C++ runtime:** `cpp_runtime/` reads the v3 store and handles directed layers, but has no context views yet. RWR stages will need them.

## Open

- **Held-out-network panel:** the scored panel for held-out networks (decision 6) is still to be designed.
- **Dendrograms:** the path Ken gave doesn't exist. The run that used this flist is `Projects/mentor-ev/brain/20261006_enhanced_edge_sorted_full_brain`. Resolve this when a stage needs dendrograms.
