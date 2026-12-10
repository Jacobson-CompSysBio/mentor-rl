# Full brain store and context lattice

S1 v11 uses the frozen lattice for its graph context. The S2 v5 candidate builder samples split-specific lattice views for all 13 graph task families.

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
- **Contexts:** a context is a set of PEN networks. IDs follow `brain:<anatomy>:<cell_type>[:<subtype>]:v1`, chosen by the user (2026-12-02) because the grammar shows how contexts relate.
  - Each field is the slug of the most specific UBERON or CL/PCL term for the networks it selects. `all` widens a field and `bulk` selects bulk-tissue networks.
  - Every non-empty anatomy × cell-type combination is a context, so widening a field names a parent. There are 47 anatomy scopes and 62 cell-type scopes.
  - A network that shares both terms with another network gets a leaf ID with its native cell-type path as a subtype (48 leaves).
  - Combinations that select the same networks are listed as aliases of the most specific one.
  - Totals: 773 distinct IDs, with 699 training views, 353 validation views and 393 test views.
- **Files:**
  - `contexts.jsonl` has one row per (context ID, split) view: `multiplex_id`, `graph_version`, the anatomy and cell-type fields with their terms, `subtype`, `aliases`, `pen_layers`, `within_s2_cap` (at most 60 networks) and the held-out networks.
  - The same ID names a context in every split; its graph version differs by split.
  - `manifest.json` (`vocabulary`) lists every field slug with its ontology term.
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

- **Module:** `runtime/world_model/context_lattice.py`. Use `ContextLattice().view(multiplex_id, split)`.
- **Rule:** a view's gene universe is its PEN genes, and backbone layers keep only edges inside it.
- **Interface:** views offer the `s2_sources.GraphView` interface (`layers`, `edges`, `nodes`, `multiplex_nodes`, `get_edge`) plus `neighbors(layer, gene, "out"|"in"|"undirected")`. Edges are read lazily from the store's memory-mapped arrays.
- **Evidence:** `diagnostics/context_lattice_v1/`. Nine contexts across splits and sizes, from 1 to 60 networks, match independent builds from the source files edge for edge.
- **C++ runtime:** `cpp_runtime/` reads the v3 store and handles directed layers, but has no context views yet. RWR stages will need them.

## Open

- **Held-out-network panel:** the scored panel for held-out networks (decision 6) is still to be designed.
- **Dendrograms:** S1 v11 uses `Projects/mentor-ev/brain/20261006_enhanced_edge_sorted_full_brain/results/20261006_enhanced_edge_sorted_full_brain_all_genes_dendrogram.txt`. Its 39,947 leaves are exactly the store's genes, and it was built over all 205 networks. S1 only uses clade IDs and sizes. S5 will need dendrograms built from training networks only.

## S2 v5 lattice candidates

- Run `python scripts/build_world_model_s2_family_candidate.py --config config/corpora/s2_v5_lattice.json --workers 12`. Add `--family S2.7` to build one family with the same config. Outputs are under `data/world_model_v4/diagnostics/s2_v5_lattice_candidates/`.
- The sampler draws contexts within PEN network count and PEN type strata before sampling task subjects. The family manifests record the realized coverage, token and call budgets, and ReAct outcomes for the two splits.
- The frozen store offers one directed layer, `TFs:brain`, with no self-loops. Reviewed cases that require a second directed layer or a directed self-loop have no native witness in this release. Some older diagnostics also rely on a harness that omits the layer inventory. The candidate checks report these gaps while retaining the reviewed predicates.
- All 13,630 protected replay rows from the historical v5 assembly reference historical graph identities. Lattice training requires source-backed equivalents for the protected behaviors.

## S2 v6 case policy

`config/corpora/s2_v6_lattice.json` pins the v5 lattice recipe and excludes seven directed self-loop cases, two cases requiring multiple directed layers, and six cases that withhold the active layer inventory. This leaves 379 reviewed cases across the 13 families. Build with the existing family candidate command and the v6 config.

The independently verified v5 lattice cohorts already cover every retained case in both splits. The v6 eligible-source receipt is under `data/world_model_v4/diagnostics/s2_v6_lattice_candidates/`. Production assembly still needs lattice-backed examples for the retained protected behaviors, the S1 and S0 replay mixture, and a scored lattice holdout for checkpoint promotion.

## S1 v11 and S2 v6 corpus changes

### S1 v11

S1 uses the split-specific `brain:all:all:v1` graph for its graph-derived facts. The train, validation, and test views have 133, 151, and 187 layers including the backbone. The progressively wider views expose held-out PEN networks according to the frozen split. The registry supplies Ensembl 116 gene identities and the October 6 full-brain dendrogram supplies clade IDs and sizes.

S1.5 adds context ID parsing with 3,000 train, 375 validation, and 375 test examples. It teaches the anatomy, cell type, optional subtype, and version fields, ontology reads, and when to reject malformed values or out-of-scope input types. Context IDs are assigned by the earliest view in which they are available. S1.6 layer tag parsing and S1.7 graph layer claims use the frozen network split. Existing identity, alignment, direction, and module families retain the S1 v10 task mix and are regenerated where their facts depend on the new source.

| Rows | S1 v10 | S1 v11 |
| --- | ---: | ---: |
| Train | 55,276 | 58,290 |
| Validation | 6,875 | 7,250 |
| Test | 6,875 | 7,250 |
| S0 replay in train | 276 | 291 |

The 4,096-token training check excluded one S1.3 ambiguity retry. The final train and validation audit measured maxima of 4,050 GPT-OSS tokens and 3,772 Inkling tokens. The held-out panels were unchanged by that exclusion. The corpus and evaluator manifest hashes, row counts, and length audit totals are recorded in `config/corpora/s1_v11_release_receipt.json`.

### S2 v6

All 13 S2 families choose a lattice view before drawing genes, pairs, paths, or layers. Sampling is stratified by PEN network count and layer type. Queries use the selected graph version, gene scope, visible layer inventory, and direction conventions. Tool calls, observations, and outcomes are recomputed from that view with native float64 weights. The exclusions remove seven directed self-loop cases, two cases requiring two directed layers, and six cases that hide the layer inventory. The remaining 379 cases preserve all families.

Traces teach a ReAct decision from the visible prefix. They check scope and the requested result, choose whether a tool call is needed, ground a retry in an observed failure, and carry pagination and worked calculations into the structured answer when the task requires them. Straightforward lookups and no-call decisions use shorter reasoning. This gives downstream RL an initial policy for productive tool use and valid stopping behavior.

The source receipt records 12,746 fresh training traces and 8,340 fresh validation traces, each split covering all 379 cases. All 8,340 validation gold traces were accepted by the scorer. The independent lattice audit checked 4,951 CSR edges, and the generation checks enforced split separation and the four-call limit. These results verify corpus construction. A trained checkpoint needs a separate evaluation for the 95% gate.

The proposed production mix is 80% S2, 15% S1 v11, and 5% S0. The historical protected replay has 13,630 rows with old graph coordinates. Five belong to the excluded S2.8.15 case. The other 13,625 are historical examples of behaviors for lattice-grounded replay. The historical test remains sealed for comparison. The v6 candidate and its pinned inputs are recorded in `config/corpora/s2_v6_lattice_receipt.json`. The production build uses those inputs as described below.

### S2 v6 production build

The production recipe is `config/corpora/s2_v6_assembly.json`. It uses the verified S2 source manifests, the length-gated S1 v11 train split, and the S0 train split. Selection keeps the 80% S2, 15% S1, and 5% S0 mix. Within S2, the ordinary cohort stays larger than the combined contrast and failure cohorts in each family.

The protected cohort retains one lattice-backed representative for each of 107 distinct behaviors from the 13,625 retained historical rows. The behavior identity covers case, final status and continuation, observed failure statuses, and cursor use. Current native evidence determines the tool acquisition sequence. Additional distinct traces remain eligible through the normal training selection.

The promotion build samples separately from the frozen test network views. It freezes public questions, private answer keys, and an identity-only reservation file before SFT assembly. The assembly checks those reservations without decoding test bodies. The source corpus and historical result panels remain available for reproducibility. The 95% structured rollout gate is configured on the new test panel. The panel contains 24,965 rows spanning all 36 held-out networks and all 379 retained cases. All gold traces pass the structured scorer. The assembled training mix contains 12,736 S2 rows, 2,388 S1 v11 rows, and 796 S0 rows. Validation contains 8,340 S2 rows.

Build and verify with the existing entry points from the repository root.

1. Run `python scripts/build_world_model_s2_family_candidate.py --config config/corpora/s2_v6_lattice.json --promotion-config config/corpora/s2_v6_assembly.json`. Use `--family` to rebuild one family.
2. Run `python scripts/assemble_world_model_s2_source_corpus.py --config config/corpora/s2_v6_assembly.json --freeze-promotion`, then run the same command without `--freeze-promotion`.
3. Run `python scripts/verify_world_model_s2_source_assembly.py --config config/corpora/s2_v6_assembly.json --output-report data/world_model_v4/diagnostics/s2_v6_lattice_candidates/production_verification.json`.
4. Prepare the comparison recipe with `python scripts/assemble_world_model_s2_source_corpus.py --config config/corpora/s2_v6_assembly.json --prepare-comparison config/world_model_s2_model_comparison_v5.json --parent-comparison config/world_model_s1_model_comparison_v11.json`. The pinned comparison matrix and evaluator are emitted under the corpus handoff directory. The shared comparison trainer requires same-mode exports from the pinned S1 recipe with a passing structured validation report.

### Comparison initialized from S1 v10

The GPT-OSS-120B LoRA run 6070739 follows GPU qualification 6070738 and starts from the archived S1 v10 adapter from training job 5768596. Its checkpoint passed the original S1 v10 structured gate. The full fine-tune 6070743 follows GPU qualification 6070742 and starts from the gate-passing S1 v10 full export from training job 6030951. The shared comparison trainer uses fresh optimizers for both arms.

This comparison uses the verified S2 v6 corpus with S1 v11 replay and the same frozen v6 promotion panel. Both plans schedule structured generation validation after training. Sealed tests run after the validation gate passes. The separate S1 v11 initialization handoff is available for a later resubmission.
