# S2 validation reasoning

**Current v5 status (2026-11-30): the corpus is assembled and independently verified; training hand-off remains pending.** See the [completed assembly](#step-3-v5-corpus-assembly-complete-2026-11-30). Earlier dated sections retain the ingredient and v3/v4 history.

AGENTS.md requires validation reasoning in the style of the corpus being
trained. Each corpus version that rewrites reasoning re-renders the frozen v1
validation rows with its own renderers. Questions, tool calls, tool responses and
final answers stay byte-identical, and the test split stays sealed. Rows the
route cannot re-render are left out and listed with their reason in the
assembled manifest.

## Splits

| Version | File | Rows | Used by |
| --- | --- | --- | --- |
| v3 | `corpora/s2_production_v3_8k_validation_v3/validation.jsonl` (sha256 `e759faed…`, build `76335757…`) | 25,128 | the model-comparison arms, which train on S2 v3 |
| v4 | `corpora/s2_production_v4_8k/validation.jsonl` (sha256 `5bd2d29b…`) | 25,144 | S2 v4 training 5984453 |

Both paths are under `data/world_model_v4/`. The v3 corpus directory itself
still holds v1's validation bytes.

Rows left out, all in S2.7:
- **S2.7.14, 64 rows, both versions:** the training rows make one failing
  later-page call, but the validation rows use other paging schedules.
- **S2.7.13, 8 rows, both versions:** overlapping pages, which no training row
  uses.
- **S2.7.5 and S2.7.29, 8 rows each, v3 only:** v3 reasoning lists every ID in
  larger evidence sets and exceeds the fixed 8,192-token limit. v4's reasoning
  summarizes long lists, so these rows fit.

Checks:
- **v3:**
  - All 13 family builds and the assembly pass `--check`, meaning an identical
    rebuild.
  - 96.9% of validation reasoning turns reuse a masked sentence template seen in
    v3 training for the same type. The rest recombine the same sentences: other
    directions, layer orders and list sizes.
  - Median reasoning length per family matches training.
- **v4:** every row passes the same gates as the v4 training rows:
  - the evaluator's token budgets;
  - the no-leak check;
  - at most 10% constant sentences per type, with S2.13.1–6 exempt.

  The longest v4 validation row is 8,137 tokens.

## Code

- [Validation route](../../runtime/world_model/s2_validation_reasoning_v3.py), shared by both versions.
- v3:
  - [family builder](../../scripts/build_world_model_s2_validation_reasoning_v3.py),
    run as `python scripts/build_world_model_s2_validation_reasoning_v3.py S2.N --workers 6 [--check]`;
  - [assembler](../../scripts/assemble_world_model_s2_validation_v3.py);
  - output in `diagnostics/s2_v3_validation_s2_N_reasoning`.
- v4:
  - [family builder](../../scripts/build_world_model_s2_validation_reasoning_v4.py),
    run as `python scripts/build_world_model_s2_validation_reasoning_v4.py S2.N --workers 16`;
  - output in `diagnostics/s2_v4_validation_s2_N_reasoning`;
  - [corpus assembler](../../scripts/assemble_world_model_s2_v4.py), which puts the
    rows into the v4 corpus.

The route calls each family's renderer unchanged:

1. It runs the renderer on a copy whose split label alone reads `train`.
2. While it runs, the family's native row validator is redirected to check the
   real `validation`-labeled row, against the validation wording bank and gene group.
3. S2.1 parses requests with the pinned bank's validation templates.
4. S2.6 receives the same one-phrase refinement as its training rows.

Do not relabel a compiled plan. Plans embed the whole task, including its split,
as a derivation operand.

The v4 builder differs from v3's in its renderer and its gates. For a later
version, give the v4 builder a renderer option rather than writing another
builder (AGENTS.md, Stage 1 Workflow).

## Open

- **Not submitted, optional:** re-score v3's seven diagnostic snapshots (5954302,
  steps 200–1371) on the v3-style split, so v3 has a validation loss comparable
  to v4's. It needs an evaluation-only GPU pass.
- **Can be deleted:** `data/world_model_v4/diagnostics/.s2_v3_validation_superseded_20261120/`
  holds earlier builds whose rows are identical to the published ones.

## S2 v5: S2.4 candidate (2026-11-24)

The first v5 ingredient is built at
`data/world_model_v4/diagnostics/s2_v5_s2_4_candidate/` (build
`aa43203fc606712e1c994c10511b86ae68fb8226c5ae4e637f78a2f5b5687618`).
This is a family candidate, not an assembled v5 corpus or a submitted run.
The user wants other improvements in v5 after S2.4.

Config: `config/corpora/s2_v5_s2_4.json`. Rebuild with the pinned environment:

```bash
USE_TORCH=0 USE_TF=0 USE_FLAX=0 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false \
  /lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python \
  scripts/build_world_model_s2_family_candidate.py \
  --config config/corpora/s2_v5_s2_4.json --workers 12
```

The generic builder takes its paths and quotas from the config. The unversioned
`runtime/world_model/s2_neighbor_map_reasoning.py` adds direction/representation
checks and canonical scope before acquisition, distinguishes native-list
completion from whole-map acquisition, and keeps normalized scope in subsequent
reasoning. It uses the existing independently checked native plans. Historical
constructors, validators and their pinned inputs remain unchanged.

The candidate retains 512 train and 64 validation rows for each of 24 types:
12,288 training and 1,536 validation rows. Of the training rows, 2,623 were
replaced with fresh real training subjects/scopes, capped at 128 per ordinary
type. All 152 existing source-change/contrastive rows and the reject-type
quotas were preserved. Twenty-one types previously had only four distinct
gene/scope/direction combinations. Summing these combinations within each type,
coverage grew from 220 to 2,843. S2.4.11 grew from four to 26; reciprocal sources
are selected before the attempt cap and their bound is recomputed on the new
map. Bound limits apply to displayed neighbors, not the full population.

All published rows passed native replay, independent prefix/value checks, leak
checks and the existing gold token budgets; the longest serialized row across
both splits is 7,196 tokens. Twenty-nine regression tests passed. Independent
verification confirmed all artifact/code hashes, unchanged validation
questions/calls/evidence/answers, protected-example retention, and zero overlap
between training and validation query subjects. Eighty-seven proposed new rows
had unsupported acquisition shapes; those slots retained their original valid
rows. Source selection never used test questions or answers.

Evidence and compact before/after examples:
`diagnostics/s2_v5_preparation/s2_4_verification.json` and
`diagnostics/s2_v5_preparation/s2_4_examples.json`.

Accuracy gains are unmeasured until training and generation evaluation. The
existing fixed validation rows still have only two gene/scope/direction units
per type; broader validation is a separate outstanding v5 improvement. Remaining
families and full v5 assembly are also pending.

The user subsequently required faithful production sampling from the entire
canonical full brain multiplex and Ensembl 116 population, now recorded in
AGENTS.md. This candidate still uses the frozen S2 source view. Its structural
checks do not establish population representativeness, and it is not ready for
production assembly until sampling is rebuilt from the full sources and its
coverage/distributions are compared with the declared populations. Keep the
candidate as a checked reasoning/source-generation ingredient for that work.

## Full-source foundation for S2 v5 (2026-11-24)

Config: `config/corpora/s2_v5_full_source.json`. The reusable implementation is
`runtime/world_model/source_foundation.py`, with CLI
`scripts/build_world_model_source_foundation.py`. Its output is
`data/world_model_v4/source_foundations/s2_v5_full_brain/`.

```bash
USE_TORCH=0 USE_TF=0 USE_FLAX=0 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 \
  /lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python \
  scripts/build_world_model_source_foundation.py \
  --config config/corpora/s2_v5_full_source.json
```

Use `--check` for an identical rebuild. The build pins the source manifest,
Ensembl GTF, HGNC and MyGene enrichment, inventories the binary store with SHA256,
and verifies every layer plus the aggregate CSR: dimensions, offsets, indices,
canonical ordering, weights, symmetry and source counts. Historical corpora,
source files and test questions/answers are not changed or used for selection.

The full human Ensembl 116 inventory is the pinned
`data/world_model_v2/sources/Homo_sapiens.GRCh38.116.gtf.gz`: **78,941 genes**.
The MyGene query cache is enrichment, not a complete release inventory.
`genes.jsonl` includes unnamed genes, biotypes, chromosomes, registry/graph
membership and gene-level split units. `identifiers.jsonl` retains complete
candidate sets and per-source origins rather than treating aliases as unique.
Queries spanning gene splits, or with noncurrent candidates, are excluded as
identity sampling subjects without discarding their candidate sets.

The canonical store has **358 layers and 33,244 raw node labels**. Two labels,
`source` and `target`, are input headers accidentally ingested as genes. The
foundation explicitly quarantines those labels and every incident arc without
editing the store, leaving **33,242 valid graph IDs**. A new unexpected malformed
ID makes the build fail. Registry IDs absent from the graph and graph IDs absent
from the current registry remain distinct populations.

`layer_degrees.uint32.bin` indexes the full eligible graph population in original
layer order. Reference proposals sample every nonempty layer/membership/degree
cell and registry biotype/membership/symbol-status cell, without replacement.
The config controls allocations; each proposal records its actual population,
sample size and inclusion probability. `sampling_cells.jsonl` supplies population
and sample counts for distribution comparisons. All source genes are assigned
before sampling using the historical S2 gene hash seed; layer/direction contrasts
share the gene's split. This protects query-subject separation, not edge-fact
separation. Test pools are cataloged but no test preview is generated.

Representation is explicit: the stored graph is a **symmetrized float32 CSR**.
Its adapter supports incident neighbors with truthful counts and pagination;
it rejects native in/out requests. Do not use it as original directed or exact
decimal source truth. The original build's raw-source list no longer exists;
the currently available list has 213 layers, with only 211 overlapping the store
(147 stored-only and two comparison-only). The native brain TF file has 8,774
unordered pairs absent from the store; it is not an interchangeable snapshot.
Details: `diagnostics/s2_v5_preparation/full_source_tf_reconciliation.json`.

The catalog and sampling foundation are separate from production supervision.
The manifest explicitly marks `production_corpus_ready: false`. The S2.4
integration below adds a runtime adapter and a separately verified native view;
other families and full corpus assembly remain pending. The frozen-view S2.4
candidate supplies protected replay and unchanged legacy validation.

Built foundation ID:
`0c37e30cc2688ec2efdbe18f747bae1c5c11732652c1af05e06f3cf0a76310d2`.
The catalog contains 32,206 registry/graph intersection genes, 46,735 registry-only
genes and 1,036 graph-only IDs (79,977 IDs in the union). There are 131,701
symbol/alias query keys, including 8,605 ambiguous keys and 1,484 keys spanning
gene splits. Of the registry genes, 35,483 have no assigned symbol.

The previews contain 47,007 train and 19,581 validation proposals across 6,686
nonempty sampling cells. Their gene/layer portions cover 20,490 distinct train
query IDs and 5,079 validation IDs, with no overlap. These are proposals, not
SFT rows. Every eligible source unit has positive selection probability; rare
cells are deliberately oversampled. `coverage.json` reports both population
and sample distributions, and `sampling_cells.jsonl` gives their cell counts.

Eight regression tests pass. Independent checks verify 1,085 stored source files,
the complete registry's IDs/symbols against the prior source index, preview
allocations/probabilities, and source-unit partition totals. The compiled C++
runtime agrees on 1,097 neighborhood queries spanning all 358 layers. One layer,
`scPEN:brain:cerebellum:artery_capillary_endothelial_cell`, has no valid edges
after header quarantine and remains present as an empty stored layer.
Evidence: `diagnostics/s2_v5_preparation/full_source_verification.json`,
`full_source_runtime_check.json`, and `full_source_tests.log`.

The full `--check` rebuild is byte-identical, including the manifest build ID.
All 63,522 gene/layer proposals also pass independent membership/degree-bin
checks, and the degree cache agrees with the compiled runtime's 1,097 checks.

The root ingestion bug is fixed in `scripts/build_multiplex_store.py`: recognize
the source formats' optional first-record headers rather than ingesting them as
unweighted edges. Headerless weighted/unweighted data keep their behavior, and
a header-only layer stays empty. Four builder tests pass, including two new
regressions (12 relevant tests total with the foundation suite). This does not
rebuild or alter the canonical store. A future clean store rebuild requires new
source pins and an updated quarantine declaration in the foundation config.

## S2.4 full-source integration (2026-11-24)

Config: `config/corpora/s2_v5_s2_4_full_source.json`. It uses the existing family
CLI, which dispatches source-foundation configs to
`runtime/world_model/s2_full_source_corpus.py`; source adapters and the reversible
wire codec are in `runtime/world_model/s2_full_source.py`. Historical pinned
constructors, validators and corpus files stay unchanged.

```bash
USE_TORCH=0 USE_TF=0 USE_FLAX=0 PYTHONDONTWRITEBYTECODE=1 \
TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 \
  /lustre/orion/syb111/world-shared/environments/pytorch-rocm/bin/python \
  scripts/build_world_model_s2_family_candidate.py \
  --config config/corpora/s2_v5_s2_4_full_source.json --workers 12
```

Active artifact (updated 2026-11-29): use
`data/world_model_v4/diagnostics/s2_v5_s2_4_full_source_serialized/`, described
in the serialization repair section below.

Original source-check output: `data/world_model_v4/diagnostics/s2_v5_s2_4_full_source/`, build
`786dab85ff5606ad9360b03bcae6949f461d6da8f047aebfa0fb358e1818657b`.
There are **11,841 fresh train rows and 1,499 fresh validation rows**, covering
all 24 retained types. The longest serialized rows are 6,913 and 6,841 tokens,
respectively. All 13,340 selected proposals passed native replay, independent
visible-prefix/value checks, leak checks and gold generation/training budgets;
none were discarded after selection. Forty-nine distinct relevant tests pass
across the regression and stratification suites.

Two source domains remain explicit rather than exchanging native semantics:

- `full_brain_stored_csr`: all 358 canonical stored layers and 33,242 graph IDs,
  with symmetric float32 edges. Stored TF labels do not establish direction.
- `s2_dataset_review_20261026_v1`: the separately pinned complete original four
  source files, containing 19,033 IDs. This is supplemental native supervision
  for types 9, 10, 11, 19 and 20, which require actual directed arcs. Its graph
  identity, direction metadata and original weights are preserved; it does not
  replace the stored brain TF layer or claim the two snapshots are identical.

Most stored types use the foundation's stratified gene/layer proposals, with a
deterministic eligible companion layer. Types 6 and 23 draw directly from full
registry-outside-graph and full graph gene pools. Native types enumerate the
whole declared source view before sampling. Every query gene is assigned by the
existing split hash before selection, including native IDs outside the stored
graph. Per-type frames, restrictions and selection probabilities are recorded
in `sampling_report.json` and row metadata. Final training draws visit every
nonempty anchor-layer frame before drawing a random bonus; smaller validation
draws sample layers before source units. Conditional inclusion probabilities
account for both stages. First-stage foundation anchor probabilities and
conditional realized-frame probabilities remain separate; do not multiply
them and label the result unconditional semantic-unit inclusion probability.

Complete-task frames explicitly restrict the sum of native list lengths to at
most eight entries; bounded types admit large native neighborhoods and retain
truthful full totals or null totals according to their case. This is a declared
size restriction, not truncated complete supervision. Random row selection has
no token-rejection refill. Type 11's compact reciprocal-prefix frame has only
65 training units (25 distinct genes) and 27 validation units (eight genes);
both frames are included in full, with no wording inflation to a fixed quota.
Other types have 512 training and 64 validation rows each.

The completed training set requests all 358 canonical layers and includes
positive edge evidence from all 357 nonempty layers. Bounded saved-map type 13
uses an absent companion layer to retain its sampled anchor's positive support;
other complete/union and bounded types retain their declared source scopes.
Independent checks verified every recorded conditional frame probability,
358 complete/bounded map queries against the compiled store runtime (including
1,600 returned neighbor rows and their float32 weights), and native maps/lists
against direct scans of the four original TSV source files. See
`s2_4_full_source_verification.json` and `s2_4_full_source_oracle.json` under the
diagnostics directory below.

The all-layer type really queries every registered layer. Listing the complete
inventory repeatedly would exceed the context budget, so the new wire contract
uses pinned catalog references for full coverage and default/exception layer
membership rows. Relevant explicit-layer metadata stays visible before calls.
The codec expands observations and answers back to the full native structure;
round-trip equality and the unchanged native row validator check every row.
`validate_candidate_row` is the new compact-row validation entrypoint. All-layer
scope is never projected to a small graph.

The source compiler now binds its transport dependency to the source-validated
row's actual page size, without mutating pinned code or shared module globals.
Its historical fixture-sized page schedule was insufficient for larger native
lists. Independent prefix checks still verify every call, cursor and terminal
result. Regression tests cover multi-page sizes above the old fixture schedule.

`replay_train.jsonl` preserves all **152** protected source-change examples.
`legacy_validation.jsonl` preserves the prior **1,536** validation rows byte for
byte; the new 1,499-row cohort is additional. New train/validation query pools
are disjoint, and new training subjects also exclude legacy validation subjects.
Protected replay and fresh training have no row-ID collisions.

This remains a family ingredient. Full S2 v5 assembly and mixture/replay checks
are still required. Per the subsequent user instruction below, evaluator changes
are deferred and mandatory for later evaluations. No training or model generation
evaluation has been run, so accuracy improvement is unknown.
Build/test/verification receipts are in `diagnostics/s2_v5_preparation/` with
the `s2_4_full_source_` prefix.

## Remaining v5 work and evaluator freeze (user instruction, 2026-11-24)

**Keep the evaluator constant for v5.** Preserve the existing generation and
scoring implementation, parser, scored fields, promotion threshold, decoding
and tool/context budgets, and the legacy scored validation/test panels. Leave
test questions/answers sealed. The new full-source validation cohort remains
available for offline corpus/source checks; do not silently substitute it for
the current scored panels or change the evaluator to accept its catalog format.
At assembly, check training/replay compatibility with the existing evaluation
contract and retain legacy-format behavior. This instruction does not establish
that the new catalog cohort already works in the current model evaluator.

**MUST FIX before later evaluations:** add verified catalog-format execution and
scoring support, a broader independent full-population validation/holdout cohort,
and coverage of source subjects, wording, representation, evidence sufficiency,
paging and failure states. Retain a bridge to the unchanged legacy benchmark.
The monitoring panel has only one row per type: in v4, its 24 S2.4 rows scored
79.17%, while the full family result was 32.55%. This is evidence that monitoring
did not describe that family reliably; it does not establish a single cause.
These repairs are explicitly deferred from the current v5 comparison.

The remaining corpus priorities follow aggregate v4 diagnoses, without reading
sealed test questions/answers or turning test examples into training data:

1. **S2.7 shared neighbors:** 611 failures, including 426 wrong tool sequences.
   Expand source-backed examples of per-subject direction, sufficient versus
   incomplete evidence, missing collections, paging, retries and empty versus
   unknown intersections. Target the first incorrect decision and regenerate
   the whole continuation from the native runtime.
2. **S2.1 edge queries:** 527 failures, including 307 wrong tool sequences.
   Cover forward/reverse/both/neither native states, reference-order changes,
   representation constraints and when a reverse check is actually required.
3. **S2.8 degree and S2.10 components:** 597 incorrect results after correct
   calls (303 and 294). Add concise, explicit derivations for distinct-neighbor
   unions, threshold application, isolated vertices, component partitions and
   canonical ordering, computed only from available evidence.
4. **S2.9 and S2.11–S2.13:** 755 incorrect results after correct calls in total.
   Strengthen induced-edge filtering, path truth and its claim limits, batch
   membership filtering to requested subjects, and the distinction between
   supported negatives, unestablished claims and positive refutations.

Apply full-source resampling throughout the other families, with declared
populations, degree/topology/size strata, split units, source restrictions and
selection probabilities. Include faithful bounded/paged tasks for large source
neighborhoods under the existing budgets. Keep lookup/copy reasoning short;
expand only computations that the answer actually requires.

Use matched training-only contrasts that change one direction, scope, bound,
evidence state or user continuation request on the same source instance. Keep
contrast/failure exposure below its corresponding ordinary branch, following
the human memo's warning about v2 oversampling. Independently verified
corrections from training-only model failures are a useful later corpus source;
unchecked self-generations and held-out examples are not training targets.

Preserve the successful behavior of S2.3/S2.5/S2.6 (v4: 96.19/98.19/99.12%),
the protected examples, all retained types, and the current 80/15/5 S2/S1/S0
mixture initially. Keep the parent, objective and main training settings fixed
when assessing the corpus intervention. Evaluate gains and regressions separately
using the unchanged evaluation machinery. S2.7 was selected first; its completed
source ingredient is recorded below. S2.1 is the next family.


## Full-source S2.7 ingredient (2026-11-24)

Built and independently checked `config/corpora/s2_v5_s2_7_full_source.json` at
`data/world_model_v4/diagnostics/s2_v5_s2_7_full_source/`, build
`9b2bed0185ea0c056b1cd8b3b7257c1e096e2fe5a0497ca6215a9d087e227eb6`.
Use the existing `scripts/build_world_model_s2_family_candidate.py --config
config/corpora/s2_v5_s2_7_full_source.json --workers 12` with the pinned CPU/tokenizer
environment. No training or inference job was submitted. The implementation is
`runtime/world_model/s2_shared_neighbor_sampling.py` and
`runtime/world_model/s2_shared_neighbor_corpus.py`; no pinned historical constructor,
reasoning module, evaluator or scored panel was edited.

- Fresh training: **14,569 rows**, all 29 types, 241–512 distinct source units per
  type, **13,692 distinct query genes**. Requested all **358 canonical stored
  layers**, with positive training evidence in all **357 nonempty layers**.
- Fresh validation: **1,768 rows**, all 29 types, 1,722 distinct query genes,
  329 requested stored layers and positive evidence in 251. These are offline
  source/corpus checks; they do not replace the frozen scored panels.
- Preserve **4,000 protected training rows** and **1,784 legacy validation rows**
  byte for byte in separate replay/legacy files. New query subjects are disjoint
  across train/validation and between new training and legacy validation.
- Every published trace passes the fixed budgets: maximum training serialization
  8,099 / 7,995 tokens for train/validation, maximum completion 2,838 / 2,568,
  maximum four calls. Excluded 39 training and eight validation proposals, all
  for token limits; no refill or wording duplication to meet quotas.

Stored tasks execute against complete canonical CSR adjacency (33,242 valid
multiplex genes), with the full Ensembl 116 registry supporting membership and
identity sampling. Direction-specific types 15/16/17/18/20/24/29 use the complete
original native directed files and the original four-layer global inventory
(19,033 genes), preserving direction, self-loops and decimal weights. The stored
symmetric float32 representation does not establish original directions. Supply
only task-relevant layer metadata to keep single-layer tasks within budget while
retaining the full parent multiplex membership and complete native layer lists.
Tool arguments and final-answer schemas remain the existing seven-argument
`get_neighbors` and native S2.7 envelope; the scope clarification changes the
training system prompt, which needs declared routing at full assembly.

Sampling is explicit in the config: split canonical query genes before sampling;
use degree-stratified SRS anchors in each layer and conditional SRS partners,
then an anchor-layer-stratified final frame draw. Reports retain stratum sizes,
anchor and partner probabilities, final conditional frame probabilities, partner
failures and token exclusions. Do not multiply these into an unsupported marginal
probability for a deduplicated semantic pair. Ordinary complete-role eligibility
uses 48 native entries per role / 64 per pair; wrong-direction saved lists also
have a 48-entry limit. Same-gene out/in eligibility uses a separate 192-entry
limit, with actual serialization deciding retention. Paging/containment proposals
can include larger complete source neighborhoods when a truthful prefix suffices;
complete tool evidence is never clipped. The resulting sample represents the
explicit task-eligible population; it is not a census of all genes or all pairs.

Matched physical source pairs support missing-evidence, saved-evidence, retry,
terminal-failure and step-versus-standalone contrasts. Per-role directions remain
ordered; identical roles deduplicate acquisition while the same gene in different
directions still requires separate native sets. Type 13 includes all five paging
branches (ordinary pages, saved prefix, overlap, empty page, unknown total).
Types 27/28 distinguish an intersecting lower bound from exact containment.
Long-set reasoning uses explicit membership checks from the smaller visible set
or an empty-set proof when available, preserving the complete source observations.
No future failures, results or acquisition IDs may enter earlier reasoning.

A useful aggregate coverage finding: the old type 15 common-target training rows
had total role sizes **3–8**, while legacy validation had **31–55**. The new
training range is **3–64** with 512 source pairs (old training: 16 pairs).
This motivates sampling by relevant difficulty as well as gene/layer identity;
it does not establish the cause of all model errors. Same-gene training now
contains 241 source units up to 189 total role neighbors; its fresh validation
contains 24 up to 177. Rare held-out frames are retained as genuine smaller
populations, rather than repeated to fill the nominal 64-row quota.

Verification: **127 regression tests** passed. Every published row was checked
through a JSON save/load and the production adapter. Independent source checks
used **766 compiled C++ queries across all 358 stored layers**, 44 additional
stored case/split examples, and 14 native directed case/split examples against
rehashed original files: **831 observations**, with every resolved sampled final
intersection equal to the complete source intersection. Artifact/code/config
hashes, sampling probabilities, protected replay, subject separation and all
12 frozen evaluator-file hashes passed. Receipts:
`diagnostics/s2_v5_preparation/s2_7_full_source_verification.json`,
`s2_7_regression_tests.log`, and `s2_7_full_source_build.log` in the same directory.
These checks establish corpus validity; accuracy improvement is unmeasured.

**Before full v5 assembly:** retain ordinary-case exposure above aggregate
contrast/failure exposure, preserve the 80/15/5 S2/S1/S0 mixture and the existing
training recipe initially, and verify routing for new prompts plus unchanged
legacy replay. Individual-row adapter checks do not establish whole-mixture
compatibility. S2.1 is next under the existing plan. The evaluator freeze and
mandatory later full-population/catalog evaluation repair still apply.

**S2.4 serialization blocker resolved 2026-11-29.** The active artifact and
required assembly inputs are recorded below. Whole-mixture compatibility and
the deferred catalog-evaluator work remain open.

## S2.4 serialization repair (2026-11-29)

The existing config, `config/corpora/s2_v5_s2_4_full_source.json`, now publishes
`data/world_model_v4/diagnostics/s2_v5_s2_4_full_source_serialized/`, build
`31807dce5da584461586742907681c8cc6a35da17fa98a3af3222ad599b205fb`.
The original immutable source-check build remains unchanged.

Recursive key sorting had changed both the row's top-level field order and the
final answer envelope. The writer now preserves native order, validates a JSON
save/load roundtrip through the native source validator and production adapter,
and measures budgets on that saved representation. All **11,841 fresh training**
and **1,499 fresh validation** rows retain exactly the original values, source
units, plans, sampling reports and budget measurements.

The original protected replay and legacy validation inputs also contained sorted
keys. Their original files are preserved byte for byte. For assembly, consume
these separately published trainer copies, listed in `manifest.ordered_legacy_files`:

- **`ordered_replay_train.jsonl`: 152 rows**, maximum 3,906 training tokens.
- **`ordered_legacy_validation.jsonl`: 1,536 rows**, maximum 7,199 training tokens.

The copies restore only the shared contract's row and final-envelope ordering.
Every question, reasoning string, call, observation, answer, metadata value and
row ID equals its original. `replay_train.jsonl` and `legacy_validation.jsonl`
remain source snapshots; use the ordered copies for the trainer. The scored
validation/test panels and evaluator are unchanged. Fresh cohort maxima remain
6,913 / 6,841 tokens; all four trainer exports pass the fixed generation budgets.

**51 regression tests pass.** Independent verification checked all **15,028
trainer-facing rows** through production flattening and tokenization, including
assistant loss masks. Fresh rows additionally pass native source/catalog checks;
all exports have identical values to their original counterparts. Manifest,
config, implementation and artifact hashes pass, original source files are
unchanged, protected replay and legacy source snapshots are byte-identical,
query-subject separation is preserved, and all **12 frozen evaluator hashes**
match. No test bodies were read and no training/inference job was submitted.

Receipts: `diagnostics/s2_v5_preparation/s2_4_full_source_serialization_verification.json`,
`s2_4_full_source_serialization_verification.log`, `s2_4_serialization_tests.log`,
and `s2_4_full_source_serialized_build.log` in the same directory.
The build reused the checked fresh files from the first serialization rebuild;
their hashes and source pins were verified before final publication.

This completes the serialization repair. Full v5 assembly must still declare
prompt/contract routing, select the ordered legacy exports, and check the
ordinary/contrast/failure balance and 80/15/5 S2/S1/S0 mixture. S2.1 remains the
next family under the existing plan; the evaluator freeze still applies.

## Step 2: full-source family ingredients complete (2026-11-30)

The requested eight remaining ingredients, **S2.2, S2.5 and S2.8–S2.13**, are
published and independently verified. Together with S2.1/S2.3/S2.4/S2.6/S2.7,
all **13 family ingredients / 394 retained types** are available: **174,094 fresh
training rows, 22,540 new offline-validation rows and 13,630 protected replay
rows**, before assembly. This completes the requested ingredient pass; full
corpus assembly and training remain next. The evaluator freeze still applies.

### S2.1 prerequisite (completed earlier)

**S2.1 is built and verified.** Config:
`config/corpora/s2_v5_s2_1_full_source.json`; output:
`data/world_model_v4/diagnostics/s2_v5_s2_1_full_source/`; build
`588de7a6bb7422dd928392f54c771b2bdd2a6c220a8937d14f7c5f71c4109ea9`.
Fresh rows: **19,569 train / 2,457 validation**, all 41 retained types. Training
contains positive evidence from all **357 nonempty stored layers**. The 2,848
protected replay and 2,624 legacy validation rows are byte-identical. All 27,498
saved rows pass source/production-adapter checks; stratified representatives
also pass production tokenization. Fresh maxima are 2,773 / 2,765 tokens.

Sampling uses degree-stratified full-population anchors and conditional partner
draws, then layer-stratified row selection. Source units are **unordered endpoint
pairs across all layers/orientations**, assigned by the original S2.1 pair hash;
gene overlap across splits is allowed, pair overlap is not. Complete supplied
neighbor contexts have a declared eight-entry restriction; bounded and direct
edge queries can use larger native neighborhoods. First-stage proposal and
conditional frame probabilities are distinct from deduplicated-pair marginals.
Rare reciprocal/source-context frames retain genuine smaller populations.

The new unversioned `runtime/world_model/s2_edge_corpus.py` uses the frozen
constructor and independent visible-prefix adjudicator. Its source predicate
adapter removes the old incidental lexical-ID ordering requirement for one-way
arrows while preserving direction, memberships, weights, reviewed evidence
branches and faults. For example, type 31 has 290 ascending and 222 descending
reference orders, all with forward-only native truth. Both directions are
checked only when required by the requested predicate. Source metadata lists
two registered layers per task while global membership remains complete.
`runtime/world_model/full_source_views.py` supplies lazy exact CSR edge access.

Verification: **86 tests**, all native source/prefix/budget and serialized-row
gates, compiled-runtime checks over stored layers, direct original-file checks
of native directed observations, and unchanged hashes for all 12 frozen
evaluator files. The compiled runtime prints weights to six significant digits;
exact float32 weights were separately checked against pinned CSR binary files.
Receipts: `diagnostics/s2_v5_preparation/s2_1_full_source_verification.json`,
`s2_1_full_source_build.log`, and `s2_1_tests.log`.

### Eight remaining ingredients

| Family | Types | Fresh train | New validation | Protected replay | Legacy validation | Max train / validation tokens | Independent verification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| S2.2 | 22 | 9,840 | 1,228 | 64 | 1,408 | 8,192 / 8,188 | [Passed](../../diagnostics/s2_v5_preparation/s2_2_full_source_verification.json) |
| S2.5 | 25 | 12,796 | 1,597 | 128 | 1,600 | 6,355 / 6,101 | [Passed](../../diagnostics/s2_v5_preparation/s2_5_full_source_verification.json) |
| S2.8 | 29 | 10,797 | 1,614 | 96 | 1,856 | 8,191 / 8,039 | [Passed](../../diagnostics/s2_v5_preparation/s2_8_full_source_verification.json) |
| S2.9 | 30 | 12,928 | 1,660 | 1,568 | 1,920 | 7,422 / 6,303 | [Passed](../../diagnostics/s2_v5_preparation/s2_9_full_source_verification.json) |
| S2.10 | 34 | 13,425 | 1,799 | 604 | 2,176 | 7,912 / 5,809 | [Passed](../../diagnostics/s2_v5_preparation/s2_10_full_source_verification.json) |
| S2.11 | 36 | 15,297 | 2,066 | 64 | 2,304 | 6,080 / 4,405 | [Passed](../../diagnostics/s2_v5_preparation/s2_11_full_source_verification.json) |
| S2.12 | 36 | 17,068 | 2,216 | 32 | 2,304 | 5,663 / 5,539 | [Passed](../../diagnostics/s2_v5_preparation/s2_12_full_source_verification.json) |
| S2.13 | 38 | 15,120 | 1,902 | 2,698 | 2,432 | 4,520 / 4,524 | [Passed](../../diagnostics/s2_v5_preparation/s2_13_full_source_verification.json) |
| **Total** | **250** | **107,271** | **14,082** | **5,254** | **16,000** | **8,192 / 8,188** | **All eight passed** |

Each config is `config/corpora/s2_v5_s2_N_full_source.json`; its active output is
`data/world_model_v4/diagnostics/s2_v5_s2_N_full_source/`. The manifests pin full
build IDs, implementations, sources, sampling frames, exclusions and budgets.
All published fresh rows pass native source/visible-prefix checks, serialized
production adaptation and the fixed gold budgets. Independent saved-file checks
also verify input/artifact pins, declared split-unit separation, sampling
probabilities, protected replay/legacy bytes, raw CSR truth, compiled-runtime
comparisons and all 12 frozen evaluator hashes. Original native source snapshots
remain distinct from the symmetric float32 stored network. Catalog ranges and
column tables preserve native values, including structural zero-weight edges;
degree/rank populations and shortest paths use complete declared source views.

Git provenance is recorded in
[`family_completion_provenance.json`](../../diagnostics/s2_v5_preparation/family_completion_provenance.json)
and each `s2_N_code_provenance.json` receipt in the same directory. Separate Git
refs retain the exact generation sources and verifier bytes without moving the
active branch or changing the user's index. S2.8 retains its original generation
snapshot; its compatible saved-row validator initialization is separately
pinned. Verification reports retain their original bytes, with Git associations
recorded afterward in the provenance receipts.

Actual visible coverage is recorded in
[`visible_semantic_coverage.json.gz`](../../diagnostics/s2_v5_preparation/visible_semantic_coverage.json.gz)
(627,635 bytes; SHA256
`db8ce8a674c0a9e63eb0500b6250bf9af31d5f78a144c5f39c38a685700be388`).
The generic [`audit_world_model_s2_semantic_coverage.py`](../../scripts/audit_world_model_s2_semantic_coverage.py)
takes explicit candidate configs and output, uses each configured release, and
checks fresh split hashes. It covers these eight ingredients' **500 case/split
groups**, separating public requests/subjects, scopes, directions, evidence,
transport, execution/outcome branches and wording from private proposal
coordinates. For example, S2.9.24 has 508 training coordinates and 955 private
genes but **361 visible literal requests and zero canonical requested subjects**;
S2.10.30 has 512 coordinates and 967 private genes, also **361 requests / zero
subjects**. Both have one initial evidence state and one execution branch.
Unresolved/ambiguous aliases are not converted into subjects; unique current
registry observations can establish aliases and versioned IDs. S2.13's six
family vocabulary cards contribute one row per type per split and **zero source
subjects**; changing their wording does not create new source instances.

Coverage remains conditional on declared eligibility and finite source frames,
not a census of all graph subsets or execution conditions. Rare branches retain
their genuine smaller populations. S2.10.20 has two training units and one
validation unit: complete native SCC searches add a 37-gene training witness
(7,912 tokens) and an eight-gene held-out witness beyond triangle-only proposals.
No source edge or predicate was weakened to fill a quota. S2.5 has positive
membership examples from all 357 nonempty stored layers in both splits; S2.12
queries all 358 layers, while its validation positives cover 356, with the missing
positive layer covered by S2.5 validation. Pair-split families permit endpoint
gene overlap across splits; their declared pair units remain separate. The
coverage report documents exact cardinalities and hashes, conservative identity
rules and explicitly abbreviated state examples. Earlier training-only probes
are historical diagnostics rather than the published ingredient artifacts.

**Next: full assembly.** Consume the active family manifests, preserve protected
examples, select S2.4's `ordered_replay_train.jsonl` and
`ordered_legacy_validation.jsonl`, declare prompt/contract routing, and check the
whole corpus through the trainer/evaluation adapters and fixed budgets. Verify
ordinary exposure exceeds its aggregate contrast/failure exposure and preserve
the initial 80/15/5 S2/S1/S0 mixture and existing parent/objective/training recipe.
Keep scored legacy panels, parser, scoring fields, decoding and budgets frozen;
new full-source validation remains offline corpus evidence. Verified catalog
evaluation plus broader independent full-population holdouts remain the mandatory
later repair described above. No new training or inference job was submitted,
and accuracy improvement remains unmeasured.

## Step 3: v5 corpus assembly complete (2026-11-30)

The corpus is published at `data/world_model_v4/corpora/s2_production_v5_8k/`, build
`61a22348fd63c905358a13a85d28b1fd8e2f4c4f18a4148a6199ac4a55fcc241`. The version selects
[`s2_v5_assembly.json`](../../config/corpora/s2_v5_assembly.json), consumed by the
generic [`assemble_world_model_s2_source_corpus.py`](../../scripts/assemble_world_model_s2_source_corpus.py).
All **394 types** remain in training and fresh offline validation.

| Cohort | Rows |
| --- | ---: |
| Fresh S2 training | 169,250 |
| Protected S2 replay | 13,630 |
| S1 replay | 34,290 |
| S0 replay | 11,430 |
| **All training** | **228,600** |
| Fresh offline validation | 22,540 |
| Separate historical validation bridge | 25,144 |
| Sealed test, copied opaquely | 25,216 |

Training is exactly **80/15/5 S2/S1/S0 by logical row exposure**. Every protected
row is retained byte for byte from its trainer export, including S2.4's ordered
copies. Global held-out split units, source units scoped by full source identity,
and model/row identities are reserved before sampling. The assembly excludes
**116** conflicting fresh training rows and
records every exclusion; original source files are unchanged. Source-unit
separation does not promise edge-disjoint graphs or unseen intermediate genes.

S2 row exposure is **138,362 ordinary / 20,479
contrast / 24,039 failure**. Ordinary rows exceed contrasts and
failures combined in all **56 actual request-form groups**.
Protected forms use their actual metadata rather than fresh-case defaults.
Optional fresh auxiliary draws use capped equal case quotas and seeded sampling
without replacement; minima and exact-mixture alignment preserve retained types.
Saved-pool draw fractions are separate from original source proposal/frame
probabilities. Supervised-token counts are reported separately in the verifier
receipt; the balance policy is explicitly a row-exposure policy.
Ordinary S2 examples also account for **110,270,086 of
145,323,906 supervised S2 tokens (75.9%)**.

All **276,284** non-test saved rows pass
production flattening and complete tokenization with nonempty current-turn
assistant masks and no truncation. Maximum lengths are **8,192
training / 8,188 fresh validation /
8,137 historical bridge**. The independent saved-file
verifier checks source-line bytes, all file/config/code pins, deterministic
selection, protected coverage, reservations, mixture and local quotas. Its
representatives also pass the existing trainer's segment and structured-final
field-mask checks. Assembly/adapter regressions: **80**; independent verifier
regressions: **18**. No test body was decoded. All 12 frozen evaluator hashes,
legacy scored panels, parser, decoding and budget settings remain fixed.

The selected-fresh semantic audit covers all 13 families and **788 type/split
groups**, with **169,250 train / 22,540
validation rows**. It verifies aligned source/token receipts and recomputes
visible requested subjects, scopes, directions, evidence states, execution
branches and wording separately from private proposal coordinates. Source-free
vocabulary cards remain source-free. The original eight-family ingredient
coverage report describes the earlier, larger proposal ingredients; use the
assembled report for selected examples.

Fresh and historical validation remain separate cohorts with native IDs:
**87 shared IDs** and
**0 shared model traces** are
reported, and these cohorts must not be pooled as independent evidence. New
catalog validation is offline teacher-forced evidence; legacy generation alarm
and scored test inputs remain at their unchanged source paths.

Evidence:

- [Corpus manifest](../../data/world_model_v4/corpora/s2_production_v5_8k/manifest.json)
- [Selection and exclusions](../../data/world_model_v4/corpora/s2_production_v5_8k/selection_report.json)
- [Independent verification](../../diagnostics/s2_v5_preparation/assembly_verification.json)
- [Selected semantic coverage](../../diagnostics/s2_v5_preparation/assembled_visible_semantic_coverage.json.gz)
- [Git provenance](../../diagnostics/s2_v5_preparation/assembly_code_provenance.json)

**Next: prepare the existing training hand-off.** The assembly config pins v4 in
`previous_training_recipe`; retain its model, passing S1 parent, objective,
optimizer, batch, one epoch, monitoring and tracking. Existing SFT tokenization
and loss telemetry are verified, but the existing trainer/helper/validator still
need their hardcoded corpus identity checks generalized to the new pinned
manifest. Recompute dataset-derived steps/padding and new implementation pins;
do not create another versioned trainer or launcher. GPU preflight, training and
generation evaluation have not run. Accuracy improvement remains unmeasured.
Catalog generation evaluation and broader independent source/wording/condition
holdouts remain the previously recorded mandatory later repairs.


## Step 4: GPT-OSS S2 v5 training and evaluation workflows submitted (2026-11-30)

The user explicitly requested new GPT-OSS-120B LoRA and full fine-tuning on v5,
including evaluation. Both production workflows were submitted and their live
Slurm resources, exclusions, and afterok dependencies were verified. They are
pending prerequisites; this is not evidence of completed GPU qualification or
model improvement.

Source commit: `1feaf13baf81a4221289fb3d35e84932665a5e59`, retained at
`refs/training-runs/s2_v5_20261130T211304Z`. The active branch/index were preserved.
The canonical common pipeline uses 316 source-file hash pins; the existing native
LoRA submitter retains its established pinned-file launch receipt.

| Arm | Preparation and prerequisite jobs | Production training | Evaluation workflow |
| --- | --- | --- | --- |
| GPT-OSS-120B LoRA r32 | CPU contract 6042414 → cache 6042415 | 6042418, 184 training + 32 monitoring nodes, 12h | adapter hand-off 6042419 → CPU dispatcher 6042420 → 512-node generation validation |
| GPT-OSS-120B full | CPU cache 6042411 → 184-node 8k longest-batch/resume qualification 6042412 | 6042413, 184 nodes, 12h, separate 32-node monitor submitted by controller | controller queues 512-node generation validation only after completed training/selected export and final generation alarm |

Both arms use one epoch over the unchanged v5 build
`61a22348fd63c905358a13a85d28b1fd8e2f4c4f18a4148a6199ac4a55fcc241`
(228,600 rows; 1,243 updates). Native teacher-forced validation uses the 22,540
fresh v5 rows. Generation validation uses the unchanged 25,144-row v4 legacy
bridge, not the fresh catalog validation. The 95% complete structured gate
controls S2 sealed test and S1/S0 retention submission. All 12 frozen evaluator
files remain unchanged; no sealed-test bodies were opened during preparation.
Production W&B uses jail-ai/mentor-sft and the established eight loss plus ten
generation curves. Diagnostic qualification disables W&B and removes diagnostic
checkpoint/export weights after saving its passed verdict and small evidence.

Final native config SHA: `8d03d6413267e8be4b89c7e029af2a9f6ea7970a10f5724ccdbd926aef06c6fc`.
Final evaluation config SHA: `9dbdc0d28bcf9873ff24fdb23320b9a21f05dd4e21ccdcc1f283a7f20c3a769e`.
Final full matrix SHA: `7c7a754e7b7786f18f843821f4e61ed20f27b4247b973cad5a7c01d600caba39`.
All eight queued jobs explicitly exclude frontier00916/frontier04979/frontier05310.
The final launch suite passed 98 tests, with prior source-corpus, frozen alarm,
and native qualification suites also passing. Native bridge tests use the actual
aggregate implementation identity recorded by the trainer.

Authoritative receipts: `launch_reports/s2_v5_20261130T211304Z/submission.json`,
`launch_reports/s2_v5_20261130T211304Z/plan.json`, and
`launch_reports/s2_v5_20261130T211304Z/scheduler_verification.json`.
Compact launch evidence: `diagnostics/s2_v5_preparation/production_launch.json`.
The older `lora_training_handoff.json` is historical and predates the final
submission-wrapper source pins. Never blindly rerun the submission driver;
reconcile these job IDs and receipts before any retry.
