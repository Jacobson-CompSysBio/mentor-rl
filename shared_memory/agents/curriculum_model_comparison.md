# GPT-OSS and Inkling curriculum training (2026-11-23)

The common ZeRO-3 trainer `scripts/train_sft_s0_zero3.py` now supports S0 v4,
S1 v10, and S2 v3 with GPT-OSS-120B or Inkling, attention LoRA r32 or full
fine-tuning. The existing TP/EP production configs and launchers are unchanged.

The user clarified that the GPT-OSS-120B LoRA checkpoints are already trained.
Reuse the existing S0/S1/S2 checkpoints as the comparison baseline; do not
submit duplicate LoRA training or continuation jobs unless explicitly asked
to retrain. The current new-training arms are GPT-OSS full, Inkling LoRA, and
Inkling full. This supersedes the earlier fresh-LoRA-control submissions below.

## Configurations and schedule

Use `config/world_model_s{0,1,2}_model_comparison.json`. Method IDs are
`oss120b-sN-lora-r32`, `oss120b-sN-full`, `inkling-sN-lora-r32`, and
`inkling-sN-full`, replacing N with the stage number. The user subsequently
requested 184 training nodes and allowed global batch 184 to improve throughput.
The mutable next recipe uses expert-intermediate TP8 × DP184 with ZeRO-3 and CPU
optimizer offload within DP groups. This new path requires its own GPU/native
qualification; the earlier pure-DP qualification does not establish its capacity.
Generation alarms use separate allocations and the same training W&B run.
Earlier frozen submissions below retain batch 1024 and their original topology.

At batch 184, S0 uses 3 epochs and 4096 tokens (270 optimizer updates). S1 uses
1 epoch and 4096 tokens (301 updates). S2 uses 1 epoch and 8192 tokens (1,371 updates), with
teacher-forced validation every 200 updates and at epoch end. Full FT LR is
1e-5; LoRA LR is 1e-4. S0/S1 differ from the historical batch-32 optimizer
schedules; S2 retains the historical batch 184. No existing GPT-OSS LoRA
checkpoint is retrained to match the new recipe.

Final partial batches use synchronized dummy forwards with zero gradient
weight and normalize over real examples. No training row is dropped or
overweighted; the final S0/S1/S2 batches contain 8/76/80 real rows, respectively.
Run summaries distinguish
logical row exposure from physical slots. Token caches use indexed mmap reads
instead of deserializing the full corpus independently in every GPU process.

S2 uses the corrected v3-style validation split at
`data/world_model_v4/corpora/s2_production_v3_8k_validation_v3/validation.jsonl`.
It has 25,128 rows; its manifest records 88 excluded rows. The original training
release and sealed test remain unchanged. Both native tokenizers preserve
current-turn reasoning and assistant-only supervision; S2 retains its family
contract routes and 80/15/5 S2/S1/S0 training mixture.

## Preparing and submitting

From the repository root, prepare each stage's train/validation token caches
before production training. Set METHOD_ID to prepare just that model; its
LoRA/full arms share a cache. Omitting it prepares both models sequentially.

```bash
STAGE=s1 METHOD_ID=inkling-s1-full sbatch world_model_comparison_check.slurm
STAGE=s2 METHOD_ID=inkling-s2-full sbatch world_model_comparison_check.slurm
```

The generic helper validates the selected config and parent, then sizes the
allocation. Add `--dry-run` to print the command without submitting. Tiny smoke
renders a bounded panel directly from the pinned corpus and needs no cache or
curriculum parent. It cannot produce promotion-eligible weights.

```bash
bash scripts/submit_world_model_comparison.sh smoke s1 inkling-s1-full --dry-run
PARENT_EXPORT=/absolute/path/to/s0/export-checkpoint-step-000048 \
PARENT_VALIDATION_REPORT=/absolute/path/to/s0/validation_metrics.json \
  bash scripts/submit_world_model_comparison.sh pilot s1 inkling-s1-full --dry-run
```

Use `train` instead of `pilot` after real-size qualification. `PILOT_UPDATES`
defaults to 2. S2 requires the corresponding S1 export, using the same model,
mode, native tokenizer, and adapter configuration. A new stage loads weights
only and creates a fresh optimizer, scheduler, and step counter. Full exports
use native model tensor names, without reapplying the original Inkling weight
conversions. LoRA loads the original base plus the continuing trainable adapter.

For resumption use `RESUME_CHECKPOINT=/path/to/run/checkpoint-step-NNNNNN`
instead of the parent arguments. The run directory, corpus, code, matrix,
world size, and device mode must match. `EXPORT_ONLY=1` restores and exports a
retained checkpoint. `EXPORT_DIR` selects a new immutable destination if a
pilot already produced an export at the default path. A selected earlier best
checkpoint can be promoted after its run completes: export-only includes the
verified final run summary as completion evidence.

## Validation evidence and remaining production work

Training loss is not a structured promotion gate. S1/S2 production requires a
passing parent validation report already bound to the SHA256 of its immutable
`comparison_export.json`. The report must identify split `validation`, stage,
method, run, evaluator contract/manifest, positive row count, and passed
structured-answer checks. `scripts/world_model_comparison_handoff.py` documents
and validates the report; its CLI can pin an already matching report, never
assign old scores to new weights. Every exported file is hash-verified.

The comparison inference/evaluation modules now consume these export identities
for both models. `world_model_comparison_tp.py` keeps weights resident by sharding
expert intermediate dimensions and summing partial outputs; attention and its
LoRA adapters remain replicated. `world_model_comparison_eval.py` renders native
prompts and translates native Inkling turns into the existing strict S0/S1/S2
state machines/scorers. Malformed output is scored as failure, not repaired.
`run_world_model_comparison_eval.py` resumes immutable, disjoint prediction shards
and requires complete panel coverage for production scoring.

Initial requested GPU smoke results are in
`diagnostics/s0_model_comparison/gpu_smoke.json`; submissions and the Inkling
padding/EOS fix are recorded in `gpu_smoke_submissions.json`. Inkling has no
tokenizer padding/EOS token; the trainer uses the existing model-config EOS
ID 200006 without adding vocabulary entries. These initial GPU jobs used a
frozen source snapshot.

Integrated curriculum GPU smoke also passed for GPT-OSS full (5976957),
Inkling LoRA (5976958), and Inkling full (5976959). Each ran S0, loaded its
export into S1, resumed S1 with exactly preserved validation loss, then loaded
S1 into S2. All nine final stage exports/checkpoints and their file hashes
passed verification. The seven-row training panels used eight physical slots,
with one zero-weight padded slot. These runs exercised the earlier frozen
implementation, before the production fixes below. Results are in
`diagnostics/s0_model_comparison/curriculum_gpu_smoke.json`; the full submission
and snapshot-packaging retry history is in `curriculum_gpu_smoke_submissions.json`.
The focused CPU suite passed 33 tests, with a further four-test rerun confirming
coverage of every S1/S2 family after strengthening the corpus sampling test.

## Production comparison preparation (2026-11-23)

The requested new training covers S0 v4, S1 v10, and S2 v3 for GPT-OSS full,
Inkling LoRA r32, and Inkling full. The GPT-OSS LoRA baseline uses existing
trained checkpoints. Earlier fresh-control submissions are superseded by the
user's correction. Record the existing LoRA checkpoints' different batch
schedules when comparing results; do not retrain the baseline to match them.

The Inkling template only prints tool content when it is a string. The native
tokenizer wrapper now serializes dictionary/list tool observations into compact
ordered JSON. Both supervision validators require full tool observations inside
unsupervised spans. Rebuilt cache identities supersede earlier Inkling caches;
the shared wrapper hash also changes GPT cache locations, without changing GPT
rendering. No canonical corpus or sealed test was rewritten.

Production validation panels contain 4,096 S0, 6,875 S1, and 25,128 corrected S2
examples. Sealed current-stage and retention tests open only after the selected
checkpoint passes its own validation gate. A failed gate stops that arm's next
curriculum stage. Diagnostic/tiny/incomplete evaluations cannot pass promotion.

`world_model_comparison_pipeline.py` and its `.slurm` launcher freeze source,
run validation-selected checkpoint export/evaluation, and schedule adjacent
stage training with its bound parent report. Model caches and qualification
jobs are explicit scheduler dependencies. Evaluation shards resume without
regenerating completed predictions. A continuation that generates no new rows
stops for inspection rather than consuming repeated allocations.

Frontier's current submission limits depend on node count: 8/16/32-node jobs
allow two hours, and 128-node jobs allow six hours. The trainer's `--run-seconds`
stops at an optimizer boundary, saves a resumable state, and skips extra
validation caused only by a walltime stop. Epoch/scheduled validation boundaries
remain fixed; resumed chunks skip repeated initial validation. The pipeline
reserves time for saving/exporting and resubmits unfinished training.

Sequential read-ahead of the current/next checkpoint shard avoids slow Lustre
mmap page faults without modifying weights or retaining model-sized Python
buffers. A read-only pilot experiment warmed a 19.79GB Inkling shard in 9.4s
(about 2GiB/s). Earlier cold mmap loading ran at roughly 100–200MiB/s. Pilot
read-ahead assists are logged under `diagnostics/model_comparison_production/`.

CPU qualification: 32 trainer/handoff/launcher/pipeline tests, 10 native eval
tests, and five inference tests passed. Inference includes eight numerical
cases across both architectures, full/LoRA, and partition/stream loaders,
exact adapter values, native cached generation parity, and real two-rank RPC.
Full-size pilot/job status is recorded in `operations.json`; production plan
and submission receipts are recorded alongside it once queued.

Production chains were submitted at 2026-11-23 18:10 UTC (13:10 Eastern).
The following are historical entry IDs. All four have been superseded; the
current alarm-enabled entries are listed in the final section below:

| Arm | Initial S0 production job | Full-size inference prerequisite |
| --- | --- | --- |
| GPT-OSS LoRA r32, matched control | 5977475 | 5977447 |
| GPT-OSS full | 5977476 | 5977446 |
| Inkling LoRA r32 | 5977477 | 5977448 |
| Inkling full | 5977478 | 5977449 |

These original entry jobs used the subsequent train/validation/test/retention
and adjacent-stage submission policy; S1/S2 were not independently queued before
their parents passed. The original 12-run plan remains preserved at
`diagnostics/model_comparison_production/production_plan.json` and
`production_submissions.json`; future job receipts are written under the plan's
`output_root/submissions`. The production snapshot is
`../mentor-rl-model-comparison-production-ready-20261123T180921Z`. Its training,
tokenization, and inference code matches qualification snapshot
`../mentor-rl-model-comparison-final-20261123T180258Z`; only the launcher's completed
cache dependency handling and its tests changed. Completed cache jobs age out
of Slurm's dependency records, so completed caches are validated directly;
unfinished caches retain explicit job dependencies. Full cache data hashes are
always verified before training model construction.

GPU qualification 5977445 passed all eight BF16 resident-inference equivalence
cases and both budget-stop/resume training cases (GPT full and Inkling LoRA).
The resumptions preserved run/code identity and learning-rate progression,
performed initial validation only once, and consumed seven real rows in eight
physical slots with one zero-weight padding row. Complete proof is in
`diagnostics/model_comparison_production/gpu_qualification/job-5977445/qualification.json`.
Both GPT full-size pilots and export-bound inference diagnostics subsequently
passed. Inkling's replacement full-size qualification is still in progress;
the current production dependencies are recorded below.

## Inkling MIOpen cache repair (2026-11-23)

Inkling LoRA pilot 5977162 failed at 13:23:30 Eastern before its first training
metric/checkpoint. MIOpen reported a malformed shared home-directory user DB,
then two ranks aborted while renaming the same `.ufdb.txt.temp` file. Slurm
killed the remaining training step (batch exit 143). This was unrelated to the
read-ahead helper, which had exited normally 69 seconds earlier.

`scripts/world_model_comparison_runtime.py` now assigns both
`MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` beneath node-local
`/mnt/bb/<user>/mentor-comparison/job-<id>/step-<id>/rank-<global-rank>/` before
GPU imports. The exec wrapper covers pilot, production, and inference launches;
direct training/backend loaders also configure it. HOME is preserved. Runtime
paths are metadata, not checkpoint identity, so a continuation in another
allocation remains valid. The helper source hash is part of training identity.

The full Inkling pilot 5977163 still had no checkpoint and used the same shared
cache configuration, so it was cancelled and replaced as well. Both old
Inkling diagnostics and production entries were cancelled. GPT jobs were
preserved at that repair step; both GPT production entries were later cancelled
for the alarm-enabled rerun. Original plans remain unchanged.

| Arm | Replacement pilot | Inference diagnostic | Production entry |
| --- | --- | --- | --- |
| Inkling LoRA r32 | 5977806 | 5977807 | 5977812 |
| Inkling full | 5977808 | 5977809 | 5977813 |

Both branches depended on repair qualification 5977805: eight concurrent GPU
ranks run native 6,144-channel convolution forward/backward at six sequence
lengths, verify actual isolated cache files, then exercise tiny Inkling LoRA
training. CPU/runtime/launcher checks passed (20 tests). GPU qualification
5977805 subsequently completed successfully: all eight ranks wrote two isolated
database files and one kernel-cache file, including odd lengths 257/513, and the
two-rank tiny Inkling LoRA run completed two updates.

The immutable repaired Inkling plan and all replacement receipts are under
`diagnostics/model_comparison_production/miopen_repair/`. The production source
snapshot is `../mentor-rl-model-comparison-miopen-repair-20261123T182920Z`.
Those repair production entries 5977812/5977813 were later cancelled for the
alarm-enabled rerun. Their pilot/inference qualification branches remain active.
Historical submission receipts and plans are preserved.

## Alarm-enabled rerun before Inkling memory repair (2026-11-23, 19:24 UTC)

At this submission, all four arms used the single frozen source snapshot
`../mentor-rl-model-comparison-alarms-20261123T191412Z` and the immutable plan
`diagnostics/model_comparison_production/alarm_rerun/proxy_repair/production_plan.json`.
The fresh shared output root is
`data/world_model_v4/checkpoints/model_comparison_alarms/20261123T191412Z`.
The main `production_submissions.json` is the current index; the complete former
indexes are preserved at `alarm_rerun/previous_production_submissions.json` and
`alarm_rerun/proxy_repair/previous_production_submissions.json`. Current receipts
are in `alarm_rerun/proxy_repair/production_submissions.json`; the first alarm
attempt's plan and receipts remain in `alarm_rerun/`.

| Arm | Current S0 entry | Train + alarm nodes | Walltime | State / remaining prerequisite |
| --- | --- | --- | --- | --- |
| GPT-OSS LoRA r32 | 5978272 | 8 + 8 = 16 | 2 hours | RUNNING |
| GPT-OSS full | 5978273 | 16 + 8 = 24 | 2 hours | RUNNING |
| Inkling LoRA r32 | 5978274 | 32 + 64 = 96 | 6 hours | PENDING / 5977807 |
| Inkling full | 5978275 | 128 + 64 = 192 | 12 hours | PENDING / 5977809 |

These are four curriculum entry jobs covering 12 requested stage/arm runs.
Later stages are submitted only after their adjacent parent passes structured
validation. Inkling inference prerequisites 5977807/5977809 already depend on
pilots 5977806/5977808. Replacement GPU alarm qualification 5978270 completed
successfully with exit 0:0 in 7m14s. Scheduler accounting at 19:24:25 UTC showed
both GPT production jobs running since 19:22:58 UTC with no dependencies left.
Inkling production remains held on its full-size inference diagnostics: LoRA
pilot 5977806 was running at 39m53s; full pilot 5977808 was pending priority.
At 19:25 UTC, the LoRA pilot was loading native shard 96/108 without reported
errors and had not yet written a training summary.

Generation alarm snapshots are requested every 16 S0, 18 S1, and 32 S2 optimizer
updates, plus the mandatory final checkpoint. There is no step-zero export.
Fixed validation-only panels contain 56 S0, 65 S1, and 393 S2 questions; sealed
tests are never read for alarms. Eight independent one-node GPT replicas or four
16-node Inkling replicas run beside training. Unstarted intermediate requests
may be coalesced if generation falls behind; partial work resumes, immutable
exports are retained, and the final alarm must drain before checkpoint selection
and stage evaluation. Drain allocations use 8 GPT or 64 Inkling nodes for two
hours. Post-stage evaluation remains 64 GPT or 16 Inkling replicas.

The trainer and alarm publisher use the same shared W&B run, with a hidden
`trainer_step` axis so delayed alarm records retain their checkpoint steps.
Exactly ten custom metrics are defined:

- `train/assistant_loss`, `validation/assistant_loss`, `train/learning_rate`
- `alarm/structured_accuracy`, `alarm/worst_family_accuracy`
- `alarm/valid_trajectory_rate`, `alarm/tool_correctness_rate`
- `alarm/mean_generated_tokens`, `alarm/budget_failure_rate`
- `alarm/regression_warning`

Other timing, family summaries, and per-question regression details remain in
local JSON. Regression warnings are diagnostic and do not replace promotion
gates. The finalizer marks the shared W&B run complete only after the final alarm
is published. W&B service tokens are stripped between Slurm allocations and
steps so workers create node-local services.

The affected CPU suite passed 50 tests; inference reload/deadline checks passed
four single-process and two distributed tests. A live online W&B qualification
verified all ten metric names, one shared run, delayed alarm steps 1/2 after
training steps 3/4, and remote finalization. Receipts are
`alarm_rerun/cpu_qualification.json` and
`alarm_rerun/wandb_shared_run_qualification.json`. GPU qualification 5978270
passed eight numerical cases and four resident reload/deadline checks, then
both GPT and Inkling full tiny trainers completed six updates with canonical
two-question generation alarms. Each model's training and alarm metrics appeared
in the same W&B run with exactly ten metric names, and both API run states were
`finished`. The receipt is
`alarm_rerun/gpu_qualification/job-5978270/qualification.json`, SHA256
`902561c66e6e6787d8c9dc8b3434c46442f8a5aabbc6a249e0e4a10a4dc8d032`.
This proves the integrated diagnostic path; it is not curriculum promotion
evidence. GPT full-size export-bound diagnostics, earlier TP/resume
qualification, and the MIOpen repair proof are recorded in the new plan.
S0/S1 native token caches are complete. At 19:24:25 UTC, S2 cache jobs
5977159/5977160 were running with all 252,160 training rows tokenized; validation
progress was 22,528/25,128 GPT rows and 20,480/25,128 Inkling rows. They remain
explicit dependencies until their manifests are published and verified.

The first alarm qualification 5978146 exposed a compute-node networking issue:
W&B Go-core initialization could not connect because outbound HTTP(S) proxy
variables were absent. It and dependent production entries 5978150–5978153 were
cancelled; no production weights from that attempt are reused. Both `.slurm`
launchers now set matching lower/uppercase HTTP(S) proxy variables, defaulting to
`http://proxy.ccs.ornl.gov:3128`, plus loopback exemptions in `NO_PROXY/no_proxy`.
A real compute-node W&B shared-run initialization, log, and finish passed in
4.28 seconds; proof is `alarm_rerun/wandb_compute_proxy_probe.json`. The repaired
snapshot changes only these launch environments and packaging metadata; all
training, inference, controller, worker, config, and test sources are identical.
The replacement full integration job 5978270 subsequently passed, releasing
the GPT production entries and clearing the common dependency for Inkling.

## Inkling memory repair and cleanup (2026-11-23)

Inkling LoRA pilot 5977806 failed during initial validation, before its first
optimizer update. DeepSpeed's coalesced fetch concatenated an additional 18 GiB
expert tensor while the 27 GiB expert block was already resident. The traceback
is in `logs/inkling-s0-lora-r32_pilot_miopen_fixed-5977806.err` at the allocation
in `partition_parameters.py:761`; this was a HIP OOM, not a MIOpen or W&B error.
No checkpoint from this pilot is reused.

At 19:44 UTC, obsolete pending jobs 5977807, 5977808, 5977809, 5978274, and
5978275 were canceled. GPT production entries 5978272 and 5978273 were preserved
with their immutable source and plan. The cleanup record is
`diagnostics/model_comparison_production/inkling_memory_repair/operations.json`.
The preceding table's Inkling IDs are therefore historical, not active entries.

The repaired Inkling recipe applies to LoRA and full training in S0, S1, and S2:
CPU parameter offload, supported single-buffer all-reduce fetching, a per-fetch
padding guard, bounded FP32 softmax buffers, and lossless CPU offload of
checkpoint inputs and floating attention saves. Integer attention views and expert weights are excluded from
activation offload. The padding guard clears unused partition tails every time,
including after optimizer updates or checkpoint restoration, because DeepSpeed
0.18's unpadded coalesced offsets otherwise permit padding to corrupt subsequent
small parameters. Native model math, trainable selections, learning rates,
global batch, corpora, stage gates, and the ten shared-run W&B metrics remain
unchanged. Both modes use bounded expert backward: frozen native linear weight
views otherwise retain a previous 27 GiB gather while ZeRO fetches another copy.
The bounded function saves actual Parameters, whose storage follows ZeRO's
partition/regather lifecycle, preserving PyTorch's in-place version checks.

Final frozen-source CPU checks passed 60 tests, covering trainer/handoff/tracking,
attention parity and layout preservation, expert math/storage/sharding, fetch
padding, runtime configuration, and distributed inference/reload. Three
DeepSpeed import checks initially lacked `ROCM_HOME` in the login shell; those
three passed when rerun with the Slurm launchers' explicit ROCm environment.
The receipt is `inkling_memory_repair/cpu_qualification.json` under diagnostics.
The first two-node GPU qualification 5978779 was submitted from the immutable snapshot
`../mentor-rl-model-comparison-inkling-memory-20261123T200236Z` (identity SHA256
`9b8461e11d0e56ccd8a8829cbfd1865e24e081d95afac1149ab8f37f6c6c4866`).
Its poisoned-padding test passed, but initial native 8K attention exhausted
memory in a 16 GiB FP32 softmax allocation. Separate expert diagnostic 5978811
passed initial validation, then exposed the frozen-weight-view lifetime issue
on backward; full mode was not reached. Both attempts are terminal and retained
as failure evidence, with no dependent large jobs.

After fixing these peaks, six-phase qualification 5978859 ran from
`../mentor-rl-model-comparison-inkling-memory-20261123T201652Z`, identity SHA256
`c2c43a2bc23c589ffab4dfa0a33f26d725a6280b28ef6f5349d09c88f99c9922`.
Padding and eight-rank tensor-parallel reload passed. Its strict short attention
gradient comparison found a maximum difference of 5.96e-8 because contiguous
host copies changed transposed operand layouts. Diagnostic 5978926 isolated the
cause; preserving dense strides with `empty_like(..., preserve_format)` restored
bit-exact outputs and all gradients for both attention types. No tolerance was
relaxed. Native 8K attention job 5978971 then passed both forward and backward
with 8 GiB ballast, peaking at 49.18 GiB global / 41.48 GiB sliding allocation.
Host saves were released after backward.

Corrected native expert LoRA passed all 16 ranks in job 5978917, with two real
CPUAdam updates, 8K tokens and 4 GiB ballast; peak allocation was 32.26 GiB.
Full training exposed allocator fragmentation: splitting cached 18/27 GiB
blocks for small tensors stranded over 22 GiB. The Inkling-only runtime now
sets `max_split_size_mb:256` before importing torch, records it locally, and
checks the actual allocator setting. GPT settings are preserved. Job 5978972
cleared fragmentation and completed a full backward, then exceeded capacity on
the synthetic 16-rank FP32 accumulation temporary. This temporary is per-shard:
2.25 GiB at 16 ranks versus 36 MiB for production's 1,024 ranks. Production full
training also uses accumulation 1, while the conservative probe uses 2.

Full expert job 5978994 passed all 32 ranks with unchanged 27 GiB weights plus
27 GiB gradients, 8K tokens, 4 GiB ballast, and two updates with accumulation 2.
Its local FP32 gate partition was 1.125 GiB; peak allocation was 61.57 GiB,
with zero OOMs and the qualified allocator setting on every rank. No production
batch size, topology, or precision was changed for this qualification.

Final integrated qualification 5979010 completed with exit `0:0` in 18m08s at
16:01:01 EST on November 23. It used four nodes and the immutable source
`../mentor-rl-model-comparison-inkling-memory-20261123T204147Z`, identity SHA256
`aeab9e16a427bc100b8f6acf0d44ba8bd3c12db56698ee90147bf7ac526f9fad`.
All six independent checks passed: padding, eight-rank TP/reload, native 8K
attention, 16-rank LoRA experts, 32-rank full experts, and actual tiny trainer
resume/export/shared alarms. The aggregate receipt is
`inkling_memory_repair/gpu_qualification/job-5979010/qualification.json`
under diagnostics, SHA256
`1960e70ca9b3bd9143b4ff22606bafd0af9528927be7c489a5721ceffb225459`.
Both tiny modes resumed from step 1 through step 6 with exact checkpoint/export
tensor bytes. LoRA frozen base fragments stayed unchanged. Online W&B verified
the full trainer's shared run had exactly ten metrics, all six training steps,
the final generation alarm, and finished state. Complete-model pilots and
export-bound inference remain necessary before production can start. Cached
generation already uses 512-token prefill chunks and retains its native
attention path.

The user clarified that longer pilots may use Frontier's extended queue.
Scheduler test-only checks accepted a single 32-node, four-hour LoRA pilot in
`extended`; however, its tentative start was November 26 versus November 24
for two linked two-hour `batch` allocations. The user explicitly selected the
two batch allocations for the earlier start. The second allocation resumes
the initial pilot's step-1 checkpoint through step 2, retaining its output and
run identity. Inference depends on the second allocation. Extended also caps
requests at 64 nodes, so the 128-node, six-hour full pilot stays in `batch`.
Start estimates are tentative scheduler forecasts, not guarantees.

Both S2 cache jobs 5977159 and 5977160 completed successfully. Atomic manifests
contain 252,160 training rows and 25,128 corrected-v3 validation rows for each
tokenizer. Maximum validation lengths are 7,919 GPT tokens and 7,687 Inkling
tokens, within the configured 8,192 limit. Sealed test data was not used.

The replacement jobs are submitted from the qualified immutable source:

| Model | Pilot | Pilot continuation | Export-bound inference | S0 production entry |
| --- | --- | --- | --- | --- |
| Inkling LoRA | 5979123 | 5979124 | 5979125 | 5979143 |
| Inkling full | 5979126 | — | 5979127 | 5979144 |

Each arrow in the LoRA chain `5979123 → 5979124 → 5979125 → 5979143`
and full chain `5979126 → 5979127 → 5979144` is an explicit `afterok`
dependency. LoRA's continuation keeps artifacts under `pilot-5979123` and
resumes the same optimizer/run identity. Both inference jobs request 16 nodes
for two hours. The production entries request 96 nodes/six hours for LoRA
(32 training plus 64 alarm nodes) and 192 nodes/twelve hours for full
(128 training plus 64 alarm nodes). At the 21:06 UTC check, initial pilots
were pending Priority and all remaining replacements were pending Dependency;
no dependency was failed. Complete-model pilot and inference results are still
pending, so the layer/tiny qualification is not evidence of completed native
production training.

The separate Inkling plan is
`diagnostics/model_comparison_production/inkling_memory_repair/production_plan.json`,
SHA256 `a9c9901ca2ff306df56743e9e6436e0fad36bd30765ab28c278ef74ae9385693`.
Its fresh output root is
`data/world_model_v4/checkpoints/model_comparison_inkling_memory/20261123T204147Z`.
It requests both modes across S0, S1, and S2. Adjacent validation gates control
stage progression; alarms use the same training W&B run with three training
and seven alarm metrics, cadence 16/18/32 updates for S0/S1/S2, and mandatory
final alarms. Do not modify this plan or frozen source after submission.

GPT originals 5978272 and 5978273 completed successfully with exit `0:0`,
after saving step-14 and step-5 checkpoints for their normal time-budget
continuations. At 21:06 UTC, continuation 5979045 (LoRA) was running and
5979060 (full) was pending Priority. Their original plan, source, output roots,
and continuation chain were preserved. The combined current submission index is
`diagnostics/model_comparison_production/production_submissions.json`; cleanup
and replacement evidence is in `inkling_memory_repair/operations.json`.

## Existing GPT-OSS LoRA baseline (user correction, 2026-11-23)

The user explicitly confirmed that the GPT-OSS-120B LoRA checkpoints have
already been trained and should be reused. `AGENTS.md` now records this rule.
Do not restart the duplicate GPT-OSS LoRA comparison arm or its continuations.
This correction supersedes the earlier instruction to preserve its live chain.

At the cleanup check, no GPT-OSS LoRA retraining or descendant job was active.
Continuation 5979045 had already failed with exit `1:0` at 16:16:09 EST after
`FloatingPointError('Nonfinite training loss')`; this was not a normal completion
or a cancellation. Its saved step-14 and step-16 checkpoints are preserved, but
have not been selected as the existing comparison baseline. No retry is needed.
GPT-OSS full 5979060 and all seven Inkling replacement jobs remain in place.
The combined production index records the LoRA policy as
`reuse_existing_checkpoints`, separate from the three new-training arms.

## Stratified loss for future submissions (2026-11-23)

The user requires the existing S1/S2 loss breakdown for future training across
stages, models, and fine-tuning modes. `AGENTS.md` records the requirement.
The mutable common trainer now always collects the five existing token segments:
reasoning, tool calls, structured final answers, free text in final answers,
and chat formatting. Total assistant loss and checkpoint selection retain the
same equal-example objective. Segment NLLs pool detached loss sums and token
counts across real rows and data-parallel ranks; synchronization-only padding
rows do not count. Empty segment means are null locally and omitted from W&B.
Teacher-forced token accuracy remains distinct from generated answer accuracy.

The user subsequently confirmed that S2 v3 is the tracking standard: eighteen
published metrics replace the earlier ten-metric total limit. Future comparison
runs use `mentor-rl-comparison-s2v3-eighteen-metrics-v3`:

- `train/loss`, `eval/loss`
- `train/nll/reasoning`, `eval/nll/reasoning`
- `train/nll/tool_call`, `eval/nll/tool_call`
- `train/nll/structured_final`, `eval/nll/structured_final`
- `generation/structured_accuracy`, `generation/structured_accuracy_se`
- `generation/protected_structured_accuracy`, `generation/revised_structured_accuracy`
- `generation/exact_tool_calls`, `generation/missing_call_rows`
- `generation/wrong_result_rows`, `generation/format_error_rows`
- `generation/length_limit_rows`, `generation/alert_count`

Training and generation share one W&B run. The hidden axes match S2 v3:
`global_step` for training/validation, `generation_global_step` for evaluated
snapshots. The S2 generation values and regression alerts use the canonical
S2 v3 definitions, including original hash-pinned protected/editable cohorts.
S0/S1 omit the two inapplicable cohort measurements. Existing validation panels
and stage-specific alarm cadences remain unchanged. All seven earlier local
alarm aggregates are retained for diagnostics and checkpoint-regression logic.
Learning rate and the five-way token counts/accuracies remain local. The legacy
S0 launcher enables segment telemetry by default; legacy S1/S2 already did so.

`scripts/world_model_comparison_loss_segments.py` preserves GPT-OSS's existing
annotation semantics and adds strict native Inkling annotation. Training token
IDs and completion masks remain unchanged. The native annotation schema is
`mentor-rl-native-loss-segments-v1`; new v2 cache identities pin the annotation
helper and data adapter for every stage, including S0. Prepare new caches from
the new source before submitting jobs; never overwrite old caches or silently
reuse unannotated rows. New run identities pin these semantics and reject
incompatible resumes.

The user explicitly requested resubmission of currently queued jobs with this
tracking standard. Running jobs retain immutable code. In particular, running
Inkling LoRA pilot 5979123 needs its original-source diagnostic continuation
5979124 and inference 5979125; these establish native-model qualification,
while its replacement production job receives new tracking. GPT full 5979060
was already running and is preserved. No GPT-OSS LoRA retraining is authorized.
The replacement plan and operational evidence belong under
`diagnostics/model_comparison_production/stratified_tracking_rerun`.

The earlier ten-metric implementation passed 83 CPU tests. The eighteen-metric
revision additionally verifies S2 v3 score/alert parity and distinct W&B axes.
Fresh CPU cache preparation and a GPU checkpoint/resume/export/shared-W&B
qualification are prerequisites for the replacement production jobs.

The queued replacements were submitted on November 23 and their scheduler
dependencies verified at approximately 16:57 EST:

| Purpose | Job | Dependencies |
| --- | --- | --- |
| Six annotated train/validation caches | 5979587 | none |
| GPU resume/export and S2 v3 shared-W&B qualification | 5979596 | none |
| Inkling full two-update pilot | 5979602 | 5979587, 5979596 |
| Inkling full export-bound inference | 5979603 | 5979602 |
| Inkling LoRA production entry | 5979607 | 5979125, 5979596, 5979587 |
| Inkling full production entry | 5979609 | 5979603, 5979596, 5979587 |

All dependency edges are `afterok`. Obsolete pending jobs 5979126, 5979127,
5979143, and 5979144 were canceled with a pending-only filter and verified
`CANCELLED 0:0`. Running GPT full 5979060 and the original LoRA diagnostic
chain 5979123 → 5979124 → 5979125 were preserved. At the verification check,
cache preparation and GPU qualification were running, with all four replacement
pilot/inference/production jobs pending their prerequisites.

The immutable training snapshot is
`../mentor-rl-model-comparison-s2v3-training-20261123T215432Z`, identity SHA256
`9ad708b1760a317c4c019a9a1a245989d07f75f43b06d3551dccc3eb88de2a59`.
The plan is `stratified_tracking_rerun/production_plan.json` under comparison
diagnostics, SHA256
`1f1a3b0e81ede26cca536539dac60ded0968525976bf30dc27fb3f1a3ca84968`.
Its fresh output root is
`data/world_model_v4/checkpoints/model_comparison_s2v3_tracking/20261123T215432Z`.
The separate cache snapshot `../mentor-rl-model-comparison-s2v3-cache-20261123T215345Z`
has identity SHA256
`52853d91f530234394e8699f8f926ee9ec48f1456fadc54bc0f7cd86dd219f32`;
all six cache identities match the training snapshot exactly.

Cache preparation uses one node with twelve CPUs, four workers per S2 model,
and one worker for each S0/S1 model. Bounded ordered work preserves byte-identical
JSONL, offsets, and manifests compared with serial preparation; worker failure
does not publish a manifest. Tests and a 786-row/393-type S2 benchmark showed
3.46–3.77× speedup, approximately 39–40 minutes per model before I/O. No old
cache or checkpoint is overwritten. The original native memory/inference
helpers are byte-identical to the preserved LoRA pilot; AST review of the
common helper found only cache identity/preparation, collation, and detached
loss reporting changed.

Operational evidence and all new IDs are in
`diagnostics/model_comparison_production/stratified_tracking_rerun/submissions.json`
and `operations.json`. The combined index lists GPT full and the two new Inkling
production entries; GPT LoRA remains an existing-checkpoint baseline.

GPU qualification 5979596 completed successfully (`0:0`, 11m09s) at 17:06 EST.
Its aggregate receipt is
`stratified_tracking_rerun/gpu_qualification/job-5979596/qualification.json`,
SHA256 `41ec780b3975a163d65fd3197ace89798f07eeeeb2e8406fea173b0377518e94`.
Both native tiny Inkling modes completed six updates with five resumed updates,
exact checkpoint/export bytes, and unchanged frozen LoRA base fragments. The
real full-mode shared W&B run finished with all six training steps and generation
snapshots 1 and 6. Its S0 panel reported sixteen applicable curves and correctly
omitted only the two S2 cohort accuracies. A separately labeled synthetic API
diagnostic proved all eighteen exact metric names, finished shared-run state,
and late generation steps 1/2 after training steps 3/4 on the separate axes.
At this check, cache job 5979587 was still running; complete-model pilots and
export-bound inference remain prerequisites. The immutable submission receipt
retains its submission-time status; mutable operations and the combined index
record subsequent qualification completion.

## 184-node batch migration (2026-11-23, in progress)

The user requested 184 training nodes for each new-training arm, first asked to
match historical S0 batch 32, then explicitly allowed batch 184 for three S0
epochs. S1/S2 keep their existing one-epoch schedules. The new batch-184 recipe
therefore has 270/301/1,371 optimizer updates for S0/S1/S2. Historical S0 batch
32 had 1,536 updates; the user's earlier reference to 100 steps was not an
identified complete-run cap.

GPT full job 5979060 completed cleanly at cumulative step 10 (five updates in
that allocation), with `stopped_for_walltime=true` and `completed_training=false`.
Its automatic continuation 5979933 belongs to the old batch-1024 recipe and was
held for replacement. Repaired Inkling LoRA pilot 5979123 completed `0:0` after
one native update, loss 1.1525677940808237; its original-source resume/inference
5979124/5979125 remain protected. These facts do not qualify the new TP recipe.

The new path shards expert/dense intermediate dimensions across TP8, keeps
attention replicated, and uses DP184 ZeRO-3 groups. It preserves the real-example
objective, DP-only telemetry pooling, GPT expert-bias ownership, Inkling scale
gradients, native export layouts, and the exact eighteen-metric W&B standard.
Generation alarms run in separate allocations and use the original training
run ID; their update cadences become 90/101/179 to preserve approximately the
same example spacing as the old batch-1024 cadences 16/18/32.

Live `sbatch --test-only` verified that batch accepts 184 nodes for 4, 6, and 12
hours. Extended rejects 184 nodes because its per-job maximum is 64. New
production requests conservatively use 12 hours in batch and do not
automatically restart training; resumable checkpoints remain available. Native
pilots report disjoint phase timings and a conservative S0 runtime estimate.
Neither a node count nor a tiny smoke test proves that a complete stage fits.

Frozen source:
`../mentor-rl-model-comparison-tp184-20261123T230031Z`, snapshot identity SHA256
`658cbdfeb02de4f5f61e5f34498136bc292ad45cf6e32479a1b374919b1ac8a5`.
The six annotated caches are reused unchanged. The immutable plan and scheduler
receipts live under `diagnostics/model_comparison_production/tp184_transition/`.

| Arm | 184-node native pilot | Export-bound inference | Production entry |
|---|---:|---:|---:|
| GPT-OSS full | 5980106 | 5980107 | 5980112 |
| Inkling LoRA | 5980108 | 5980109 | 5980113 |
| Inkling full | 5980110 | 5980111 | 5980114 |

All three pilots depend on GPU qualification 5980104. Each inference job waits
for its pilot, and each production entry waits for qualification plus inference.
S1/S2 are submitted only after their preceding stage passes the existing
structured validation gate. GPT-OSS LoRA remains an existing-checkpoint baseline.

GPU qualification 5980104 subsequently completed `0:0` in 20m35s. Its aggregate
receipt is `tp184_transition/gpu_qualification/job-5980104/qualification.json`,
SHA256 `1d8cea1951758332e931a1c37af2fee0b85d2bbd1aba1f8d9b3b5c5015c9f5af`.
All three phases passed: GPU reference math/gradient/optimizer/export parity;
TP8/DP2 six-step training with five resumed updates, exact exports and both S1
handoffs; and the complete eighteen-metric shared-run/late-axis API proof.
The actual S0 full-mode W&B run correctly published sixteen applicable metrics
and omitted the two nonexistent S2 cohort accuracies. Both real native model
layouts also passed 16,584 header-only TP slice checks before allocation.

The five superseded pending jobs 5979933, 5979607, 5979609, 5979602, and 5979603
were canceled with `CANCELLED 0:0`; none had started. Old-source diagnostic
follow-ups 5979124/5979125 and every checkpoint remain preserved. The combined
index now lists only production entries 5980112/5980113/5980114 as active.
At the final scheduler check, all nine native pilot, inference, and production
jobs were pending. Full-size memory/throughput and production remain unproven;
the completed tiny qualification does not remove those native prerequisites.

## TP184 outcomes and the GPT-OSS full stop-token fix (2026-11-24)

GPT-OSS full 5980112 completed all 270 S0 updates (validation loss 2.14 to
2.8e-5). Its generation alarms at steps 90 and 180 scored 0% because every row
was a format error, not because of the weights. Full exports write their own
`generation_config.json` with `eos_token_id: 200002` only, while the base model
also stops on `<|call|>` (200012). The inference backend preferred the export's
file, so decoding ran past each tool call and invented the tool result. The
backend now reads stop tokens from the pinned base model. Inkling and GPT-OSS
LoRA resolve to the same tokens as before. The step-270 alarm never ran
(watcher 5982001 died), so the pipeline never scheduled validation.

The fix was applied in place to the tp184 snapshot and the mutable repo. The
production plan's `source_sha256` entry for
`scripts/world_model_comparison_inference.py` was updated (previous plan kept
as `production_plan.before_stopfix-20261124.json`); `snapshot_identity.json` was
not, so native pilots from this snapshot fail preflight on that file.
`world_model_comparison_validation_eval.slurm` scores one export's validation
panel in a single allocation (one concurrent srun step per replica) without the
pipeline's automatic sealed-test and next-stage submissions. S0 validation of
`training/export-checkpoint-step-000270` is job 5984308 (64 nodes, 64 replicas),
writing to `oss120b-s0-full/s0/validation-s0`.

Both Inkling native pilots (5980108 LoRA, 5980110 full) hung after weight
streaming began. On every node, local ranks {2,6} (LoRA) or {3,5} (full)
reached the TP-group trainable-parameter all-reduce in `train_sft_s0_zero3.py`
about 30 to 56 minutes after process-group setup. The other six ranks never
arrived, and the 10-minute default timeout of the `new_group` killed the step.
Dependent jobs 5980109, 5980111, 5980113, and 5980114 were canceled.

The other six ranks were still streaming the checkpoint rather than deadlocked.
All eight TP-slice readers (DP rank 0, so global ranks 0-7) sat on the first node,
and each read every full Inkling tensor (1.8 TB) before slicing. GPT-OSS
(218 GB) streamed in about 6 minutes on the same layout; the 32-node pure-DP
Inkling pilot took about 56 minutes from job start to the same point. Two fixes
are in the mutable repo, not yet in a snapshot:

1. `create_parallel_topology(tp_size, timeout=...)` gives the TP/DP sub-groups the
   world group's 60-minute timeout instead of PyTorch's 10-minute default.
2. `ParallelTopology.load_dp_rank` places TP slice t's reader on DP replica t
   (node t). `load_streamed_weights` and the parent-export loader read there,
   use it as the ZeRO `modifier_rank`, and broadcast buffers from
   `load_source_rank`.

`world_model_comparison_load_check.slurm` runs the CPU TP2/DP2 topology tests
and then `scripts/qualify_comparison_weight_load.py`. That script streams real
weights at TP8 with a small DP size, times each reader, and checks a sharded
parameter, a replicated parameter, and a checkpoint buffer against the source
on a non-reader rank, before the first TP collective. The CPU tests passed (6/6)
in 5984413, but its 8-node real-weight step was killed for host memory: at DP8
each rank pins a 28 GB share of Inkling's CPU-offloaded parameters, and a reader
used about 93 GB more. At 184 nodes the pinned share is about 10 GB per node.
The 16-node rerun is job 5984520, writing to
`diagnostics/model_comparison_production/inkling_load_check/20261124-n16/report.json`.

## S1 v10 submission and Inkling S0 repair (2026-11-24)

The user requested GPT-OSS full S1 v10 plus evaluation and repaired Inkling
LoRA/full S0 runs. Comparison implementation and fixes are committed as
`301e0f3295f4f9475d822c740f2517d3350fbf72`; unrelated worktree changes were
excluded. A fresh snapshot was extracted from that commit at
`../mentor-rl-model-comparison-recovery-20261124T182040Z`, with snapshot identity
SHA256 `6f142d91a2e4598cf5ea46c2c19efd05bd0fb62d655d27513dbb26eb323dbf97`.
No previous source snapshot or checkpoint was modified.

GPT-OSS full S0 job 5980112 completed all 270 updates. Corrected validation
5984308 completed with all 4,096 rows correct and every gate check passing.
A full export-file hash check and S1 handoff dry run also passed. The selected
parent is `training/export-checkpoint-step-000270`; selection metadata was
published outside the immutable export. S1 v10 training is 5986592 (184 nodes,
TP8/DP184, global batch 184, one epoch/301 updates, 12-hour cap). Independent
S1 validation 5986593 waits for successful training. Sealed S0/S1 evaluations
5986594/5986595 wait for validation and recheck the export-bound passing gate
before opening their panels. Their launcher resolves the completed run's
actual validation-selected export at runtime. Explicit evaluation submission
prevents the alarm watcher from submitting duplicate evaluations or S2.

The latest failed Inkling load check 5984520 had not reached model loading:
it rejected production batch 184 at diagnostic DP16. Loading-only qualification
now uses diagnostic batch equal to its DP size and records both diagnostic and
production batches; the production recipe is unchanged. Reader distribution,
non-reader buffer broadcasts, and 60-minute subgroup timeouts are included in
the new snapshot. Seven CPU tests passed, including distributed reference math,
gradients, export/reload parity, and the diagnostic batch regression.

Inkling's new chain is 16-node real-weight check 5986597, then LoRA native pilot
5986598 / export inference 5986599 / S0 production 5986602, and full native pilot
5986600 / export inference 5986601 / S0 production 5986603. Every transition uses
`afterok`; production retains 184 nodes, batch 184, three epochs/270 updates.
The pipeline now enforces the plan's requested stages and cannot advance these
S0-only Inkling arms to S1 automatically. Full-size qualification is pending,
not proven by the successful CPU tests.

The missing final S0 generation alarm was also traced: resident inference ranks
waited in a broadcast while the coordinator polled for work, exceeding the
one-hour collective timeout between snapshots. Idle workers now receive a
periodic existing memory RPC heartbeat. Generation metrics still publish to
the production training run; diagnostics remain local.

Launch tools, committed-snapshot receipt, GPT submission receipt, and Inkling
per-job receipts are under
`diagnostics/model_comparison_production/20261124_recovery/`. The initial live
queue check showed GPT S1 waiting for resources, Inkling loading waiting for
priority, and all downstream jobs correctly pending on dependencies. New
Inkling production output is
`data/world_model_v4/checkpoints/model_comparison_recovery/20261124T182040Z`.

A subsequent live check showed GPT S1 5986592 and Inkling loading 5986597
RUNNING. GPT's pipeline launched generation watcher 5986606 and recorded
`oss120b-s1-full-train-5986592` as its shared run ID. Initial module setup and
Inkling CPU topology checks showed no startup error. Root's additional suite
passed 45 tests; the two distributed inference tests initially failed because
the sandbox could not resolve loopback, then both passed with local networking
and `GLOO_SOCKET_IFNAME=lo` (133.79 seconds). Detailed verification is recorded
in the recovery directory's `verification.json`.

## Recovery from Frontier node failure (2026-11-24)

At 13:49:24 Eastern, Frontier marked a large block of nodes unresponsive.
S2 allocation5984453, GPT full S15986592, and Inkling pilots5986598/5986600
ended NODE_FAIL. S2 training had completed all1371 updates and saved its adapter
and complete exposure receipt; its final alarm was interrupted. GPT S1 had one
unsaved update and no resumable checkpoint. Both Inkling pilots were interrupted
before training. Full-size loading5986597 had already passed (22m48s).

The user explicitly requested resubmission including unsatisfied dependencies.
Recovery preflights verified the completed S2 checkpoint and exact alarm resume
binding. S2's path resolver needed a compatibility fix for a frozen source tree
sharing the original data directory; it now permits only the declared shared
data link, with four boundary tests passing. S2 training config and weights
remain unchanged. The S2 evaluation config pins the updated resolver.

Source commits2dcc82e and ae42b30 pin the original S2 implementation and this
compatibility fix. Final snapshot is
`../mentor-rl-model-comparison-recovery-20261124T190248Z` (commit ae42b30).
Comparison trainer sources match the qualified loader byte for byte. Fresh
training output root is
`data/world_model_v4/checkpoints/node_failure_recovery/20261124T190254Z`.

Replacement graph, submitted held then verified and released:
- GPT full S1:5987018 -> validation5987019 -> sealed S0/S1 tests5987020/5987021.
- Inkling LoRA: pilot5987022 -> inference5987023 -> S0 production5987026.
- Inkling full: pilot5987024 -> inference5987025 -> S0 production5987027.
- S2 final validation alarm5987028 -> full test5987029, using original
  training job5984453's checkpoint without retraining S2. Alarm partial
  predictions are reused; stale heartbeats/errors were archived after proving
  all old worker locks were free.

Canceled obsolete pending5986593/5986594/5986595/5986599/5986602/5986601/5986603/
5984454 and idle watcher5986606. New jobs were all released, waiting on priority
or valid dependencies at final check. Operational receipts, verification and
full commands are in
`diagnostics/model_comparison_production/20261124_recovery/node_failure_retry/`.
The initial failed snapshot-path preflight is preserved separately in
`node_failure_retry_initial_preflight/`; no jobs were submitted from it.


## Shared home mount failure recovery (2026-11-24)

Inkling full pilot 5987024 and GPT-OSS full S1 5987018 failed during
DeepSpeed optimizer initialization. A live Python stack placed rank zero in
`_create_fp16_partitions_with_defragmentation`'s world barrier. Inkling had
1,416 ranks enqueue collective 3 and 56 ranks remain at 2; GPT had 1,456 ranks
at 5 and 16 at 4. The lagging ranks mapped to seven and two complete nodes.
Slurm node-health history matched all nine nodes exactly: each was drained for
`/autofs/nccs-svm1_home1 mount is not healthy`. The two GPT nodes were rebooted
and returned to service; the seven Inkling nodes were subsequently drained.
This is a cluster filesystem failure. The earlier abandoned-compiler-lock
hypothesis is superseded; no abandoned lock was observed. Inkling LoRA 5987022
failed earlier during default communicator setup; its exact cause was not proven.

Commit `1453076` isolates PyTorch extension builds per node/job/step/attempt,
sharing only among local ranks. Commit `a32936c` adds a timeout-bounded home
access check on every node before comparison startup, native preflight, and
evaluation. These are startup changes; model math and training recipes are
unchanged. Forty CPU tests passed. Two-node/16-rank startup check 5988530
passed CPU Adam update parity, GPU all-reduce and barrier in 162.3 seconds.
The final source snapshot is
`../mentor-rl-model-comparison-recovery-20261124T225809Z` (commit `a32936c`).
Final startup check 5988607 passed all 16 ranks including the home-access guard
in 2m25s (Slurm COMPLETED 0:0). Native-model pilot qualification is still pending.

Replacement graph was submitted held, verified for dependencies, dimensions,
source and all nine node exclusions, then released:
- GPT full S1 5988609 -> validation 5988610 -> sealed S0/S1 tests 5988611/5988612.
- Inkling LoRA pilot 5988613 -> inference 5988614 -> S0 production 5988617.
- Inkling full pilot 5988615 -> inference 5988616 -> S0 production 5988618.
All three entry jobs depended on startup check 5988607, which passed. At final
check they were pending on priority; downstream dependencies were valid. New output:
`data/world_model_v4/checkpoints/startup_recovery/20261124T225854Z`.
GPT reuses the original gate-passing S0 export at step 270. Failed allocations
had no complete resumable checkpoint. S2 evaluation 5987029 was left untouched.

The first fresh-cache-only held graph 5988537-5988546 and targeted diagnostic
5988531 were canceled before execution after node-health history identified the
actual cause. No full-size training was duplicated. Exact node events, startup
checks, plan files, submitted commands, held-job verification and final status
are under `diagnostics/model_comparison_production/20261124_recovery/startup_retry/`,
with the current graph in `node_health_recovery/`.

Separate S2 evaluation 5987029 subsequently reported FAILED 1:0 after 2h36m.
It was not diagnosed or resubmitted as part of this comparison startup recovery.


## Inkling full inference and continuation repair (2026-11-29)

Slurm confirmed full native pilot 5988615 completed three real updates and
saved its complete checkpoint/export. Its inference prerequisite 5988616
failed after one hour waiting for rank zero during export verification;
dependent production 5988618 was canceled before starting. The 1.9 TB export
was being hashed serially. No full S0 production updates were completed.

Commit 0cd1c30 distributes every export-file hash across inference ranks,
with collective progress while background threads hash their assigned files.
Metadata/inventory are rechecked after hashing; corrupt shards fail every
rank. Initial inference and resident export reloads use the same path.
The separate-alarm training controller now treats a valid walltime checkpoint
as a continuation, preserving optimizer/RNG state, run ID and one watcher
chain. Monitors accept the queued continuation and stop if its scheduler job
dies; incomplete checkpoints and exhausted restart limits fail closed.

Focused regression passed 59 tests including real two-process inference,
partition/reload parity, corruption propagation and handoff. The final
pipeline/alarm suite passed 47 tests after adding handoff-race coverage.
Those suites overlap. The native trainer, recipe, topology and objective
are unchanged; the passing full pilot is reused for inference qualification.

The replacement graph is inference 6030839 (16 nodes, two-hour cap) ->
S0 production 6030840 (184 nodes, TP8/DP184, batch 184, three epochs).
Slurm enforces afterok and cancels invalid dependencies. Production now permits
up to eight 12-hour allocations and reserves two hours per allocation for
checkpoint/export shutdown. The pilot's conservative S0 estimate was 51.7h.
S1/S2 remain outside this S0-only plan. At the scheduler check, inference was
RUNNING with every node passing the home-mount guard; production was PENDING
on its inference dependency. Full-size inference has not yet passed.

Current receipts: /lustre/orion/syb111/proj-shared/Personal/krusepi/projects/llms/mentor-rl/diagnostics/model_comparison_production/inkling_full_repair_20261129T173610Z
Frozen source: /lustre/orion/syb111/proj-shared/Personal/krusepi/projects/llms/mentor-rl-model-comparison-recovery-20261129T173610Z
Production output: /lustre/orion/syb111/proj-shared/Personal/krusepi/projects/llms/mentor-rl/data/world_model_v4/checkpoints/inkling_full_repair/20261129T173610Z


## Inkling LoRA routing replay repair and relaunch (2026-11-29)

The user requested repair and relaunch of the failed Inkling LoRA chain. Live
accounting confirmed pilot 5988613 failed at 04:59 Eastern on November 25;
its rank 1284 raised `Expert routing changed during activation recomputation`
in the first backward. Its only metric was step-zero validation and it saved
no resumable checkpoint. Dependent inference 5988614 and production 5988617
were canceled before starting.

Repair commit `ad6c22e38c83bc5df81d752e05f4a2d90ecce492` is on branch
`fix/inkling-lora-routing-20261129` in
`../mentor-rl-inkling-routing-20261129`. Concurrent GPT/inference changes were
present in the canonical checkout, so the repair was isolated from base
`a32936c`; those concurrent edits were preserved. The canonical checkout's
in-progress source has NOT been merged with this repair. Future canonical
launches must integrate this commit's Inkling changes explicitly.

`scripts/moe_reentrant_checkpointing.py` keeps a separate integer top-k index
cache per reentrant checkpoint invocation. Backward gathers current scores at
those original indices, retaining router-score gradients and the existing
route equality guard. Metadata and operation-count mismatches still fail.
Only Inkling enables this helper. Reentrant ZeRO-3 checkpointing and bounded
attention/offload remain enabled. The helper is pinned in trainer code identity.
CPU checks passed 48 tests, including deliberate route drift, native router and
Inkling LoRA gradient parity, memory policy, and pipeline behavior.

Frozen snapshot:
`../mentor-rl-model-comparison-recovery-20261129T173405Z`.
Operational receipts and source identities:
`diagnostics/model_comparison_production/20261129_lora_routing_repair/`.
The S0 matrix and all six cache contracts match the previous snapshot exactly.
Recipe remains LoRA r32, TP8/DP184, global batch184, three epochs/270 updates.
Diagnostics use local telemetry and production uses the eighteen-metric W&B
standard. Old snapshots and checkpoints remain preserved.

The new released afterok chain is GPU qualification 6030826 (2 nodes), native
three-update pilot 6030827 (184 nodes), export inference 6030828 (16 nodes),
and S0 production 6030829 (184 nodes, 12-hour cap). All four held submissions
were checked for source, dimensions and dependencies before release. Production
output is `data/world_model_v4/checkpoints/inkling_lora_routing_repair/20261129T173405Z`.
The earlier successful real-weight load check 5986597 is reused as historical
loader evidence; the new native pilot must independently load and train the
actual model before production.

At 12:38 Eastern the tiny TP8/DP2 qualification had completed two optimizer
updates and saved/exported step2, with four GPU route-replay regression checks
passing. GPU gradient parity, optimizer resume to step6 and native qualification
were still in progress or pending at that observation.

GPU qualification 6030826 subsequently COMPLETED `0:0` in 5m37s. All five
GPU regression tests passed; TP8/DP2 training reached step6 with four resumed
updates, complete sixteen-shard optimizer/model checkpoints, adapter export,
and released activation-offload buffers. Its code identity exactly matches the
frozen snapshot. At 12:41:31 Eastern, native pilot 6030827 was RUNNING on184
nodes (started12:41:30), while inference6030828 and production6030829 remained
PENDING on valid afterok dependencies. `verification.json` records this handoff;
full-size training is still pending qualification.

Native pilot6030827 then passed home-access checks on all184nodes and
its source/cache/topology preflight (TP8/DP184, batch184, three epochs,270
production updates). Model initialization is underway; no native training
result is claimed yet.


## GPT-OSS full S1 routing replay recovery (2026-11-29)

Latest prior S1 job 5988609 failed on the first backward with `Expert routing changed during activation recomputation`; its downstream jobs were canceled. Commit `4dca188` adds GPT-OSS reentrant top-k replay below autograd, keeping original values and indices without retaining ZeRO-gathered parameter storage. Replay caches are per checkpoint invocation; forward routes are checked across TP ranks. S1 saves recovery state after update one and every 1,200 seconds, retaining the latest two complete states and the validation-selected checkpoint. Recovery saves do not become selection candidates.

The production recipe is unchanged: S1 v10, 55,276 training rows, 6,875 validation rows, one epoch/301 updates, batch 184, TP8/DP184, BF16, full-tune LR 1e-5. The existing gate-passing S0 step-270 export is reused. Local suites passed 37 tests and the TP2/DP2 suite passed two tests including replay gradient/update and export parity. A TP2/DP1 CPU ZeRO-3 update and checkpoint smoke test passed.

Frozen snapshot: `../mentor-rl-model-comparison-recovery-20261129T173919Z`. Native qualification 6030950 is running; it uses the first S1 batch plus the longest training rows, then reloads the step-three checkpoint and checks actual Adam counters before update four. Production S1 6030951 depends on qualification success; validation 6030952 depends on training, and gated S0/S1 tests 6030953/6030954 depend on validation. All five jobs were submitted held, verified, and released. Home access passed on all 184 qualification nodes. Native qualification has not yet completed; no production updates are claimed.

Receipts, the plan, source hashes, and verification are under `diagnostics/model_comparison_production/20261129_s1_routing_recovery/`. Output root: `/lustre/orion/syb111/proj-shared/Personal/krusepi/projects/llms/mentor-rl/data/world_model_v4/checkpoints/s1_routing_recovery/20261129T174449Z`. No S0 or GPT-OSS LoRA training was resubmitted.

The follow-up TP2/DP1 CPU ZeRO-3 resume also passed: actual Adam/global update counters restored at one and training advanced to update two. Native full-size qualification remains in progress.


## Results, W&B final evals and the dashboard Models tab (2026-11-30)

GPT-OSS full S1 (training 6030951, S1 v10, step 301) passed `structured_95_v1`:
validation 98.59% (6,778/6,875), sealed S1 test 98.12% ± 0.16 (6,746/6,875),
against the 32-node LoRA r32 v10 gate run's 95.16% ± 0.26 on the same panel,
answer key and history policy (+2.97 ± 0.31 pts). The S0 retention test 6030953
hit its 2-hour limit: the panel has 120,766 rows, the 5,400-second passes
finished 10,783 (about 171 rows per replica), and replica 6 never started
(its c10d store on frontier00916 timed out). It needs about ten more 64-node
passes with the same 64 replicas; nothing has been resubmitted.

Inkling full S0 did not fail: it continues across 12-hour allocations
(6030840 to step 76, 6036043 to 147, 6038657 running). Inkling LoRA S0 6030829
stopped at step 94 of 270 when its allocation ran out. Its snapshot (`...173405Z`)
predates the walltime continuation in `0cd1c30`, so it raised instead of
queueing a continuation. Checkpoint step 94 is complete. Both arms run about
410 seconds per update. More nodes would not shorten that: TP8 x DP184 with
global batch 184 already gives each replica one row per update, so extra
nodes need a larger batch (no longer matched to the GPT arms) or cross-node
model parallelism, and Frontier's walltime cap is 12 hours at any size above
184 nodes.

`scripts/publish_comparison_final_eval.py` logs eight headline numbers per
complete panel (structured accuracy and SE, rows, worst family, valid
trajectory, exact tool calls, gate) to the training run under
`final_eval/<stage>_<split>/`, as a secondary shared-mode writer, then
re-finishes a finished run so the summary merges. It was backfilled for
`oss120b-s1-full-train-6030951` (S1 validation and test) and
`oss120b-s0-full-train-5980112` (S0 validation). The canonical eval launcher
and the pipeline's merge action now call it, non-blocking. Frozen snapshots
are unchanged; publish their panels by hand.

The dashboard registry has `models:` per stage, and stage pages have a Models
tab (per corpus version: each model's structured accuracy with SE, the change
from the first scored model, per-type dots, W&B links, pending arms).


## Inkling LoRA continuation and GPT S0 retention relaunch (2026-11-30)

The user approved resuming Inkling LoRA with walltime handoff and finishing
the GPT full-FT S0 retention test.

Inkling LoRA: branch `fix/inkling-lora-continuation-20261130` (commit `dc3f88c`,
in `../mentor-rl-inkling-routing-20261129`) is the LoRA routing fix `ad6c22e`
plus only `0cd1c30`'s pipeline and alarm-allocation continuation. The 22
trainer files in `code_sha256` are byte-identical to checkpoint step 94, and
matrix, tracking, alarm policy, stack and world size were checked against
its `comparison_state.json`. A resume after a failed or dead allocation now
starts a new alarm watcher unless `squeue` shows one for the arm. Before this,
only the first allocation started one, so the LoRA resume would have trained
without one. Snapshot `../mentor-rl-model-comparison-recovery-20261130T173056Z`;
plan `diagnostics/model_comparison_production/20261130_lora_continuation/`
(max_training_allocations 5, shutdown reserve 2,400 s). Train 6040265 resumes
run `inkling-s0-lora-r32-train-6030829` and started watcher 6040266. Expect
about two more 12-hour allocations (94 updates each). The canonical pipeline
has the same watcher fix.

GPT S0 retention: restarted as one 184-node, 12-hour job, 6040258, with 184
replicas (656-657 rows each of 120,766, about 5.7 h at 31 s/row) instead of about 11 more
64-node passes. The 64-replica partial (10,783 rows) is kept at
`.../s1/test-s0.partial-64replicas-6030953`; shard identity includes the
replica count, so it cannot be merged. The snapshot `...173919Z` eval launcher
gained `RUN_SECONDS` (37,800 here), `REPLICAS` plus `REPLICA_LIST` for rerunning
single failed shards, and the W&B final-eval publish. The eval-identity files
are unchanged; gpt_plan.json source hashes were updated. frontier00916 is
excluded after its c10d store hung. Receipts:
`diagnostics/model_comparison_production/20261130_s0_retention_184r/`.

Follow-up: 183 of 184 replicas started; replica 116 (step 6040258.72,
frontier05310) hung in model load after export verification, so its step was
cancelled at 12:46 ET. Shard 116 reruns as chained 1-node passes
6040568 -> 6040571 (REPLICAS=184, REPLICA_LIST=116, RUN_SECONDS=6840,
afterany; frontier05310 excluded). It was producing rows at 12:55 ET. The
last job to finish scores the panel and publishes `final_eval/s0_test` to
`oss120b-s1-full-train-6030951`. Inkling LoRA reached step 95 at 12:48 ET,
16 minutes after its start, on the same cosine schedule; W&B resumed run
6030829.

Correction: 6040258 ended NODE_FAIL at 12:49 ET, three minutes after its
hung replica-116 step was cancelled. The 116 repair chain was cancelled, and
the panel resumed as one 184-node job, 6040867, keeping 6,676 rows. Its
replica 37 hung at GPU init on frontier04979 ("Failed to initialize RSMI
device mutex"). That step was cancelled cleanly at 14:03 ET and shard 37 reruns
as 1-node passes 6041294 -> 6041297. The last job to finish scores the panel.


## Inkling at TP8 x DP1024 (2026-12-01)

The user chose 1024 nodes and global batch 1024 for Inkling S1 and S2, to cut
the number of 12-hour allocations. Inkling is no longer batch-matched to the
GPT-OSS arms (batch 184). At TP8 x DP184 an Inkling update takes about
410-440 s whatever the node count (one row per replica, CPU-offloaded
parameters), so more nodes only help with a larger batch.

Recipe (`config/world_model_s1_model_comparison_inkling_1024.json`, Inkling
arms only): TP8 x DP1024, batch 1024, S1 v10 = 54 updates (2 warmup), LR scaled
by sqrt(1024/184) = 2.36 (full 2.36e-5, LoRA 2.36e-4), recovery checkpoint every
3,600 s (a full Inkling checkpoint is 12.3 TB). Plan alarm cadence for this
batch is 18 updates in S1 and 32 in S2. S1 should fit one 12-hour allocation.

Code (local branch `inkling-tp8-dp1024`, commit `2f07811`, parent `1feaf13`;
the `s2-v4` checkout and its uncommitted files were not touched):
- Parallel full-model export. At S0 one rank wrote every safetensors file
  (38 min) and then hashed 1.89 TB alone (27 min), pausing training 65-70 min
  per alarm snapshot. Now shard j belongs to DP replica j mod DP; owners
  rebuild within their TP group and write and hash concurrently, in rounds of
  one shard per replica (bounded host memory at small DP). The read-only gather
  uses `modifier_rank=None`, skipping DeepSpeed's exit broadcast and write-back.
  File names, index and receipt layout are unchanged.
- Pipeline: resume from the newest complete checkpoint (recovery saves after
  the last summary); a run that failed before its first checkpoint is moved to
  `abandoned-before-checkpoint-<job>/` and restarted; with
  `max_failure_retries` in the plan, a crashed `srun` requeues the allocation
  excluding nodes whose tasks exited with an error (`excluded_nodes.json` in
  the run directory); each train allocation, and completion, starts an alarm
  watcher if none is live (the LoRA watcher 6040266 died mid-run on 11-30 and
  nothing restarted it).
- The native qualifier and launcher read batch, DP and node count from the
  matrix instead of assuming 184.

Pilot: `config/world_model_s0_model_comparison_inkling_1024.json` (diagnostic,
Inkling full from original weights). Receipt
`launch_reports/inkling_1024_20261201/` (44 pinned files). Jobs: S0 cache
6047888, S1 cache 6047889 (CPU), qualification 6047890 (1024 nodes, 4 h,
afterok 6047888; weights under `diagnostic_runs/inkling_tp8_dp1024_20261201`).
It measures update time, checkpoint and parallel-export time at 8,192 ranks;
the qualifier re-hashes every export file from disk.

S1 launch (after the pilot passes and each Inkling S0 validation gate passes):
a new plan with `stage_configs.s1` pinned to the 1024 matrix, `curriculum_parents`
pinning each arm's S0 selected export and validation report, `cache_dependencies`
s1 inkling = 6047889, `max_failure_retries` 3, alarm cadence s1 18, and
single-allocation Inkling evaluation (for example 64 replicas x 16 nodes); then
`world_model_comparison_pipeline.py --submit --stage s1`.

Open cost question: after S1 validation passes, the pipeline queues sealed S0
and S1 tests. Inkling generates about 2 min per row per 16-node replica, so the
120,766-row S0 retention panel is roughly 4,000 replica-hours (about 64K
node-hours). Decide whether to run it in full before S1 validation finishes.

### Follow-up 2026-12-01 afternoon: replay, one-allocation validation, sampled tests

- Pilot 6047890 loaded in 87 min at 1024 nodes (vs about 15 at 184), passed
  initial validation (eval loss 1.159), then one rank of 8,192 (frontier09044)
  raised "Expert routing changed during activation recomputation" in update 1.
  The user chose GPT-OSS-style routing replay for Inkling (commit `1b996fa`):
  the replay function is installed before Inkling's activation offload wraps
  each layer (otherwise offload is silently dropped), carries
  `use_reentrant=True`, and only routed layers must replay a top-k (Inkling's
  leading layers are dense). Both TP8/DP1024 matrices select
  `reentrant_with_routing_replay_v2` for Inkling. Replay pilot 6050002
  (receipt `launch_reports/inkling_1024_20261201_replay/`, 30 pinned trainer
  files only, so evaluation edits cannot fail its hash checks).
- Receipt bug: `submit()` wrote `array=range(...)` to JSON, so an array
  evaluation crashed after queueing and never queued its merge (Inkling full
  export 6048189 -> array 6049234, no merge; shard 2 segfaulted on
  frontier07112). Fixed in `1b996fa` and in the LoRA snapshot.
- Inkling full S0 validation now runs as one allocation, as the user prefers:
  array 6049234 cancelled (its 207 rows kept in
  `validation-s0.partial-16replicas-6049234`), job 6049917 = 64 replicas x 16
  nodes, 6 h, from snapshot `...173610Z` (its eval launcher replaced by the
  `...173919Z` version with REPLICAS/REPLICA_LIST/RUN_SECONDS; plan pins
  updated). Warm Inkling generation is about 2 min/row per 16-node replica.
- Sealed tests use a stratified sample (user decision; commit `900afb3`):
  `stratified_sample` in `world_model_comparison_eval.py`, strata = question
  family x expected status, proportional (largest remainder, >= 1 per
  stratum), rows ranked by SHA-256(seed:record_id), own panel ID with the
  sample block in panel_identity; drawn only after the gate check. Plans set
  `evaluation.<model>.test_samples.<stage> = {rows, seed}`. Inkling uses
  4,096 rows, seed 20261201 (about 2-3K node-hours instead of ~130K).
  Full-arm sampled S0 test 6050032 is queued afterok 6049917.
- The alarm shard identity hashes `world_model_comparison_eval.py` and the
  runner, so the LoRA snapshot's evaluator must not change until its final
  alarm is done. Its `scripts/world_model_comparison_pipeline.py` was patched
  instead (plan keys `validation_allocation`, `sealed_test_allocation`): after
  its export, LoRA validation runs as one 64 x 16-node allocation (9 h) and the
  sampled S0 test follows afterok from the `...173610Z` snapshot, which carries
  the sampler. Neither queues anything else.
- For the S1 plan: set `evaluation.inkling.test_samples.s0 = {"rows": 4096,
  "seed": 20261201}` so the S0 retention test is sampled; S1 test (6,875 rows)
  can run in full.

### 2026-12-03: S1 v11 launches (GPT-OSS LoRA, GPT-OSS full, Inkling full)

Already queued: do not resubmit. Receipt and plans are in
`diagnostics/model_comparison_production/20261203_s1_v11/` (`launch.py`,
`submissions.json`, `gpt_plan.json`, `inkling_plan.json`).
- Source: frozen snapshot `../mentor-rl-s1-v11-launch-20261203T154917Z`, built
  from local commit `1faa0c1` (branch `s1-v11-launch-20261203`). That commit is
  `inkling-tp8-dp1024` plus the working tree as it stood (S1 v11, the lattice,
  TP route adoption, gate override). S1 v11 and the lattice are also on local
  `main` (`77800fa`). Delete the snapshot once nothing queued or running
  depends on it.
- Jobs:
  - S1 v11 cache 6069480 (both models).
  - GPT-OSS LoRA, legacy 32-node runner: 6069481.
  - GPT-OSS full: qualification 6069482 -> train 6069483 -> validation-s1
    6069484 -> test-s1 6069485 and test-s0 6069486 (184 replicas,
    PUBLISH_FINAL_EVAL=0; publish from a login node).
  - Inkling full S1 v11 train 6069487 (1024 nodes), afterok pilot 6069471 and
    cache 6069480. Parent: step-90 export with the 2026-12-02 gate-override
    receipt. The pipeline then queues one-allocation validation and the sealed
    tests (S0 sampled 4,096 rows, seed 20261201; S1 full).
- The pilot's 31 pinned files are byte-identical to the snapshot. Inkling LoRA
  S1 waits for its S0 watcher 6069467, export and validation.
- `runtime/world_model_training.py` now lists `context_id_parsing` (S1.5). Its
  hash keys every token cache, so any canonical-checkout job needs rebuilt
  caches.

## RCCL corrupts DP-184 collectives; S2 v6 LoRA and memory fixes (2026-12-03)

S2 v6 GPT-OSS qualifications (receipts in
`launch_reports/s2_v6_from_s1_v10_20261203T183223Z/`) both died at update 1.
LoRA 6070738 had TP route disagreement on 1.3-3.2% of tokens in every TP
group; full 6070742 ran out of GPU memory on a long row. Evidence and scripts
are in `diagnostics/s2_v6_lora_tp_divergence/`.

### Route disagreement is collective corruption, not trainer code

- The exact trainer construction (`diag_lora_zero3.py`) is clean at 1, 2 and
  8 nodes. At 184 nodes (6073066), after `deepspeed.initialize`, 72 of 761
  TP-replicated tensors differ across TP ranks: `q_proj.lora_B` and
  `o_proj.lora_A` (131,072 elements) in every layer. The TP ranks therefore
  route with different weights.
- With no model, plain collectives over the eight DP groups of 184 ranks (one
  GCD per node, eight groups sharing each node's NICs) return wrong data.
  Stack: RCCL 2.21.5 bundled with torch, aws-ofi-rccl, CXI.
  - Default protocol: all-gather and reduce-scatter are wrong for totals of
    262,384-368,000 bytes, in every repeat (6073346, 6073511). All-reduce was
    always exact.
  - `NCCL_PROTO=^LL`: all-gather and reduce-scatter become exact, but
    broadcasts of 100-240 KB are corrupted (the LL128 path). On the model
    (6073415) 140 tensors then differ, now the 92,160-element LoRA tensors.
  - `^LL128`, `FI_CXI_RDZV_PROTO=alt_read` and `NCCL_NET_GDR_LEVEL=0` do not help.
  - `NCCL_PROTO=Simple` is exact for every collective and size tested.
- Fix: `export NCCL_PROTO=Simple` in TP8 x DP184 jobs. Verified on the S2 v6
  LoRA model at 184 nodes (6073552, `diag_lora_zero3_184_simple.slurm`):
  - After initialize, 0 of 761 replicated tensors differ.
  - Route disagreement is 0 in all 184 TP groups in each of: full step-0
    validation (368 rows, up to 8,182 tokens), the grad-enabled first
    training forward, eval, and eval with the adapter disabled.
  - Timing (6073637, `rccl_protocol_timing.py`, 184 nodes): Simple adds
    about 1.3-1.4 ms to each collective up to 262 KB (about 1.0-1.6 ms
    becomes 2.3-2.6 ms). From 1.5 MB to 1.5 GB, all-gather and
    reduce-scatter take the same time.
  - `world_model_comparison.slurm` (training and native qualification) and
    `world_model_comparison_pipeline.slurm` now export
    `NCCL_PROTO=${NCCL_PROTO:-Simple}`. Frozen snapshots and jobs already
    queued keep their own copies of the launchers.
- Other runs: any DP-184 job on the default protocol (GPT-OSS full S0/S1,
  comparison evals) may have gathered wrong parameters, or reduced wrong
  gradients, whenever a collective fell in that size window. Not checked:
  which full-model collectives fall in the window, Inkling at DP 1024, and
  whether earlier "Expert routing changed during activation recomputation"
  errors had the same cause.

### Long-row OOM and the bounded-memory module

- Eager GPT-OSS attention with sinks materializes several (64, T, T) tensors
  per layer, and `assistant_loss` makes fp32 copies of the (T, 201,088)
  logits. `mem_probe.py` (6072826; two layers at real widths, TP8, replay
  checkpointing) measured peak memory above baseline, eager vs bounded:

  | Tokens | Eager (GiB) | Bounded (GiB) |
  |---:|---:|---:|
  | 3,849 | 11.5 | 5.9 |
  | 6,145 | 23.5 | 7.4 |
  | 8,167 | 38.3 | 8.3 |

- `scripts/gpt_oss_memory_bounded.py` contains blockwise sink attention (sinks
  folded into the log-sum-exp; backward recomputes the probabilities) and
  blockwise cross entropy. On CPU in float64 it matches HF eager attention and
  `assistant_loss` to rounding.
- Speed and accuracy (probes 6073597 and 6073606, warm runs): bounded is as
  fast as eager (8,167 tokens: 2.6 s vs 3.0 s per row). Both differ from an
  fp32-attention reference by the same amount. Median relative gradient
  difference, bounded vs eager: 0.20 vs 0.22 at 2,048 tokens, 0.22 vs 0.23 at
  3,849, 0.18 vs 0.17 at 6,145. That level is the noise floor of the
  random-weight bf16 probe model, shared by both versions.
- The trainer wiring is `trainer_bounded_memory.patch`. It is opt-in through
  `shared_settings.gpt_oss_memory_policy = "bounded_attention_and_loss_v1"`
  and applies to GPT-OSS only. It is not applied: queued GPT-OSS LoRA S1
  6070934 pins the trainer files.
