# S2 validation generation alarm

While S2 trains, the alarm generates answers to a fixed panel of validation
questions at each training snapshot and scores them. It is diagnostic only. Its
warnings do not stop training or promote a model, and it is not the 25,216-row
test gate.

## Runs

| Corpus | Training job | Panel | Result |
| --- | --- | --- | --- |
| v3 | 5954302 | `diagnostics/s2_v3_validation_alarm` (`10c6b24f…`) | final panel 80.5% ± 2.0; logged to separate `s2-alarm-*` W&B runs |
| v4 | 5984453 | `diagnostics/s2_v4_validation_alarm` (`26b53b2f…`) | training complete at step 1371; final panel 80.2% ± 2.0, exact calls 90.4%, no alerts |

On 2026-11-24, job 5984453 saved all 1,371 updates and its complete exposure
receipt before a node failure interrupted the final alarm. Alarm retry 5987028
completed successfully. Full test retry 5987029 completed inference and scoring
on all 25,216 rows: structured accuracy 82.1185% (20,707 correct), exact tool
calls 90.4902%, valid trajectories 94.6264%. It exited with status 1 because
the 95% structured-accuracy gate failed; coverage is complete and this was not
an inference crash. Results were uploaded into the training W&B run. The report
is at `data/world_model_v4/eval_runs/s2_v4_120b_test/oss120b-plain-base-tokenizer-lora-r32/slurm-5987029/report/metrics.json`.
Final validation loss was 0.0137439 over 25,144 rows; all 252,160 training rows
were exposed.

Each run's launch receipt
(`data/world_model_v4/launch_reports/s2_vN_184n/prepared-*/preparation.json`)
records its exact sources, configs and job graph. Check a run's state with
Slurm, not by resubmitting.

## Design

Dedicated inference workers keep the base model resident while training
continues. The trainer publishes immutable adapters under
`RUN_ROOT/diagnostic_snapshots/step-NNNNNN`, including the final step. The alarm
reads those snapshots, never the resumable checkpoint directories that training
prunes.

Each worker stages the base once per allocation, then loads it once per process.
The base has 36 weight shards totaling 233,658,384,288 bytes (217.61 GiB). The
rank-32 attention adapter has 47,814,632 bytes (45.60 MiB). At each checkpoint
only the adapter is read from shared storage and copied into the resident model;
there is no per-checkpoint merge or full-model copy. A worker restart reloads
the model, and a new allocation may need to stage it again.

Inference uses the Transformers 4.57.1 / PEFT 0.15.2 path with the routed-expert
behavior and generation limits of the S2 evaluation. The installed vLLM
0.10.2+rocm631 GPT-OSS implementation lacks `SupportsLoRA`, and its worker
rejects LoRA loading.

## Fixed panel and scoring

The panel has 394 validation questions, one per retained type: 186 originally
protected types and 208 originally revised. Each is the smallest fixed-seed
row-ID hash for its type, chosen before any generation. 108 questions need zero
calls, 230 one, 53 two, two need three and one needs four.

The v4 panel reuses the v3 panel's question, fixture and answer files byte for
byte, so both runs score the same 394 rows, and binds them to the v4 corpus.
393 of its prompts match v4 validation rows. The other row, in S2.7, is absent
from v4 validation because its reasoning could not be re-rendered; the alarm
never uses reasoning.

Model prompts contain only the original system, harness and user prefix plus the
tools. Reference reasoning is absent from the panel and the scorer. Tool fixtures
are kept apart from the final targets and are served only after the exact
expected calls. Only the coordinator opens the structured targets, after all
prediction shards finish. No test body or sealed evaluator file is read.

Scoring uses the unchanged `score_s2_record`. Reports cover overall,
original-cohort, family and type results with standard errors, plus call,
length, JSON/format, status, result, provenance, continuation and blocker
failures. One example per type is a broad sample, not a type-level estimate.
Generation settings match the S2 evaluation:
- limits of 1,024 call tokens, 4,096 new tokens, 8,192 total tokens, 8,191
  final-prompt tokens and four calls;
- greedy decoding with low reasoning effort;
- retained current-turn history;
- seed 900913;
- batch size four.

The alarm runs every 200 updates and on the final snapshot. Shard zero picks one
snapshot for all workers. It finishes the current panel before taking the newest
ready snapshot, and records any skipped checkpoints and lag. A regression warning
needs two things against a group's best earlier observation, for the overall,
protected or revised group: a drop of at least five percentage points, and a
drop larger than two paired standard errors. Length or context failures and
repeated JSON or format failures also raise warnings.

Execution, snapshot, code and file hashes bind every result, and incomplete
shards cannot produce a complete score. Interrupted workers resume from
completed batches. A reported fatal error stops the alarm visibly. Correct the
cause, then either use a new output directory or archive the error receipts
before resuming.

## Resources and launch

The combined launcher requests 184 training plus 32 alarm nodes, 216 in one
allocation, as separate job steps on disjoint node lists. Training keeps
DP184/TP8/EP8, 1,472 ranks, and batch 184. In v3, 32 alarm nodes answered every
200-update snapshot and the final one. Both 184 and 216 nodes fall in Frontier's
`batch` bin, which allows 12 hours. A separate `extended` job allows 24 hours but
at most 64 nodes, queues independently, and counts against the
one-running-job limit
([queue policy](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html#job-priority-by-node-count)).

The launcher calls [the alarm recipe](../../world_model_s2_validation_alarm.slurm)
on the 32-node subset and waits for the final panel before reporting success.
Alarm failures are reported while training continues. A missing final alarm
report fails the combined job without removing completed training artifacts.

The current S2 entrypoint is the v4 submit script:

```bash
bash scripts/submit_world_model_s2_v4.sh --check
bash scripts/submit_world_model_s2_v4.sh --submit-pipeline
```

The test evaluation is a separate `sbatch` of `world_model_s2_v4_eval.slurm`
with `afterok` on the training job; its header gives the command. For a
continuation, set `S2_TRAIN_JOB_ID` to the original run's job ID, not the
continuation allocation's.

Version values belong in the version's config: corpus, split hashes, row counts,
token maxima and panel (AGENTS.md, Stage 1 Workflow). The v3 and v4 launch files
don't follow this yet. They hard-code these values, so each version has its own
copies of these files:
- the launcher and the submit script;
- the trainer;
- the training and evaluation contract validators;
- `runtime/world_model/s2_training_vN.py`.

The copies are to be merged into one config-driven set after v4 evaluation
retry 5987029 finishes (original 5984454 was cancelled after the node failure).
Recovery jobs execute the frozen source tree
`../mentor-rl-model-comparison-recovery-20261124T190248Z`. Keep its sources and
the existing launch receipts intact. The original recipe pins describe those
runs; source fixes in the working tree need fresh pins in the next launch recipe.
For a new version, extend the shared set rather than copying it. The two panel
builders should become one that takes the corpus and output as arguments:
- [`build_world_model_s2_validation_alarm.py`](../../scripts/build_world_model_s2_validation_alarm.py)
  selects a panel from a corpus;
- [`build_world_model_s2_validation_alarm_v4.py`](../../scripts/build_world_model_s2_validation_alarm_v4.py)
  rebinds an existing panel to a new corpus.

CPU-only launch inspection, which creates no run directory and loads no model:

```bash
S2_ALARM_DRY_RUN=1 S2_ALARM_NODES=32 \
S2_ALARM_RUN_ROOT=/path/to/planned/training/run \
bash world_model_s2_validation_alarm.slurm
```

The alarm writes `RUN_ROOT/validation_alarm/metrics.jsonl`, `latest.json` and
per-step receipts, predictions and records. Its log is
`RUN_ROOT/run_contract/validation_alarm.log`.

## W&B

Since 2026-11-20 the alarm logs into the training run itself. The combined
launcher sets `S2_WANDB_SHARED_RUN=1`, so the trainer opens the run in W&B
shared mode as the primary writer. Intermediate uploads join the same run ID as
secondary writers (`x_primary=False`, `x_update_finish_state=False`). The final
panel uploader takes primary ownership with `x_update_finish_state=True` and
finishes successfully only after logging its metrics. The final snapshot is
published after the completed exposure receipt, so this cannot finish training
early. It sends
ten scalars per panel against `generation_global_step`, the snapshot's training
step:

- `generation/structured_accuracy` and `generation/structured_accuracy_se`
- `generation/protected_structured_accuracy` and `generation/revised_structured_accuracy`
- `generation/exact_tool_calls`
- `generation/missing_call_rows`, `generation/wrong_result_rows`,
  `generation/format_error_rows` and `generation/length_limit_rows`
- `generation/alert_count`

Per-family and per-type results stay in the local reports, and no validation
text is uploaded. Generation workers keep their offline network guard, and
upload errors leave the local reports intact. On 2026-11-24, v4 exposed a
completion bug: a late secondary upload reopened the finished run, then left it
running until W&B marked it crashed. The final-writer change above fixes that
path; 15 tracking tests pass, including successful and failed final uploads.
The broader W&B summary test could not collect on the login node because
`libamd_smi.so` is absent.

S2 v4 and completed GPT-OSS S0 full run `oss120b-s0-full-train-5980112` were
reconciled to `finished` using the SDK's file-stream completion message, after
checking their local training and validation receipts. Summary metrics, configs,
and history counts (150 and 276) were verified unchanged. Evidence hashes and
before/after states are in
`diagnostics/model_comparison_production/20261124_recovery/wandb_completion_repair.json`.
Incomplete and failed runs were left alone. Run 5954302 predates shared mode,
so v4 is its first real use.

## Code

- [Validation scoring](../../runtime/world_model/s2_validation_alarm_v3.py)
- [Snapshot validation](../../runtime/world_model/s2_alarm_checkpoints_v3.py)
- [Resident inference](../../runtime/world_model/s2_alarm_inference_v3.py)
- [Coordinator and worker](../../scripts/run_world_model_s2_validation_alarm.py)
- [Aggregate W&B publisher](../../scripts/publish_world_model_s2_validation_alarm.py)
