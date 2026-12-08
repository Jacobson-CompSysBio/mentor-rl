# Overview
This AGENTS.md file describes MENTOR-RL, a LLM-based agent for mechanistic interpretation of biological networks. The repository includes code for mid-training and reinforcment learning 

## Stage 1: Mid-Training
* Mid-training consists of 10 stages, S0-S9. In each stage, the model is trained via SFT to learn component parts of network reasoning and mechanistic interpretation. 
* Questions across all stages are formatted with a ReAct-Style User query -> reasoning -> optional tool call -> optional tool output -> reasoning -> answer format. 
* All questions related to multiplexes, ensembl IDs, or other external context should be derived from the appropriate data sources.
  * ensembl IDs and symbols are stored in the ensembl 116 registry at `data/runtime/alias_registry/mygene_query_cache.json`.
  * the current full brain multiplex is stored at `data/runtime/full_brain_multiplex_store`, built by `scripts/build_multiplex_store.py` from `config/full_brain_multiplex_store.json`. Its source is Ken Smith's flist `/lustre/orion/syb111/proj-shared/Data/H_sap/mentor-ev_multiplexes/brain_multiplexes/full_brain/full_brain_flist.tsv`, except that `TFs:brain` uses the raw directed TF-to-target file so the model can learn direction.
  * the context lattice, a network registry with a UBERON/CL/PCL DAG of context-specific multiplexes, is at `/lustre/orion/syb111/proj-shared/Projects/mentor-ev/Network_Ontology_Mapping_for_DAG_Generation_beta_v1.0/`. For now, use only the full-brain part of the DAG: each context keeps only its networks that belong to the full brain multiplex.
  * all tools are built and stored in the `data/runtime` folder.
* The SFT should serve as a cold-start for downstream reinforcment learning. The model must learn appropriate tasks at each stage that will later be composed for longer, autonomous network exploration
* Each additional stage builds on the gate-passing checkpoint from the prior stage, so that the model is progressively learning more difficult tasks.
* `gpt-oss-120b` LoRA checkpoints have already been trained. Reuse the appropriate existing checkpoints for evaluation and as the comparison baseline. Do not submit duplicate LoRA training or continuation jobs unless the user explicitly requests retraining. New training is needed for `gpt-oss-120b` full fine-tuning, Inkling LoRA, and Inkling full fine-tuning.
* Only production runs should be tracked to wandb; smoke tests and diagnostic runs should be tracked locally only.

## Stage 2: Reinforcement Learning
* The reinforcement learning stage builds on Stage 1 by enabling longer, RLVR-based exploration. 
* Stage 2 will consist of two stages: DPO and GRPO. 
  * In the DPO stage, trajectories are sampled from the model and scored based on a verifiable reward function. The highest-scoring trajectories serve as preferred pairs, while lower-scoring trajectories serve as dispreferred. Then, DPO is used to improve the generation probability of preferred trajectories.
  * In the GRPO stage, the same reward function is applied for RLVR.

# Tech Stack
This project exists on [OLCF's Frontier Supercomputer](https://docs.olcf.ornl.gov/systems/frontier_user_guide.html). The project uses the `/lustre/orion/syb111/world-shared/environments/pytorch-rocm` environment. The following packages should be used for this project:
* `transformers` and `pytorch` for model and dataset loading and training.
* `deepspeed` for model parallelism across GPUs and Nodes.
* `wandb` for logging training metrics.
* `vllm` is used as an inference engine.
We are using a `gpt-oss-120b` model as the base model for training, but also testing Thinking Machines Inkling as well. We are currently using LoRA for training, but this can change as later stages need more capacity.

# Shared Memory and Documentation
## Shared Memory
Additional guidance about specific parts of the project is included in `shared_memory/`.`shared_memory/human` contains human-written memos and guidance for certain parts of the project. The most recently dated files in this directory are the most relevant. The files in this repository are:
* `shared_memory/human/Memo - 11.06.2026 LLM Meeting and MoE Handbook.md`: Details feedback and takeways from the 11.06.2026 LLM meeting and the MoE handbook from huggingface. 
* `shared_memory/human/Memo - 11.19.2026 S2 v2 Training Results .md`: Details training results and takeaways from the S2 v2 corpus, with guidance on building the v3 corpus.
* `shared_memory/human/Memo - S2 v1 Training Update.md`: Details training results and takeawars from the S2 v1 corpus, with guidance on building the v2 corpus.
* `shared_memory/human/Memo - Training Takeaways and Struggles.md`: Details general thoughts, struggles, and takeaways surrounding the MENTOR-RL midtraining stage.
* `shared_memory/human/sft_for_rl_principles.md`: Details general principles for mid-training with SFT prior to reinforcement learning. 
* `shared_memory/human/Memo - 11.20.2026 LLM Meeting.md`: Input on the S2 v3 training results and other future work.
* `shared_memory/human/mentor-rl-methods.tex`: provides an overview of the entire mentor-rl project, including the multiplex lattice, context ontology, curriculum, and evaluation.

`shared_memory/agents` contains agent-written memory and guidance for certain parts of the project. Any markdown files written by an agent belong here. If any memory objects become obsolete, irrelevant, or outdated, they must be deleted.
* `shared_memory/agents/node_hours_summary.csv`, `node_hours_daily.csv`, and `node_hours_jobs.csv`: the Frontier node-hour ledger for one week of runs, currently Monday 2026-11-30 through Sunday 2026-12-06. It splits usage into training and eval/test and by model type, per day and per job, and projects how long the SYB114 allocation lasts at that week's rate. Read it before planning large jobs. `scripts/node_hour_ledger.py` writes it; run it with `/lustre/orion/syb111/proj-shared/Personal/krusepi/environments/mentor-hf-moe/bin/python` and pass `--start`/`--end` (Monday and Sunday) for another week.

## Other Documentation
* `site/curriculum-dashboard.html`: Contains a dashboard showing training results across corpus stages for `gpt-oss-120b` training runs. The dashboard is up to date with results as of 2026-12-07, including the S2 v6 validation results and both models' (gpt-oss-120b and Inkling) runs; the S2 v6 sealed test is pending.

# Conventions and Principles
* Do not edit this file without permission. 
* Code should be written and documented in a human-readable manner. 
* Avoid uneccessary tests, audits, or configuration files.
* `.slurm` files should be used for submitting jobs.
* Large jobs need the advisor's permission before they are submitted. A job is large when it is projected to use more than 10,000 node-hours at once, counted as nodes × requested time limit (for example, 1,024 nodes × 12 h = 12,288 node-hours). Before submitting one, ask the user to confirm that the advisor has approved it.
* If changes to a file are minimal, do not make a copy of the file. For example, we should have a single `v2_training.py` file where paths for a corpus version (`v1`, `v2`, `v3`, etc.) can be swapped out. 
* Work in this checkout. Do not create git worktrees or copies of the repository, including frozen launch snapshots, unless the user asks for one. If a task seems to need one (for example, because the checkout holds other sessions' uncommitted work), ask first. Delete any you were asked to make once no queued or current job uses it.
* Smoke, pilot, qualification, and other diagnostic runs write model weights (checkpoints, exports, and reload or I/O test models) under `data/world_model_v4/checkpoints/diagnostic_runs/`, which git ignores. For native pilots, set `NATIVE_OUTPUT_ROOT` there. `diagnostics/` holds only the small evidence a run leaves behind: receipts, verdict JSON, metrics, and logs.
* Once a diagnostic run's verdict is recorded and no queued or current job reads its weights, delete the weights and keep the evidence files.

## Stage 1 Conventions
* Production corpora sample contexts from the context lattice listed above and the full Ensembl 116 population. Each context's multiplex follows the lattice rule: its PEN layers define the gene universe, the non-PEN layers are induced on that universe, and all layers are stacked. Record each row's lattice context, ontology versions, and graph version. Sample throughout the task-eligible gene and graph space, covering identifiers and aliases, graph membership and absence, layer families and representations, degree ranges, connectivity patterns, and problem sizes as relevant to the stage. Verify that the source inventories cover the declared population. Reserve small curated graphs and gene panels for diagnostics.
* Declare the sampling population, sampling unit, target distribution, and selection probabilities before generation. Assign the task's source units to disjoint train/validation/test pools before sampling, then sample throughout the eligible training pool while preserving truthful execution against the full native sources. Compare sample coverage and relevant distributions with the source population. Record task restrictions, exclusions, token/size filters, and any deliberate stratification or rare-branch oversampling. Use faithful bounded or paged tasks where appropriate; never label a truncated neighborhood or result as complete.
* Measure semantic coverage per question type. Report distinct source subjects, scopes, directions, evidence states, and execution branches, with wording variations counted separately. Row count alone does not establish coverage; repeating a few source instances with new wording must not substitute for sampling the eligible population.
* Freeze context-level splits once, before any stage generates rows, and use them for every stage. Hold out whole networks: a held-out network never appears in a training multiplex, including the unions that contain it. Gene and pair split units apply within each context.
* Preserve each source's native representation. Keep source direction and decimal weights, and never store a directed source as undirected; label derived views, such as the undirected view used for random walks, as derived. Within one graph version, a layer name refers to exactly one network. The harness lists every layer of the question's multiplex with its directedness.
* A corpus uses only the prompt, tool, harness, and answer formats that the scored evaluator accepts. Add evaluator support before introducing a new format.
* A new corpus version is a new config, not new code. Each stage keeps one training launcher, one evaluation launcher, one trainer, one contract validator, and one submit script. Values that change between versions belong in that version's training and evaluation configs: corpus root, manifest and split hashes, row counts, maximum token counts, validation alarm panel, output root, and the previous run it inherits from.
* Code must not hard-code version values such as corpus IDs, file hashes, row counts, maximum token counts, or panel IDs. Read them from the config or the corpus manifest. Corpus assembly records split row counts and maximum token counts in the manifest so the trainer checks against it.
* A new version's config names the previous run's config in `previous_training_recipe`. The validator checks the unchanged settings (run settings, objective, parent checkpoint, tracking) against that config, so a new config states only what differs.
* Provenance comes from git and launch receipts, not from copies of files. Commit before submitting. The submit script records the commit and snapshots the pinned files into the receipt, and jobs run from that snapshot, so later edits cannot break a queued job. Reproduce an earlier run by checking out its commit. Delete a version-specific file once no queued or current run uses it; git history keeps it.
* Make a versioned copy of a file (for example `*_v4.py`) only when its behavior changes, such as a new loss contract or reasoning renderer, and say why in its docstring. A new corpus version alone never justifies a copy. Ask before adding one.
* The following objects are the tracking standard for all future training jobs, across stages, models, and fine-tuning modes. Publish eight loss curves: `train/loss`, `eval/loss`, and `train/nll/{reasoning,tool_call,structured_final}` plus `eval/nll/{reasoning,tool_call,structured_final}`. Preserve the training objective and pool segment NLL by real supervised tokens, excluding padding.
* Publish ten generation metrics in the same W&B as each training run: `generation/structured_accuracy`, `generation/structured_accuracy_se`, `generation/protected_structured_accuracy`, `generation/revised_structured_accuracy`, `generation/exact_tool_calls`, `generation/missing_call_rows`, `generation/wrong_result_rows`, `generation/format_error_rows`, `generation/length_limit_rows`, and `generation/alert_count`. These eight loss plus ten generation metrics replace the earlier ten-metric total limit. Use `global_step` for training/validation and `generation_global_step` for generation snapshots so delayed alarms remain aligned. Omit absent cohort/segment measurements rather than inventing zero values; keep detailed predictions and finer diagnostics local. Generated structured accuracy and tool-call correctness are distinct from teacher-forced token accuracy.
* Reasoning length should match the computation required for each question; simple questions, such as copy and lookup tasks, require less computation and less reasoning. More detailed questions, such as set question, require step-by-step reasoning traces that fully detail the process
* Reasoning traces should not leak any unseen information. For example, the first reasoning block of a failed tool call questions MUST NOT contain any information that the tool call failed, because the model hasn't actually made the tool call at this point. Reasoning traces should follow logically from the supplied context, user query, or existing tool call output in block 2.
* Reasoning traces should not contain any unncessary or boilerplate wording; all tokens should be directly related to the task at hand.
* Validation reasoning must match the reasoning style of the corpus version being trained. When a corpus version rewrites reasoning (for example, S2 v3), its validation split must be re-rendered in that version's style; carrying forward an earlier version's validation bytes is a build defect. Questions, answers, and tool calls stay fixed, and the test split stays sealed.
* Evaluate gains and regressions separately. Compare generated accuracy by family and type, and report previously wrong examples fixed versus previously correct examples broken on matched validation rows. Investigate substantial regressions even when overall accuracy improves.
* Separate monitoring from candidate selection. Use small generation panels for frequent monitoring, and broader validation panels covering source facts, wording, representations, and execution conditions for selecting corpus changes and checkpoints. Low teacher-forced loss alone does not establish generation accuracy.
* Recompute supervision whenever inputs change. New subjects, scopes, or bounds require regenerated calls, observations, results, provenance, and continuation decisions from the native runtime. Recompute dependent values on the new instance rather than copying them from a template.
* Verify traces independently of their constructor. Check source truth, visible-prefix decisions, case predicates, split separation, and generation budgets. Discard unsupported proposals rather than weakening checks to satisfy a quota.
* Distinguish corpus validation from model improvement. Structural checks establish that a candidate is valid; claim an accuracy improvement only after training and generation evaluation. Report coverage gaps and untested changes explicitly.

## Stage 2 Conventions
* These conventions will be added when Stage 1 is completed.
