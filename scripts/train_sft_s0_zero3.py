#!/usr/bin/env python3
"""Train S0/S1/S2 model comparisons with native DeepSpeed ZeRO-3 and CPU Adam.

Prepare token caches with --prepare-only before allocating GPUs. --tiny-model
exercises both actual architectures, LoRA/full updates, checkpointing, and export
using small random models; its outputs are explicitly marked as smoke artifacts.
Use --resume-from-checkpoint RUN/checkpoint-step-NNNNNN to resume at an optimizer
boundary, or add --export-only to export that checkpoint as HF/PEFT weights.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import timedelta
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import (
    assistant_loss, cache_identity, collate, configure_fine_tuning, deepspeed_config,
    enable_activation_checkpointing, ensure_padding_token,
    initialize_derived_buffers,
    epoch_order, evaluation_indices, export_weights, load_matrix,
    load_streamed_weights, local_update_samples, model_loader, parameter_count,
    prepare_cache, read_cache, select_arm, tiny_config, write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/world_model_s0_model_comparison.json")
    parser.add_argument("--expected-config-sha256")
    parser.add_argument("--method-id")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cache-workers", type=int, default=1,
                        help="Ordered CPU tokenization processes for --prepare-only.")
    parser.add_argument("--describe", action="store_true", help="Print launch resources without loading ML libraries.")
    parser.add_argument("--tiny-model", action="store_true")
    parser.add_argument("--tensor-parallel-size", type=int,
                        help="Override tensor parallelism for tiny qualification only.")
    parser.add_argument("--cpu-smoke", action="store_true", help="Exercise ZeRO-3 on CPU; requires --tiny-model.")
    parser.add_argument("--max-updates", type=int)
    parser.add_argument("--qualify-longest-batch", action="store_true",
                        help="Local-only native qualification: use the longest training rows for update two.")
    parser.add_argument("--run-seconds", type=int,
                        help="Checkpoint at an optimizer boundary after this wall-clock budget.")
    parser.add_argument("--alarm-every-updates", type=int,
                        help="Publish diagnostic generation snapshots at this optimizer-update cadence.")
    parser.add_argument("--alarm-root", type=Path, help="Immutable alarm exports, requests, and run identity.")
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--parent-export", type=Path)
    parser.add_argument("--parent-validation-report", type=Path)
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--export-dir", type=Path, help="New immutable destination for an export-only run.")
    parser.add_argument("--export-final", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if args.cache_workers < 1 or (not args.prepare_only and args.cache_workers != 1):
        parser.error("--cache-workers must be positive and is only used with --prepare-only")
    if args.max_updates is not None and args.max_updates < 1:
        parser.error("--max-updates must be positive")
    if args.qualify_longest_batch and (
            os.environ.get("WANDB_MODE") != "disabled" or args.max_updates is None
            or args.alarm_root or args.tiny_model):
        parser.error("Longest-batch qualification requires disabled W&B, bounded native updates, and no alarms")
    if args.run_seconds is not None and args.run_seconds < 1:
        parser.error("--run-seconds must be positive")
    if ((args.alarm_root is None) != (args.alarm_every_updates is None)
            or (args.alarm_every_updates is not None and args.alarm_every_updates < 1)):
        parser.error("--alarm-root and positive --alarm-every-updates are required together")
    if args.cpu_smoke and not args.tiny_model:
        parser.error("--cpu-smoke requires --tiny-model")
    if args.tensor_parallel_size is not None and (
            not args.tiny_model or args.tensor_parallel_size < 1):
        parser.error("--tensor-parallel-size requires --tiny-model and a positive size")
    if args.export_only and not args.resume_from_checkpoint:
        parser.error("--export-only requires --resume-from-checkpoint")
    if args.export_dir and not args.export_only:
        parser.error("--export-dir requires --export-only")
    if args.resume_from_checkpoint and (args.parent_export or args.parent_validation_report):
        parser.error("Resume restores the current run; parent initialization starts a new run")
    if args.parent_validation_report and not args.parent_export:
        parser.error("--parent-validation-report requires --parent-export")
    if not args.prepare_only and not args.method_id:
        parser.error("--method-id is required")
    if not (args.prepare_only or args.describe) and args.output_dir is None:
        parser.error("--output-dir is required")
    return args


def code_identity():
    names = [
        "scripts/train_sft_s0_zero3.py", "scripts/world_model_s0_zero3.py",
        "scripts/s0_zero3_experts.py", "scripts/s2_moe_checkpointing.py",
        "scripts/moe_consistent_routing.py", "scripts/tp_replica_state.py",
        "scripts/gpt_oss_memory_bounded.py",
        "scripts/world_model_s0_comparison.py",
        "runtime/world_model_training.py", "runtime/world_model/contract.py",
        "runtime/world_model_loss_metrics.py",
        "runtime/world_model/contract.yaml",
        "scripts/world_model_comparison_data.py", "scripts/world_model_comparison_handoff.py",
        "scripts/world_model_comparison_loss_segments.py",
        "scripts/world_model_comparison_runtime.py",
        "scripts/world_model_comparison_tracking.py",
        "scripts/inkling_training_memory.py",
        "scripts/inkling_zero3_fetch.py",
        "scripts/world_model_comparison_parallel.py", "scripts/tp_ep_autograd.py",
        "runtime/world_model/s2_production_adapter.py", "runtime/world_model/s2_production_replay.py",
        "runtime/world_model/s2_3_tokens.py", "runtime/world_model/s2_training_v3.py",
        "runtime/world_model/s2_training_v4.py",
        "runtime/world_model/s4/training.py", "runtime/world_model/s4/contract.py",
    ]
    return {name: file_sha256(ROOT / name) for name in names}


def validate_stack(matrix):
    versions = {name: importlib.metadata.version(name) for name in matrix["tested_stack"]}
    for name, actual in versions.items():
        if actual.split("+", 1)[0] != matrix["tested_stack"][name]:
            raise ValueError(f"Expected {name} {matrix['tested_stack'][name]}, found {actual}")
    return versions


def rank_zero_result(function, rank):
    """Run expensive file verification once and propagate failures to every rank."""
    import torch
    message = [None]
    if rank == 0:
        try:
            message[0] = {"value": function()}
        except Exception as error:
            message[0] = {"error": f"{type(error).__name__}: {error}"}
    torch.distributed.broadcast_object_list(message, src=0)
    if "error" in message[0]:
        raise ValueError(message[0]["error"])
    return message[0]["value"]


def empty_segment_totals(device):
    import torch
    from runtime.world_model_training import LOSS_SEGMENT_NAMES
    return torch.zeros((len(LOSS_SEGMENT_NAMES), 3), dtype=torch.float64, device=device)


def loss_telemetry_identity():
    from runtime.world_model_training import LOSS_SEGMENT_NAMES, LOSS_SEGMENT_SCHEMA_VERSION
    from scripts.world_model_comparison_loss_segments import LOSS_SEGMENT_SCHEMA_VERSION as ANNOTATION_SCHEMA
    return {"schema_version": LOSS_SEGMENT_SCHEMA_VERSION,
        "annotation_schema_version": ANNOTATION_SCHEMA,
        "segments": list(LOSS_SEGMENT_NAMES.values()),
        "objective": "equal_example_mean_of_uniform_assistant_token_nll",
        "segment_normalization": "pooled_supervised_tokens_excluding_batch_padding"}


def reduce_loss_segment_metrics(totals, prefix, *, group=None):
    """Pool true-token sums once across the ZeRO data-parallel world."""
    import torch
    from runtime.world_model_loss_metrics import summarize_segment_totals
    from runtime.world_model_training import LOSS_SEGMENT_SCHEMA_VERSION
    from scripts.world_model_comparison_loss_segments import LOSS_SEGMENT_SCHEMA_VERSION as ANNOTATION_SCHEMA
    if prefix not in {"train", "eval"}:
        raise ValueError("Unknown loss metric prefix")
    reduced = totals.clone()
    torch.distributed.all_reduce(reduced, group=group)
    segments = summarize_segment_totals(reduced)
    result = {"loss_segment_schema_version": LOSS_SEGMENT_SCHEMA_VERSION,
              "loss_annotation_schema_version": ANNOTATION_SCHEMA, "loss_segments": segments}
    for name in ("reasoning", "tool_call", "structured_final"):
        if segments[name]["nll"] is not None:
            result[f"{prefix}/nll/{name}"] = segments[name]["nll"]
    return result


def evaluate(engine, rows, pad_token_id, rank, world, *, return_segments=False, group=None,
             loss_function=assistant_loss):
    import torch
    engine.eval()
    sums = torch.zeros(2, dtype=torch.float64, device=engine.device)
    segment_totals = empty_segment_totals(engine.device) if return_segments else None
    nonfinite_rows = 0
    with torch.no_grad():
        for index, real in evaluation_indices(len(rows), rank, world):
            module = getattr(engine, "module", engine)
            if hasattr(module, "_routing_replay_statistics"):
                module._routing_replay_statistics["context"] = {
                    "phase": "validation", "row_index": index, "real_row": bool(real)}
            batch = collate([rows[index]], pad_token_id, engine.device, return_segments=return_segments)
            inputs, labels = batch[:2]
            if return_segments:
                values, totals = loss_function(engine(**inputs, use_cache=False).logits, labels, segments=batch[2])
                value = values[0]
            else:
                value = loss_function(engine(**inputs, use_cache=False).logits, labels)[0]
            if not torch.isfinite(value):
                if nonfinite_rows < 2:
                    print(json.dumps({"event": "validation_nonfinite_row",
                        "global_rank": torch.distributed.get_rank(), "dp_rank": rank,
                        "row_index": index, "real_row": bool(real),
                        "input_tokens": labels.shape[1],
                        "supervised_targets": int((labels[:, 1:] != -100).sum()),
                        "loss": str(value.item())}), file=sys.stderr, flush=True)
                nonfinite_rows += 1
            # All ranks still run padding forwards for ZeRO/TP collectives,
            # but zero multiplication cannot exclude NaN or infinity.
            if real:
                sums[0] += value.double()
                if return_segments:
                    segment_totals.add_(totals)
            sums[1] += real
    torch.distributed.all_reduce(sums, group=group)
    # Each tensor-parallel rank reduces over its own data-parallel group, and
    # TP replicas can differ in the last bits of their logits (S3 v1 job
    # 6136060: TP rank 4 had 0.18358718938 against rank 0's 0.18358735154).
    # Every rank adopts global rank 0's sums so the loss, the best-checkpoint
    # choice and the state each TP rank saves match rank 0's receipt.
    torch.distributed.broadcast(sums, src=0)
    loss_sum, row_count = sums.tolist()
    if row_count != len(rows):
        raise ValueError(f"Validation row count mismatch: observed={row_count!r}, "
                         f"expected={len(rows)}, loss_sum={loss_sum!r}")
    if not math.isfinite(loss_sum):
        raise FloatingPointError(f"Validation loss sum is nonfinite: loss_sum={loss_sum!r}, "
                                 f"rows={row_count!r}, expected={len(rows)}")
    engine.train()
    loss = (sums[0] / sums[1]).item()
    return (loss, reduce_loss_segment_metrics(segment_totals, "eval", group=group)) if return_segments else loss


def save_checkpoint(engine, output, state, rank):
    import torch
    tag = f"checkpoint-step-{state['step']:06d}"
    checkpoint = output / tag
    status = [None]
    if rank == 0:
        status[0] = "complete" if (checkpoint / "CHECKPOINT_COMPLETE").is_file() else (
            "incomplete" if checkpoint.exists() else "new"
        )
    torch.distributed.broadcast_object_list(status, src=0)
    if status[0] == "incomplete":
        raise FileExistsError(f"Incomplete checkpoint already exists: {checkpoint}")
    if status[0] == "new":
        engine.save_checkpoint(str(output), tag=tag, client_state=state, exclude_frozen_parameters=False)
        rng = {"python": random.getstate(), "torch": torch.get_rng_state()}
        if engine.device.type == "cuda":
            rng["cuda"] = torch.cuda.get_rng_state()
        torch.save(rng, checkpoint / f"rng-rank-{rank:05d}.pt")
        torch.distributed.barrier()
        if rank == 0:
            write_json(checkpoint / "comparison_state.json", state)
            marker = checkpoint / "CHECKPOINT_COMPLETE.tmp"
            marker.write_text("complete\n")
            marker.replace(checkpoint / "CHECKPOINT_COMPLETE")
        torch.distributed.barrier()
    return tag


def prune_recovery_checkpoints(output, state, keep):
    """Retain recent complete recovery states and the validation-selected state.

    The caller synchronizes all ranks after a successful save. Incomplete
    writes are never candidates for retention pruning.
    """
    complete = sorted(path for path in output.glob("checkpoint-step-*")
                      if (path / "CHECKPOINT_COMPLETE").is_file())
    retained = {path.name for path in complete[-keep:]} | {state.get("best_tag")}
    for path in complete:
        if path.name not in retained:
            shutil.rmtree(path)


def recovery_checkpoint_policy(settings):
    policy = settings.get("recovery_checkpoint", {})
    if not policy:
        return None
    if (set(policy) != {"interval_seconds", "keep", "save_first_update"}
            or type(policy["interval_seconds"]) is not int or policy["interval_seconds"] < 1
            or type(policy["keep"]) is not int or policy["keep"] < 2
            or type(policy["save_first_update"]) is not bool):
        raise ValueError("Recovery checkpoints require a positive interval, at least two states, and a boolean first-update policy")
    return policy


def main():
    invocation_started = time.monotonic()
    phase_seconds = {}
    phase_counts = {}

    @contextmanager
    def measure_phase(name):
        started = time.monotonic()
        try:
            yield
        finally:
            phase_seconds[name] = phase_seconds.get(name, 0.0) + time.monotonic() - started
            phase_counts[name] = phase_counts.get(name, 0) + 1

    args = parse_args()
    matrix, baseline = load_matrix(args.config, args.expected_config_sha256)
    if args.prepare_only:
        names = [select_arm(matrix, args.method_id)["model"]] if args.method_id else list(matrix["models"])
        for name in names:
            print(prepare_cache(matrix, baseline, name, workers=args.cache_workers), flush=True)
        return
    arm = select_arm(matrix, args.method_id)
    recovery_policy = recovery_checkpoint_policy(matrix["shared_settings"])
    checkpointing_policy = matrix["shared_settings"].get("activation_checkpointing_overrides", {}).get(
        arm["model"], matrix["shared_settings"]["activation_checkpointing"])
    stage = matrix.get("stage", "s0")
    if args.describe:
        world = arm["proposed_topology"]["dp"] * arm["proposed_topology"]["tp"]
        print(json.dumps({"method_id": arm["method_id"], "nodes": world // 8,
                          "world_size": world, "matrix_sha256": file_sha256(args.config)}))
        return
    if stage == "s0" and args.parent_export:
        raise ValueError("S0 starts from original model weights")
    if stage != "s0" and not (args.tiny_model or args.parent_export or args.resume_from_checkpoint):
        raise ValueError("S1/S2 require --parent-export and its passing validation report")
    if args.cpu_smoke:
        os.environ["DS_ACCELERATOR"] = "cpu"
    from scripts.world_model_comparison_runtime import configure_training_environment
    runtime_environment = configure_training_environment(arm["model"])
    if checkpointing_policy == "reentrant_with_consistent_routing_v3" and not args.cpu_smoke:
        if os.environ.get("NCCL_PROTO") != "Simple":
            raise ValueError("Canonical router qualification requires the verified NCCL_PROTO=Simple transport")
        runtime_environment["NCCL_PROTO"] = os.environ["NCCL_PROTO"]
    import torch
    import deepspeed
    import transformers
    from transformers.initialization import no_init_weights
    from deepspeed.utils import set_z3_leaf_modules

    versions = validate_stack(matrix)
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world))
    tp_size = args.tensor_parallel_size or (1 if args.tiny_model else arm["proposed_topology"]["tp"])
    if not args.tiny_model and world != arm["proposed_topology"]["dp"] * tp_size:
        raise ValueError("Allocated ranks differ from the selected ZeRO-3 arm")
    if not args.cpu_smoke:
        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError("Production and GPU smoke runs require ROCm GPUs")
        local_rank = 0 if torch.cuda.device_count() == 1 else local_rank
        torch.cuda.set_device(local_rank)
    os.environ["LOCAL_RANK"] = str(local_rank)
    # TP/DP sub-groups use the world timeout: Inkling checkpoint streaming
    # takes 45+ minutes, and its TP slices finish at different times.
    timeout = timedelta(minutes=60)
    deepspeed.init_distributed(
        dist_backend="gloo" if args.cpu_smoke else "nccl", auto_mpi_discovery=False,
        timeout=timeout,
    )
    parallel = None
    if tp_size > 1:
        from scripts.world_model_comparison_parallel import create_parallel_topology
        parallel = create_parallel_topology(tp_size, timeout=timeout)
    dp_rank = parallel.dp_rank if parallel is not None else rank
    dp_size = parallel.dp_size if parallel is not None else world
    dp_group = parallel.dp_group if parallel is not None else None
    seed = matrix["shared_settings"]["seed"]
    random.seed(seed)
    torch.manual_seed(seed)
    if not args.cpu_smoke:
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    spec = matrix["models"][arm["model"]]
    model_path = (ROOT / spec["path"]).resolve()
    for name, field in (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")):
        if file_sha256(model_path / name) != spec[field]:
            raise ValueError(f"Pinned model metadata changed: {name}")
    # Only rank zero hashes the large cache; every rank maps the same immutable
    # files without deserializing hundreds of thousands of rows into RAM.
    if args.tiny_model:
        from scripts.world_model_comparison_data import smoke_data
        data, cache_key = rank_zero_result(lambda: smoke_data(
            matrix, baseline, arm["model"], train_rows=dp_size * 4 - 1), rank)
    else:
        rank_zero_result(lambda: read_cache(matrix, baseline, arm["model"])[1], rank)
        data, cache_key = read_cache(matrix, baseline, arm["model"], verify_files=False)
    longest_indices = None
    if args.qualify_longest_batch:
        if args.max_updates >= math.ceil(len(data["train"]) / matrix["shared_settings"]["global_batch_size"]):
            raise ValueError("A qualification must stop before completing an epoch")
        longest_indices = rank_zero_result(lambda: sorted(
            range(len(data["train"])), key=lambda i: (-len(data["train"][i]["input_ids"]), i))[:dp_size], rank)
    parent_identity = None
    from scripts.world_model_comparison_tracking import (
        alarm_policy, initialize_training_run, log_training_metrics,
        publish_alarm_request, tracking_identity, write_alarm_run_identity,
    )
    if args.parent_export:
        from scripts.world_model_comparison_handoff import validate_parent_export
        parent_identity = rank_zero_result(lambda: validate_parent_export(
            args.parent_export, matrix, arm, allow_tiny=args.tiny_model,
            parent_validation_report=args.parent_validation_report,
        ), rank)
    elif args.resume_from_checkpoint:
        saved = rank_zero_result(lambda: json.loads(
            (args.resume_from_checkpoint / "comparison_state.json").read_text()), rank)
        parent_identity = saved.get("initialization")
    identity = {
        "matrix_sha256": file_sha256(args.config), "method_id": arm["method_id"],
        "world_size": world, "cache_key": cache_key, "tiny_model": args.tiny_model,
        "execution_device": "cpu" if args.cpu_smoke else "rocm",
        "code_sha256": code_identity(), "stack": versions,
        "stage": stage, "model": arm["model"], "mode": arm["mode"], "lora": arm["lora"],
        "model_identity": {name: spec[name] for name in ("config_sha256", "index_sha256")},
        "tokenizer_hashes": cache_identity(matrix, baseline, arm["model"])["tokenizer_hashes"],
        "initialization": parent_identity,
        "tracking": tracking_identity(),
        "loss_telemetry": loss_telemetry_identity(),
        "alarm_policy": alarm_policy(args.alarm_root, args.alarm_every_updates),
        "memory_policy": ("inkling_cpu_parameters_guarded_fetch_bounded_attention_unsplit_buffers_v3"
                          if arm["model"] == "inkling" else "native_zero3_v1"),
        "activation_checkpointing": checkpointing_policy,
        "recovery_checkpoint_policy": recovery_policy,
        "diagnostic_longest_batch": longest_indices,
    }
    if parallel is not None:
        identity["parallelism"] = {"schema": "mentor-comparison-expert-tp-zero3-v1",
                                   "tp_size": tp_size, "dp_size": dp_size,
                                   "attention": "replicated", "expert_intermediate": "sharded"}
    if args.resume_from_checkpoint:
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("Resume model, data, code, mode, or world size changed")
        if args.resume_from_checkpoint.resolve().parent != args.output_dir.resolve():
            raise ValueError("Resume output must be the checkpoint's existing run directory")
    ds_config = deepspeed_config(matrix, arm, dp_size, smoke=args.tiny_model)
    batch = ds_config["train_batch_size"]
    if args.cpu_smoke:
        # A 200k-token vocabulary makes CPU-only communication/checkpoint tests
        # unnecessarily expensive. Preserve the masks on a short prefix/tail,
        # mapping token IDs into the toy vocabulary. GPU smoke uses native IDs.
        for rows in data.values():
            for row in rows:
                positions = sorted(set(range(min(8, len(row["input_ids"])))) | set(
                    range(max(0, len(row["input_ids"]) - 24), len(row["input_ids"]))
                ))
                row["input_ids"] = [row["input_ids"][i] % 64 for i in positions]
                row["completion_mask"] = [row["completion_mask"][i] for i in positions]
                row["loss_segments"] = [row["loss_segments"][i] for i in positions]
    epochs = matrix["shared_settings"]["num_train_epochs"]
    updates_per_epoch = math.ceil(len(data["train"]) / batch)
    total_steps = epochs * updates_per_epoch
    max_steps = min(total_steps, args.max_updates or (2 if args.tiny_model else total_steps))
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True)
    ensure_padding_token(tokenizer, config)
    if args.cpu_smoke:
        tokenizer.pad_token_id = 0
    config.use_cache = False
    config.get_text_config().use_cache = False
    config.get_text_config().output_router_logits = False
    if args.tiny_model:
        config = tiny_config(config, vocab_size=64 if args.cpu_smoke else None)
    native_config = config
    if parallel is not None:
        from scripts.world_model_comparison_parallel import local_model_config
        config = local_model_config(native_config, tp_size)
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / "CHECKPOINT_COMPLETE").is_file():
        raise ValueError("Resume checkpoint is incomplete")
    # Construct directly under zero.Init. HF's from_pretrained ZeRO-3 branch
    # merges/converts all source shards before copying, which is too large here.
    with deepspeed.zero.Init(config_dict_or_path=ds_config, dtype=torch.bfloat16,
                             data_parallel_group=dp_group, mpu=parallel):
        with no_init_weights():
            model = model_loader(config).from_config(
                config, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager",
            )
    if args.tiny_model and not args.resume_from_checkpoint:
        from scripts.world_model_s0_zero3 import initialize_tiny_weights
        initialize_tiny_weights(model, parallel=parallel)
    initialize_derived_buffers(model)
    if not args.resume_from_checkpoint:
        if args.parent_export and arm["mode"] == "full":
            from scripts.world_model_comparison_handoff import load_parent_full_weights
            load_parent_full_weights(model, args.parent_export, rank, parallel=parallel)
        elif not args.tiny_model:
            load_streamed_weights(model, model_path, rank, parallel=parallel)
    torch.manual_seed(seed)
    model = configure_fine_tuning(model, arm)
    # S2 v6 rows reach 8K tokens. TP replicates attention, so HF's eager
    # GPT-OSS attention holds several (64, T, T) tensors per layer, and the
    # loss keeps fp32 copies of the (T, 201,088) logits: 38 GiB above baseline
    # for one 8,167-token row, versus 8 GiB with the blockwise forms
    # (diagnostics/s2_v6_lora_tp_divergence/mem_probe.py).
    loss_function = assistant_loss
    memory_policy = matrix["shared_settings"].get("gpt_oss_memory_policy")
    if memory_policy is not None:
        if memory_policy != "bounded_attention_and_loss_v1" or arm["model"] != "gpt_oss_120b":
            raise ValueError(f"Unsupported GPT-OSS memory policy: {memory_policy}")
        from scripts.gpt_oss_memory_bounded import bounded_assistant_loss, install_chunked_attention
        install_chunked_attention()
        loss_function = bounded_assistant_loss
    model._comparison_original_config = native_config
    if parallel is not None:
        from scripts.world_model_comparison_parallel import install_training_tp
        install_training_tp(model, parallel)
    if args.parent_export and arm["mode"] == "lora":
        from scripts.world_model_comparison_handoff import load_parent_adapter
        load_parent_adapter(model, args.parent_export, rank, parallel=parallel)
    routing_handles = enable_activation_checkpointing(model, policy=checkpointing_policy,
        tp_group=parallel.tp_group if parallel is not None else None)
    leaves = set_z3_leaf_modules(model, ["GptOssExperts", "InklingExperts"], raise_if_not_found=True)
    trainable = sum(parameter_count(p) for p in model.parameters() if p.requires_grad)
    if parallel is not None:
        unique = sum(parameter_count(p) for p in model.parameters() if p.requires_grad
                     and (getattr(p, "model_parallel", False) or parallel.tp_rank == 0))
        count = torch.tensor(unique, dtype=torch.int64,
                             device="cpu" if args.cpu_smoke else torch.device("cuda", local_rank))
        torch.distributed.all_reduce(count, group=parallel.tp_group)
        trainable = int(count.item())
    # DeepSpeed casts ordinary buffers with module.bfloat16(). Restore explicit
    # FP32 buffers, such as Inkling's routing correction bias, afterward.
    fp32_buffers = {name: value.clone() for name, value in model.named_buffers() if value.dtype == torch.float32}
    scheduler = lambda optimizer: transformers.get_scheduler(
        "cosine", optimizer=optimizer,
        num_warmup_steps=math.ceil(total_steps * matrix["shared_settings"]["warmup_ratio"]),
        num_training_steps=total_steps,
    )
    engine, _, _, _ = deepspeed.initialize(
        model=model, model_parameters=[p for p in model.parameters() if p.requires_grad],
        config=ds_config, lr_scheduler=scheduler, dist_init_required=False,
        mpu=parallel,
    )
    if arm["model"] == "inkling":
        from scripts.inkling_zero3_fetch import install_fetch_padding_guard
        install_fetch_padding_guard(model)
        if not args.cpu_smoke and torch.cuda.memory_stats().get("max_split_size") != 256 * 1024 * 1024:
            raise RuntimeError("Inkling requires the qualified 256 MiB allocator split limit")
    for name, value in fp32_buffers.items():
        parent_name, _, field = name.rpartition(".")
        model.get_submodule(parent_name)._buffers[field] = value.to(engine.device)
    del fp32_buffers
    # Replicated attention/embedding/router state must stay identical across TP
    # ranks; each TP rank otherwise steps its own DP-reduced copy (job 6193009).
    replicas = None
    if parallel is not None and parallel.tp_size > 1:
        from scripts.tp_replica_state import TPReplicaState
        replicas = TPReplicaState(model, parallel)
    output = args.output_dir.resolve()
    state = dict(identity, epoch=0, next_update=0, step=0,
                 completed_training=False, logical_rows_seen=0, padding_rows_seen=0,
                 best_validation_loss=None, best_tag=None,
                 run_id=f"{arm['method_id']}-{'smoke' if args.tiny_model else 'train'}-{os.environ.get('SLURM_JOB_ID', output.name)}")
    resume_verification = None
    if args.resume_from_checkpoint:
        checkpoint = args.resume_from_checkpoint.resolve()
        saved = json.loads((checkpoint / "comparison_state.json").read_text())
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("Resume model, data, code, mode, or world size changed")
        if checkpoint.parent != output:
            raise ValueError("Resume output must be the checkpoint's existing run directory")
        loaded, restored = engine.load_checkpoint(str(output), tag=checkpoint.name, load_module_strict=True)
        if loaded is None:
            raise RuntimeError("DeepSpeed did not restore the checkpoint")
        # DeepSpeed 0.18 also returns frozen-parameter tensors in client state.
        # Retain only our JSON metadata and verify it against the complete receipt.
        state = {key: restored[key] for key in saved}
        if state != saved:
            raise ValueError("DeepSpeed checkpoint metadata differs from its receipt")
        if engine.global_steps != state["step"]:
            raise ValueError("DeepSpeed optimizer update count differs from the saved training step")
        optimizer_steps = sorted({int(value["step"]) for value in engine.optimizer.optimizer.state.values()
                                  if "step" in value})
        if optimizer_steps != [state["step"]]:
            raise ValueError(f"Restored Adam steps differ from the saved training step: {optimizer_steps}")
        resume_verification = {"checkpoint": str(checkpoint), "global_steps": engine.global_steps,
                               "optimizer_steps": optimizer_steps}
        rng = torch.load(checkpoint / f"rng-rank-{rank:05d}.pt", map_location="cpu", weights_only=False)
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if "cuda" in rng:
            torch.cuda.set_rng_state(rng["cuda"])
    else:
        if rank == 0:
            output.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(args.config, output / "comparison_config.json")
            write_json(output / "deepspeed_config.json", ds_config)
            write_json(output / "run_identity.json", dict(identity, trainable_parameters=trainable,
                expert_leaf_modules=len(leaves), runtime_environment=runtime_environment))
        torch.distributed.barrier()
    if replicas is not None:
        replicas.verify("resume" if args.resume_from_checkpoint else "start",
                        moments=bool(args.resume_from_checkpoint))
    if args.export_only:
        summary_path = output / "training_summary.json"
        completion = None
        if summary_path.is_file() and not state["completed_training"]:
            from scripts.world_model_comparison_handoff import validate_completed_run_summary
            summary = json.loads(summary_path.read_text())
            if summary.get("completed_training"):
                rank_zero_result(lambda: validate_completed_run_summary(state, summary), rank)
                completion = summary_path
        destination = args.export_dir or output / f"export-{args.resume_from_checkpoint.name}"
        export_weights(model, tokenizer, destination, rank, state,
                       completed_run_summary=completion, parallel=parallel)
        torch.distributed.destroy_process_group()
        return
    wandb_run = None
    if rank == 0:
        if args.alarm_root:
            write_alarm_run_identity(args.alarm_root, state, output)
        wandb_run = initialize_training_run(state, dict(identity, settings=matrix["shared_settings"],
            arm=arm, trainable_parameters=trainable), output)

    def record(metrics):
        if rank == 0:
            print(json.dumps(metrics), flush=True)
            with (output / "metrics.jsonl").open("a") as stream:
                stream.write(json.dumps(metrics) + "\n")
            log_training_metrics(wandb_run, metrics, state["step"])

    def publish_generation_snapshot(destination=None):
        if not args.alarm_root:
            return
        if destination is None:
            destination = args.alarm_root.resolve() / "exports" / f"step-{state['step']:06d}"
            with measure_phase("export"):
                export_weights(model, tokenizer, destination, rank, state, parallel=parallel)
        rank_zero_result(lambda: publish_alarm_request(args.alarm_root, destination, state), rank)

    def validate_and_save(event):
        with measure_phase("validation"):
            validation_loss, segments = evaluate(engine, data["validation"], tokenizer.pad_token_id,
                                                 dp_rank, dp_size, return_segments=True, group=dp_group,
                                                 loss_function=loss_function)
        record({"step": state["step"], "eval/loss": validation_loss,
                "event": event, **segments})
        if state["best_validation_loss"] is None or validation_loss < state["best_validation_loss"]:
            state["best_validation_loss"] = validation_loss
            state["best_tag"] = f"checkpoint-step-{state['step']:06d}"
        with measure_phase("checkpoint"):
            save_checkpoint(engine, output, state, rank)
        if recovery_policy:
            rank_zero_result(lambda: prune_recovery_checkpoints(output, state, recovery_policy["keep"]), rank)

    phase_seconds["initialization"] = time.monotonic() - invocation_started
    phase_counts["initialization"] = 1
    if not args.resume_from_checkpoint:
        with measure_phase("initial_validation"):
            initial_loss, segments = evaluate(engine, data["validation"], tokenizer.pad_token_id,
                                              dp_rank, dp_size, return_segments=True, group=dp_group,
                                              loss_function=loss_function)
        record({"step": state["step"], "eval/loss": initial_loss,
                "event": "validation_before_training", **segments})
    started = time.monotonic()
    last_recovery_save = started
    eval_steps = matrix["shared_settings"].get("eval_steps", 0)
    engine.train()
    budget_stop = False
    initial_step = state["step"]
    for epoch in range(state["epoch"], epochs):
        order = epoch_order(len(data["train"]), seed, epoch)
        first = state["next_update"] if epoch == state["epoch"] else 0
        for update in range(first, updates_per_epoch):
            if state["step"] >= max_steps:
                break
            losses = torch.zeros(1, dtype=torch.float64, device=engine.device)
            update_started = time.monotonic()
            segment_totals = empty_segment_totals(engine.device)
            real_rows = min(batch, len(order) - update * batch)
            gradient_sync = None
            for index, weight in local_update_samples(order, update, batch, dp_rank, dp_size):
                if longest_indices is not None and state["step"] == 1:
                    index = longest_indices[dp_rank]
                if hasattr(model, "_routing_replay_statistics"):
                    model._routing_replay_statistics["context"] = {
                        "phase": "train", "update": state["step"] + 1, "row_index": index,
                        "row_id": data["train"][index].get("id", data["train"][index].get("row_id")),
                    }
                inputs, labels, segments = collate([data["train"][index]], tokenizer.pad_token_id,
                                                   engine.device, return_segments=True)
                values, totals = loss_function(engine(**inputs, use_cache=False).logits, labels, segments=segments)
                loss = values.mean()
                # The gradient's batch/real-row correction is not a token
                # multiplicity. Count each true row once and exclude dummies.
                if weight > 0:
                    segment_totals.add_(totals)
                finite = torch.isfinite(loss).to(torch.int32)
                torch.distributed.all_reduce(finite, op=torch.distributed.ReduceOp.MIN)
                if not finite.item():
                    raise FloatingPointError("Nonfinite training loss")
                losses += loss.detach().double() * weight
                engine.backward(loss * weight)
                if replicas is not None and engine.is_gradient_accumulation_boundary():
                    gradient_sync = replicas.canonicalize_gradients()
                engine.step()
                del loss, inputs, labels, segments, values, totals
            if replicas is not None:
                replicas.verify(f"update {state['step'] + 1}")
            state.update(step=state["step"] + 1, epoch=epoch, next_update=update + 1)
            state["logical_rows_seen"] += real_rows
            state["padding_rows_seen"] += batch - real_rows
            state["completed_training"] = state["step"] == total_steps
            torch.distributed.all_reduce(losses, group=dp_group)
            update_seconds = time.monotonic() - update_started
            phase_seconds["training"] = phase_seconds.get("training", 0.0) + update_seconds
            phase_counts["training"] = phase_counts.get("training", 0) + 1
            record({"step": state["step"], "epoch": epoch,
                    "train/loss": (losses / batch).item(),
                    "train/learning_rate": engine.get_lr()[0],
                    "train/real_rows": real_rows,
                    "train/elapsed_seconds": time.monotonic() - started,
                    "train/update_seconds": update_seconds,
                    **({"train/tp_gradient_sync_max_abs_change": gradient_sync["max_abs_change"],
                        "train/tp_gradient_sync_max_abs_gradient": gradient_sync["max_abs_gradient"]}
                       if gradient_sync else {}),
                    **reduce_loss_segment_metrics(segment_totals, "train", group=dp_group)})
            if (eval_steps and state["step"] % eval_steps == 0
                    and state["step"] < max_steps and update + 1 < updates_per_epoch):
                validate_and_save("validation_after_updates")
            if (args.alarm_every_updates and state["step"] % args.alarm_every_updates == 0
                    and state["step"] < max_steps):
                publish_generation_snapshot()
            if recovery_policy and state["step"] < max_steps:
                # Rank zero chooses the boundary: clocks and I/O timing may
                # differ between ranks, while ZeRO checkpointing is collective.
                due = [None]
                if rank == 0:
                    due[0] = ((state["step"] == 1 and recovery_policy["save_first_update"])
                              or time.monotonic() - last_recovery_save >= recovery_policy["interval_seconds"])
                torch.distributed.broadcast_object_list(due, src=0)
                if due[0]:
                    with measure_phase("checkpoint"):
                        tag = save_checkpoint(engine, output, state, rank)
                    rank_zero_result(lambda: prune_recovery_checkpoints(output, state, recovery_policy["keep"]), rank)
                    last_recovery_save = time.monotonic()
                    if rank == 0:
                        print(json.dumps({"event": "recovery_checkpoint", "step": state["step"], "checkpoint": tag}), flush=True)
            if args.run_seconds:
                elapsed = torch.tensor(time.monotonic() - invocation_started, device=engine.device)
                torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
                budget_stop = elapsed.item() >= args.run_seconds
                if budget_stop:
                    break
        if state["next_update"] == updates_per_epoch:
            state.update(epoch=epoch + 1, next_update=0)
        # Budget continuations do not introduce extra selection checkpoints.
        # Epoch and scheduled validation boundaries remain identical across arms.
        if not budget_stop or state["next_update"] == 0:
            validate_and_save("validation_after_epoch_or_stop")
        if state["step"] >= max_steps or budget_stop:
            break
    with measure_phase("checkpoint"):
        final_tag = save_checkpoint(engine, output, state, rank)
    if (args.export_final or args.alarm_root) and (
            not budget_stop or state["completed_training"] or state["step"] >= max_steps):
        final_export = output / f"export-{final_tag}"
        with measure_phase("export"):
            export_weights(model, tokenizer, final_export, rank, state, parallel=parallel)
        publish_generation_snapshot(final_export)
    routing_replay = getattr(model, "_routing_replay_statistics", None)
    if routing_replay is not None and parallel is not None:
        # Every rank of a TP group counts that group's adopted rank-0 routes;
        # summing over the world and dividing by TP size totals all groups.
        adopted = torch.tensor([routing_replay.get("tp_route_adoptions", 0),
                                routing_replay.get("tp_route_adopted_tokens", 0)],
                               dtype=torch.int64, device=engine.device)
        torch.distributed.all_reduce(adopted)
        routing_replay = dict(routing_replay,
                              all_groups_tp_route_adoptions=int(adopted[0]) // parallel.tp_size,
                              all_groups_tp_route_adopted_tokens=int(adopted[1]) // parallel.tp_size)
    if rank == 0:
        prune_recovery_checkpoints(output, state, recovery_policy["keep"] if recovery_policy else 1)
        write_json(output / "training_summary.json", dict(
            state, final_checkpoint=final_tag,
            completed_training=state["step"] == total_steps,
            row_exposures=state["logical_rows_seen"],
            physical_row_exposures=state["step"] * batch, global_batch_size=batch,
            curriculum_promotion_eligible=False, sealed_test_opened=False,
            stopped_for_walltime=budget_stop, invocation_updates=state["step"] - initial_step,
            total_training_steps=total_steps, updates_per_epoch=updates_per_epoch,
            phase_seconds=phase_seconds, phase_counts=phase_counts,
            invocation_seconds=time.monotonic() - invocation_started,
            runtime_environment=runtime_environment,
            activation_offload=(model._inkling_memory_policy.snapshot()
                                if arm["model"] == "inkling" else None),
            routing_replay=routing_replay,
            resume_verification=resume_verification,
        ))
        if wandb_run is not None:
            wandb_run.finish()
    torch.distributed.barrier()
    torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
