#!/usr/bin/env python3
"""Stream real base-model weights into the TP/ZeRO-3 layout and check them.

Follows the trainer from process-group creation through its first TP
collective (the trainable-parameter count), on fewer data-parallel replicas
than production. It reports how long each TP slice's checkpoint reader takes
and how far apart the ranks finish. On one non-reader rank per TP slice, it
checks that a TP-sharded parameter, a replicated parameter, and a checkpoint
buffer equal the source checkpoint, and that every buffer matches across the
slice's replicas. No training data is read and no optimizer is built.

Launch 8 ranks per node under scripts/world_model_comparison_runtime.py, with
at least tp_size nodes so that each TP slice's reader has its own node, as in
production.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import (
    configure_fine_tuning, deepspeed_config, ensure_padding_token, gathered,
    initialize_derived_buffers, load_matrix, load_streamed_weights, model_loader,
    parameter_count, select_arm,
)


def source_locations(model, model_path):
    """Map each model tensor name to its (checkpoint key, shard), from headers only."""
    from scripts.world_model_s0_zero3 import converted_weights
    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    locations = {}
    for key, converted in converted_weights(model, model_path, metadata_only=True):
        for name in converted:
            locations[name] = (key, index[key])
    return locations


def expected_slice(model, model_path, name, key, shard, parallel, dtype):
    """Convert one checkpoint tensor as the loader does and take this rank's TP slice."""
    from safetensors import safe_open
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.integrations.deepspeed import _apply_weight_conversions_to_state_dict
    from scripts.world_model_comparison_parallel import shard_parameter
    mapping = get_checkpoint_conversion_mapping(model.config.model_type) or []
    with safe_open(model_path / shard, framework="pt", device="cpu") as source:
        tensor = source.get_tensor(key)
    converted = _apply_weight_conversions_to_state_dict(model, {key: tensor}, mapping) if mapping else {key: tensor}
    # The loader casts to the destination's dtype (bf16 weights, some FP32 buffers).
    return shard_parameter(model, name, converted[name], parallel).to(dtype)


def choose_tensors(model, locations, parallel):
    """Pick the smallest sharded and replicated parameters of at least 1M values, and a checkpoint buffer."""
    from scripts.world_model_comparison_parallel import native_parameter_shape
    sharded, replicated = [], []
    for name, parameter in model.named_parameters():
        local = tuple(getattr(parameter, "ds_shape", parameter.shape))
        size = parameter_count(parameter)
        if name not in locations or size < 1_000_000:
            continue
        native = tuple(native_parameter_shape(model, name, parallel))
        (sharded if native != local else replicated).append((size, name))
    if not sharded or not replicated:
        raise ValueError("Expected both TP-sharded and replicated parameters")
    buffers = [name for name, _ in model.named_buffers() if name in locations]
    return {"sharded": min(sharded)[1], "replicated": min(replicated)[1],
            "buffer": buffers[0] if buffers else None}


def buffer_digest(buffer):
    import torch
    values = buffer.detach().to(device="cpu", dtype=torch.float64).flatten()
    return [float(values.sum()), [float(v) for v in values[:4]], list(buffer.shape)]


def weight_load_config(matrix, arm, dp_size):
    """Use one diagnostic microbatch per replica without changing training.

    This check constructs and loads weights only. Its smaller DP allocation
    need not divide the production batch (184 is not divisible by 16).
    Preserve the production memory/offload settings and its strict batch
    validation, while giving this diagnostic a consistent unused batch size.
    """
    diagnostic = dict(matrix, shared_settings=dict(matrix["shared_settings"], global_batch_size=dp_size))
    return deepspeed_config(diagnostic, arm, dp_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/world_model_s0_model_comparison.json")
    parser.add_argument("--method-id", default="inkling-s0-full")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matrix, _ = load_matrix(args.config)
    arm = select_arm(matrix, args.method_id)
    from scripts.world_model_comparison_runtime import configure_training_environment
    runtime_environment = configure_training_environment(arm["model"])
    import torch
    import deepspeed
    import transformers
    from transformers.initialization import no_init_weights
    from scripts.world_model_comparison_parallel import (
        create_parallel_topology, install_training_tp, local_model_config,
    )

    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local_rank))
    torch.cuda.set_device(local_rank)
    timeout = timedelta(minutes=60)
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False, timeout=timeout)
    tp_size = arm["proposed_topology"]["tp"]
    parallel = create_parallel_topology(tp_size, timeout=timeout)
    if parallel.dp_size < tp_size:
        raise ValueError("Use at least tp_size nodes so each TP slice's reader has its own node")

    spec = matrix["models"][arm["model"]]
    model_path = (ROOT / spec["path"]).resolve()
    for name, field in (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")):
        if file_sha256(model_path / name) != spec[field]:
            raise ValueError(f"Pinned model metadata changed: {name}")
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    native_config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True)
    ensure_padding_token(tokenizer, native_config)
    native_config.use_cache = False
    native_config.get_text_config().use_cache = False
    native_config.get_text_config().output_router_logits = False
    config = local_model_config(native_config, tp_size)
    ds_config = weight_load_config(matrix, arm, parallel.dp_size)

    phases = {}
    started = time.monotonic()
    with deepspeed.zero.Init(config_dict_or_path=ds_config, dtype=torch.bfloat16,
                             data_parallel_group=parallel.dp_group, mpu=parallel):
        with no_init_weights():
            model = model_loader(config).from_config(
                config, dtype=torch.bfloat16, attn_implementation="eager", experts_implementation="eager",
            )
    initialize_derived_buffers(model)
    phases["construct_seconds"] = time.monotonic() - started

    # Common start, so finish times are comparable across ranks and nodes.
    torch.distributed.barrier()
    load_started = time.time()
    load_streamed_weights(model, model_path, rank, parallel=parallel)
    load_finished = time.time()
    phases["load_seconds"] = load_finished - load_started

    # Check against the source before fine-tuning wrappers rename parameters.
    verifier = parallel.dp_rank == (parallel.load_dp_rank + 1) % parallel.dp_size
    locations = source_locations(model, model_path)
    chosen = choose_tensors(model, locations, parallel)
    checks = {}
    parameters = dict(model.named_parameters())
    for kind in ("sharded", "replicated"):
        name = chosen[kind]
        with gathered(parameters[name], parallel=parallel, modifier_rank=None):
            actual = parameters[name].detach().to("cpu").clone() if verifier else None
        if verifier:
            expected = expected_slice(model, model_path, name, *locations[name], parallel, actual.dtype)
            checks[kind] = {"name": name, "shape": list(actual.shape), "equal": bool(torch.equal(actual, expected))}
    buffers = dict(model.named_buffers())
    if chosen["buffer"] is not None and verifier:
        name = chosen["buffer"]
        actual = buffers[name].detach().to("cpu")
        expected = expected_slice(model, model_path, name, *locations[name], parallel, actual.dtype)
        checks["buffer"] = {"name": name, "dtype": str(actual.dtype), "equal": bool(torch.equal(actual, expected))}
    digests = {name: buffer_digest(value) for name, value in buffers.items()}
    replicas = [None] * parallel.dp_size
    torch.distributed.all_gather_object(replicas, digests, group=parallel.dp_group)
    buffers_match = all(replica == replicas[0] for replica in replicas)

    # The trainer's first TP-group collective after loading; at 184 nodes the
    # earlier pilots timed out here while other TP slices were still loading.
    model = configure_fine_tuning(model, arm)
    install_training_tp(model, parallel)
    unique = sum(parameter_count(p) for p in model.parameters() if p.requires_grad
                 and (getattr(p, "model_parallel", False) or parallel.tp_rank == 0))
    count = torch.tensor(unique, dtype=torch.int64, device=torch.device("cuda", local_rank))
    torch.distributed.all_reduce(count, group=parallel.tp_group)
    phases["first_tp_collective_seconds"] = time.monotonic() - started

    record = {"rank": rank, "node": os.environ.get("SLURMD_NODENAME"), "tp_rank": parallel.tp_rank,
              "dp_rank": parallel.dp_rank, "reader": parallel.dp_rank == parallel.load_dp_rank,
              "verifier": verifier, "load_started": load_started, "load_finished": load_finished,
              "phases": phases, "checks": checks, "buffers_match": buffers_match,
              "max_cpu_rss_gib": None}
    try:
        import resource
        record["max_cpu_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    except (ImportError, OSError):
        pass
    records = [None] * world
    torch.distributed.all_gather_object(records, record)
    if rank == 0:
        start = min(item["load_started"] for item in records)
        readers = sorted((item for item in records if item["reader"]), key=lambda item: item["tp_rank"])
        finishes = [item["load_finished"] - start for item in records]
        passed = (all(item["buffers_match"] for item in records)
                  and all(check["equal"] for item in records for check in item["checks"].values())
                  and sum(bool(item["checks"]) for item in records) == tp_size)
        report = {
            "passed": passed, "method_id": arm["method_id"], "model": arm["model"],
            "world_size": world, "tp_size": tp_size, "dp_size": parallel.dp_size,
            "production_global_batch_size": matrix["shared_settings"]["global_batch_size"],
            "diagnostic_global_batch_size": ds_config["train_batch_size"],
            "subgroup_timeout_minutes": timeout.total_seconds() / 60,
            "trainable_parameters": int(count.item()), "chosen_tensors": chosen,
            "reader_nodes": {item["tp_rank"]: item["node"] for item in readers},
            "reader_load_minutes": {item["tp_rank"]: round(item["phases"]["load_seconds"] / 60, 2) for item in readers},
            "load_finish_spread_minutes": round((max(finishes) - min(finishes)) / 60, 2),
            "slowest_load_minutes": round(max(finishes) / 60, 2),
            "construct_minutes": round(max(item["phases"]["construct_seconds"] for item in records) / 60, 2),
            "runtime_environment": runtime_environment, "ranks": records,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: report[key] for key in (
            "passed", "reader_nodes", "reader_load_minutes", "load_finish_spread_minutes",
            "slowest_load_minutes", "construct_minutes", "chosen_tensors")}), flush=True)
    status = torch.tensor(int(rank != 0 or passed), device=torch.device("cuda", local_rank))
    torch.distributed.all_reduce(status, op=torch.distributed.ReduceOp.MIN)
    torch.distributed.destroy_process_group()
    raise SystemExit(0 if status.item() == 1 else 1)


if __name__ == "__main__":
    main()
