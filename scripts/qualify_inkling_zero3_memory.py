#!/usr/bin/env python3
"""Qualify native Inkling expert storage through a real ZeRO-3 optimizer.

Run each mode in a fresh srun step: 16 ranks for LoRA, 32 for full training.
Full training uses 32 ranks to bound its qualification-only FP32 gradient shard
temporaries; production uses 1024 ranks with smaller temporaries. This layer keeps
the native 18 GiB gate/up tensor and 9 GiB down tensor; it does not load a model
checkpoint or consume training examples. Its smaller global batch is explicitly
qualification-only. A successful result supplements, rather than replaces, the
full-model pilot required to measure attention and all-layer activation memory.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

NATIVE_SHAPE = {"experts": 256, "hidden": 6144, "intermediate": 3072, "top_k": 6}
GIB = 1024 ** 3


def tensor_bytes(shape=NATIVE_SHAPE):
    gate = shape["experts"] * 2 * shape["intermediate"] * shape["hidden"] * 2
    down = shape["experts"] * shape["hidden"] * shape["intermediate"] * 2
    return {"gate_up": gate, "down": down, "total": gate + down}


def qualification_config(matrix, mode, world_size, accumulation):
    from scripts.world_model_s0_zero3 import deepspeed_config
    if mode not in {"lora", "full"} or world_size not in {8, 16, 32} or accumulation < 1:
        raise ValueError("Use lora/full, 8/16/32 ranks, and positive accumulation")
    arm = next(arm for arm in matrix["arms"] if arm["model"] == "inkling" and arm["mode"] == mode)
    config = deepcopy(deepspeed_config(matrix, arm, world_size))
    if not config["zero_optimization"].get("stage3_use_all_reduce_for_fetch_params"):
        raise ValueError("The production Inkling recipe must enable single-buffer parameter fetching")
    overrides = {"train_batch_size": world_size * accumulation,
                 "gradient_accumulation_steps": accumulation}
    config.update(overrides)
    gate_fp32_bytes = 2 * tensor_bytes()["gate_up"] if mode == "full" else 0
    return config, {"production_global_batch": matrix["shared_settings"]["global_batch_size"],
                    "production_topology": deepcopy(arm["proposed_topology"]),
                    "qualification_only_overrides": overrides, "source_method_id": arm["method_id"],
                    "expert_gradients": {
                        "full_bf16_gradient_bytes": tensor_bytes()["total"] if mode == "full" else 0,
                        "probe_gate_fp32_partition_bytes": gate_fp32_bytes // world_size,
                        "production_gate_fp32_partition_bytes": gate_fp32_bytes // arm["proposed_topology"]["dp"],
                        "probe_accumulation": accumulation,
                        "production_accumulation": arm["proposed_topology"]["gradient_accumulation_steps"],
                    }}


def routed_experts(rank, world_size, shape=NATIVE_SHAPE):
    """Touch each rank's owned expert range without 256 Python expert loops."""
    if world_size not in {8, 16, 32} or not 0 <= rank < world_size:
        raise ValueError("Invalid qualification rank/world size")
    start = rank * shape["experts"] // world_size
    return list(range(start, start + shape["top_k"]))


def source_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def allocator_statistics(statistics):
    """Keep allocator fragmentation evidence without producing a memory dump."""
    keys = {"max_split_size", "num_alloc_retries", "num_ooms"}
    keys.update(f"{name}.all.{measure}" for name in (
        "allocated_bytes", "reserved_bytes", "active_bytes", "inactive_split_bytes", "inactive_split",
    ) for measure in ("current", "peak"))
    return {key: statistics[key] for key in sorted(keys) if key in statistics}


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def make_layer(config, mode):
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint
    from transformers.models.inkling.modeling_inkling import InklingExperts
    from scripts.s0_zero3_experts import install_bounded_expert_gradients

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.experts = InklingExperts(config)
            # A trainable rank-32 input adapter makes frozen expert backward
            # necessary, as attention LoRA does upstream in the complete model.
            self.lora_a = nn.Linear(config.hidden_size, 32, bias=False)
            self.lora_b = nn.Linear(32, config.hidden_size, bias=False)
            self.experts.requires_grad_(mode == "full")
            self.input_gradient_samples = []
            install_bounded_expert_gradients(self)

        def forward(self, hidden, indices, routing):
            hidden = hidden + 2 * self.lora_b(self.lora_a(hidden))
            if self.training and hidden.requires_grad:
                def note_gradient(gradient):
                    sample = gradient.detach().reshape(-1)[::256].float()
                    self.input_gradient_samples.append(float(sample.norm().item()))
                hidden.register_hook(note_gradient)
                return checkpoint(self.experts, hidden, indices, routing, use_reentrant=True)
            return self.experts(hidden, indices, routing)

    return Layer()


def local_master_samples(engine):
    """Sample CPU masters directly: DS's safe accessor copies entire shards to GPU."""
    result = {}
    optimizer = engine.optimizer
    for name, parameter in engine.module.named_parameters():
        if not parameter.requires_grad:
            continue
        group, offset, length = optimizer.grad_position[optimizer.get_param_id(parameter)]
        master = optimizer.fp32_partitioned_groups_flat[group]
        if master.device.type != "cpu":
            raise RuntimeError("Qualification requires the production CPU optimizer offload")
        result[name] = master.detach().narrow(0, offset, min(length, 2048)).clone()
    return result


def run(args):
    from scripts.world_model_comparison_runtime import configure_training_environment
    runtime_environment = configure_training_environment("inkling")
    import torch
    import deepspeed
    import transformers
    from deepspeed.utils import set_z3_leaf_modules
    from scripts.world_model_s0_zero3 import load_matrix

    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    if world not in {8, 16, 32} or not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("This qualification requires 8, 16, or 32 ROCm GPU ranks")
    local = 0 if torch.cuda.device_count() == 1 else local
    torch.cuda.set_device(local)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False,
                              timeout=timedelta(minutes=30))
    args.output.mkdir(parents=True, exist_ok=True)
    prior = [bool(list(args.output.iterdir())) if rank == 0 else None]
    torch.distributed.broadcast_object_list(prior, src=0)
    if prior[0]:
        raise ValueError("Use a fresh output directory; previous qualification receipts are immutable")
    matrix, _ = load_matrix(args.config)
    ds_config, batch_identity = qualification_config(matrix, args.mode, world, args.accumulation)
    model_config_path = ROOT / matrix["models"]["inkling"]["path"] / "config.json"
    if source_sha256(model_config_path) != matrix["models"]["inkling"]["config_sha256"]:
        raise ValueError("The pinned native Inkling configuration changed")
    config = transformers.AutoConfig.from_pretrained(
        ROOT / matrix["models"]["inkling"]["path"], local_files_only=True).get_text_config()
    observed = {"experts": config.n_routed_experts, "hidden": config.hidden_size,
                "intermediate": config.moe_intermediate_size, "top_k": config.num_experts_per_tok}
    if observed != NATIVE_SHAPE:
        raise ValueError(f"Inkling native expert dimensions changed: {observed}")
    config._experts_implementation = "eager"
    torch.manual_seed(900913 + rank)
    report = {"schema_version": "inkling-native-expert-memory-qualification-v1",
              "mode": args.mode, "rank": rank, "world_size": world, "shape": observed,
              "tensor_bytes": tensor_bytes(), "tokens": args.tokens, "ballast_gib": args.ballast_gib,
              "optimizer_updates_requested": args.optimizer_updates, "batch": batch_identity,
              "runtime_environment": runtime_environment,
              "allocator_backend": torch.cuda.memory.get_allocator_backend(),
              "allocator_environment": {key: os.environ.get(key) for key in (
                  "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")},
              "deepspeed_config": ds_config, "torch": torch.__version__, "deepspeed": deepspeed.__version__,
              "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(),
              "source_sha256": {name: source_sha256(ROOT / name) for name in (
                  "scripts/qualify_inkling_zero3_memory.py", "scripts/s0_zero3_experts.py",
                  "scripts/world_model_s0_zero3.py", "scripts/inkling_zero3_fetch.py",
                  "scripts/world_model_comparison_runtime.py")},
              "config_sha256": source_sha256(args.config),
              "model_config_sha256": source_sha256(model_config_path), "phases": [], "passed": False,
              "limitation": "Synthetic single expert layer; full-model pilot remains required."}
    started = time.monotonic()

    def phase(name, **extra):
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        entry = {"phase": name, "elapsed_seconds": time.monotonic() - started,
                 "allocated_bytes": torch.cuda.memory_allocated(),
                 "reserved_bytes": torch.cuda.memory_reserved(),
                 "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                 "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                 "memory_stats": allocator_statistics(torch.cuda.memory_stats()),
                 "free_bytes": free, "total_bytes": total, **extra}
        report["phases"].append(entry)
        write_json(args.output / f"rank-{rank:04d}.json", report)
        if rank == 0:
            print(json.dumps(entry), flush=True)

    try:
        with deepspeed.zero.Init(config_dict_or_path=ds_config, dtype=torch.bfloat16):
            model = make_layer(config, args.mode)
        # Initialize only owned shards, avoiding a second native-sized gather.
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                deviation = 0.001 if name == "lora_b.weight" else 1 / math.sqrt(config.hidden_size)
                parameter.ds_tensor.normal_(0, deviation)
        set_z3_leaf_modules(model, ["InklingExperts"], raise_if_not_found=True)
        engine, _, _, _ = deepspeed.initialize(
            model=model, model_parameters=[p for p in model.parameters() if p.requires_grad],
            config=ds_config, dist_init_required=False)
        from scripts.inkling_zero3_fetch import install_fetch_padding_guard
        install_fetch_padding_guard(model)
        if type(engine.optimizer.optimizer).__name__ != "DeepSpeedCPUAdam":
            raise RuntimeError("Qualification must execute the actual CPUAdam optimizer")
        ballast = torch.empty(int(args.ballast_gib * GIB), dtype=torch.uint8, device="cuda")
        ballast.zero_()
        torch.cuda.reset_peak_memory_stats()
        before = local_master_samples(engine)
        frozen_before = {name: p.ds_tensor[:2048].detach().cpu().clone()
                         for name, p in model.named_parameters() if not p.requires_grad}
        gathers = []

        def inspect_gather(module, inputs):
            gate, down = module.gate_up_proj, module.down_proj
            expected = tensor_bytes()
            if gate.numel() * gate.element_size() != expected["gate_up"]:
                raise RuntimeError("The 18 GiB expert gate tensor was not gathered")
            if down.numel() * down.element_size() != expected["down"]:
                raise RuntimeError("The 9 GiB expert down tensor was not gathered")
            if gate.untyped_storage().data_ptr() != down.untyped_storage().data_ptr():
                raise RuntimeError("Expert tensors did not share the single fetched buffer")
            if gate.untyped_storage().nbytes() != expected["total"]:
                raise RuntimeError("The fetched expert buffer has an unexpected size")
            gathers.append({"training": module.training, "grad_enabled": torch.is_grad_enabled()})

        handle = model.experts.register_forward_pre_hook(inspect_gather)
        hidden = torch.randn(args.tokens, config.hidden_size, dtype=torch.bfloat16, device="cuda")
        indices = torch.tensor(routed_experts(rank, world), device="cuda").expand(args.tokens, -1)
        routing = torch.full((args.tokens, config.num_experts_per_tok),
                             config.route_scale / config.num_experts_per_tok,
                             dtype=torch.bfloat16, device="cuda")
        phase("initialized")

        def evaluate(label):
            engine.eval()
            with torch.no_grad():
                output = engine(hidden, indices, routing)
                loss = (output.float() - hidden.float()).square().mean()
                value = float(loss.item())
                if not math.isfinite(value):
                    raise RuntimeError("Nonfinite validation loss")
            del output, loss
            phase(label, loss=value)

        evaluate("initial_validation")
        engine.train()
        for update in range(args.optimizer_updates):
            for micro in range(args.accumulation):
                output = engine(hidden, indices, routing)
                loss = (output.float() - hidden.float()).square().mean()
                value = float(loss.detach().item())
                if not math.isfinite(value):
                    raise RuntimeError("Nonfinite training loss")
                engine.backward(loss)
                del output, loss
                phase("backward", update=update + 1, micro=micro + 1, loss=value)
                engine.step()
            norm = float(engine.get_global_grad_norm())
            if not math.isfinite(norm) or norm <= 0:
                raise RuntimeError("The real optimizer did not receive finite nonzero gradients")
            phase("optimizer_update", update=update + 1, gradient_norm=norm)
        evaluate("final_validation")
        after = local_master_samples(engine)
        changed = {name: float((after[name] - value).abs().max().item()) for name, value in before.items()}
        if not any(delta > 0 for name, delta in changed.items() if name.startswith("lora_")):
            raise RuntimeError("Frozen expert path failed to update the upstream adapter")
        if args.mode == "full" and not all(changed.get("experts." + name, 0) > 0
                                           for name in ("gate_up_proj", "down_proj")):
            raise RuntimeError("Full expert CPU master shards did not update")
        for name, parameter in model.named_parameters():
            if name in frozen_before and not torch.equal(frozen_before[name], parameter.ds_tensor[:2048].cpu()):
                raise RuntimeError("A frozen expert shard changed")
        if len(model.input_gradient_samples) != args.optimizer_updates * args.accumulation:
            raise RuntimeError("Not every checkpointed backward reached the upstream adapter")
        if not all(math.isfinite(value) and value > 0 for value in model.input_gradient_samples):
            raise RuntimeError("Invalid upstream input gradients")
        if int(engine.global_steps) != args.optimizer_updates:
            raise RuntimeError("The requested optimizer updates did not complete")
        if len(gathers) != 2 + 2 * args.optimizer_updates * args.accumulation:
            raise RuntimeError("Validation and checkpoint recomputation did not exercise every gather")
        report.update(passed=True, optimizer_updates=int(engine.global_steps),
                      cpu_master_sample_max_changes=changed, gather_observations=gathers,
                      upstream_gradient_sample_norms=model.input_gradient_samples)
        phase("complete")
        handle.remove()
        reports = [None] * world
        torch.distributed.all_gather_object(reports, report)
        if rank == 0:
            write_json(args.output / "report.json", {
                "passed": all(item["passed"] for item in reports), "mode": args.mode,
                "native_shape": NATIVE_SHAPE, "ranks": reports,
                "maximum_peak_allocated_bytes": max(item["phases"][-1]["peak_allocated_bytes"] for item in reports),
                "maximum_peak_reserved_bytes": max(item["phases"][-1]["peak_reserved_bytes"] for item in reports),
            })
        # Keep ballast alive until the last measurement and all-rank receipt.
        del ballast
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        try:
            report["failure_memory_stats"] = allocator_statistics(torch.cuda.memory_stats())
        except Exception as statistics_error:
            report["failure_memory_stats_error"] = str(statistics_error)
        write_json(args.output / f"rank-{rank:04d}.json", report)
        raise
    finally:
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "config/world_model_s0_model_comparison.json")
    parser.add_argument("--mode", choices=("lora", "full"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--ballast-gib", type=float, default=4)
    parser.add_argument("--optimizer-updates", type=int, default=2)
    parser.add_argument("--accumulation", type=int, default=2)
    args = parser.parse_args()
    if (args.tokens != 8192 or not math.isfinite(args.ballast_gib) or args.ballast_gib < 4
            or args.optimizer_updates < 2 or args.accumulation < 2):
        parser.error("Qualification requires 8192 tokens, >=4 GiB ballast, >=2 updates, and >=2 accumulation")
    run(args)


if __name__ == "__main__":
    main()
