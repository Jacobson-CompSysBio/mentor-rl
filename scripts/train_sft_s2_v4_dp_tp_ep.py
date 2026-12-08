#!/usr/bin/env python3
"""Run native GPT-OSS data-parallel x tensor/expert-parallel mixed S2 LoRA SFT.

This entry point intentionally does not use Trainer/Accelerate or stock PEFT.
Accelerate 1.10.1 re-wraps the local expert shards from the GPT-OSS native plan
as replicated DTensors, while PEFT 0.15.2 creates unsharded LoRA branches after
TP.  Both are incorrect for this model.  Instead, this script keeps the native
Transformers TP/EP plan, adds TP-aware attention-only LoRA branches, and runs a
small explicit optimization loop. Each node holds one eight-GPU TP/EP replica.
The script averages adapter gradients across data-parallel replicas.
"""

from __future__ import annotations

import argparse
import hashlib
from functools import lru_cache
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import accelerate
import numpy as np
import peft
import torch
import torch.distributed as dist
import transformers
import trl
from datasets import Dataset, Features, Value
from dotenv import load_dotenv
from safetensors.torch import load_file, save_file
from torch import nn
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module
from torch.utils.data import DataLoader
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, get_scheduler
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(REPO_ROOT))

from world_model_dp_tp_ep import (  # noqa: E402
    ATTENTION_LORA_TARGETS,
    WorldModelTopology,
    validate_gpt_oss_dimensions,
    validate_native_tp_plan,
    validate_tested_stack,
)
from runtime.world_model_training import (  # noqa: E402
    LOSS_SEGMENT_NAMES,
    LOSS_SEGMENT_SCHEMA_VERSION,
    consumed_training_index_plan,
    derive_optimizer_step_schedule,
    epoch_training_indices_with_replica_padding,
    flatten_v3_trace_for_arrow,
    question_families_for_dataset,
    S0_LOSS_CONTRACTS,
    S0_V3_TRACE_LOSS_CONTRACT,
    S0_V4_PRIORITY_LOSS_CONTRACT,
    s0_exposure_corpus_identity,
    s0_exposure_scope,
    sha256_file,
    tokenize_v3_trace_for_sft,
    tokenizer_artifact_hashes,
)
from runtime.world_model.s2_loss_metrics import (  # noqa: E402
    segment_token_totals,
    summarize_segment_totals,
    LOSS_CATEGORY_NAMES,
    LOSS_GROUP_NAMES,
    LOSS_TELEMETRY_SCHEMA_VERSION,
    loss_group_ids,
    stratified_token_totals,
    summarize_stratified_totals,
)

from runtime.world_model.s2_training_v4 import (
    S2_FAMILIES, load_corpus_manifest, stable_hash,
    tokenize_training_row, validate_question_families,
    build_training_exposure_manifest, capture_validation_snapshot,
)
from runtime.world_model.s2_production_adapter import flatten_row
from s2_retry1_optimization import clip_grad_norm_host_coefficient_, scratch_optimizer
from s2_moe_checkpointing import CHECKPOINT_POLICY, gradient_checkpointing_kwargs

from tp_ep_autograd import (  # noqa: E402
    copy_to_expert_parallel_region,
    reduce_from_expert_parallel_region,
)


# Block 1 defines the S0 run identity, loss, and metric contract.
ADAPTER_CONFIG_NAME = "adapter_config.json"
ADAPTER_WEIGHTS_NAME = "adapter_model.safetensors"
TP_MANIFEST_NAME = "tp_adapter_manifest.json"
TRAINING_STATE_NAME = "training_state.json"
_WANDB_RUN = None

S0_IDENTITY_ENV = {
    "run_id": "S0_RUN_ID",
    "method_id": "S0_METHOD_ID",
    "run_config_sha256": "S0_RUN_CONFIG_SHA256",
    "corpus_manifest_sha256": "S0_CORPUS_MANIFEST_SHA256",
    "train_sha256": "S0_TRAIN_SHA256",
    "validation_sha256": "S0_VALIDATION_SHA256",
    "validation_answer_key_sha256": "S0_VALIDATION_ANSWER_KEY_SHA256",
    "tokenizer_arm_manifest_sha256": "S0_TOKENIZER_ARM_MANIFEST_SHA256",
    "tokenizer_manifest_sha256": "S0_TOKENIZER_MANIFEST_SHA256",
    "model_identity_sha256": "MODEL_IDENTITY_SHA256",
    "training_code_sha256": "S0_TRAINING_CODE_SHA256",
}



def required_run_identity() -> dict[str, str]:
    """Return the exact S0 run identity from the launch contract."""

    identity: dict[str, str] = {}
    for key, environment_name in S0_IDENTITY_ENV.items():
        value = os.environ.get(environment_name, "").strip()
        if not value:
            raise RuntimeError(
                f"The launch contract lacks {environment_name}"
            )
        identity[key] = value
    return identity


def loss_contract_config(loss_contract: str) -> dict[str, Any]:
    """Return the fixed S0 loss contract.

    The adapter manifest records this as its objective.
    """

    if loss_contract not in S0_LOSS_CONTRACTS:
        raise ValueError(f"Unknown loss contract: {loss_contract!r}")
    result = {
        "loss_contract": loss_contract,
        "completion_loss_weight": 1.0,
        "target_format": "multiplex_sft_v3",
        "supervised_messages": [
            "assistant_thinking",
            "assistant_tool_call",
            "assistant_final_thinking",
            "assistant_final",
        ],
        "masked_messages": [
            "system",
            "harness",
            "user",
            "tool",
            "earlier_assistant_final",
        ],
        "enable_thinking": True,
        "reasoning_effort": "low",
    }
    if loss_contract == S0_V4_PRIORITY_LOSS_CONTRACT:
        result["token_loss_weights"] = {
            "nonassistant": 0.0,
            "assistant_prose": 1.0,
            "tool_call": 4.0,
            "final_json": 4.0,
            "critical_final_fields": 8.0,
            "critical_field_names": [
                "status",
                "result",
                "continuation_decision",
                "blocked_reason",
            ],
            "normalization": "positive_token_mean_per_row",
        }
    return result


def validate_dataset_question_families(dataset_id, question_families, *, label):
    """Require the pinned mixed-train or S2-only validation families."""
    validate_question_families(dataset_id, question_families, label=label)



def initialize_wandb(
    args: argparse.Namespace,
    topology: WorldModelTopology,
    *,
    output_dir: Path,
):
    """Initialize the one authoritative rank-0 W&B run or fail closed."""

    run_scope = os.environ.get("S0_RUN_SCOPE", "").strip()
    mode = os.environ.get("WANDB_MODE", "online").strip().lower()
    if mode != "online":
        raise RuntimeError(
            f"The {run_scope or 'unknown'} scope requires "
            f"WANDB_MODE=online, got {mode!r}"
        )
    load_dotenv(REPO_ROOT / ".env", override=False)
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("W&B tracking was requested but the wandb package is unavailable") from exc
    wandb_dir = Path(os.environ.get("WANDB_DIR", output_dir / "wandb"))
    wandb_dir.mkdir(parents=True, exist_ok=True)
    tags = [value.strip() for value in os.environ.get("WANDB_TAGS", "").split(",") if value.strip()]
    run_identity = required_run_identity()
    # The validation alarm logs its generation metrics into this same run from a
    # separate process. W&B shared mode lets both write; training is the primary,
    # so it alone uploads config and files and sets the run's final state.
    shared = os.environ.get("S2_WANDB_SHARED_RUN", "0") == "1"
    init_kwargs: dict[str, Any] = {
        "project": os.environ.get("WANDB_PROJECT", "mentor-sft"),
        "group": os.environ.get("WANDB_RUN_GROUP"),
        "name": os.environ.get("WANDB_NAME"),
        "id": os.environ.get("WANDB_RUN_ID"),
        "resume": os.environ.get("WANDB_RESUME", "allow"),
        "mode": "shared" if shared else mode,
        "tags": tags,
        "dir": str(wandb_dir),
        "config": {
            "model_name": os.environ.get("MODEL_NAME", Path(args.model_path).name),
            **run_identity,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "run_scope": run_scope,
            "wandb_mode": mode,
            "world_size": topology.world_size,
            "tp_size": topology.tp_size,
            "ep_size": topology.ep_size,
            "global_batch_size": topology.global_batch_size,
            "learning_rate": args.learning_rate,
            "lr_scheduler_type": args.lr_scheduler_type,
            "warmup_ratio": args.warmup_ratio,
            **loss_contract_config(args.loss_contract),
            **(
                {"loss_segment_telemetry": LOSS_SEGMENT_SCHEMA_VERSION,
                 "loss_telemetry_schema_version": LOSS_TELEMETRY_SCHEMA_VERSION}
                if getattr(args, "segment_loss_telemetry", False) else {}
            ),
            "num_train_epochs": args.num_train_epochs,
            "max_length": args.max_length,
            "eval_strategy": args.eval_strategy,
            "eval_on_start": args.eval_on_start,
            "per_device_eval_batch_size": args.per_device_eval_batch_size,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "tokenizer_path": args.tokenizer_path,
            "seed": args.seed,
            "preserve_dataset_order": args.preserve_dataset_order,
            "autograd_multithreading": args.autograd_multithreading,
            "resume_from_checkpoint": args.resume_from_checkpoint,
            "init_adapter_dir": args.init_adapter_dir,
            "init_adapter_sha256": args.init_adapter_sha256,
            "init_adapter_run_id": args.init_adapter_run_id,
            "wandb_version": wandb.__version__,
            "wandb_shared_with_validation_alarm": shared,
        },
    }
    if shared:
        init_kwargs["settings"] = wandb.Settings(x_primary=True, x_label="training")
    entity = os.environ.get("WANDB_ENTITY")
    if entity:
        init_kwargs["entity"] = entity
    run = wandb.init(**init_kwargs)
    if run is None or getattr(run, "disabled", False):
        raise RuntimeError(f"wandb.init did not create an active {mode} run")
    run.define_metric("global_step", hidden=True)
    run.define_metric("train/*", step_metric="global_step")
    run.define_metric("eval/*", step_metric="global_step")
    run.summary["tracking_contract"] = "rank0_online_fail_closed"
    run.summary["detailed_metrics_dir"] = str(output_dir.resolve())
    return run


# Block 2 defines the topology state and the native TP/EP boundaries.
@dataclass(frozen=True)
class LoraSpec:
    r: int
    alpha: int
    dropout: float

    @property
    def scaling(self) -> float:
        return self.alpha / self.r


@dataclass
class LoopState:
    global_step: int = 0
    epoch: int = 0
    batches_consumed_in_epoch: int = 0


class TPAwareLoraLinear(nn.Module):
    """A frozen native-TP linear plus a separately sharded LoRA branch."""

    def __init__(self, base_layer: nn.Linear, r: int, alpha: int, dtype: torch.dtype, device: torch.device):
        super().__init__()
        # Keep the native TP projection as the frozen base path.
        self.base_layer = base_layer
        self.lora_A = nn.Linear(base_layer.in_features, r, bias=False, dtype=dtype, device=device)
        self.lora_B = nn.Linear(r, base_layer.out_features, bias=False, dtype=dtype, device=device)
        self.scaling = float(alpha / r)
        # A zero B matrix makes the first LoRA output equal the base output.
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.base_layer(hidden_states) + self.lora_B(self.lora_A(hidden_states)) * self.scaling


def install_autograd_expert_gather() -> None:
    """Install autograd-safe GPT-OSS expert and router EP boundaries."""

    from transformers.integrations.tensor_parallel import (
        ALL_PARALLEL_STYLES,
        GatherParallel,
        RouterParallel,
    )

    # This gather keeps expert communication inside the autograd graph.
    class AutogradExpertGatherParallel(GatherParallel):
        @staticmethod
        def _prepare_input_fn(input_layouts, desired_input_layouts, module, inputs, device_mesh):
            group = device_mesh.get_group()
            module.expert_parallel_group = group
            tensor = inputs[0]
            if isinstance(tensor, DTensor):
                tensor = tensor.to_local()
            return (copy_to_expert_parallel_region(tensor, group), *inputs[1:])

        @staticmethod
        def _prepare_output_fn(output_layouts, use_local_output, module, outputs, device_mesh):
            group = device_mesh.get_group()
            if isinstance(outputs, torch.Tensor):
                return reduce_from_expert_parallel_region(outputs, group)
            if not isinstance(outputs, tuple) or not outputs or not isinstance(outputs[0], torch.Tensor):
                raise TypeError(
                    "Autograd expert gather requires a Tensor or Tensor-first tuple; "
                    f"got {type(outputs).__name__}"
                )
            return (reduce_from_expert_parallel_region(outputs[0], group), *outputs[1:])

        def prepare_module_tp(self, module: nn.Module, device_mesh) -> nn.Module:
            result = super().prepare_module_tp(module, device_mesh)
            module._mentor_autograd_expert_gather = True
            return result

    # This router restores derivatives from every expert rank.
    class AutogradRouterParallel(RouterParallel):
        @staticmethod
        def _prepare_input_fn(
            input_layouts, desired_input_layouts, module, inputs, device_mesh
        ):
            group = device_mesh.get_group()
            module.expert_parallel_group = group
            tensor = inputs[0]
            if isinstance(tensor, DTensor):
                raise NotImplementedError(
                    "Autograd router parallelism expects the replicated hidden "
                    "state as a rank-local Tensor"
                )
            # RouterParallel divides scores by expert rank.
            # This boundary rebuilds the complete route derivative.
            return copy_to_expert_parallel_region(tensor, group)

        def prepare_module_tp(self, module: nn.Module, device_mesh) -> nn.Module:
            result = super().prepare_module_tp(module, device_mesh)
            module._mentor_autograd_ep_router = True
            return result

    ALL_PARALLEL_STYLES["gather"] = AutogradExpertGatherParallel()
    ALL_PARALLEL_STYLES["ep_router"] = AutogradRouterParallel()


def assert_expert_gradient_parity(device_mesh, rank: int) -> None:
    """Require full hidden gradients from both rank-local EP branches."""

    import warnings

    group = device_mesh.get_group()
    # Compare the custom copy/reduce pair with its exact derivative sum.
    probe = torch.ones(1, device=torch.cuda.current_device(), requires_grad=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        expert_input = copy_to_expert_parallel_region(probe, group)
        router_input = copy_to_expert_parallel_region(probe, group)
        local_expert_output = expert_input * float(rank + 1)
        local_router_output = router_input * float(2 * (rank + 1))
        gathered_output = reduce_from_expert_parallel_region(
            local_expert_output + local_router_output, group
        )
        gathered_output.sum().backward()
    expected = 3 * device_mesh.size() * (device_mesh.size() + 1) / 2
    actual = None if probe.grad is None else float(probe.grad.item())
    if actual != expected:
        raise RuntimeError(
            "Expert/router gradient parity gate failed: expected the sum of "
            f"both rank-local derivative branches {expected}, got {actual}."
        )
    c10d_warnings = [
        str(item.message)
        for item in caught
        if "autograd kernel" in str(item.message).lower() or "c10d" in str(item.message).lower()
    ]
    if c10d_warnings:
        raise RuntimeError(f"Expert-parallel parity emitted unsafe c10d autograd warnings: {c10d_warnings}")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    # Slurm may render task counts as ``8(x4)``.
    digits = "".join(character for character in raw if character.isdigit())
    if not digits:
        raise ValueError(f"Environment variable {name} is not an integer: {raw!r}")
    if "(" in raw:
        digits = raw.split("(", 1)[0]
    return int(digits)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    # These paths select the exact model, tokenizer, corpus, and output.
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--tokenizer_path", required=True)
    parser.add_argument("--dataset_path", required=True)
    parser.add_argument("--validation_dataset_path", required=True)
    parser.add_argument("--validation_answer_key_path")
    parser.add_argument("--corpus_manifest_path", required=True)
    parser.add_argument("--eval_steps", type=int, default=200)
    parser.add_argument("--expected_optimizer_updates", type=int, required=True)
    parser.add_argument("--expected_data_parallel_size", type=int, default=184)
    parser.add_argument("--gpu_preflight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--throughput_calibration_updates", type=int, default=100)
    parser.add_argument("--prepare-data-only", "--prepare_data_only", action="store_true")
    parser.add_argument(
        "--preparation_workers", type=int,
        default=int(os.environ.get("S2_PREPARATION_WORKERS", "1")),
        help="CPU processes for cache tokenization; does not affect GPU training.",
    )
    parser.add_argument("--prepared_cache_report")
    parser.add_argument("--output_dir", required=True)
    # These values define the parallel layout and batch size.
    parser.add_argument("--tp_size", type=int, default=8)
    parser.add_argument("--ep_size", type=int, default=8)
    parser.add_argument(
        "--preserve_dataset_order",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Consume the deterministic family-cycling subset order instead of reshuffling it.",
    )
    parser.add_argument("--num_train_epochs", type=int, default=1)
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    # These values define the optimizer and loss contract.
    parser.add_argument("--learning_rate", type=float, default=5e-5)
    parser.add_argument("--lr_scheduler_type", default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument(
        "--loss_contract",
        choices=tuple(sorted(S0_LOSS_CONTRACTS)),
        required=True,
    )
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    # These values control metric reports and checkpoint files.
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument(
        "--segment_loss_telemetry",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Report v3 teacher-forced loss by token segment without changing the objective.",
    )
    parser.add_argument("--per_device_eval_batch_size", type=int, default=1)
    parser.add_argument("--eval_strategy", choices=("steps",), default="steps")
    parser.add_argument(
        "--eval_on_start",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--save_strategy", choices=("no", "steps"), default="steps")
    parser.add_argument("--save_steps", type=int, default=200)
    parser.add_argument("--save_total_limit", type=int, default=3)
    parser.add_argument("--diagnostic_snapshot_steps", default="",
                        help="Comma-separated saved steps whose adapters are retained for validation.")
    parser.add_argument("--max_length", type=int, default=1024)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=int, default=64)
    parser.add_argument("--lora_dropout", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=900913)
    parser.add_argument("--resume_from_checkpoint")
    # Start a new run from the consolidated adapter of a completed parent run.
    parser.add_argument("--init_adapter_dir")
    parser.add_argument("--init_adapter_sha256")
    parser.add_argument("--init_adapter_run_id")
    parser.add_argument(
        "--autograd-multithreading",
        dest="autograd_multithreading",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--local_files_only", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--strict_tested_stack", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def validate_cli(args: argparse.Namespace) -> None:
    # Reject an invalid run before the model uses GPU memory.
    raw_snapshot_steps = getattr(args, "diagnostic_snapshot_steps", "")
    try:
        if isinstance(raw_snapshot_steps, str):
            steps = [int(step) for step in raw_snapshot_steps.split(",")] if raw_snapshot_steps else []
        else:
            steps = list(raw_snapshot_steps)
    except ValueError as exc:
        raise ValueError("Diagnostic snapshot steps must be comma-separated integers") from exc
    if steps != sorted(set(steps)) or any(
        step <= 0 or args.save_steps <= 0 or (step % args.save_steps and step != args.expected_optimizer_updates) for step in steps
    ):
        raise ValueError("Diagnostic snapshot steps must be unique increasing saved steps")
    if steps and args.save_strategy != "steps":
        raise ValueError("Diagnostic snapshots require step checkpoint saving")
    args.diagnostic_snapshot_steps = steps
    if (
        getattr(args, "segment_loss_telemetry", False)
        and args.loss_contract not in S0_LOSS_CONTRACTS
    ):
        raise ValueError("Segment loss telemetry requires a v3 trace loss contract")
    positive = (
        "tp_size",
        "ep_size",
        "num_train_epochs",
        "per_device_train_batch_size",
        "gradient_accumulation_steps",
        "logging_steps",
        "per_device_eval_batch_size",
        "save_steps",
        "save_total_limit",
        "max_length",
        "lora_r",
        "lora_alpha",
    )
    for name in positive:
        if getattr(args, name) < 1:
            raise ValueError(f"--{name} must be positive")
    if args.lora_dropout != 0.0:
        raise ValueError(
            "TP-aware LoRA dropout is deliberately fixed at zero until identical-mask "
            "semantics across the TP group are validated."
        )
    if not args.bf16:
        raise ValueError("S0 GPT-OSS LoRA requires --bf16")
    if not Path(args.validation_dataset_path).is_file():
        raise ValueError("--validation_dataset_path does not exist")
    if args.max_length != 8192 or args.loss_contract != S0_V3_TRACE_LOSS_CONTRACT:
        raise ValueError("S2 requires complete 8192-token traces and uniform assistant loss")
    if args.eval_steps < 1 or args.throughput_calibration_updates < 1:
        raise ValueError("Validation and calibration intervals must be positive")
    if args.preparation_workers < 1:
        raise ValueError("CPU preparation requires at least one worker")
    if args.prepare_data_only and "SLURM_CPUS_PER_TASK" in os.environ:
        allocated_cpus = int(os.environ["SLURM_CPUS_PER_TASK"])
        if args.preparation_workers > allocated_cpus:
            raise ValueError("CPU preparation workers exceed the allocated CPUs per task")
    cached_s2_manifest(args.corpus_manifest_path)
    init_values = (
        args.init_adapter_dir,
        args.init_adapter_sha256,
        args.init_adapter_run_id,
    )
    if any(init_values) and not all(init_values):
        raise ValueError(
            "--init_adapter_dir, --init_adapter_sha256, and "
            "--init_adapter_run_id must be given together"
        )
    if args.init_adapter_dir and not Path(args.init_adapter_dir).is_dir():
        raise ValueError("--init_adapter_dir does not exist")


def configure_topology(
    args: argparse.Namespace,
) -> tuple[WorldModelTopology, int, int, int]:
    # One node holds one complete TP/EP replica.
    rank = _env_int("RANK", _env_int("SLURM_PROCID", 0))
    world_size = _env_int("WORLD_SIZE", _env_int("SLURM_NTASKS", 1))
    local_rank = _env_int("LOCAL_RANK", _env_int("SLURM_LOCALID", 0))
    local_world_size = _env_int("LOCAL_WORLD_SIZE", _env_int("SLURM_NTASKS_PER_NODE", world_size))
    node_count = _env_int("SLURM_NNODES", _env_int("SLURM_JOB_NUM_NODES", 1))
    topology = WorldModelTopology(
        world_size=world_size,
        local_world_size=local_world_size,
        node_count=node_count,
        tp_size=args.tp_size,
        ep_size=args.ep_size,
        per_replica_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    ).validate()
    if not torch.cuda.is_available():
        raise RuntimeError("S0 LoRA requires ROCm GPUs; torch.cuda.is_available() is false")
    visible_device_count = torch.cuda.device_count()
    if visible_device_count == 1:
        device_index = 0
    elif visible_device_count == local_world_size:
        device_index = local_rank
    else:
        raise RuntimeError(
            "Each S0 LoRA rank must see one GPU or all local GPUs; "
            f"visible={visible_device_count}, local_world_size={local_world_size}"
        )
    torch.cuda.set_device(device_index)
    return topology, rank, local_rank, device_index


def initialize_distributed(
    rank: int,
    world_size: int,
    device_index: int,
) -> None:
    # NCCL connects all model replicas and tensor shards.
    if not dist.is_initialized():
        timeout_seconds = _env_int("MENTOR_DIST_INIT_TIMEOUT_SECONDS", 600)
        dist.init_process_group(
            backend="nccl",
            rank=rank,
            world_size=world_size,
            timeout=timedelta(seconds=timeout_seconds),
            device_id=torch.device("cuda", device_index),
        )
    if dist.get_rank() != rank or dist.get_world_size() != world_size:
        raise RuntimeError("Initialized process group does not match the validated topology")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# Block 3 creates the exact S0 token sequence and loss masks.






@lru_cache(maxsize=1)
def cached_s2_manifest(path):
    """Parse the large pinned manifest once per tokenization process."""
    config_path = Path(os.environ['S0_RUN_CONFIG'])
    if sha256_file(config_path) != os.environ['S0_RUN_CONFIG_SHA256']:
        raise ValueError('The selected training config changed before corpus loading')
    return load_corpus_manifest(path, corpus=json.loads(config_path.read_text())['corpus'])


def _tokenize_v3_trace(record, tokenizer, max_length, *, priority_weights=False, segment_telemetry=False):
    """Serialize a production row with its exact current-turn supervision."""
    if max_length != 8192 or priority_weights:
        raise ValueError("S2 forbids truncation and priority weighting")
    row = json.loads(record["trace_json"])
    manifest = cached_s2_manifest(os.environ["S2_CORPUS_MANIFEST_PATH"])
    return tokenize_training_row(row, tokenizer, expected_split=record["split"],
        contract_routes=manifest["contract_routes"], segment_loss_telemetry=segment_telemetry)



def _iter_flattened_sft_records(path, source_size, source_mtime_ns, expected_split, loss_contract, dataset_id=None):
    """Validate canonical production routes into the stable scalar Arrow schema."""
    del source_size, source_mtime_ns
    manifest = cached_s2_manifest(os.environ["S2_CORPUS_MANIFEST_PATH"])
    if dataset_id != manifest['production_id'] or loss_contract != S0_V3_TRACE_LOSS_CONTRACT:
        raise ValueError("Unknown S2 corpus or loss contract")
    routes = manifest["contract_routes"]
    with Path(path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                raise ValueError(f"Empty production line {line_number}")
            try:
                yield flatten_row(json.loads(line), expected_split=expected_split, contract_routes=routes)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(f"Invalid production row {path}:{line_number}: {exc}") from exc



def _load_flattened_sft_dataset(
    path: str,
    rank: int,
    *,
    expected_split: str,
    loss_contract: str,
    dataset_id: str | None = None,
):
    """Build one homogeneous Arrow cache, then share it across local TP ranks."""

    if dist.is_initialized():
        from datasets import concatenate_datasets
        report = json.loads(Path(os.environ['S2_PREPARED_CACHE_REPORT']).read_text())
        label = 'validation' if expected_split == 'validation' else 'training'
        prepared = report['datasets'][label]
        parts = [Dataset.from_file(file) for file in prepared['flattened_cache_files']]
        dataset = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
        dataset._fingerprint = prepared['flattened_fingerprint']
        return dataset
    source = Path(path).resolve()
    stat = source.stat()
    common_features = {
        "metadata_json": Value("string"),
        "question_family": Value("string"),
        "record_id": Value("string"),
        "fact_id": Value("string"),
        "prompt_form_id": Value("string"),
        "split": Value("string"),
    }
    if loss_contract not in S0_LOSS_CONTRACTS:
        raise ValueError(f"Unknown loss contract: {loss_contract!r}")
    features = Features(
        {"trace_json": Value("string"), **common_features}
    )
    # These source attributes force a new cache after a local file change.
    generator_kwargs = {
        "path": str(source),
        "source_size": stat.st_size,
        "source_mtime_ns": stat.st_mtime_ns,
        "expected_split": expected_split,
        "loss_contract": loss_contract,
        "dataset_id": dataset_id,
    }

    # All ranks must use one shared Hugging Face cache directory.
    # Rank 0 parses the source once. The other ranks use the same cache.
    if dist.is_initialized() and rank != 0:
        dist.barrier()
    dataset = Dataset.from_generator(
        _iter_flattened_sft_records,
        features=features,
        gen_kwargs=generator_kwargs,
    )
    if dist.is_initialized() and rank == 0:
        dist.barrier()
    return dataset


def _tokenization_cache_fingerprint(
    *,
    source_fingerprint: str,
    max_length: int,
    tokenizer_identity_sha256: str,
    loss_contract: str,
    segment_loss_telemetry: bool = False,
) -> str:
    """Return the cache identity for one tokenization contract."""

    identity = {
        "s2_manifest_sha256": sha256_file(Path(os.environ["S2_CORPUS_MANIFEST_PATH"])),
        "s2_training_sha256": sha256_file(REPO_ROOT / "runtime/world_model/s2_training_v4.py"),
        "s2_adapter_sha256": sha256_file(REPO_ROOT / "runtime/world_model/s2_production_adapter.py"),
        "s2_serializer_sha256": sha256_file(REPO_ROOT / "runtime/world_model/s2_3_tokens.py"),
        "training_code_sha256": os.environ.get("S0_TRAINING_CODE_SHA256"),
        "source_fingerprint": source_fingerprint,
        "max_length": max_length,
        "tokenizer_identity_sha256": tokenizer_identity_sha256,
        "loss_contract": loss_contract,
    }
    if segment_loss_telemetry:
        identity["loss_segments"] = {
            "schema_version": LOSS_SEGMENT_SCHEMA_VERSION,
            "implementation_sha256": sha256_file(
                REPO_ROOT / "runtime/world_model_training.py"
            ),
            "telemetry_schema_version": LOSS_TELEMETRY_SCHEMA_VERSION,
            "metrics_implementation_sha256": sha256_file(REPO_ROOT / "runtime/world_model/s2_loss_metrics.py"),
        }
    return hashlib.sha256(
        json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def load_tokenized_dataset(
    path: str,
    tokenizer,
    rank: int,
    *,
    max_length: int,
    label: str,
    tokenizer_identity_sha256: str,
    loss_contract: str,
    answer_key_path: str | None = None,
    dataset_id: str | None = None,
    segment_loss_telemetry: bool = False,
    preparation_workers: int = 1,
):
    if type(preparation_workers) is not int or preparation_workers < 1:
        raise ValueError("CPU preparation workers must be a positive integer")
    if loss_contract not in S0_LOSS_CONTRACTS:
        raise ValueError(f"Unknown loss contract: {loss_contract!r}")
    if segment_loss_telemetry and loss_contract not in S0_LOSS_CONTRACTS:
        raise ValueError("Segment loss telemetry requires a v3 trace loss contract")
    expected_split = "validation" if label == "validation" else "train"
    dataset = _load_flattened_sft_dataset(
        path,
        rank,
        expected_split=expected_split,
        loss_contract=loss_contract,
        dataset_id=dataset_id,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"{label} dataset is empty")
    question_families = list(dataset["question_family"])
    identities = {
        "flattened_cache_files": [item["filename"] for item in dataset.cache_files],
        "flattened_fingerprint": dataset._fingerprint,
        "source_stages": [json.loads(value).get("source_stage", "S2") for value in dataset["metadata_json"]],
        "record_ids": list(dataset["record_id"]),
        "fact_ids": list(dataset["fact_id"]),
        "question_families": question_families,
        "prompt_form_ids": list(dataset["prompt_form_id"]),
    }

    def tokenize_record(
        record: dict[str, Any],
        tokenizer_identity_sha256: str,
    ) -> dict[str, list[int]]:
        del tokenizer_identity_sha256
        if loss_contract in S0_LOSS_CONTRACTS:
            encoded = _tokenize_v3_trace(
                record,
                tokenizer,
                max_length,
                priority_weights=(
                    loss_contract == S0_V4_PRIORITY_LOSS_CONTRACT
                ),
                segment_telemetry=segment_loss_telemetry,
            )
            if segment_loss_telemetry:
                encoded["loss_group_ids"] = loss_group_ids(json.loads(record["metadata_json"]))
            return encoded
        raise ValueError(f"Unknown loss contract: {loss_contract!r}")

    if dist.is_initialized():
        from datasets import concatenate_datasets
        report = json.loads(Path(os.environ['S2_PREPARED_CACHE_REPORT']).read_text())
        prepared = report['datasets'][label]
        parts = [Dataset.from_file(file) for file in prepared['tokenized_cache_files']]
        tokenized = parts[0] if len(parts) == 1 else concatenate_datasets(parts)
        tokenized._fingerprint = prepared['fingerprint']
        if len(tokenized) != prepared['rows']:
            raise RuntimeError('Prepared S2 token cache changed its row count')
        validate_question_families(dataset_id, question_families, label=label)
        return tokenized, question_families, identities
    # Rank 0 builds the token cache once. The other TP ranks use that cache.
    if dist.is_initialized() and rank != 0:
        dist.barrier()
    # The fingerprint covers each value that can change token IDs or masks.
    tokenization_fingerprint = _tokenization_cache_fingerprint(
        source_fingerprint=dataset._fingerprint,
        max_length=max_length,
        tokenizer_identity_sha256=tokenizer_identity_sha256,
        loss_contract=loss_contract,
        segment_loss_telemetry=segment_loss_telemetry,
    )
    if dist.is_initialized():
        receipt_path = Path(os.environ['S2_PREPARED_CACHE_REPORT'])
        receipt = json.loads(receipt_path.read_text())
        if receipt['datasets'][label]['fingerprint'] != tokenization_fingerprint:
            raise RuntimeError('S2 tokenization cache identity changed; prepare on CPU before submitting')
    # Remove source columns after token conversion. Keep only IDs and masks.
    tokenized = dataset.map(
        tokenize_record,
        fn_kwargs={
            "tokenizer_identity_sha256": tokenizer_identity_sha256,
        },
        # Datasets adds a 15-character multiprocessing suffix within its
        # 64-character limit. Receipts still retain the complete SHA-256.
        new_fingerprint=tokenization_fingerprint[:48],
        num_proc=preparation_workers if preparation_workers > 1 else None,
        remove_columns=dataset.column_names,
        desc=f"Tokenizing {label} prompt/completion rows" if rank == 0 else None,
    )
    tokenized._fingerprint = tokenization_fingerprint
    if dist.is_initialized() and rank == 0:
        dist.barrier()
    validate_question_families(dataset_id, question_families, label=label)
    return tokenized, question_families, identities


def pad_loss_weights(
    examples: list[dict[str, Any]],
    *,
    padded_length: int,
    padding_side: str,
) -> torch.Tensor:
    """Pad row-normalized token weights with the tokenizer's alignment."""

    if padding_side not in {"left", "right"}:
        raise RuntimeError(f"Unsupported tokenizer padding side: {padding_side!r}")
    weights = torch.zeros(
        (len(examples), padded_length), dtype=torch.float32
    )
    for row_index, example in enumerate(examples):
        row_weights = torch.tensor(
            example["loss_weights"], dtype=torch.float32
        )
        row_length = len(example["input_ids"])
        if row_weights.numel() != row_length or row_length > padded_length:
            raise RuntimeError(
                "A priority loss mask differs from its token sequence"
            )
        start = 0 if padding_side == "right" else padded_length - row_length
        weights[row_index, start : start + row_length] = row_weights
    return weights


class S0DataCollator(DataCollatorForLanguageModeling):
    """Collate S0 trajectories with completion-only labels."""

    def torch_call(self, examples):
        """Pad optional per-token weights alongside the standard SFT batch."""

        segmented = ["loss_segments" in example for example in examples]
        if any(segmented) and not all(segmented):
            raise RuntimeError("A batch cannot mix segmented and unsegmented SFT rows")
        batch = super().torch_call(
            [{key: value for key, value in example.items() if key not in {"loss_segments", "loss_field_masks", "loss_group_ids"}}
             for example in examples] if any(segmented) else examples
        )
        weighted = ["loss_weights" in example for example in examples]
        if any(weighted) and not all(weighted):
            raise RuntimeError(
                "A batch cannot mix weighted and uniform SFT rows"
            )
        if all(weighted):
            batch["loss_weights"] = pad_loss_weights(
                examples,
                padded_length=int(batch["input_ids"].shape[1]),
                # TRL's DataCollatorForLanguageModeling pads every field on
                # the right, independently of the tokenizer configuration.
                padding_side="right",
            )
        if all(segmented):
            segments = torch.zeros_like(batch["input_ids"])
            for index, example in enumerate(examples):
                values = example["loss_segments"]
                if len(values) != len(example["input_ids"]):
                    raise RuntimeError("A loss segment mask differs from its token sequence")
                segments[index, :len(values)] = torch.tensor(values, dtype=torch.long)
            if (
                ((segments < 0) | (segments > len(LOSS_SEGMENT_NAMES))).any()
                or ((segments > 0) != (batch["labels"] != -100)).any()
            ):
                raise RuntimeError("Loss segments do not match completion-only labels")
            batch["loss_segments"] = segments
            for name in ("loss_field_masks", "loss_group_ids"):
                present = [name in example for example in examples]
                if any(present) and not all(present):
                    raise RuntimeError(f"A batch cannot mix rows with and without {name}")
                if all(present):
                    if name == "loss_group_ids":
                        values = torch.tensor([example[name] for example in examples], dtype=torch.long)
                        if values.shape != (len(examples), 3):
                            raise RuntimeError("Each row requires stage, family, and source-trace IDs")
                    else:
                        values = torch.zeros_like(batch["input_ids"])
                        for index, example in enumerate(examples):
                            if len(example[name]) != len(example["input_ids"]):
                                raise RuntimeError("Field masks differ from the token sequence")
                            values[index, :len(example[name])] = torch.tensor(example[name], dtype=torch.long)
                        if ((values > 0) & (segments != 3)).any():
                            raise RuntimeError("Field masks must lie within structured-final tokens")
                    batch[name] = values
        return batch


def assert_s0_supervision(
    dataset,
    collator,
    loss_contract: str,
    max_examples: int = 8,
) -> dict[str, int]:
    # Inspect a small sample before the model allocates its weights.
    checked_prompt = 0
    checked_completion = 0
    checked_priority_rows = 0
    if loss_contract not in S0_LOSS_CONTRACTS:
        raise ValueError(f"Unknown loss contract: {loss_contract!r}")
    for index in range(min(max_examples, len(dataset))):
        example = dataset[index]
        mask = example.get("completion_mask")
        if not mask or 0 not in mask or 1 not in mask:
            raise RuntimeError(f"S0 preflight found an invalid completion mask in row {index}")
        batch = collator([example])
        labels = batch["labels"][0].tolist()
        input_ids = batch["input_ids"][0].tolist()
        for position, is_completion in enumerate(mask):
            if is_completion:
                if labels[position] != input_ids[position]:
                    raise RuntimeError(
                        f"Assistant token is masked or altered at row {index}, position {position}"
                    )
                checked_completion += 1
            else:
                if labels[position] != -100:
                    raise RuntimeError(
                        f"Prompt token receives loss at row {index}, position {position}"
                    )
                checked_prompt += 1
        weights = example.get("loss_weights")
        if loss_contract == S0_V4_PRIORITY_LOSS_CONTRACT:
            if not isinstance(weights, list) or len(weights) != len(mask):
                raise RuntimeError(
                    f"S0 priority row {index} lacks one weight per token"
                )
            positive = []
            for position, (is_completion, weight) in enumerate(
                zip(mask, weights, strict=True)
            ):
                if not math.isfinite(float(weight)) or float(weight) < 0.0:
                    raise RuntimeError(
                        f"S0 priority row {index} has an invalid weight at "
                        f"position {position}"
                    )
                if is_completion:
                    if float(weight) <= 0.0:
                        raise RuntimeError(
                            f"S0 priority row {index} masks a completion "
                            f"weight at position {position}"
                        )
                    positive.append(float(weight))
                elif float(weight) != 0.0:
                    raise RuntimeError(
                        f"S0 priority row {index} weights a prompt token at "
                        f"position {position}"
                    )
            if not math.isclose(
                sum(positive) / len(positive), 1.0, rel_tol=1e-6, abs_tol=1e-6
            ):
                raise RuntimeError(
                    f"S0 priority row {index} weights are not mean-normalized"
                )
            collated_weights = batch["loss_weights"][0, : len(mask)].tolist()
            if any(
                not math.isclose(actual, expected, rel_tol=1e-6, abs_tol=1e-6)
                for actual, expected in zip(
                    collated_weights, weights, strict=True
                )
            ):
                raise RuntimeError(
                    f"S0 priority row {index} weights changed during collation"
                )
            checked_priority_rows += 1
        elif weights is not None or "loss_weights" in batch:
            raise RuntimeError(
                "A uniform loss contract contains priority token weights"
            )
        if "mapping_target_mask" in example or "mapping_target_mask" in batch:
            raise RuntimeError("A trajectory row has a mapping target mask")
    if checked_prompt == 0 or checked_completion == 0:
        raise RuntimeError("S0 preflight did not inspect prompt and completion tokens")
    return {
        "examples_checked": min(max_examples, len(dataset)),
        "prompt_tokens_masked": checked_prompt,
        "completion_tokens_trainable": checked_completion,
        "priority_rows_checked": checked_priority_rows,
    }


# Block 4 installs LoRA with the required tensor placements.
def _replicate_linear(module: nn.Linear, device_mesh) -> None:
    from transformers.integrations.tensor_parallel import ReplicateParallel

    for name, parameter in list(module.named_parameters(recurse=False)):
        replicated = distribute_tensor(parameter, device_mesh, [Replicate()], src_data_rank=0)
        module.register_parameter(name, nn.Parameter(replicated, requires_grad=True))
    ReplicateParallel().prepare_module_tp(module, device_mesh)


def _require_close(label: str, actual: torch.Tensor, expected: torch.Tensor) -> None:
    if not torch.allclose(actual, expected, rtol=1e-4, atol=1e-5):
        difference = float((actual - expected).abs().max().item())
        raise RuntimeError(f"TP LoRA parity failed for {label}; max_abs_diff={difference}")


def assert_tp_lora_gradient_parity(device_mesh) -> None:
    """Compare both adapter layouts with an unsharded numerical reference."""

    device = torch.device("cuda", torch.cuda.current_device())
    rank = device_mesh.get_local_rank()
    width = 2 * device_mesh.size()
    lora_rank = 4
    scaling = 2.0

    # Test the q/k/v layout against one full reference layer.
    # The A matrix is replicated, and the B matrix uses column shards.
    torch.manual_seed(1103)
    q_base = nn.Linear(width, width, bias=False, device=device, dtype=torch.float32)
    q_base_weight = q_base.weight.detach().clone()
    parallelize_module(q_base, device_mesh, ColwiseParallel(use_local_output=True))
    q_wrapper = TPAwareLoraLinear(q_base, lora_rank, int(scaling * lora_rank), torch.float32, device)
    nn.init.normal_(q_wrapper.lora_B.weight, std=0.05)
    q_a = q_wrapper.lora_A.weight.detach().clone()
    q_b = q_wrapper.lora_B.weight.detach().clone()
    _replicate_linear(q_wrapper.lora_A, device_mesh)
    parallelize_module(
        q_wrapper,
        device_mesh,
        {"lora_B": ColwiseParallel(output_layouts=Shard(-1), use_local_output=True)},
    )
    q_wrapper.base_layer.weight.requires_grad_(False)
    q_input = torch.randn(3, width, device=device, requires_grad=True)
    q_output = q_wrapper(q_input)
    q_output.square().sum().backward()

    q_reference_input = q_input.detach().clone().requires_grad_(True)
    q_reference_a = q_a.detach().clone().requires_grad_(True)
    q_reference_b = q_b.detach().clone().requires_grad_(True)
    q_reference = torch.nn.functional.linear(q_reference_input, q_base_weight)
    q_reference = q_reference + torch.nn.functional.linear(
        torch.nn.functional.linear(q_reference_input, q_reference_a), q_reference_b
    ) * scaling
    q_reference.square().sum().backward()
    output_chunk = q_reference.chunk(device_mesh.size(), dim=-1)[rank]
    b_gradient_chunk = q_reference_b.grad.chunk(device_mesh.size(), dim=0)[rank]
    _require_close("qkv forward", q_output, output_chunk)
    _require_close("qkv replicated A gradient", q_wrapper.lora_A.weight.grad.to_local(), q_reference_a.grad)
    _require_close("qkv colwise B gradient", q_wrapper.lora_B.weight.grad.to_local(), b_gradient_chunk)

    # Test the output layout against one full reference layer.
    # The A matrix uses row shards, and the B matrix is replicated.
    torch.manual_seed(2207)
    o_base = nn.Linear(width, width, bias=False, device=device, dtype=torch.float32)
    o_base_weight = o_base.weight.detach().clone()
    parallelize_module(o_base, device_mesh, RowwiseParallel(use_local_output=True))
    o_wrapper = TPAwareLoraLinear(o_base, lora_rank, int(scaling * lora_rank), torch.float32, device)
    nn.init.normal_(o_wrapper.lora_B.weight, std=0.05)
    o_a = o_wrapper.lora_A.weight.detach().clone()
    o_b = o_wrapper.lora_B.weight.detach().clone()
    parallelize_module(
        o_wrapper,
        device_mesh,
        {"lora_A": RowwiseParallel(input_layouts=Shard(-1), use_local_output=True)},
    )
    _replicate_linear(o_wrapper.lora_B, device_mesh)
    o_wrapper.base_layer.weight.requires_grad_(False)
    full_o_input = torch.randn(3, width, device=device)
    local_o_input = full_o_input.chunk(device_mesh.size(), dim=-1)[rank].detach().clone().requires_grad_(True)
    o_output = o_wrapper(local_o_input)
    o_output.square().sum().backward()

    o_reference_a = o_a.detach().clone().requires_grad_(True)
    o_reference_b = o_b.detach().clone().requires_grad_(True)
    o_reference = torch.nn.functional.linear(full_o_input, o_base_weight)
    o_reference = o_reference + torch.nn.functional.linear(
        torch.nn.functional.linear(full_o_input, o_reference_a), o_reference_b
    ) * scaling
    o_reference.square().sum().backward()
    a_gradient_chunk = o_reference_a.grad.chunk(device_mesh.size(), dim=1)[rank]
    _require_close("o forward", o_output, o_reference)
    _require_close("o rowwise A gradient", o_wrapper.lora_A.weight.grad.to_local(), a_gradient_chunk)
    _require_close("o replicated B gradient", o_wrapper.lora_B.weight.grad.to_local(), o_reference_b.grad)

    dist.barrier(group=device_mesh.get_group())
    del q_wrapper, q_reference, o_wrapper, o_reference
    torch.cuda.empty_cache()


def inject_tp_lora(model, spec: LoraSpec, seed: int) -> list[str]:
    if spec.dropout != 0.0:
        raise ValueError("TP LoRA injection requires dropout=0")
    device_mesh = getattr(model, "_device_mesh", None)
    if device_mesh is None or device_mesh.size() != getattr(model, "_tp_size", None):
        raise RuntimeError("Model has no compatible native TP device mesh")
    # Freeze every base parameter before any LoRA module enters the model.
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Select every attention projection and no expert parameter.
    candidates = [
        (name, module)
        for name, module in model.named_modules()
        if name.rsplit(".", 1)[-1] in ATTENTION_LORA_TARGETS
    ]
    expected = model.config.num_hidden_layers * len(ATTENTION_LORA_TARGETS)
    if len(candidates) != expected:
        raise RuntimeError(f"Expected {expected} attention LoRA targets, found {len(candidates)}")

    torch.manual_seed(seed)
    injected = []
    for name, base_layer in candidates:
        if not isinstance(base_layer, nn.Linear):
            raise TypeError(f"LoRA target {name} is {type(base_layer).__name__}, not nn.Linear")
        if not isinstance(base_layer.weight, DTensor):
            raise RuntimeError(f"LoRA target {name} was not sharded by the native TP plan")
        target = name.rsplit(".", 1)[-1]
        wrapper = TPAwareLoraLinear(
            base_layer,
            r=spec.r,
            alpha=spec.alpha,
            dtype=base_layer.weight.dtype,
            device=torch.device("cuda", torch.cuda.current_device()),
        )
        if target in {"q_proj", "k_proj", "v_proj"}:
            # q/k/v input is replicated and output is colwise-sharded.
            _replicate_linear(wrapper.lora_A, device_mesh)
            parallelize_module(
                wrapper,
                device_mesh,
                {"lora_B": ColwiseParallel(output_layouts=Shard(-1), use_local_output=True)},
            )
        elif target == "o_proj":
            # o_proj input is rowwise-sharded and output is replicated.
            parallelize_module(
                wrapper,
                device_mesh,
                {"lora_A": RowwiseParallel(input_layouts=Shard(-1), use_local_output=True)},
            )
            _replicate_linear(wrapper.lora_B, device_mesh)
        # Replace the native layer but keep its frozen base projection.
        parent_name, attribute = name.rsplit(".", 1)
        setattr(model.get_submodule(parent_name), attribute, wrapper)
        injected.append(name)

    trainable = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    if len(trainable) != expected * 2:
        raise RuntimeError(f"Expected {expected * 2} trainable LoRA tensors, found {len(trainable)}")
    if any(".lora_A." not in name and ".lora_B." not in name for name in trainable):
        raise RuntimeError(f"Non-LoRA parameters remain trainable: {trainable}")
    if any(not isinstance(parameter, DTensor) for parameter in model.parameters() if parameter.requires_grad):
        raise RuntimeError("Every trainable LoRA tensor must have an explicit TP placement")
    return injected


def _lora_parameters(model) -> list[tuple[str, DTensor]]:
    return [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and (".lora_A." in name or ".lora_B." in name)
    ]


def _adapter_parameters(model) -> list[tuple[str, nn.Parameter]]:
    return list(_lora_parameters(model))


def _peft_key(name: str) -> str:
    return "base_model.model." + name


# Block 5 saves and restores the LoRA state.
def _write_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_adapter(model, output_dir: Path, args: argparse.Namespace, topology: WorldModelTopology, rank: int) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = output_dir / "tp_adapter_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    adapter_parameters = _adapter_parameters(model)
    logical_trainable_parameters = sum(
        int(parameter.numel()) for _, parameter in adapter_parameters
    )
    # Save one local shard per rank for an exact train resume.
    local_state = {
        name: parameter.to_local().detach().cpu().contiguous()
        for name, parameter in adapter_parameters
    }
    save_file(local_state, shard_dir / f"rank-{rank:05d}.safetensors")

    # Gather full LoRA tensors for standard PEFT inference.
    full_state = {}
    for name, parameter in _lora_parameters(model):
        full = parameter.full_tensor()
        if rank == 0:
            full_state[_peft_key(name)] = full.detach().cpu().contiguous()
    if rank == 0:
        save_file(full_state, output_dir / ADAPTER_WEIGHTS_NAME)
        stable_model_path = os.environ.get("MODEL_PATH", str(args.model_path))
        _write_json(
            output_dir / ADAPTER_CONFIG_NAME,
            {
                "alpha_pattern": {},
                "auto_mapping": None,
                "base_model_name_or_path": stable_model_path,
                "bias": "none",
                "exclude_modules": None,
                "fan_in_fan_out": False,
                "inference_mode": True,
                "init_lora_weights": True,
                "layer_replication": None,
                "layers_pattern": None,
                "layers_to_transform": None,
                "loftq_config": {},
                "lora_alpha": args.lora_alpha,
                "lora_bias": False,
                "lora_dropout": 0.0,
                "megatron_config": None,
                "megatron_core": "megatron.core",
                "modules_to_save": None,
                "peft_type": "LORA",
                "r": args.lora_r,
                "rank_pattern": {},
                "revision": None,
                "target_modules": sorted(ATTENTION_LORA_TARGETS),
                "task_type": "CAUSAL_LM",
                "use_dora": False,
                "use_rslora": False,
            },
        )
        # Bind the adapter to its model, corpus, tokenizer, and run contract.
        adapter_identity = {
            **required_run_identity(),
            "tokenizer_artifacts_sha256": args.tokenizer_artifacts_sha256,
        }
        tp_manifest = {
            "format": "mentor-rl-s0-tp-lora-v1",
            "topology": asdict(topology),
            "base_model": stable_model_path,
            "lora": asdict(LoraSpec(args.lora_r, args.lora_alpha, args.lora_dropout)),
            "objective": loss_contract_config(args.loss_contract),
            "logical_trainable_parameters": logical_trainable_parameters,
            "rank_shards": topology.world_size,
            "consolidated_peft_adapter": ADAPTER_WEIGHTS_NAME,
            "identity": adapter_identity,
        }
        initialization = adapter_initialization_record(args)
        if initialization is not None:
            tp_manifest["initialization"] = initialization
        _write_json(output_dir / TP_MANIFEST_NAME, tp_manifest)
        # Reload the consolidated adapter and require exact tensor equality.
        reloaded = load_file(output_dir / ADAPTER_WEIGHTS_NAME, device="cpu")
        if set(reloaded) != set(full_state) or any(
            not torch.equal(reloaded[name], tensor) for name, tensor in full_state.items()
        ):
            raise RuntimeError("Consolidated PEFT adapter failed exact save/reload parity")
        from peft import LoraConfig

        parsed = LoraConfig.from_pretrained(output_dir)
        if set(parsed.target_modules or ()) != set(ATTENTION_LORA_TARGETS):
            raise RuntimeError("Consolidated adapter_config.json is not PEFT-compatible")
    dist.barrier()




















def load_adapter_shard(
    model,
    checkpoint: Path,
    topology: WorldModelTopology,
    rank: int,
    loss_contract: str,
    tokenizer_artifacts_sha256: str,
) -> None:
    manifest = json.loads((checkpoint / TP_MANIFEST_NAME).read_text(encoding="utf-8"))
    if manifest.get("format") != "mentor-rl-s0-tp-lora-v1":
        raise RuntimeError("The checkpoint has an unsupported S0 LoRA format")
    # A resume must use the same shard layout and the same artifact identity.
    saved_topology = manifest.get("topology", {})
    for field in ("world_size", "tp_size", "ep_size"):
        if saved_topology.get(field) != getattr(topology, field):
            raise RuntimeError(
                f"Checkpoint {field}={saved_topology.get(field)!r} does not match current {getattr(topology, field)}"
            )
    saved_objective = manifest.get("objective")
    expected_objective = loss_contract_config(loss_contract)
    if saved_objective != expected_objective:
        raise RuntimeError("The checkpoint loss contract does not match this run")
    expected_identity = {
        **required_run_identity(),
        "tokenizer_artifacts_sha256": tokenizer_artifacts_sha256,
    }
    if manifest.get("identity") != expected_identity:
        raise RuntimeError(
            "Checkpoint model and tokenizer identity differs from the launch contract"
        )
    shard_path = checkpoint / "tp_adapter_shards" / f"rank-{rank:05d}.safetensors"
    state = load_file(shard_path, device="cpu")
    expected = dict(_adapter_parameters(model))
    if set(state) != set(expected):
        raise RuntimeError("Rank-local adapter checkpoint keys do not match the injected model")
    # Copy each saved local tensor into its installed adapter parameter.
    with torch.no_grad():
        for name, parameter in expected.items():
            local = parameter.to_local()
            if tuple(local.shape) != tuple(state[name].shape):
                raise RuntimeError(f"Adapter shard shape mismatch for {name}")
            local.copy_(state[name].to(local.device, dtype=local.dtype))
    dist.barrier()


def adapter_initialization_record(args: argparse.Namespace) -> dict[str, str] | None:
    """Return the parent adapter that started this run, if any."""

    if not getattr(args, "init_adapter_dir", None):
        return None
    return {
        "parent": "s1_checkpoint",
        "checkpoint_path": str(args.init_adapter_dir),
        "run_id": str(args.init_adapter_run_id),
        "adapter_sha256": str(args.init_adapter_sha256),
    }


def initialize_adapter_from_checkpoint(
    model,
    checkpoint: Path,
    args: argparse.Namespace,
) -> None:
    """Copy a completed parent adapter into this run before step 0."""

    adapter_path = checkpoint / ADAPTER_WEIGHTS_NAME
    if sha256_file(adapter_path) != args.init_adapter_sha256:
        raise RuntimeError("The parent adapter differs from the launch contract")
    manifest = json.loads((checkpoint / TP_MANIFEST_NAME).read_text(encoding="utf-8"))
    identity = manifest.get("identity", {})
    current = required_run_identity()
    # The parent must use this base model, tokenizer, and LoRA shape.
    if (
        manifest.get("format") != "mentor-rl-s0-tp-lora-v1"
        or manifest.get("lora") != asdict(LoraSpec(args.lora_r, args.lora_alpha, args.lora_dropout))
        or identity.get("run_id") != args.init_adapter_run_id
        or identity.get("model_identity_sha256") != current["model_identity_sha256"]
        or identity.get("tokenizer_manifest_sha256") != current["tokenizer_manifest_sha256"]
        or identity.get("tokenizer_artifacts_sha256") != args.tokenizer_artifacts_sha256
    ):
        raise RuntimeError("The parent adapter contract differs from this run")
    state = load_file(adapter_path, device="cpu")
    parameters = dict(_lora_parameters(model))
    if set(state) != {_peft_key(name) for name in parameters}:
        raise RuntimeError("Parent adapter keys do not match the injected model")
    # The consolidated tensors fit any TP layout, so slice each one for this rank.
    with torch.no_grad():
        for name, parameter in parameters.items():
            full = state[_peft_key(name)]
            if tuple(full.shape) != tuple(parameter.shape):
                raise RuntimeError(f"Parent adapter shape mismatch for {name}")
            local = parameter.to_local()
            sharded = distribute_tensor(
                full.to(local.device, dtype=local.dtype),
                parameter.device_mesh,
                parameter.placements,
                src_data_rank=0,
            )
            local.copy_(sharded.to_local())
    # Require that every installed tensor gathers back to the parent tensor.
    for name, parameter in parameters.items():
        gathered = parameter.full_tensor().detach().cpu()
        if not torch.equal(gathered, state[_peft_key(name)].to(gathered.dtype)):
            raise RuntimeError(f"Parent adapter load parity failed for {name}")
    dist.barrier()


def _optimizer_parameters(optimizer) -> list[torch.Tensor]:
    return [parameter for group in optimizer.param_groups for parameter in group["params"]]


def save_optimizer_shard(optimizer, output_dir: Path, rank: int) -> None:
    # Store optimizer tensors in stable parameter order for this rank.
    parameters = _optimizer_parameters(optimizer)
    index = {id(parameter): position for position, parameter in enumerate(parameters)}
    states = {}
    for parameter, state in optimizer.state.items():
        encoded = {}
        for key, value in state.items():
            if isinstance(value, DTensor):
                encoded[key] = {"is_dtensor": True, "value": value.to_local().detach().cpu()}
            elif torch.is_tensor(value):
                encoded[key] = {
                    "is_dtensor": False,
                    "device_type": value.device.type,
                    "value": value.detach().cpu(),
                }
            else:
                encoded[key] = value
        states[index[id(parameter)]] = encoded
    groups = []
    offset = 0
    for group in optimizer.param_groups:
        item = {key: value for key, value in group.items() if key != "params"}
        item["params"] = list(range(offset, offset + len(group["params"])))
        offset += len(group["params"])
        groups.append(item)
    torch.save({"state": states, "param_groups": groups}, output_dir / f"optimizer-rank-{rank:05d}.pt")


def load_optimizer_shard(optimizer, checkpoint: Path, rank: int) -> None:
    payload = torch.load(
        checkpoint / f"optimizer-rank-{rank:05d}.pt", map_location="cpu", weights_only=False
    )
    # Rebuild each DTensor state with the parameter placement from this run.
    parameters = _optimizer_parameters(optimizer)
    optimizer.state.clear()
    for index, encoded in payload["state"].items():
        parameter = parameters[int(index)]
        restored = {}
        for key, value in encoded.items():
            if isinstance(value, dict) and "is_dtensor" in value:
                device = torch.device("cuda", torch.cuda.current_device())
                tensor = value["value"]
                if value["is_dtensor"]:
                    if not isinstance(parameter, DTensor):
                        raise RuntimeError(f"Optimizer expected a DTensor parameter for state {index}")
                    tensor = tensor.to(device)
                    tensor = DTensor.from_local(
                        tensor,
                        parameter.device_mesh,
                        parameter.placements,
                        run_check=False,
                        shape=parameter.shape,
                        stride=parameter.stride(),
                    )
                elif value.get("device_type") != "cpu":
                    tensor = tensor.to(device)
                restored[key] = tensor
            else:
                restored[key] = value
        optimizer.state[parameter] = restored
    for current, saved in zip(optimizer.param_groups, payload["param_groups"], strict=True):
        for key, value in saved.items():
            if key != "params":
                current[key] = value


def save_rng(output_dir: Path, rank: int) -> None:
    torch.save(
        {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.random.get_rng_state(),
            "cuda": torch.cuda.random.get_rng_state(),
        },
        output_dir / f"rng-rank-{rank:05d}.pt",
    )


def load_rng(checkpoint: Path, rank: int) -> None:
    payload = torch.load(checkpoint / f"rng-rank-{rank:05d}.pt", map_location="cpu", weights_only=False)
    random.setstate(payload["python"])
    np.random.set_state(payload["numpy"])
    torch.random.set_rng_state(payload["torch"])
    torch.cuda.random.set_rng_state(payload["cuda"], device=torch.cuda.current_device())


def checkpoint_paths(output_dir: Path) -> list[Path]:
    result = []
    for path in output_dir.glob("checkpoint-*"):
        try:
            int(path.name.rsplit("-", 1)[1])
        except ValueError:
            continue
        if path.is_dir() and (path / "CHECKPOINT_COMPLETE").is_file():
            result.append(path)
    return sorted(result, key=lambda path: int(path.name.rsplit("-", 1)[1]))


def resolve_resume(value: str | None, output_dir: Path) -> Path | None:
    if not value:
        return None
    if value.lower() in {"auto", "true", "yes", "latest"}:
        paths = checkpoint_paths(output_dir)
        return paths[-1] if paths else None
    path = Path(value)
    if not path.is_dir():
        raise FileNotFoundError(f"Resume checkpoint does not exist: {path}")
    return path


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    state: LoopState,
    output_dir: Path,
    args: argparse.Namespace,
    topology: WorldModelTopology,
    rank: int,
    *,
    final: bool = False,
) -> None:
    # The final state uses the output root. Interim states use step directories.
    destination = output_dir if final else output_dir / f"checkpoint-{state.global_step}"
    destination.mkdir(parents=True, exist_ok=True)
    save_adapter(model, destination, args, topology, rank)
    save_optimizer_shard(optimizer, destination, rank)
    save_rng(destination, rank)
    if rank == 0:
        torch.save(scheduler.state_dict(), destination / "scheduler.pt")
        _write_json(destination / TRAINING_STATE_NAME, asdict(state))
    dist.barrier()
    # Publish the complete marker only after every rank writes its files.
    if rank == 0 and not final:
        (destination / "CHECKPOINT_COMPLETE").write_text(
            f"global_step={state.global_step}\n", encoding="utf-8"
        )
    dist.barrier()
    # Retain selected inference adapters before rolling checkpoints are pruned.
    if rank == 0 and not final and state.global_step in getattr(args, "diagnostic_snapshot_steps", []):
        capture_validation_snapshot(
            destination, output_dir, state.global_step, args.diagnostic_exposure_manifest_args,
        )
    dist.barrier()
    # Keep only the newest complete interim checkpoints.
    if rank == 0 and not final:
        stale = checkpoint_paths(output_dir)[: -args.save_total_limit]
        for path in stale:
            shutil.rmtree(path)
    dist.barrier()


def load_checkpoint(
    model,
    optimizer,
    scheduler,
    checkpoint: Path,
    topology: WorldModelTopology,
    rank: int,
    loss_contract: str,
    tokenizer_artifacts_sha256: str,
) -> LoopState:
    load_adapter_shard(
        model,
        checkpoint,
        topology,
        rank,
        loss_contract,
        tokenizer_artifacts_sha256,
    )
    load_optimizer_shard(optimizer, checkpoint, rank)
    scheduler.load_state_dict(torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True))
    load_rng(checkpoint, rank)
    payload = json.loads((checkpoint / TRAINING_STATE_NAME).read_text(encoding="utf-8"))
    return LoopState(**payload)


def move_batch(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to(torch.cuda.current_device(), non_blocking=True) for key, value in batch.items()}


def assert_identical_tp_batch(
    batch: dict[str, torch.Tensor], group, *, global_step: int, batch_index: int
) -> list[int]:
    """Check shape and content fingerprints before every model forward."""

    # Each TP rank must receive identical IDs, masks, and sequence lengths.
    checksum = torch.zeros(4, dtype=torch.int64, device=torch.cuda.current_device())
    for key_index, key in enumerate(sorted(batch)):
        source = batch[key].detach()
        if source.is_floating_point():
            if not torch.isfinite(source).all():
                raise RuntimeError(
                    f"TP batch field {key!r} contains a non-finite value"
                )
            tensor = source.mul(1_000_000).round().to(torch.int64).reshape(-1)
        else:
            tensor = source.to(torch.int64).reshape(-1)
        positions = torch.arange(1, tensor.numel() + 1, device=tensor.device, dtype=torch.int64)
        checksum[0] += tensor.numel()
        checksum[1] += tensor.sum()
        checksum[2] += (tensor * positions).sum()
        checksum[3] += (key_index + 1) * (tensor.square().sum() + len(key))
    minimum = checksum.clone()
    maximum = checksum.clone()
    dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=group)
    dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
    if not torch.equal(minimum, maximum):
        raise RuntimeError(
            "TP ranks received different model inputs before forward at "
            f"global_step={global_step}, batch_index={batch_index}: "
            f"local={checksum.tolist()}, min={minimum.tolist()}, max={maximum.tolist()}"
        )
    return checksum.tolist()


def assert_first_step_gradient_contract(model, optimizer, group) -> None:
    """Require a frozen base and finite LoRA gradients on every TP rank."""

    # The first step detects an unfrozen base or a disconnected adapter.
    optimizer_parameters = {id(parameter) for parameter in _optimizer_parameters(optimizer)}
    local_errors = []
    for name, parameter in model.named_parameters():
        is_adapter = (
            ".lora_A." in name
            or ".lora_B." in name
        )
        if is_adapter:
            if not parameter.requires_grad or id(parameter) not in optimizer_parameters:
                local_errors.append(f"trainable adapter parameter missing from optimizer: {name}")
            if parameter.grad is None:
                local_errors.append(f"adapter parameter has no first-step gradient: {name}")
            else:
                gradient = parameter.grad.to_local() if isinstance(parameter.grad, DTensor) else parameter.grad
                if not torch.isfinite(gradient).all():
                    local_errors.append(f"adapter parameter has non-finite gradient: {name}")
        else:
            if parameter.requires_grad:
                local_errors.append(f"base parameter is not frozen: {name}")
            if parameter.grad is not None:
                local_errors.append(f"frozen base parameter acquired a gradient: {name}")
            if id(parameter) in optimizer_parameters:
                local_errors.append(f"frozen base parameter is present in optimizer: {name}")
    gathered: list[list[str] | None] = [None] * dist.get_world_size(group=group)
    dist.all_gather_object(gathered, local_errors, group=group)
    errors = [f"rank{index}: {error}" for index, items in enumerate(gathered) for error in (items or [])]
    if errors:
        raise RuntimeError("First-step frozen-base/gradient gate failed: " + "; ".join(errors[:20]))


def assert_tp_replicated_lora_parity(model, group, *, gradients: bool) -> int:
    """Require identical gradients/parameters for every replicated LoRA tensor."""

    checked = 0
    for name, parameter in _lora_parameters(model):
        if parameter.placements != (Replicate(),):
            continue
        value = parameter.grad if gradients else parameter
        kind = "gradient" if gradients else "parameter"
        if value is None:
            raise RuntimeError(f"Replicated LoRA {kind} is missing for {name}")
        if not isinstance(value, DTensor) or value.placements != (Replicate(),):
            raise RuntimeError(
                f"Replicated LoRA {kind} has the wrong DTensor placement for {name}"
            )
        local = value.to_local().detach()
        if not torch.isfinite(local).all():
            raise RuntimeError(f"Replicated LoRA {kind} is non-finite for {name}")
        minimum = local.clone()
        maximum = local.clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=group)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=group)
        if not torch.equal(minimum, maximum):
            max_abs_diff = float((maximum - minimum).abs().max().item())
            raise RuntimeError(
                f"TP replicated LoRA {kind}s diverged for {name}; "
                f"max_abs_diff={max_abs_diff}"
            )
        checked += 1
    if checked == 0:
        raise RuntimeError("No replicated LoRA tensors were available for TP parity")
    return checked


def assert_finite_lora_parameters(model, group) -> None:
    local_ok = all(
        torch.isfinite(parameter.to_local()).all().item()
        for _, parameter in _adapter_parameters(model)
    )
    status = torch.tensor(int(local_ok), device=torch.cuda.current_device())
    dist.all_reduce(status, op=dist.ReduceOp.MIN, group=group)
    if status.item() != 1:
        raise RuntimeError("First optimizer step produced non-finite adapter parameters")


def average_lora_gradients(model, dp_group, dp_size: int) -> None:
    """Average corresponding local LoRA shards across model replicas."""

    for name, parameter in _adapter_parameters(model):
        if parameter.grad is None:
            raise RuntimeError(f"Adapter parameter has no gradient before DP reduction: {name}")
        gradient = parameter.grad.to_local() if isinstance(parameter.grad, DTensor) else parameter.grad
        dist.all_reduce(gradient, op=dist.ReduceOp.SUM, group=dp_group)
        gradient.div_(dp_size)


def assert_dp_lora_parameter_parity(model, dp_group) -> None:
    """Fail if corresponding LoRA shards differ across model replicas."""

    for name, parameter in _adapter_parameters(model):
        local = parameter.to_local().detach().float()
        checksum = torch.stack((local.sum(), local.square().sum()))
        minimum, maximum = checksum.clone(), checksum.clone()
        dist.all_reduce(minimum, op=dist.ReduceOp.MIN, group=dp_group)
        dist.all_reduce(maximum, op=dist.ReduceOp.MAX, group=dp_group)
        if not torch.allclose(minimum, maximum, rtol=1e-5, atol=1e-6):
            raise RuntimeError(f"DP replicas diverged for adapter shard {name}")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def compute_loss_objective(
    model,
    batch: dict[str, torch.Tensor],
    loss_contract: str,
) -> dict[str, Any]:
    """Compute one forward pass and the fixed S0 loss contract."""

    if loss_contract not in S0_LOSS_CONTRACTS:
        raise ValueError(f"Unknown loss contract: {loss_contract!r}")

    if "mapping_target_mask" in batch:
        raise RuntimeError("The trajectory batch has a mapping target mask")
    model_batch = {
        key: value
        for key, value in batch.items()
        if key not in {"labels", "loss_weights", "loss_segments", "loss_field_masks", "loss_group_ids"}
    }
    labels = batch["labels"]
    outputs = model(**model_batch)
    logits = outputs.logits.float()
    # Each logit predicts the next token, so shift labels by one position.
    shift_labels = nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    flat_token_loss = nn.functional.cross_entropy(
        logits.view(-1, model.config.vocab_size),
        shift_labels.view(-1).to(logits.device),
        ignore_index=-100,
        reduction="none",
    )
    token_loss = flat_token_loss.view_as(shift_labels)
    # Completion loss covers the complete assistant response.
    completion_positions = shift_labels != -100
    completion_tokens = int(completion_positions.sum().item())
    if completion_tokens == 0:
        raise RuntimeError("The batch has no completion target token")
    completion_loss = token_loss[completion_positions].mean()

    objective_loss = completion_loss
    if loss_contract == S0_V4_PRIORITY_LOSS_CONTRACT:
        weights = batch.get("loss_weights")
        if weights is None or weights.shape != labels.shape:
            raise RuntimeError(
                "The priority loss contract requires one weight per label"
            )
        shift_weights = nn.functional.pad(
            weights, (0, 1), value=0.0
        )[..., 1:].contiguous().to(logits.device, dtype=token_loss.dtype)
        if not torch.isfinite(shift_weights).all() or (shift_weights < 0).any():
            raise RuntimeError("The priority loss weights must be finite and nonnegative")
        if (shift_weights[~completion_positions] != 0).any():
            raise RuntimeError("The priority loss weights include a masked token")
        supervised_weights = shift_weights[completion_positions]
        if (supervised_weights <= 0).any():
            raise RuntimeError("A priority completion token has no positive weight")
        objective_loss = (
            token_loss[completion_positions] * supervised_weights
        ).sum() / supervised_weights.sum()
    elif "loss_weights" in batch:
        raise RuntimeError(
            "A uniform loss contract received priority loss weights"
        )

    result = {
        "loss": objective_loss,
        "completion_loss": completion_loss,
        "completion_tokens": completion_tokens,
    }
    if "loss_segments" in batch:
        segments = batch["loss_segments"]
        if segments.shape != labels.shape:
            raise ValueError("Loss segments must align with unshifted labels")
        shift_segments = nn.functional.pad(
            segments, (0, 1), value=0
        )[..., 1:].contiguous()
        if "loss_field_masks" in batch and "loss_group_ids" in batch:
            shift_fields = nn.functional.pad(batch["loss_field_masks"], (0, 1), value=0)[..., 1:].contiguous()
            result["stratified_totals"] = stratified_token_totals(
                token_loss=token_loss, shift_labels=shift_labels,
                shift_segments=shift_segments, shift_field_masks=shift_fields,
                group_ids=batch["loss_group_ids"], logits=logits,
            )
            result["segment_totals"] = result["stratified_totals"][0, :len(LOSS_SEGMENT_NAMES)]
        else:
            result["segment_totals"] = segment_token_totals(
                token_loss=token_loss, shift_labels=shift_labels,
                shift_segments=shift_segments, logits=logits,
            )
    return result


def reduce_loss_segment_window(
    totals: torch.Tensor | None, *, dp_group
) -> dict[str, Any]:
    """Sum token totals across replicas without multiplying by TP shard count."""
    if totals is None:
        return {}
    reduced = totals.clone()
    # Every TP rank uses its corresponding DP group; only rank 0 publishes.
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=dp_group)
    if reduced.ndim == 3:
        return {
            "loss_segment_schema_version": LOSS_SEGMENT_SCHEMA_VERSION,
            "loss_segments": summarize_segment_totals(reduced[0, :len(LOSS_SEGMENT_NAMES)]),
            **summarize_stratified_totals(reduced),
        }
    return {
        "loss_segment_schema_version": LOSS_SEGMENT_SCHEMA_VERSION,
        "loss_segments": summarize_segment_totals(reduced),
    }


def training_wandb_metrics(payload: dict[str, Any], prefix: str) -> dict[str, Any]:
    """Publish total and three segment losses; keep finer breakdowns local."""
    metrics = {
        "global_step": payload["global_step"],
        f"{prefix}/loss": payload["loss"],
    }
    for name in ("reasoning", "tool_call", "structured_final"):
        nll = payload.get("loss_segments", {}).get(name, {}).get("nll")
        if nll is not None:
            metrics[f"{prefix}/nll/{name}"] = nll
    return metrics


def reduce_training_loss_window(
    *,
    loss_sum: float,
    completion_loss_sum: float,
    sample_count: int,
    input_tokens: int,
    dp_group,
) -> dict[str, float]:
    """Average loss values across all data-parallel replicas."""

    # Sum local metric totals before rank 0 calculates global averages.
    values = torch.tensor(
        [
            loss_sum,
            completion_loss_sum,
            sample_count,
            input_tokens,
        ],
        dtype=torch.float64,
        device=torch.cuda.current_device(),
    )
    dist.all_reduce(values, op=dist.ReduceOp.SUM, group=dp_group)
    reduced = values.tolist()
    total_samples = max(1.0, reduced[2])
    return {
        "loss": reduced[0] / total_samples,
        "completion_loss": reduced[1] / total_samples,
        "sample_count": reduced[2],
        "input_tokens": reduced[3],
    }


@torch.no_grad()
def evaluate_validation(
    model,
    dataset,
    collator,
    args: argparse.Namespace,
    topology: WorldModelTopology,
    *,
    rank: int,
    dp_rank: int,
    dp_group,
    global_step: int,
    epoch: int,
    trigger: str,
    output_dir: Path,
    wandb_run=None,
) -> dict[str, Any]:
    """Measure the trajectory loss on the validation panel."""

    was_training = model.training
    model.eval()
    tp_group = model._device_mesh.get_group()
    sampler = range(dp_rank, len(dataset), topology.data_parallel_size)
    dataloader = DataLoader(
        dataset,
        batch_size=args.per_device_eval_batch_size,
        shuffle=False,
        sampler=sampler,
        collate_fn=collator,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    torch.cuda.synchronize()
    started = time.monotonic()
    loss_sum = 0.0
    completion_loss_sum = 0.0
    sample_count = 0
    input_tokens = 0
    segment_totals = (
        torch.zeros(
            (len(LOSS_GROUP_NAMES), len(LOSS_CATEGORY_NAMES), 3), dtype=torch.float64,
            device=torch.cuda.current_device(),
        )
        if getattr(args, "segment_loss_telemetry", False) else None
    )
    for batch_index, batch in enumerate(dataloader):
        batch = move_batch(batch)
        assert_identical_tp_batch(
            batch,
            tp_group,
            global_step=global_step,
            batch_index=batch_index,
        )
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            objective = compute_loss_objective(
                model,
                batch,
                args.loss_contract,
            )
        batch_size = int(batch["input_ids"].shape[0])
        loss_sum += objective["loss"].item() * batch_size
        completion_loss_sum += (
            objective["completion_loss"].item() * batch_size
        )
        sample_count += batch_size
        input_tokens += int(batch["attention_mask"].sum().item())
        if segment_totals is not None:
            segment_totals.add_(objective["stratified_totals"])
    reduced = reduce_training_loss_window(
        loss_sum=loss_sum,
        completion_loss_sum=completion_loss_sum,
        sample_count=sample_count,
        input_tokens=input_tokens,
        dp_group=dp_group,
    )
    torch.cuda.synchronize()
    elapsed = time.monotonic() - started
    model.train(was_training)
    payload = {
        "event": "validation",
        "trigger": trigger,
        "epoch": epoch,
        "global_step": global_step,
        "loss_contract": args.loss_contract,
        "loss": reduced["loss"],
        "completion_loss": reduced["completion_loss"],
        "examples": int(reduced["sample_count"]),
        "input_tokens": int(reduced["input_tokens"]),
        "elapsed_seconds": elapsed,
        **reduce_loss_segment_window(segment_totals, dp_group=dp_group),
    }
    if rank == 0:
        print(json.dumps(payload, sort_keys=True), flush=True)
        append_jsonl(output_dir / "validation_metrics.jsonl", payload)
        if wandb_run is not None:
            wandb_run.log(training_wandb_metrics(payload, "eval"))
    return payload


def train_loop(
    model,
    dataset,
    validation_dataset,
    collator,
    optimizer,
    scheduler,
    state: LoopState,
    total_steps: int,
    args: argparse.Namespace,
    topology: WorldModelTopology,
    output_dir: Path,
    rank: int,
    dp_rank: int,
    dp_group,
    wandb_run=None,
) -> LoopState:
    model.train()
    tp_group = model._device_mesh.get_group()
    running_loss = 0.0
    running_completion_loss = 0.0
    running_loss_samples = 0
    running_segment_totals = (
        torch.zeros(
            (len(LOSS_GROUP_NAMES), len(LOSS_CATEGORY_NAMES), 3), dtype=torch.float64,
            device=torch.cuda.current_device(),
        )
        if getattr(args, "segment_loss_telemetry", False) else None
    )
    segment_start_step = state.global_step
    segment_start_time = time.monotonic()
    interval_start_time = segment_start_time
    interval_start_step = state.global_step
    interval_tokens = 0
    segment_tokens = 0
    throughput_path = output_dir / "throughput.jsonl"
    first_step_gate_pending = state.global_step == 0
    for epoch in range(state.epoch, args.num_train_epochs):
        # Build one deterministic global order and add declared DP padding.
        padded_epoch_indices, _ = (
            epoch_training_indices_with_replica_padding(
                len(dataset),
                args.seed + epoch,
                args.preserve_dataset_order,
                topology.data_parallel_size,
            )
        )
        # Each model replica receives one strided shard of the global order.
        epoch_indices = padded_epoch_indices[
            dp_rank::topology.data_parallel_size
        ]
        dataloader = DataLoader(
            dataset,
            batch_size=args.per_device_train_batch_size,
            shuffle=False,
            sampler=epoch_indices,
            collate_fn=collator,
            pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed + epoch),
        )
        start_batch = state.batches_consumed_in_epoch if epoch == state.epoch else 0
        optimizer.zero_grad(set_to_none=True)
        accumulated = 0
        accumulation_target = args.gradient_accumulation_steps
        for batch_index, batch in enumerate(dataloader):
            if batch_index < start_batch:
                continue
            batch = move_batch(batch)
            checksum = assert_identical_tp_batch(
                batch,
                tp_group,
                global_step=state.global_step,
                batch_index=batch_index,
            )
            # A short final window uses its actual accumulation count.
            if accumulated == 0:
                accumulation_target = min(
                    args.gradient_accumulation_steps, len(dataloader) - batch_index
                )
            input_tokens = int(batch["attention_mask"].sum().item())
            interval_tokens += input_tokens
            if rank == 0:
                segment_tokens += input_tokens
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                objective = compute_loss_objective(model, batch, args.loss_contract)
                loss = objective["loss"]
                scaled_loss = loss / accumulation_target
            with torch.autograd.set_multithreading_enabled(
                args.autograd_multithreading
            ):
                scaled_loss.backward()
            accumulated += 1
            running_loss += float(loss.detach().item())
            running_completion_loss += float(
                objective["completion_loss"].detach().item()
            )
            running_loss_samples += 1
            if running_segment_totals is not None:
                running_segment_totals.add_(objective["stratified_totals"])
            state.batches_consumed_in_epoch = batch_index + 1
            is_last_batch = batch_index + 1 == len(dataloader)
            if accumulated < accumulation_target and not is_last_batch:
                continue

            from torch.distributed._tensor.experimental import implicit_replication

            # Average adapter gradients across model replicas exactly once.
            average_lora_gradients(model, dp_group, topology.data_parallel_size)
            if first_step_gate_pending:
                # Check gradients before the first optimizer update.
                assert_first_step_gradient_contract(model, optimizer, tp_group)
                replicated_lora_gradient_replicas = (
                    assert_tp_replicated_lora_parity(
                        model, tp_group, gradients=True
                    )
                )
            with implicit_replication():
                if args.max_grad_norm > 0:
                    clip_grad_norm_host_coefficient_(_optimizer_parameters(optimizer), args.max_grad_norm)
                optimizer.step()
            if first_step_gate_pending:
                # Check parameter parity after the first optimizer update.
                assert_finite_lora_parameters(model, tp_group)
                assert_dp_lora_parameter_parity(model, dp_group)
                replicated_lora_parameter_replicas = (
                    assert_tp_replicated_lora_parity(
                        model, tp_group, gradients=False
                    )
                )
                if rank == 0:
                    print(
                        json.dumps(
                            {
                                "event": "first_step_gate",
                                "status": "passed",
                                "batch_checksum": checksum,
                                "tp_replicated_lora_gradient_replicas_checked": (
                                    replicated_lora_gradient_replicas
                                ),
                                "tp_replicated_lora_parameter_replicas_checked": (
                                    replicated_lora_parameter_replicas
                                ),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    if wandb_run is not None:
                        wandb_run.summary["first_step_gradient_gate"] = "passed"
                first_step_gate_pending = False
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            accumulated = 0
            state.global_step += 1

            if state.global_step % args.logging_steps == 0:
                # Rank 0 records global loss and throughput totals.
                reduced_loss = reduce_training_loss_window(
                    loss_sum=running_loss,
                    completion_loss_sum=running_completion_loss,
                    sample_count=running_loss_samples,
                    input_tokens=interval_tokens,
                    dp_group=dp_group,
                )
                segment_metrics = reduce_loss_segment_window(
                    running_segment_totals, dp_group=dp_group,
                )
                if rank == 0:
                    torch.cuda.synchronize()
                    now = time.monotonic()
                    elapsed = now - interval_start_time
                    interval_steps = state.global_step - interval_start_step
                    payload = {
                        "event": "train",
                        "epoch": epoch,
                        "global_step": state.global_step,
                        "loss_contract": args.loss_contract,
                        "loss": reduced_loss["loss"],
                        "completion_loss": reduced_loss["completion_loss"],
                        "learning_rate": scheduler.get_last_lr()[0],
                        "global_batch_size": topology.global_batch_size,
                        "elapsed_seconds": elapsed,
                        "steps_per_second": interval_steps / elapsed,
                        "input_tokens": int(reduced_loss["input_tokens"]),
                        "input_tokens_per_second": reduced_loss["input_tokens"] / elapsed,
                        **segment_metrics,
                    }
                    print(json.dumps(payload, sort_keys=True), flush=True)
                    append_jsonl(throughput_path, payload)
                    if wandb_run is not None:
                        wandb_run.log(training_wandb_metrics(payload, "train"))
                running_loss = 0.0
                running_completion_loss = 0.0
                running_loss_samples = 0
                if running_segment_totals is not None:
                    running_segment_totals.zero_()
                interval_tokens = 0
                interval_start_step = state.global_step
                if rank == 0:
                    interval_start_time = now
            if args.save_strategy == "steps" and state.global_step % args.save_steps == 0:
                # Save a complete resume point at the declared interval.
                state.epoch = epoch
                save_checkpoint(model, optimizer, scheduler, state, output_dir, args, topology, rank)
            if state.global_step == args.throughput_calibration_updates:
                torch.cuda.synchronize()
                if rank == 0:
                    elapsed = time.monotonic() - segment_start_time
                    _write_json(output_dir / "throughput_calibration.json", {
                        "schema_version": "mentor-rl-s2-throughput-calibration-v1",
                        "global_step": state.global_step, "elapsed_seconds": elapsed,
                        "steps_per_second": (state.global_step - segment_start_step) / elapsed,
                        "estimated_training_seconds": total_steps * elapsed / (state.global_step - segment_start_step),
                        "excludes_validation_and_setup": True, "topology": asdict(topology)})
            if (state.global_step % args.eval_steps == 0 and state.global_step < total_steps):
                validation = evaluate_validation(model, validation_dataset, collator, args, topology,
                    rank=rank, dp_rank=dp_rank, dp_group=dp_group,
                    global_step=state.global_step, epoch=epoch, trigger="steps",
                    output_dir=output_dir, wandb_run=wandb_run)
                segment_start_time += validation["elapsed_seconds"]
                interval_start_time += validation["elapsed_seconds"]
            if state.global_step >= total_steps:
                state.epoch = epoch + (1 if is_last_batch else 0)
                validation = evaluate_validation(
                    model,
                    validation_dataset,
                    collator,
                    args,
                    topology,
                    rank=rank,
                    dp_rank=dp_rank,
                    dp_group=dp_group,
                    global_step=state.global_step,
                    epoch=state.epoch,
                    trigger="epoch_end",
                    output_dir=output_dir,
                    wandb_run=wandb_run,
                )
                segment_start_time += validation["elapsed_seconds"]
                interval_start_time += validation["elapsed_seconds"]
                if rank == 0:
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - segment_start_time
                    _write_json(
                        output_dir / "throughput_summary.json",
                        {
                            "segment_start_step": segment_start_step,
                            "segment_end_step": state.global_step,
                            "optimizer_steps": state.global_step - segment_start_step,
                            "elapsed_seconds": elapsed,
                            "input_tokens": segment_tokens,
                            "steps_per_second": (state.global_step - segment_start_step) / elapsed,
                            "input_tokens_per_second": segment_tokens / elapsed,
                            "topology": asdict(topology),
                        },
                    )
                return state
        state.epoch = epoch + 1
        state.batches_consumed_in_epoch = 0
        validation = evaluate_validation(
            model,
            validation_dataset,
            collator,
            args,
            topology,
            rank=rank,
            dp_rank=dp_rank,
            dp_group=dp_group,
            global_step=state.global_step,
            epoch=state.epoch,
            trigger="epoch_end",
            output_dir=output_dir,
            wandb_run=wandb_run,
        )
        segment_start_time += validation["elapsed_seconds"]
        interval_start_time += validation["elapsed_seconds"]
    if rank == 0:
        torch.cuda.synchronize()
        elapsed = time.monotonic() - segment_start_time
        _write_json(
            output_dir / "throughput_summary.json",
            {
                "segment_start_step": segment_start_step,
                "segment_end_step": state.global_step,
                "optimizer_steps": state.global_step - segment_start_step,
                "elapsed_seconds": elapsed,
                "input_tokens": segment_tokens,
                "steps_per_second": (state.global_step - segment_start_step) / max(elapsed, 1e-12),
                "input_tokens_per_second": segment_tokens / max(elapsed, 1e-12),
                "topology": asdict(topology),
            },
        )
    return state


# S2 preparation and GPU checks do not alter optimizer or sampler state.
def prepared_cache_report_path(args):
    """Use the shared cache receipt in both CPU preparation and the GPU job."""
    return Path(args.prepared_cache_report or os.environ.get('S2_PREPARED_CACHE_REPORT')
        or str(Path(os.environ.get('HF_DATASETS_CACHE', Path.home() / '.cache/huggingface/datasets'))
               / 's2_production_preparation.json'))


def cache_input_identity(args):
    """Pin every source that changes token IDs, masks, or cached annotations."""
    files = {'train': args.dataset_path, 'validation': args.validation_dataset_path,
        'corpus_manifest': args.corpus_manifest_path,
        'training_adapter': REPO_ROOT / 'runtime/world_model/s2_production_adapter.py',
        'training_helpers': REPO_ROOT / 'runtime/world_model/s2_training_v4.py',
        'canonical_serializer': REPO_ROOT / 'runtime/world_model/s2_3_tokens.py',
        'loss_metrics': REPO_ROOT / 'runtime/world_model/s2_loss_metrics.py',
        'loss_annotations': REPO_ROOT / 'runtime/world_model_training.py'}
    environment_pins = {'train': 'S0_TRAIN_SHA256', 'validation': 'S0_VALIDATION_SHA256',
        'corpus_manifest': 'S0_CORPUS_MANIFEST_SHA256'}
    return {key: os.environ.get(environment_pins.get(key, ''), '') or sha256_file(Path(path))
            for key, path in files.items()} | {
        'tokenizer_artifacts': stable_hash(tokenizer_artifact_hashes(Path(args.tokenizer_path))),
        'max_length': args.max_length, 'segment_loss_telemetry': args.segment_loss_telemetry,
        'training_code_sha256': os.environ.get('S0_TRAINING_CODE_SHA256')}


def arrow_length_statistics(dataset):
    """Read Arrow offsets rather than decoding hundreds of millions of tokens."""
    import pyarrow.compute as pc
    lengths = pc.list_value_length(dataset.data.column('input_ids'))
    maximum = pc.max(lengths).as_py()
    return {'rows': len(dataset), 'input_tokens': pc.sum(lengths).as_py(),
        'max_input_tokens': maximum, 'longest_row_index': pc.index(lengths, maximum).as_py()}


def prepare_data_only(args):
    """Build the exact shared CPU token cache before reserving production GPUs."""
    # Parallelize independent rows while keeping each process single-threaded.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path,
        local_files_only=True, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    identity = cache_input_identity(args)
    manifest = cached_s2_manifest(args.corpus_manifest_path)
    datasets = {}
    cache_files = []
    for label, path in (('training', args.dataset_path), ('validation', args.validation_dataset_path)):
        tokenized, families, identities = load_tokenized_dataset(path, tokenizer, 0,
            max_length=args.max_length, label=label,
            tokenizer_identity_sha256=identity['tokenizer_artifacts'],
            loss_contract=args.loss_contract, dataset_id=manifest['production_id'],
            segment_loss_telemetry=args.segment_loss_telemetry,
            preparation_workers=args.preparation_workers)
        statistics = arrow_length_statistics(tokenized)
        if statistics['max_input_tokens'] > args.max_length:
            raise ValueError('Prepared cache contains an overlength trace')
        split = 'train' if label == 'training' else 'validation'
        expected = manifest['files'][split + '.jsonl']['row_count']
        if len(tokenized) != expected:
            raise ValueError(f'Unexpected {label} corpus size')
        statistics['fingerprint'] = tokenized._fingerprint
        statistics['flattened_fingerprint'] = identities['flattened_fingerprint']
        statistics['flattened_cache_files'] = identities['flattened_cache_files']
        statistics['tokenized_cache_files'] = [item['filename'] for item in tokenized.cache_files]
        expected_maximum = manifest.get('max_tokens', {}).get(split)
        if expected_maximum is not None and statistics['max_input_tokens'] != expected_maximum:
            raise ValueError('The pinned complete-wire maximum token count changed')
        statistics['source_stage_counts'] = dict(sorted(__import__('collections').Counter(identities['source_stages']).items()))
        datasets[label] = statistics
        cache_files.extend(item['filename'] for item in tokenized.cache_files)
        cache_files.extend(identities['flattened_cache_files'])
    report = {'schema_version': 'mentor-rl-s2-prepared-token-cache-v1',
        'status': 'complete', 'identity': identity, 'datasets': datasets,
        'run_config_sha256': os.environ.get('S0_RUN_CONFIG_SHA256'),
        'preparation_workers': args.preparation_workers,
        'cache_files': sorted(set(cache_files)),
        'cache_artifacts': {file: {'sha256': sha256_file(Path(file)), 'bytes': Path(file).stat().st_size}
                            for file in sorted(set(cache_files))}, 'max_length': 8192,
        'truncation_applied': False, 'current_turn_assistant_only': True}
    path = prepared_cache_report_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, report)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    _write_json(output / 'data_preparation.json', report)
    print(json.dumps({'event': 's2_cpu_cache_prepared', 'report': str(path),
        'datasets': datasets}, sort_keys=True), flush=True)


def verify_prepared_cache(args):
    """Fail before distributed allocation work when the CPU cache is absent/stale."""
    path = prepared_cache_report_path(args)
    os.environ['S2_PREPARED_CACHE_REPORT'] = str(path.resolve())
    report = json.loads(path.read_text())
    if (report.get('schema_version') != 'mentor-rl-s2-prepared-token-cache-v1'
            or report.get('status') != 'complete'
            or report.get('identity') != cache_input_identity(args)
            or report.get('run_config_sha256') != os.environ.get('S0_RUN_CONFIG_SHA256')
            or not report.get('cache_files')
            or set(report.get('cache_artifacts', {})) != set(report['cache_files'])
            or any(not Path(file).is_file() for file in report['cache_files'])):
        raise ValueError('The S2 prepared token cache is missing or differs from this run')
    if _env_int('RANK', _env_int('SLURM_PROCID', 0)) == 0:
        for file, pin in report['cache_artifacts'].items():
            if Path(file).stat().st_size != pin['bytes'] or sha256_file(Path(file)) != pin['sha256']:
                raise ValueError(f'Prepared S2 cache artifact changed: {file}')
    return report


def gpu_preflight_row_plan(dataset_rows, longest_row_index, args, topology, *, dp_rank, state):
    """Cover the memory maximum and each replica's next three training rows.

    Use the exact epoch permutation, replica stride and resume position from
    train_loop. This includes replica 179's failing first batch from 5938809
    on a fresh run, without opening evaluator data or changing training order.
    """
    indices, _ = epoch_training_indices_with_replica_padding(
        dataset_rows, args.seed + state.epoch, args.preserve_dataset_order,
        topology.data_parallel_size,
    )
    replica_indices = indices[dp_rank::topology.data_parallel_size]
    start = state.batches_consumed_in_epoch
    plan = [("longest_trace", longest_row_index)]
    plan.extend((f"training_batch_{start + offset}", index)
                for offset, index in enumerate(replica_indices[start:start + 3]))
    return plan


def gpu_max_trace_preflight(model, dataset, collator, optimizer, args, topology, *, rank,
                            dp_rank, state, output_dir, tp_group, dp_group):
    """Exercise memory and production routing with state-restored scratch updates."""
    statistics = arrow_length_statistics(dataset)
    plan = gpu_preflight_row_plan(len(dataset), statistics["longest_row_index"],
        args, topology, dp_rank=dp_rank, state=state)
    # Identical replica lengths/remaining batch counts make every rank execute
    # the same number of DP/TP collectives, including on a resumed allocation.
    was_training = model.training
    model.train()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.monotonic()
    completed = []

    def phase(name, sample):
        if rank == 0:
            print(json.dumps({"event": "gpu_update_preflight_phase", "phase": name,
                "sample": sample, "activation_checkpoint_policy": CHECKPOINT_POLICY}), flush=True)

    from torch.distributed._tensor.experimental import implicit_replication
    try:
        # No real optimizer/scheduler step or training exposure is consumed.
        # Restore RNG across the complete probe, including checkpoint replay.
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for sample, row_index in plan:
                optimizer.zero_grad(set_to_none=True)
                batch = move_batch(collator([dataset[row_index]]))
                assert_identical_tp_batch(batch, tp_group, global_step=state.global_step,
                                          batch_index=row_index)
                phase("forward_backward", sample)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    objective = compute_loss_objective(model, batch, args.loss_contract)
                with torch.autograd.set_multithreading_enabled(args.autograd_multithreading):
                    objective["loss"].backward()
                average_lora_gradients(model, dp_group, topology.data_parallel_size)
                assert_first_step_gradient_contract(model, optimizer, tp_group)
                assert_tp_replicated_lora_parity(model, tp_group, gradients=True)
                with scratch_optimizer(optimizer) as scratch:
                    with implicit_replication():
                        phase("gradient_clipping", sample)
                        if args.max_grad_norm > 0:
                            clip_grad_norm_host_coefficient_(_optimizer_parameters(scratch), args.max_grad_norm)
                        torch.cuda.synchronize()
                        dist.barrier()
                        phase("scratch_adamw_step", sample)
                        scratch.step()
                        torch.cuda.synchronize()
                        dist.barrier()
                    assert_finite_lora_parameters(model, tp_group)
                    assert_dp_lora_parameter_parity(model, dp_group)
                    assert_tp_replicated_lora_parity(model, tp_group, gradients=False)
                phase("parameters_restored", sample)
                completed.append({"sample": sample, "rank0_row_index": row_index})
                del objective, batch
    finally:
        optimizer.zero_grad(set_to_none=True)
        model.train(was_training)
    torch.cuda.synchronize()
    values = torch.tensor([torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved(),
        time.monotonic() - start], dtype=torch.float64, device=torch.cuda.current_device())
    dist.all_reduce(values, op=dist.ReduceOp.MAX)
    if rank == 0:
        _write_json(output_dir / "gpu_preflight.json", {
            "schema_version": "mentor-rl-s2-update-gpu-preflight-v3",
            "status": "passed", **statistics, "optimizer_updates": 0,
            "activation_checkpoint_policy": CHECKPOINT_POLICY,
            "samples": completed,
            "production_batch_selection": "next_three_seeded_strided_rows_per_replica",
            "scratch_optimizer_steps": len(completed), "parameters_restored": True,
            "real_optimizer_and_scheduler_stepped": False,
            "rng_restored": True, "dp_gradient_average": True,
            "global_gradient_clipping": "host_coefficient_preserved_dtype_epsilon_clamp",
            "peak_allocated_bytes": int(values[0].item()),
            "peak_reserved_bytes": int(values[1].item()),
            "elapsed_seconds_max_rank": values[2].item(), "topology": asdict(topology)})
    torch.cuda.empty_cache()
    dist.barrier()


# Block 7 validates the contract and runs the complete train job.
def main() -> None:
    global _WANDB_RUN
    args = parse_args()
    validate_cli(args)
    # Validate the launch identity before any distributed resource starts.
    run_identity = required_run_identity()
    os.environ["S2_CORPUS_MANIFEST_PATH"] = str(Path(args.corpus_manifest_path).resolve())
    corpus_manifest = cached_s2_manifest(args.corpus_manifest_path)
    exposure_corpus_identity = {"dataset_id": corpus_manifest['production_id'],
        "family_contract_routes_sha256": stable_hash(corpus_manifest["contract_routes"])}
    if args.prepare_data_only:
        prepare_data_only(args)
        return
    verify_prepared_cache(args)
    selected_dataset_id = exposure_corpus_identity["dataset_id"]
    method_match = re.fullmatch(
        r"(oss20b|oss120b)-"
        r"plain-base-tokenizer-lora-r(32|128|1024)",
        run_identity["method_id"],
    )
    if method_match is None:
        raise RuntimeError(
            "The S0 method ID must select one supported LoRA configuration"
        )
    if int(method_match.group(2)) != args.lora_r:
        raise RuntimeError(
            "The S0 method ID differs from the selected LoRA rank"
        )
    # Validate the process layout before the model loads.
    topology, rank, local_rank, device_index = configure_topology(args)
    if topology.data_parallel_size != args.expected_data_parallel_size:
        raise ValueError("The S2 continuation requires the configured DP topology")
    if args.strict_tested_stack:
        validate_tested_stack(
            {
                "accelerate": accelerate.__version__,
                "peft": peft.__version__,
                "torch": torch.__version__,
                "transformers": transformers.__version__,
                "trl": trl.__version__,
            }
        )
    # Start the process group only after all local checks pass.
    initialize_distributed(rank, topology.world_size, device_index)
    dist.barrier(device_ids=[device_index])
    if rank == 0:
        distributed_ready_marker = os.environ.get("MENTOR_DISTRIBUTED_READY_MARKER")
        if distributed_ready_marker:
            marker_path = Path(distributed_ready_marker)
            marker_path.parent.mkdir(parents=True, exist_ok=True)
            marker_path.write_text(
                f"job_id={os.environ.get('SLURM_JOB_ID', 'unknown')}\n"
                f"world_size={topology.world_size}\n",
                encoding="utf-8",
            )
    seed_everything(args.seed)
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "topology_preflight",
                    **asdict(topology),
                    "data_parallel_size": topology.data_parallel_size,
                    "global_batch_size": topology.global_batch_size,
                    "local_rank": local_rank,
                    "device_index": device_index,
                    "visible_device_count": torch.cuda.device_count(),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        _WANDB_RUN = initialize_wandb(
            args,
            topology,
            output_dir=output_dir,
        )
        _write_json(
            output_dir / "wandb_run.json",
            {
                "id": _WANDB_RUN.id,
                "name": _WANDB_RUN.name,
                "project": _WANDB_RUN.project,
                "entity": _WANDB_RUN.entity,
                "url": _WANDB_RUN.url,
                "mode": os.environ["WANDB_MODE"],
            },
        )
    dist.barrier()

    # Inspect the model shape and native TP plan before weight allocation.
    config = AutoConfig.from_pretrained(
        args.model_path, local_files_only=args.local_files_only, trust_remote_code=True
    )
    validate_gpt_oss_dimensions(config, args.tp_size)
    validate_native_tp_plan(config.base_model_tp_plan)
    install_autograd_expert_gather()
    from torch.distributed.device_mesh import init_device_mesh

    # The first mesh axis holds model replicas. The second axis holds TP shards.
    model_mesh = init_device_mesh(
        "cuda",
        (topology.data_parallel_size, args.tp_size),
        mesh_dim_names=("dp", "tp"),
    )
    tp_mesh = model_mesh["tp"]
    dp_mesh = model_mesh["dp"]
    dp_group = dp_mesh.get_group()
    dp_rank = rank // args.tp_size
    tp_rank = rank % args.tp_size
    assert_expert_gradient_parity(tp_mesh, tp_rank)
    assert_tp_lora_gradient_parity(tp_mesh)
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "distributed_gradient_preflight",
                    "expert_autograd_pair": "passed",
                    "router_autograd_input": "passed",
                    "tp_lora_unsharded_parity": "passed",
                },
                sort_keys=True,
            ),
            flush=True,
        )
    # Validate and tokenize the corpus before model weight allocation.
    tokenizer = AutoTokenizer.from_pretrained(
        args.tokenizer_path,
        local_files_only=args.local_files_only,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    tokenizer_files = tokenizer_artifact_hashes(
        Path(args.tokenizer_path)
    )
    tokenizer_identity_sha256 = hashlib.sha256(
        json.dumps(
            tokenizer_files,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    args.tokenizer_artifacts_sha256 = tokenizer_identity_sha256
    dataset, _train_question_families, train_identities = load_tokenized_dataset(
        args.dataset_path,
        tokenizer,
        rank,
        max_length=args.max_length,
        label="training",
        tokenizer_identity_sha256=tokenizer_identity_sha256,
        loss_contract=args.loss_contract,
        dataset_id=selected_dataset_id,
        segment_loss_telemetry=args.segment_loss_telemetry,
    )
    validation_dataset, validation_question_families, validation_identities = (
        load_tokenized_dataset(
            args.validation_dataset_path,
            tokenizer,
            rank,
            max_length=args.max_length,
            label="validation",
            tokenizer_identity_sha256=tokenizer_identity_sha256,
            loss_contract=args.loss_contract,
            answer_key_path=args.validation_answer_key_path,
            dataset_id=selected_dataset_id,
            segment_loss_telemetry=args.segment_loss_telemetry,
        )
    )
    schedule = derive_optimizer_step_schedule(
        len(dataset),
        num_train_epochs=args.num_train_epochs,
        replica_count=topology.data_parallel_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    if total_expected := args.expected_optimizer_updates:
        if schedule["total_steps"] != total_expected:
            raise ValueError("Derived optimizer schedule differs from the S2 contract")
    batches_per_epoch = schedule["batches_per_epoch"]
    updates_per_epoch = schedule["updates_per_epoch"]
    total_steps = schedule["total_steps"]
    validate_dataset_question_families(
        selected_dataset_id,
        validation_question_families,
        label="validation",
    )
    if set(validation_identities["prompt_form_ids"]) != {"validation"}:
        raise RuntimeError(
            "The S0 validation set must use the validation prompt form"
        )
    # Build the exact logical exposure and DP padding plan.
    padding_plan = consumed_training_index_plan(
        len(dataset),
        total_steps=total_steps,
        num_train_epochs=args.num_train_epochs,
        replica_count=topology.data_parallel_size,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        seed=args.seed,
        preserve_order=args.preserve_dataset_order,
    )
    consumed_indices = list(padding_plan["logical_indices"])
    exposure_manifest_args = {
        "run_id": run_identity["run_id"],
        "method_id": run_identity["method_id"],
        "run_config_sha256": run_identity["run_config_sha256"],
        "corpus_manifest_sha256": run_identity["corpus_manifest_sha256"],
        "train_sha256": run_identity["train_sha256"],
        "tokenizer_arm_manifest_sha256": run_identity[
            "tokenizer_arm_manifest_sha256"
        ],
        "tokenizer_manifest_sha256": run_identity[
            "tokenizer_manifest_sha256"
        ],
        "source_stages": train_identities["source_stages"],
        "record_ids": train_identities["record_ids"],
        "fact_ids": train_identities["fact_ids"],
        "question_families": train_identities["question_families"],
        "prompt_form_ids": train_identities["prompt_form_ids"],
        "consumed_indices": consumed_indices,
        "distributed_padding_indices": list(
            padding_plan["distributed_padding_indices"]
        ),
        "seed": args.seed,
        "total_steps": total_steps,
        "num_train_epochs": args.num_train_epochs,
        "per_device_train_batch_size": args.per_device_train_batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "data_parallel_size": topology.data_parallel_size,
        "preserve_order": args.preserve_dataset_order,
        "padding_policy": padding_plan["padding_policy"],
        "exposure_scope": s0_exposure_scope(
            os.environ.get("S0_RUN_SCOPE", "").strip()
        ),
        **exposure_corpus_identity,
    }
    args.diagnostic_exposure_manifest_args = exposure_manifest_args
    # Write the planned receipt before the first optimizer step.
    exposure_path = output_dir / "run_contract" / "training_exposure.json"
    if rank == 0:
        exposure_path.parent.mkdir(parents=True, exist_ok=True)
        planned_exposure = build_training_exposure_manifest(
            **exposure_manifest_args,
            status="planned",
        )
        if exposure_path.exists():
            previous = json.loads(exposure_path.read_text())
            if previous.get("status") == "complete":
                raise RuntimeError("Refusing to replace a completed S2 exposure receipt")
        _write_json(exposure_path, planned_exposure)
        print(
            json.dumps(
                {
                    "event": "training_exposure_planned",
                    "selected_records": len(dataset),
                    "exposed_records": planned_exposure[
                        "logical_exposure"
                    ]["record_occurrences"],
                    "exposed_facts": planned_exposure[
                        "logical_exposure"
                    ]["unique_fact_count"],
                    "all_eligible_train_rows_exposed": planned_exposure[
                        "logical_exposure"
                    ][
                        "all_eligible_train_rows_exposed"
                    ],
                    "manifest_sha256": planned_exposure["manifest_sha256"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
    dist.barrier()
    collator = S0DataCollator(
        pad_token_id=tokenizer.pad_token_id,
        completion_only_loss=True,
        pad_to_multiple_of=8,
    )
    supervision = assert_s0_supervision(
        dataset,
        collator,
        args.loss_contract,
    )
    validation_supervision = assert_s0_supervision(
        validation_dataset,
        collator,
        args.loss_contract,
    )
    if rank == 0:
        print(
            json.dumps(
                {"event": "s0_supervision_preflight", **supervision},
                sort_keys=True,
            ),
            flush=True,
        )
        _WANDB_RUN.config.update(
            {
                "training_examples": len(dataset),
                "updates_per_epoch": updates_per_epoch,
                "total_steps": total_steps,
                "tokenizer_artifacts_sha256": tokenizer_identity_sha256,
                "completion_preflight_examples": supervision["examples_checked"],
                "validation_examples": len(validation_dataset),
                "validation_completion_preflight_examples": (
                    validation_supervision["examples_checked"]
                ),
            },
            allow_val_change=True,
        )

    # Load the frozen base model with its native TP/EP plan.
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        config=config,
        dtype=torch.bfloat16,
        attn_implementation="eager",
        local_files_only=args.local_files_only,
        trust_remote_code=True,
        tp_plan="auto",
        device_mesh=tp_mesh,
    )
    expert_modules = [
        module for name, module in model.named_modules() if name.endswith(".mlp.experts")
    ]
    if len(expert_modules) != model.config.num_hidden_layers or any(
        not getattr(module, "_mentor_autograd_expert_gather", False)
        for module in expert_modules
    ):
        raise RuntimeError(
            "Native GPT-OSS expert modules did not receive the autograd-aware EP input/output pair"
        )
    router_modules = [
        module for name, module in model.named_modules() if name.endswith(".mlp.router")
    ]
    if len(router_modules) != model.config.num_hidden_layers or any(
        not getattr(module, "_mentor_autograd_ep_router", False)
        for module in router_modules
    ):
        raise RuntimeError(
            "Native GPT-OSS router modules did not receive the autograd-aware EP input boundary"
        )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs=gradient_checkpointing_kwargs())
    model.enable_input_require_grads()
    # Add attention LoRA after the native plan places every base layer.
    injected = inject_tp_lora(
        model, LoraSpec(args.lora_r, args.lora_alpha, args.lora_dropout), args.seed
    )
    trainable = _adapter_parameters(model)
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "model_preflight",
                    "activation_checkpoint_policy": CHECKPOINT_POLICY,
                    "lora_modules": len(injected),
                    "trainable_tensors": len(trainable),
                    "trainable_global_parameters": sum(parameter.numel() for _, parameter in trainable),
                    "targets": list(ATTENTION_LORA_TARGETS),
                },
                sort_keys=True,
            ),
            flush=True,
        )

    # The optimizer receives LoRA and optional token-row parameters only.
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        foreach=False,
        fused=False,
    )
    warmup_steps = round(total_steps * args.warmup_ratio)
    scheduler = get_scheduler(
        args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )
    if rank == 0:
        _WANDB_RUN.config.update(
            {"warmup_steps": warmup_steps},
            allow_val_change=True,
        )
    # Restore all adapter, optimizer, scheduler, RNG, and loop state together.
    resume = resolve_resume(args.resume_from_checkpoint, output_dir)
    if resume is not None:
        state = load_checkpoint(
            model,
            optimizer,
            scheduler,
            resume,
            topology,
            rank,
            args.loss_contract,
            args.tokenizer_artifacts_sha256,
        )
        if rank == 0:
            print(f"Resume S0 LoRA from {resume} at step {state.global_step}", flush=True)
    else:
        state = LoopState()
        # A new run may start from a parent adapter with a fresh optimizer.
        if args.init_adapter_dir:
            initialize_adapter_from_checkpoint(model, Path(args.init_adapter_dir), args)
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "event": "adapter_initialized",
                            **adapter_initialization_record(args),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )
    if state.global_step > total_steps:
        raise RuntimeError(
            f"Checkpoint step {state.global_step} exceeds requested total steps {total_steps}"
        )
    if rank == 0:
        print(
            json.dumps(
                {
                    "event": "training_start",
                    "dataset_rows": len(dataset),
                    "batches_per_epoch": batches_per_epoch,
                    "updates_per_epoch": updates_per_epoch,
                    "total_steps": total_steps,
                    "warmup_steps": warmup_steps,
                    **loss_contract_config(args.loss_contract),
                },
                sort_keys=True,
            ),
            flush=True,
        )
    if args.gpu_preflight:
        gpu_max_trace_preflight(model, dataset, collator, optimizer, args, topology,
            rank=rank, dp_rank=dp_rank, state=state, output_dir=output_dir,
            tp_group=tp_mesh.get_group(), dp_group=dp_group)
    if args.eval_on_start:
        evaluate_validation(
            model,
            validation_dataset,
            collator,
            args,
            topology,
            rank=rank,
            dp_rank=dp_rank,
            dp_group=dp_group,
            global_step=state.global_step,
            epoch=state.epoch,
            trigger="train_start",
            output_dir=output_dir,
            wandb_run=_WANDB_RUN if rank == 0 else None,
        )
    if state.global_step < total_steps:
        state = train_loop(
            model,
            dataset,
            validation_dataset,
            collator,
            optimizer,
            scheduler,
            state,
            total_steps,
            args,
            topology,
            output_dir,
            rank,
            dp_rank,
            dp_group,
            _WANDB_RUN if rank == 0 else None,
        )
    # Save the final inference adapter and the complete resume state.
    save_checkpoint(
        model, optimizer, scheduler, state, output_dir, args, topology, rank, final=True
    )
    if rank == 0:
        # Replace the planned receipt with the exact completed receipt.
        completed_exposure = build_training_exposure_manifest(
            **exposure_manifest_args,
            status="complete",
            completed_global_step=state.global_step,
        )
        _write_json(exposure_path, completed_exposure)
        print(
            json.dumps(
                {
                    "event": "training_exposure_completed",
                    "manifest_sha256": completed_exposure["manifest_sha256"],
                    "all_eligible_train_rows_exposed": completed_exposure[
                        "logical_exposure"
                    ]["all_eligible_train_rows_exposed"],
                },
                sort_keys=True,
            ),
            flush=True,
        )
        if state.global_step in args.diagnostic_snapshot_steps:
            capture_validation_snapshot(output_dir, output_dir, state.global_step, exposure_manifest_args)
        tokenizer.save_pretrained(output_dir)
        print(f"S0 LoRA finished at step {state.global_step}: {output_dir}", flush=True)
        _WANDB_RUN.summary["completed_optimizer_steps"] = state.global_step
        _WANDB_RUN.summary["run_status"] = "completed"
        _WANDB_RUN.finish(exit_code=0)
        _WANDB_RUN = None
    dist.barrier()
    # Rank 0 owns the TCPStore. Other ranks close their process groups first.
    # This order prevents false TCPStore errors after success.
    if rank == 0 and topology.world_size > 1:
        time.sleep(float(os.environ.get("MENTOR_RANK0_STORE_SETTLE_SECONDS", "5")))
    dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        if _WANDB_RUN is not None:
            _WANDB_RUN.summary["run_status"] = "failed"
            _WANDB_RUN.summary["error_type"] = type(exc).__name__
            _WANDB_RUN.summary["error_message"] = str(exc)[:2000]
            _WANDB_RUN.finish(exit_code=1)
            _WANDB_RUN = None
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()
        raise
