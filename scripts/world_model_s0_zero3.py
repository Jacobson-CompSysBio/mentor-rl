"""Shared data, model loading, and export operations for curriculum ZeRO-3 SFT.

All four comparison arms use the same renderer, per-example assistant-token
objective, global row order, optimizer, and sharded checkpoint format. Base
weights and full exports are streamed one tensor at a time. In particular,
Inkling checkpoint conversions never accumulate a converted trillion-parameter
state dictionary in host memory.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import tempfile

from scripts.world_model_s0_comparison import ReasoningTokenizer, file_sha256

ROOT = Path(__file__).resolve().parent.parent


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_matrix(path: Path, expected_sha256: str | None = None):
    if expected_sha256 and file_sha256(path) != expected_sha256:
        raise ValueError("The comparison config changed after submission")
    matrix = json.loads(path.read_text())
    if matrix["schema_version"] not in {
        "mentor-rl-s0-model-comparison-v2", "mentor-rl-curriculum-model-comparison-v1",
    }:
        raise ValueError("Expected the common ZeRO-3 comparison config")
    stage = matrix.get("stage", "s0")
    if stage == "s0":
        if matrix["initialization"] != "original_model_weights_no_curriculum_parent":
            raise ValueError("S0 comparison arms must start from original model weights")
    elif stage in {"s1", "s2", "s3", "s4"}:
        if (matrix["initialization"] != "previous_stage_export"
                or matrix.get("parent_stage") != f"s{int(stage[1:]) - 1}"):
            raise ValueError("Curriculum training requires the preceding stage's export")
    else:
        raise ValueError("Unsupported curriculum stage")
    if not matrix["zero3"]["offload_optimizer"]:
        raise ValueError("This recipe's memory budget requires CPU optimizer offload")
    settings = matrix["shared_settings"]
    if (
        settings["loss_contract"] != "multiplex_sft_v3"
        or settings["precision"] != "bf16"
        or settings["packing"] or settings["truncation_allowed"]
        or settings["lr_scheduler_type"] != "cosine"
    ):
        raise ValueError("Unsupported S0 objective, precision, packing, or scheduler")
    baseline = ROOT / matrix["baseline_config"]
    if file_sha256(baseline) != matrix["baseline_config_sha256"]:
        raise ValueError("The pinned S0 source config changed")
    for key in ("previous_training_recipe", "qualified_parent_recipe"):
        if key in matrix:
            pin = matrix[key]
            if file_sha256(ROOT / pin["path"]) != pin["sha256"]:
                raise ValueError(f"The pinned comparison {key} changed")
    experiment = matrix.get("batch_size_experiment")
    if experiment is not None:
        if (stage not in {"s3", "s4"} or not isinstance(experiment, dict)
                or set(experiment) != {"path", "sha256"}):
            raise ValueError("A batch experiment requires one pinned reference recipe")
        reference_path = (ROOT / experiment["path"]).resolve()
        if not reference_path.is_relative_to(ROOT.resolve()):
            raise ValueError("The batch experiment reference escaped the source root")
        if file_sha256(reference_path) != experiment["sha256"]:
            raise ValueError("The batch experiment reference recipe changed")
        if "batch_size_experiment" in json.loads(reference_path.read_text()):
            raise ValueError("Batch experiment references cannot be nested")
        reference, _ = load_matrix(reference_path, experiment["sha256"])
        if len(matrix["arms"]) != 1 or len(reference["arms"]) != 1:
            raise ValueError("Batch experiments require a single reference arm")
        arm = select_arm(matrix, matrix["arms"][0]["method_id"])
        normalized = json.loads(json.dumps(matrix))
        normalized.pop("batch_size_experiment")
        normalized["shared_settings"]["global_batch_size"] = reference["shared_settings"]["global_batch_size"]
        normalized["arms"][0]["proposed_topology"]["dp"] = reference["arms"][0]["proposed_topology"]["dp"]
        if normalized != reference:
            raise ValueError("A batch experiment may change only global batch size and data parallel size")
    elif stage in {"s3", "s4"}:
        parent = json.loads((ROOT / matrix["previous_training_recipe"]["path"]).read_text())
        parent_arm = select_arm(parent, matrix["arms"][0]["parent_method_id"])
        arm = matrix["arms"][0]
        # A declared canonical-router repair changes numerical execution,
        # while retaining the preceding stage's objective and optimizer.
        current_settings = dict(matrix["shared_settings"])
        parent_settings = dict(parent["shared_settings"])
        current_overrides = dict(current_settings.get("activation_checkpointing_overrides", {}))
        parent_overrides = dict(parent_settings.get("activation_checkpointing_overrides", {}))
        for model, policy in current_overrides.items():
            if policy == "reentrant_with_consistent_routing_v3" and parent_overrides.get(model) == "reentrant_with_routing_replay_v2":
                current_overrides[model] = parent_overrides[model]
        current_settings["activation_checkpointing_overrides"] = current_overrides
        if (current_settings != parent_settings or matrix["zero3"] != parent["zero3"]
                or any(arm[key] != parent_arm[key] for key in
                       ("model", "mode", "lora", "implementation", "learning_rate", "proposed_topology"))):
            raise ValueError("The full fine-tune changed the qualified preceding-stage training recipe")
    from scripts.world_model_comparison_data import resolve_baseline
    return matrix, resolve_baseline(matrix, json.loads(baseline.read_text()))


def select_arm(matrix: dict, method_id: str) -> dict:
    arms = [arm for arm in matrix["arms"] if arm["method_id"] == method_id]
    if len(arms) != 1:
        raise ValueError(f"Unknown or duplicated comparison method: {method_id}")
    arm = arms[0]
    top = arm["proposed_topology"]
    if (any(type(top[name]) is not int or top[name] < 1
            for name in ("tp", "dp", "gradient_accumulation_steps"))
            or (top["pp"], top["zero_stage"]) != (1, 3)):
        raise ValueError("Comparison arms require positive TP/DP sizes, PP=1, and ZeRO-3")
    if top["micro_batch_size"] != 1:
        raise ValueError("This matched per-example objective requires micro-batch size one")
    if top["dp"] * top["micro_batch_size"] * top["gradient_accumulation_steps"] != matrix["shared_settings"]["global_batch_size"]:
        raise ValueError("Arm topology changes the shared batch size")
    if arm["mode"] not in {"lora", "full"} or (arm["mode"] == "full") != (arm["lora"] is None):
        raise ValueError("Invalid full/LoRA configuration")
    if arm["lora"] and (
        arm["lora"]["dropout"] != 0
        or set(arm["lora"]["targets"]) != {"q_proj", "k_proj", "v_proj", "o_proj"}
    ):
        raise ValueError("The comparison uses attention-only LoRA with dropout zero")
    return arm


def cache_identity(matrix: dict, baseline: dict, model_name: str) -> dict:
    from scripts.world_model_comparison_loss_segments import LOSS_SEGMENT_SCHEMA_VERSION

    spec = matrix["models"][model_name]
    model_path = ROOT / spec["path"]
    hashes = {
        path.name: file_sha256(path) for path in sorted(model_path.iterdir())
        if path.is_file() and (
            path.name.startswith("tokenizer")
            or path.name in {"chat_template.jinja", "special_tokens_map.json"}
        )
    }
    if not hashes:
        raise ValueError("No local tokenizer artifacts")
    identity = {
        "schema": "mentor-s0-zero3-tokens-v2",
        "model": model_name,
        "train_sha256": baseline["corpus"]["train_sha256"],
        "validation_sha256": baseline["corpus"]["validation_sha256"],
        "tokenizer_hashes": hashes,
        "reasoning_field": spec["reasoning_field"],
        "max_length": matrix["shared_settings"]["max_length"],
        "loss_contract": matrix["shared_settings"]["loss_contract"],
        "renderer_sha256": file_sha256(ROOT / "runtime/world_model_training.py"),
        "reasoning_adapter_sha256": file_sha256(ROOT / "scripts/world_model_s0_comparison.py"),
        "data_adapter_sha256": file_sha256(ROOT / "scripts/world_model_comparison_data.py"),
        "loss_segment_schema": LOSS_SEGMENT_SCHEMA_VERSION,
        "loss_segment_adapter_sha256": file_sha256(ROOT / "scripts/world_model_comparison_loss_segments.py"),
    }
    if matrix.get("stage", "s0") != "s0":
        identity.update(
            schema="mentor-curriculum-zero3-tokens-v2", stage=matrix["stage"],
            corpus_manifest_sha256=baseline["corpus"]["manifest_sha256"],
            validation_manifest_sha256=baseline["corpus"].get("validation_manifest_sha256"),
        )
        if matrix["stage"] == "s2":
            from scripts.world_model_comparison_data import declared_s2_corpus
            helper = "s2_training_v4.py" if declared_s2_corpus(baseline) else "s2_training_v3.py"
            identity["s2_renderer_sha256"] = {
                name: file_sha256(ROOT / name) for name in (
                    "runtime/world_model/s2_production_adapter.py",
                    "runtime/world_model/s2_production_replay.py",
                    "runtime/world_model/s2_3_tokens.py",
                    "runtime/world_model/" + helper,
                )
            }
        elif matrix["stage"] in {"s3", "s4"}:
            identity[f"{matrix['stage']}_renderer_sha256"] = {name: file_sha256(ROOT / name) for name in (
                "runtime/world_model/s2_3_tokens.py", "runtime/world_model/s2_production_adapter.py",
                f"runtime/world_model/{matrix['stage']}/training.py", f"runtime/world_model/{matrix['stage']}/traces.py",
                f"runtime/world_model/{matrix['stage']}/contract.py",
            )}
    return identity


def cache_location(matrix: dict, baseline: dict, model_name: str) -> tuple[Path, dict]:
    identity = cache_identity(matrix, baseline, model_name)
    key = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return ROOT / matrix["cache_root"] / model_name / key, identity


def prepare_cache(matrix: dict, baseline: dict, model_name: str, *, workers: int = 1) -> Path:
    """Tokenize train/validation only, once per model, without silent truncation."""
    from contextlib import ExitStack
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing
    from scripts.world_model_comparison_data import (
        corpus_context, initialize_cache_worker, tokenized_cache_rows,
    )

    if type(workers) is not int or workers < 1:
        raise ValueError("Cache workers must be a positive integer")
    destination, identity = cache_location(matrix, baseline, model_name)
    if (destination / "manifest.json").is_file():
        read_cache(matrix, baseline, model_name)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".preparing-", dir=destination.parent))
    spec = matrix["models"][model_name]
    manifest = {"identity": identity, "splits": {}}
    try:
        with ExitStack() as stack:
            context = corpus_context(matrix, baseline)
            tokenizer = executor = None
            if workers == 1:
                from transformers import AutoTokenizer
                tokenizer = ReasoningTokenizer(
                    AutoTokenizer.from_pretrained(ROOT / spec["path"], local_files_only=True), spec["reasoning_field"],
                )
            else:
                executor = stack.enter_context(ProcessPoolExecutor(
                    max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                    initializer=initialize_cache_worker,
                    initargs=(str(ROOT / spec["path"]), spec["reasoning_field"], matrix, context),
                ))
            for split in ("train", "validation"):
                source = ROOT / baseline["corpus"]["root"] / baseline["corpus"][f"{split}_file"]
                if file_sha256(source) != identity[f"{split}_sha256"]:
                    raise ValueError(f"The canonical {split} corpus changed")
                rows, maximum = 0, 0
                offset = 0
                with source.open() as incoming, (staging / f"{split}.jsonl").open("wb") as output, \
                        (staging / f"{split}.offsets").open("wb") as offsets:
                    offsets.write(struct.pack("<Q", offset))
                    for payload, length in tokenized_cache_rows(
                            incoming, tokenizer, matrix, split, context, executor=executor, workers=workers):
                        output.write(payload)
                        offset += len(payload)
                        offsets.write(struct.pack("<Q", offset))
                        maximum = max(maximum, length)
                        rows += 1
                        if rows % 2048 == 0:
                            print(f"{matrix.get('stage', 's0')}/{model_name}: prepared {rows} {split} rows", flush=True)
                if rows != baseline["corpus"][f"{split}_rows"]:
                    raise ValueError(f"Unexpected {split} row count")
                manifest["splits"][split] = {
                    "rows": rows, "maximum_tokens": maximum,
                    "sha256": file_sha256(staging / f"{split}.jsonl"),
                    "offsets_sha256": file_sha256(staging / f"{split}.offsets"),
                }
        write_json(staging / "manifest.json", manifest)
        staging.rename(destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination


def read_cache(matrix: dict, baseline: dict, model_name: str, *, verify_files: bool = True):
    from scripts.world_model_comparison_data import TokenizedRows
    path, identity = cache_location(matrix, baseline, model_name)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["identity"] != identity:
        raise ValueError("Tokenization cache identity changed; prepare it again")
    splits = {}
    for split in ("train", "validation"):
        source = path / f"{split}.jsonl"
        if verify_files and file_sha256(source) != manifest["splits"][split]["sha256"]:
            raise ValueError("Tokenized cache bytes changed")
        offsets = path / f"{split}.offsets" if "offsets_sha256" in manifest["splits"][split] else None
        if offsets is not None and verify_files and file_sha256(offsets) != manifest["splits"][split]["offsets_sha256"]:
            raise ValueError("Tokenized cache offsets changed")
        splits[split] = TokenizedRows(source, offsets)
        if len(splits[split]) != baseline["corpus"][f"{split}_rows"]:
            raise ValueError("Tokenized cache has an invalid row count")
    return splits, path.name


def deepspeed_config(matrix: dict, arm: dict, world_size: int, *, smoke: bool = False) -> dict:
    """Build optimizer settings using the data-parallel size, excluding TP ranks."""
    settings, zero = matrix["shared_settings"], matrix["zero3"]
    if type(world_size) is not int or world_size < 1:
        raise ValueError("Data-parallel size must be a positive integer")
    batch = world_size * 2 if smoke else settings["global_batch_size"]
    if batch % world_size:
        raise ValueError("World size must divide the shared batch")
    config = {
        "train_batch_size": batch,
        "train_micro_batch_size_per_gpu": 1,
        "gradient_accumulation_steps": batch // world_size,
        "bf16": {"enabled": True},
        "data_types": {"grad_accum_dtype": "fp32"},
        "gradient_clipping": settings["max_grad_norm"],
        "optimizer": {
            "type": "AdamW",
            "params": {"lr": arm["learning_rate"], "betas": settings["adam_betas"],
                       "eps": settings["adam_epsilon"], "weight_decay": settings["weight_decay"]},
        },
        "zero_optimization": {
            "stage": 3,
            "offload_optimizer": {"device": "cpu", "pin_memory": True},
            "overlap_comm": zero["overlap_comm"],
            "contiguous_gradients": True,
            "reduce_bucket_size": zero["reduce_bucket_size"],
            "stage3_prefetch_bucket_size": zero["prefetch_bucket_size"],
            "stage3_param_persistence_threshold": zero["param_persistence_threshold"],
            "stage3_max_live_parameters": zero["max_live_parameters"],
            "stage3_max_reuse_distance": 0,
            "sub_group_size": zero["sub_group_size"],
            "stage3_gather_16bit_weights_on_model_save": False,
        },
        "steps_per_print": 1000000,
        "wall_clock_breakdown": False,
    }
    if arm["model"] == "inkling":
        # The native expert leaf contains 18 GiB gate/up and 9 GiB down
        # tensors. Coalesced all-gather additionally concatenates complete
        # tensors, exceeding MI250 HBM before the first validation completes.
        # This supported fetch path exposes views of one collective buffer.
        config["zero_optimization"].update(
            stage3_use_all_reduce_for_fetch_params=True,
            offload_param={"device": "cpu", "pin_memory": True},
        )
    return config


def model_loader(config):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
    if config.model_type == "gpt_oss":
        return AutoModelForCausalLM
    if config.model_type == "inkling_mm_model":
        return AutoModelForImageTextToText
    raise ValueError(f"Unsupported model type {config.model_type}")


def ensure_padding_token(tokenizer, config):
    """Use an existing vocabulary ID; Inkling declares EOS only on its model."""
    text = config.get_text_config()
    candidates = [tokenizer.pad_token_id, tokenizer.eos_token_id]
    for owner in (text, config):
        candidates.extend(getattr(owner, field, None) for field in ("pad_token_id", "eos_token_id"))
    for candidate in candidates:
        if isinstance(candidate, (list, tuple)):
            candidate = candidate[0] if candidate else None
        if type(candidate) is int and 0 <= candidate < len(tokenizer):
            tokenizer.pad_token_id = candidate
            return candidate
    raise ValueError("Neither tokenizer nor model declares an existing padding/EOS token")


def tiny_config(config, vocab_size: int | None = None):
    """Keep both real architectures for inexpensive forward/backward smoke runs."""
    import copy
    config = copy.deepcopy(config)
    text = config.get_text_config()
    for name, value in {
        "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2, "head_dim": 16, "intermediate_size": 128,
        "num_experts_per_tok": 2, "num_local_experts": 4,
    }.items():
        setattr(text, name, value)
    if vocab_size is not None:
        text.vocab_size = vocab_size
        text.eos_token_id, text.pad_token_id = 2, 0
        config.eos_token_id, config.pad_token_id = 2, 0
    if config.model_type == "gpt_oss":
        config.layer_types = ["sliding_attention", "full_attention"]
    else:
        for name, value in {
            "moe_intermediate_size": 32, "n_routed_experts": 4,
            "n_shared_experts": 1, "swa_num_attention_heads": 4,
            "swa_num_key_value_heads": 2, "swa_head_dim": 16,
            "d_rel": 4, "rel_extent": 16, "sliding_window_size": 16,
            "layer_types": ["hybrid_sliding", "hybrid"],
            "mlp_layer_types": ["dense", "sparse"], "num_mtp_layers": None,
            "unpadded_vocab_size": None,
        }.items():
            setattr(text, name, value)
        config.vision_config.text_hidden_size = 64
        config.audio_config.text_hidden_size = 64
    return config


def parameter_count(parameter) -> int:
    return getattr(parameter, "ds_numel", parameter.numel())


def initialize_derived_buffers(model):
    """Rebuild RoPE outside zero.Init, including on resume from empty parameters.

    These buffers are absent from checkpoints. Computing them while zero.Init
    intercepts tensor creation can change their precision, so use the model's
    own constructor after leaving that context and preserve its FP32 buffers.
    """
    for module in model.modules():
        if type(module).__name__ == "GptOssRotaryEmbedding":
            rebuilt = type(module)(module.config, device=next(model.parameters()).device)
            for name in module._non_persistent_buffers_set:
                module._buffers[name] = rebuilt._buffers[name]
            module.attention_scaling = rebuilt.attention_scaling


def initialize_tiny_weights(model, *, parallel=None):
    """Initialize diagnostic models on every ZeRO group's leader.

    The installed HF initializer assumes global rank zero. Hybrid training has
    one ZeRO group for each TP slice, so each group's DP0 must initialize its
    own local tensor. The native recursive dispatch and no-parameter buffer
    initialization remain the same as HF's implementation.
    """
    if parallel is None:
        from transformers.integrations.deepspeed import initialize_weights_zero3
        return initialize_weights_zero3(model)
    import deepspeed
    import torch
    from transformers.initialization import guard_torch_init_functions
    from transformers.modeling_utils import PreTrainedModel

    is_remote_code = model.is_remote_code()

    def initialize_module(module, fn):
        for child in module.children():
            initialize_module(child, child._initialize_weights if isinstance(child, PreTrainedModel) else fn)
        parameters = list(module.parameters(recurse=False))
        if parameters:
            if any(hasattr(parameter, "ds_id") and parameter.ds_process_group != parallel.dp_group
                   for parameter in parameters):
                raise ValueError("Tiny initialization found the wrong data-parallel group")
            with deepspeed.zero.GatheredParameters(parameters, modifier_rank=0):
                if parallel.dp_rank == 0:
                    fn(module, is_remote_code)
        else:
            fn(module, is_remote_code)

    with torch.no_grad(), guard_torch_init_functions():
        initialize_module(model, model._initialize_weights)


def configure_fine_tuning(model, arm: dict):
    import torch
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if arm["mode"] == "full":
        model.requires_grad_(True)
    else:
        from peft import LoraConfig, TaskType, get_peft_model
        spec = arm["lora"]
        modules = [m for n, m in model.named_modules() if n.rsplit(".", 1)[-1] in targets]
        if len(modules) != model.config.get_text_config().num_hidden_layers * 4:
            raise ValueError("The model's attention LoRA targets changed")
        if not all(isinstance(module, torch.nn.Linear) for module in modules):
            raise ValueError("Attention LoRA targets must be linear modules")
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.CAUSAL_LM, r=spec["rank"], lora_alpha=spec["alpha"],
            lora_dropout=spec["dropout"], target_modules=spec["targets"], bias="none",
        ), autocast_adapter_dtype=False)
        if any(p.requires_grad and "lora_" not in n for n, p in model.named_parameters()):
            raise ValueError("A LoRA arm left base parameters trainable")
    if model.config.model_type == "inkling_mm_model":
        # Frozen experts still backpropagate into attention LoRA. Native saved
        # weight slices retain the previous gathered storage across ZeRO's next
        # fetch; the bounded function saves the actual Parameter objects.
        from scripts.s0_zero3_experts import install_bounded_expert_gradients
        install_bounded_expert_gradients(model)
    return model


def enable_activation_checkpointing(model, *, policy="reentrant_with_routing_check_v1", tp_group=None):
    """Use ZeRO-3-compatible reentrant recomputation with checked or replayed routes.

    Nonreentrant selective checkpointing retains references to full parameters
    which ZeRO-3 subsequently partitions. Reentrant checkpointing records the
    backward graph after regathering. GPT-OSS and Inkling can replay top-k
    operation outputs below autograd; the legacy policy rejects changed
    choices. Neither policy silently differentiates a different routed graph.
    """
    import torch
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    if hasattr(model, "peft_config"):
        model.enable_input_require_grads()

    def install_inkling_offload():
        # Inkling's offload wraps each layer's final checkpoint function, so it
        # is installed after a replay function replaces the default one.
        if model.config.model_type == "inkling_mm_model":
            from scripts.inkling_training_memory import install_inkling_activation_offload
            model._inkling_memory_policy = install_inkling_activation_offload(model)

    if policy in {"reentrant_with_routing_replay_v2", "reentrant_with_consistent_routing_v3"}:
        from functools import partial
        from scripts.s2_moe_checkpointing import reentrant_routing_checkpoint
        if model.config.model_type not in {"gpt_oss", "inkling_mm_model"}:
            raise ValueError("Reentrant top-k replay is qualified only for GPT-OSS and Inkling")
        model._routing_replay_statistics = {}
        checkpoint_function = reentrant_routing_checkpoint
        arguments = {"tp_group": tp_group}
        if policy == "reentrant_with_consistent_routing_v3":
            from scripts.moe_consistent_routing import install_consistent_routing, consistent_routing_checkpoint
            install_consistent_routing(model, tp_group=tp_group, statistics=model._routing_replay_statistics)
            checkpoint_function, arguments = consistent_routing_checkpoint, {}
        model._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=partial(
            checkpoint_function, **arguments,
            statistics=model._routing_replay_statistics, use_reentrant=True,
        ))
        # Only layers with a router must replay a top-k (Inkling has dense layers).
        routers = {"GptOssTopKRouter", "InklingTopkRouter"}
        for module in model.modules():
            if getattr(module, "gradient_checkpointing", False) and callable(
                    getattr(module, "_gradient_checkpointing_func", None)):
                module._gradient_checkpointing_func = partial(
                    checkpoint_function, **arguments,
                    statistics=model._routing_replay_statistics, use_reentrant=True,
                    expect_routing=any(type(child).__name__ in routers for child in module.modules()))
        install_inkling_offload()
        return []
    if policy != "reentrant_with_routing_check_v1":
        raise ValueError(f"Unsupported activation checkpointing policy: {policy}")
    install_inkling_offload()

    def check_routing(module, inputs, outputs):
        if not module.training:
            return
        indices = outputs[2]
        if not torch.is_grad_enabled():
            module._s0_forward_routes = indices.detach().clone()
        else:
            expected = getattr(module, "_s0_forward_routes", None)
            if expected is None or not torch.equal(indices, expected):
                raise RuntimeError("Expert routing changed during activation recomputation")
            del module._s0_forward_routes

    handles = []
    for module in model.modules():
        if type(module).__name__ in {"GptOssTopKRouter", "InklingTopkRouter"}:
            handles.append(module.register_forward_hook(check_routing))
    if not handles:
        raise ValueError("No supported MoE routers found for recomputation checks")
    return handles


def sequential_shards(model_path: Path, filenames, *, read_ahead: bool = False):
    """Warm one upcoming shard with sequential reads before mmap tensor copies.

    Lustre's many small mmap page faults can make model initialization much
    slower than sequential I/O. A single bounded reader keeps at most the current
    and next shard warm, without allocating model-sized Python buffers.
    """
    from concurrent.futures import ThreadPoolExecutor
    filenames = list(filenames)
    if any(Path(name).name != name for name in filenames):
        raise ValueError("Unsafe checkpoint shard path")
    if not read_ahead or not filenames:
        yield from filenames
        return

    def warm(filename):
        buffer = bytearray(8 * 1024 * 1024)
        with (model_path / filename).open("rb", buffering=0) as source:
            while source.readinto(buffer):
                pass

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-read-ahead") as reader:
        pending = reader.submit(warm, filenames[0])
        for index, filename in enumerate(filenames):
            pending.result()
            if index + 1 < len(filenames):
                pending = reader.submit(warm, filenames[index + 1])
            yield filename


def converted_weights(model, model_path: Path, *, metadata_only: bool = False,
                      read_ahead: bool = False):
    """Apply the installed, pinned HF conversions to one source tensor at a time."""
    import torch
    from safetensors import safe_open
    from transformers.conversion_mapping import get_checkpoint_conversion_mapping
    from transformers.integrations.deepspeed import _apply_weight_conversions_to_state_dict

    index = json.loads((model_path / "model.safetensors.index.json").read_text())["weight_map"]
    mapping = get_checkpoint_conversion_mapping(model.config.model_type) or []
    if any(len(rule.source_patterns) != 1 for rule in mapping):
        raise ValueError("Streaming conversion supports single-source transforms only")
    for shard in sequential_shards(model_path, sorted(set(index.values())),
                                   read_ahead=read_ahead and not metadata_only):
        if Path(shard).name != shard:
            raise ValueError("Unsafe checkpoint shard path")
        if metadata_only:
            with (model_path / shard).open("rb") as source:
                header = json.loads(source.read(struct.unpack("<Q", source.read(8))[0]))
            for key in sorted(key for key, owner in index.items() if owner == shard):
                if key.startswith("model.mtp."):
                    continue  # The released HF causal-LM implementation excludes MTP heads.
                tensor = torch.empty(header[key]["shape"], device="meta")
                converted = _apply_weight_conversions_to_state_dict(model, {key: tensor}, mapping) if mapping else {key: tensor}
                if not converted:
                    raise ValueError(f"Checkpoint tensor has no model destination: {key}")
                yield key, converted
        else:
            with safe_open(model_path / shard, framework="pt", device="cpu") as source:
                for key in sorted(key for key, owner in index.items() if owner == shard):
                    if key.startswith("model.mtp."):
                        continue
                    tensor = source.get_tensor(key)
                    converted = _apply_weight_conversions_to_state_dict(model, {key: tensor}, mapping) if mapping else {key: tensor}
                    if not converted:
                        raise ValueError(f"Checkpoint tensor has no model destination: {key}")
                    yield key, converted
                    del converted, tensor


def check_checkpoint_layout(model, model_path: Path) -> dict:
    targets = model.state_dict(keep_vars=True)
    loaded = set()
    for source, converted in converted_weights(model, model_path, metadata_only=True):
        for name, value in converted.items():
            if name not in targets or name in loaded:
                raise ValueError(f"Unexpected/duplicate converted tensor: {source} -> {name}")
            expected = tuple(getattr(targets[name], "ds_shape", targets[name].shape))
            if tuple(value.shape) != expected:
                raise ValueError(f"Shape mismatch for {source} -> {name}: {tuple(value.shape)} != {expected}")
            loaded.add(name)
    if loaded != set(targets):
        raise ValueError(f"Original checkpoint lacks model tensors: {sorted(set(targets) - loaded)[:8]}")
    return {"converted_tensors_checked": len(loaded), "ignored_prefixes": ["model.mtp."]}


def gathered(parameter, *, parallel=None, modifier_rank=0):
    """Gather a local TP tensor over its ZeRO data-parallel group.

    DeepSpeed interprets modifier_rank within the parameter's process group and
    broadcasts that rank's values on exit. Therefore each TP slice has its own
    data-parallel leader, rather than only global rank zero. Fail before a
    collective if construction used the wrong partition group.
    """
    if hasattr(parameter, "ds_id"):
        import deepspeed
        if parallel is not None and parameter.ds_process_group != parallel.dp_group:
            raise ValueError("ZeRO parameter belongs to the wrong data-parallel group")
        return deepspeed.zero.GatheredParameters([parameter], modifier_rank=modifier_rank)
    return nullcontext()


def load_streamed_weights(model, model_path: Path, rank: int, *, parallel=None) -> None:
    import torch
    if parallel is not None:
        from scripts.world_model_comparison_parallel import native_parameter_shape, shard_parameter
        if rank != parallel.global_rank:
            raise ValueError("Weight-loader rank differs from the parallel topology")
    # Each TP slice's reader (ParallelTopology.load_dp_rank, on its own node)
    # loads that slice. Other replicas execute the identical collective
    # schedule and shape validation using metadata-only tensors.
    reader = 0 if parallel is None else parallel.load_dp_rank
    leader = rank == 0 if parallel is None else parallel.dp_rank == reader
    targets = model.state_dict(keep_vars=True)
    seen = set()
    with torch.no_grad():
        for source, converted in converted_weights(model, model_path, metadata_only=not leader,
                                                    read_ahead=leader):
            for name, value in converted.items():
                if name not in targets or name in seen:
                    raise ValueError(f"Unexpected/duplicate tensor: {source} -> {name}")
                target = targets[name]
                expected = tuple(getattr(target, "ds_shape", target.shape))
                if parallel is not None:
                    native_shape = native_parameter_shape(model, name, parallel)
                    if tuple(value.shape) != tuple(native_shape):
                        raise ValueError(f"Wrong native checkpoint shape for {name}")
                    value = shard_parameter(model, name, value, parallel)
                if tuple(value.shape) != expected:
                    raise ValueError(f"Wrong checkpoint shape for {name}")
                with gathered(target, parallel=parallel, modifier_rank=reader):
                    if leader:
                        target.copy_(value.to(device=target.device, dtype=target.dtype))
                seen.add(name)
    if seen != set(targets):
        raise ValueError("The original checkpoint did not populate every model tensor")
    # Ordinary persistent buffers do not participate in GatheredParameters.
    if torch.distributed.is_initialized():
        for buffer in model.buffers():
            if parallel is None:
                torch.distributed.broadcast(buffer, src=0)
            else:
                torch.distributed.broadcast(buffer, src=parallel.load_source_rank, group=parallel.dp_group)


def collate(rows: list[dict], pad_token_id: int, device, *, return_segments=False):
    """Keep segment annotations separate from model inputs when requested."""
    import torch
    length = max(len(row["input_ids"]) for row in rows)
    ids = torch.full((len(rows), length), pad_token_id, dtype=torch.long, device=device)
    labels = torch.full_like(ids, -100)
    attention = torch.zeros_like(ids)
    segments = torch.zeros_like(ids) if return_segments else None
    for i, row in enumerate(rows):
        n = len(row["input_ids"])
        ids[i, :n] = torch.tensor(row["input_ids"], device=device)
        attention[i, :n] = 1
        mask = torch.tensor(row["completion_mask"], device=device, dtype=torch.bool)
        labels[i, :n] = torch.where(mask, ids[i, :n], -100)
        if return_segments:
            from runtime.world_model_training import LOSS_SEGMENT_NAMES
            values = row.get("loss_segments")
            if (not isinstance(values, list) or len(values) != n
                    or any(type(value) is not int or value < 0 or value > len(LOSS_SEGMENT_NAMES)
                           for value in values)
                    or any(bool(value) != bool(active) for value, active in
                           zip(values, row["completion_mask"]))):
                raise ValueError("Every supervised token requires one valid loss segment; masked tokens require zero")
            segments[i, :n] = torch.tensor(values, device=device, dtype=torch.long)
    batch = {"input_ids": ids, "attention_mask": attention}, labels
    return (*batch, segments) if return_segments else batch


def assistant_loss(logits, labels, *, segments=None):
    """Equal-example assistant loss, optionally with detached segment totals.

    The optional result is ``(per_example_loss, token_totals)``. Only the first
    participates in backward; both reuse the same unreduced cross entropy.
    """
    import torch.nn.functional as F
    shifted = labels[:, 1:]
    counts = (shifted != -100).sum(dim=1)
    if (counts == 0).any():
        raise ValueError("A training row has no supervised next-token targets")
    losses = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]),
        shifted.reshape(-1), ignore_index=-100, reduction="none",
    ).reshape_as(shifted)
    objective = losses.sum(dim=1) / counts
    if segments is None:
        return objective
    if segments.shape != labels.shape:
        raise ValueError("Loss segments must align with unshifted labels")
    # Reuse the existing CE result. Diagnostics are detached and never create
    # another vocabulary-sized tensor or change the per-example objective.
    # Import lazily so runtime allocator settings still precede torch imports.
    from runtime.world_model_loss_metrics import segment_token_totals
    totals = segment_token_totals(token_loss=losses, shift_labels=shifted,
        shift_segments=segments[:, 1:], logits=logits[:, :-1])
    return objective, totals


def epoch_order(rows: int, seed: int, epoch: int) -> list[int]:
    import torch
    return torch.randperm(rows, generator=torch.Generator().manual_seed(seed + epoch)).tolist()


def local_update_indices(order: list[int], update: int, batch: int, rank: int, world: int):
    if batch % world or len(order) % batch:
        raise ValueError("Matched global batches must not require padding")
    return order[update * batch:(update + 1) * batch][rank::world]


def local_update_samples(order: list[int], update: int, batch: int, rank: int, world: int):
    """Synchronize a final partial batch while excluding padding from gradients.

    DeepSpeed averages over batch slots. Scaling each real row by batch/real
    yields the mean over actual examples even when some ranks have no real row.
    Every rank still executes the same number of forward/backward collectives.
    """
    if not order or batch % world or not 0 <= rank < world:
        raise ValueError("Invalid distributed batch")
    rows = order[update * batch:(update + 1) * batch]
    if not rows:
        raise ValueError("Update is outside the epoch")
    scale = batch / len(rows)
    for position in range(rank, batch, world):
        yield (rows[position], scale) if position < len(rows) else (order[0], 0.0)


def evaluation_indices(rows: int, rank: int, world: int):
    """Keep collective counts equal while giving padded validation rows zero weight."""
    for offset in range(math.ceil(rows / world)):
        index = offset * world + rank
        yield (index if index < rows else 0), int(index < rows)


def _write_safetensors(tensors: dict, path: Path) -> str:
    """Write one safetensors shard and return its SHA-256, hashed from memory."""
    from safetensors.torch import save
    data = save(tensors, metadata={"format": "pt"})
    with open(path, "wb") as handle:
        handle.write(data)
    return hashlib.sha256(data).hexdigest()


def export_weights(model, tokenizer, destination: Path, rank: int, identity: dict,
                   shard_bytes=5_000_000_000, *, completed_run_summary: Path | None = None,
                   parallel=None):
    """Write a standard HF full model or PEFT adapter without a full state dict.

    A full model is written by many data-parallel replicas at once. Every rank
    plans the same shards from native shapes, so file names and the index need
    no communication, and shard j belongs to replica j mod DP. The shards are
    exported in rounds of one shard per replica: every rank joins the ZeRO
    gathers for the round, but only a shard's owner keeps a host copy of its
    slice. Owners then rebuild native tensors within their own TP group, write
    and hash their shards concurrently, so no global collective waits on file
    I/O. One round covers the whole model when DP is at least the shard count;
    a small DP still holds at most one shard per replica. Rank zero collects
    the shard hashes and writes the small files. An adapter is small and is
    still written by rank zero.
    """
    import torch
    native_config = model.config
    if parallel is not None:
        from scripts.world_model_comparison_parallel import gather_parameter, native_parameter_shape
        if rank != parallel.global_rank:
            raise ValueError("Export rank differs from the parallel topology")
        if parallel.tp_size > 1:
            native_config = getattr(model, "_comparison_original_config", None)
            if native_config is None:
                raise ValueError("A TP export requires its unchanged native model config")
    distributed = torch.distributed.is_initialized()
    world = torch.distributed.get_world_size() if distributed else 1
    replica, replicas = (rank, world) if parallel is None else (parallel.dp_rank, parallel.dp_size)
    staging = destination.with_name(destination.name + ".incomplete")
    if rank == 0:
        if destination.exists() or staging.exists():
            raise FileExistsError(f"Export destination already exists: {destination}")
        staging.mkdir(parents=True)
    if distributed:
        torch.distributed.barrier()
    adapter = hasattr(model, "peft_config")
    selected = {
        name: value for name, value in model.state_dict(keep_vars=True).items()
        if not adapter or "lora_" in name
    }

    def host_copy(name, value, keep):
        """Join this tensor's ZeRO gather; return a host copy only if keep is true."""
        local_tensor = None
        # Read-only export: modifier_rank=None skips DeepSpeed's broadcast and
        # write-back of the unchanged parameter on exit.
        with gathered(value, parallel=parallel, modifier_rank=None):
            if keep:
                local_tensor = value.detach().cpu().contiguous().clone()
        return local_tensor

    def rebuild(name, local_tensor):
        """Return the native tensor on the replica's first TP rank, else None."""
        if parallel is None:
            return local_tensor
        tensor = gather_parameter(model, name, local_tensor, parallel)
        if parallel.tp_rank == 0 and (tensor is None or tuple(tensor.shape) != tuple(
                native_parameter_shape(model, name, parallel))):
            raise ValueError(f"Export reconstruction changed the native shape of {name}")
        return tensor

    if adapter:
        adapter_state = {}
        for name, value in selected.items():
            local_tensor = host_copy(name, value, replica == 0)
            tensor = rebuild(name, local_tensor) if replica == 0 else None
            if rank == 0:
                adapter_state[name] = tensor
    else:
        shards, current, size, total = [], [], 0, 0
        for name, value in selected.items():
            shape = (native_parameter_shape(model, name, parallel) if parallel is not None
                     else getattr(value, "ds_shape", value.shape))
            needed = math.prod(shape) * value.element_size()
            if current and size + needed > shard_bytes:
                shards.append(current)
                current, size = [], 0
            current.append(name)
            size, total = size + needed, total + needed
        if current:
            shards.append(current)
        filenames = [f"model-{index + 1:05d}.safetensors" for index in range(len(shards))]
        weight_map = {name: filenames[index] for index, names in enumerate(shards) for name in names}
        shard_hashes = {}
        for start in range(0, len(shards), replicas):
            owned = start + replica
            local = {}
            for index in range(start, min(start + replicas, len(shards))):
                for name in shards[index]:
                    local_tensor = host_copy(name, selected[name], index == owned)
                    if index == owned:
                        local[name] = local_tensor
            if owned < len(shards):
                tensors = {name: rebuild(name, local.pop(name)) for name in shards[owned]}
                if parallel is None or parallel.tp_rank == 0:
                    shard_hashes[filenames[owned]] = _write_safetensors(tensors, staging / filenames[owned])
                del tensors
        if distributed:
            collected = [None] * world if rank == 0 else None
            torch.distributed.gather_object(shard_hashes, collected, dst=0)
            if rank == 0:
                shard_hashes = {name: digest for part in collected for name, digest in part.items()}
        if rank == 0 and set(shard_hashes) != set(filenames):
            raise ValueError("Parallel export did not write every planned shard")
    if rank == 0:
        if adapter:
            model.save_pretrained(
                staging, state_dict=adapter_state, safe_serialization=True,
                save_embedding_layers=False,
            )
        else:
            write_json(staging / "model.safetensors.index.json", {
                "metadata": {"total_size": total}, "weight_map": weight_map,
            })
            native_config.save_pretrained(staging)
            if getattr(model, "generation_config", None) is not None:
                model.generation_config.save_pretrained(staging)
        tokenizer.save_pretrained(staging)
        export_identity = dict(identity, format="peft" if adapter else "huggingface_full")
        export_identity["weight_layout"] = "peft_adapter" if adapter else "native_model_state_dict"
        if adapter:
            export_identity["peft_load_kwargs"] = {"autocast_adapter_dtype": False}
        if completed_run_summary is not None:
            from scripts.world_model_comparison_handoff import validate_completed_run_summary
            summary_bytes = completed_run_summary.read_bytes()
            validate_completed_run_summary(identity, json.loads(summary_bytes))
            summary_name = "completed_run_summary.json"
            (staging / summary_name).write_bytes(summary_bytes)
            export_identity.update(training_run_completed=True,
                training_run_summary_file=summary_name,
                training_run_summary_sha256=hashlib.sha256(summary_bytes).hexdigest())
        # Shard owners hashed their shards while writing them; hash the rest here.
        written = {} if adapter else shard_hashes
        export_identity["files"] = {
            str(path.relative_to(staging)): written.get(str(path.relative_to(staging))) or file_sha256(path)
            for path in sorted(staging.rglob("*")) if path.is_file()
        }
        write_json(staging / "comparison_export.json", export_identity)
        staging.rename(destination)
    if distributed:
        torch.distributed.barrier()
