"""Resident inference with sharded expert intermediate dimensions.

Attention remains replicated, including its native PEFT adapters. Expert and
dense-MLP partial outputs are summed once. Explicit layouts are necessary:
GPT-OSS stores interleaved, transposed gate/up weights, whereas Inkling stores
concatenated gate/up weights. No model weights are gathered during decoding.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.world_model_s0_zero3 import ROOT, converted_weights, initialize_derived_buffers, model_loader


def _slice(tensor, dim, rank, world_size):
    width = tensor.shape[dim]
    if width % world_size:
        raise ValueError(f"Intermediate dimension {width} is not divisible by TP={world_size}")
    return tensor.narrow(dim, rank * (width // world_size), width // world_size)


def shard_tensor(module_type, name, tensor, *, rank, world_size):
    """Return the local tensor without materializing a full weight on a GPU."""
    import torch
    if world_size == 1:
        return tensor
    if module_type == "GptOssExperts":
        if name in {"gate_up_proj", "gate_up_proj_bias"}:
            if tensor.shape[-1] % (2 * world_size):
                raise ValueError("GPT gate/up shard must preserve interleaved pairs")
            return _slice(tensor, -1, rank, world_size)
        if name == "down_proj":
            return _slice(tensor, -2, rank, world_size)
        if name == "down_proj_bias":
            return tensor / world_size
    elif module_type == "InklingExperts":
        if name == "gate_up_proj":
            gate, up = tensor.chunk(2, dim=-2)
            return torch.cat([_slice(x, -2, rank, world_size) for x in (gate, up)], dim=-2)
        if name == "down_proj":
            return _slice(tensor, -1, rank, world_size)
    elif module_type == "InklingSharedExperts":
        if name in {"gate_proj", "up_proj"}:
            return _slice(tensor, -2, rank, world_size)
        if name == "down_proj":
            return _slice(tensor, -1, rank, world_size)
    elif module_type == "InklingMLP":
        if name == "global_scale":
            return tensor
        child, field = name.split(".", 1)
        if field != "weight":
            raise ValueError("Unexpected biased Inkling dense MLP")
        return _slice(tensor, -1 if child == "down_proj" else -2, rank, world_size)
    return tensor


def _kind(model, name):
    module_name, field = name.rsplit(".", 1)
    module = model.get_submodule(module_name)
    kind = type(module).__name__
    if kind == "Linear" and "." in module_name:
        parent_name, child = module_name.rsplit(".", 1)
        if type(model.get_submodule(parent_name)).__name__ == "InklingMLP":
            return "InklingMLP", f"{child}.{field}"
    return kind, field


def _install_reductions(model, world_size):
    import torch.distributed as dist
    if world_size == 1:
        return
    if not dist.is_initialized() or dist.get_world_size() != world_size:
        raise ValueError("Resident TP requires one initialized process group per replica")

    def reduce_output(module, inputs, output):
        dist.all_reduce(output)
        return output

    for module in model.modules():
        if type(module).__name__ in {"GptOssExperts", "InklingExperts", "InklingSharedExperts", "InklingMLP"}:
            if getattr(module, "_comparison_tp", False):
                raise ValueError("Model was already partitioned")
            module.register_forward_hook(reduce_output)
            module._comparison_tp = True
            if type(module).__name__ == "GptOssExperts":
                module.intermediate_size //= world_size
            elif type(module).__name__ == "InklingExperts":
                module.intermediate_dim //= world_size


def partition_model(model, *, device, rank, world_size):
    """Partition an already loaded small model; used for numerical qualification."""
    import torch
    for name, param in list(model.named_parameters()):
        kind, field = _kind(model, name)
        value = shard_tensor(kind, field, param.detach(), rank=rank, world_size=world_size)
        owner, field = name.rsplit(".", 1)
        setattr(model.get_submodule(owner), field, torch.nn.Parameter(value.contiguous().to(device), requires_grad=False))
    for name, buffer in list(model.named_buffers()):
        owner, field = name.rsplit(".", 1)
        model.get_submodule(owner)._buffers[field] = buffer.to(device)
    _install_reductions(model, world_size)
    return model.eval()


def _native_weights(directory):
    from safetensors import safe_open
    index_path = directory / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text())["weight_map"]
    else:
        with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as source:
            index = {key: "model.safetensors" for key in source.keys()}
    for filename in sorted(set(index.values())):
        if Path(filename).name != filename:
            raise ValueError("Unsafe weight filename")
        with safe_open(directory / filename, framework="pt", device="cpu") as source:
            for name in sorted(key for key, owner in index.items() if owner == filename):
                yield name, {name: source.get_tensor(name)}


def load_comparison_tp_model(matrix, arm, export_dir, *, device, rank, world_size, tiny=False, cpu=False):
    from scripts.world_model_comparison_runtime import configure_miopen_environment
    configure_miopen_environment()
    import torch
    from transformers import AutoConfig
    from transformers.initialization import no_init_weights
    export_dir = Path(export_dir)
    base = (ROOT / matrix["models"][arm["model"]]["path"]).resolve()
    source = export_dir if arm["mode"] == "full" else base
    config = AutoConfig.from_pretrained(source, local_files_only=True)
    if tiny and arm["mode"] == "lora" and config.get_text_config().hidden_size > 64:
        raise ValueError("Tiny adapter inference requires its exact saved tiny base weights")
    config.use_cache = config.get_text_config().use_cache = True
    config.get_text_config().output_router_logits = False
    dtype = torch.float32 if cpu else torch.bfloat16
    with torch.device("meta"), no_init_weights():
        model = model_loader(config).from_config(config, dtype=dtype, attn_implementation="eager", experts_implementation="eager")
    targets = dict(model.state_dict(keep_vars=True))
    loaded = set()
    # Full exports use the native tensor layout; released bases use HF conversions.
    weights = _native_weights(source) if arm["mode"] == "full" else converted_weights(model, source)
    for _, values in weights:
        for name, value in values.items():
            if name not in targets or name in loaded or value.shape != targets[name].shape:
                raise ValueError(f"Unexpected, duplicate, or misshaped tensor: {name}")
            target = targets[name]
            kind, field = _kind(model, name)
            value = shard_tensor(kind, field, value, rank=rank, world_size=world_size)
            value = value.contiguous().to(device=device, dtype=target.dtype)
            owner, field = name.rsplit(".", 1)
            module = model.get_submodule(owner)
            if field in module._buffers:
                module._buffers[field] = value
            else:
                setattr(module, field, torch.nn.Parameter(value, requires_grad=False))
            loaded.add(name)
    if loaded != set(targets):
        raise ValueError(f"Missing model tensors: {sorted(set(targets)-loaded)}")
    initialize_derived_buffers(model)
    for name, value in list(model.named_buffers()):
        if not value.is_meta:
            continue
        owner, field = name.rsplit(".", 1)
        module = model.get_submodule(owner)
        if type(module).__name__ == "InklingAudioModelEmbeddings" and field == "audio_tokens_offsets":
            audio = config.audio_config
            module._buffers[field] = torch.arange(audio.num_codebooks, device=device) * audio.codebook_size
        else:
            raise ValueError(f"Uninitialized derived buffer: {name}")
    _install_reductions(model, world_size)
    if arm["mode"] == "lora":
        from scripts.world_model_s0_zero3 import configure_fine_tuning
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file
        model = configure_fine_tuning(model, arm)
        result = set_peft_model_state_dict(model, load_file(export_dir / "adapter_model.safetensors"), adapter_name="default")
        if result.unexpected_keys or any("lora_" in name for name in result.missing_keys):
            raise ValueError("Adapter tensors do not match the configured attention adapter")
    model.requires_grad_(False)
    return model.eval()


def reload_comparison_tp_weights(model, arm, export_dir, *, device, rank, world_size):
    """Update a resident replica from an immutable same-architecture export."""
    import torch
    export_dir = Path(export_dir)
    if arm["mode"] == "lora":
        from peft import get_peft_model_state_dict, set_peft_model_state_dict
        from safetensors.torch import load_file
        values = load_file(export_dir / "adapter_model.safetensors")
        expected = get_peft_model_state_dict(model, save_embedding_layers=False)
        if set(values) != set(expected) or any(values[k].shape != expected[k].shape for k in values):
            raise ValueError("Resident adapter keys or shapes changed")
        result = set_peft_model_state_dict(model, values, adapter_name="default")
        if result.unexpected_keys or any("lora_" in key for key in result.missing_keys):
            raise ValueError("Resident adapter reload was incomplete")
    else:
        targets = model.state_dict(keep_vars=True)
        seen = set()
        with torch.no_grad():
            for _, values in _native_weights(export_dir):
                for name, value in values.items():
                    if name not in targets or name in seen:
                        raise ValueError(f"Unexpected resident model tensor: {name}")
                    kind, field = _kind(model, name)
                    value = shard_tensor(kind, field, value, rank=rank, world_size=world_size)
                    if value.shape != targets[name].shape:
                        raise ValueError(f"Resident tensor shape changed: {name}")
                    targets[name].copy_(value.to(device=device, dtype=targets[name].dtype))
                    seen.add(name)
        if seen != set(targets):
            raise ValueError("Resident full-weight reload was incomplete")
    model.requires_grad_(False)
    model.eval()
