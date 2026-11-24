"""Offload Inkling attention saves and reentrant checkpoint inputs to CPU.

The native forward equations and parameter layout remain unchanged. Expert
weights are outside the attention scope. Integer attention indices remain on
their original device: copying an expanded index would materialize a much
larger dense host allocation than its underlying GPU storage.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import wraps
import weakref

import torch
import torch.nn.functional as F


ATTENTION_INTERFACE = "mentor_inkling_eager_bounded_softmax_v1"
SOFTMAX_MAX_ELEMENTS = 32 * 1024 * 1024


def bounded_softmax(scores, output_dtype, *, max_elements=SOFTMAX_MAX_ELEMENTS, policy=None):
    """Use native FP32 softmax per complete row with bounded cast buffers.

    SplitBackward concatenates the row gradients once. Independent slicing
    would scatter a full score-sized gradient separately for every chunk.
    """
    if max_elements < 1 or scores.shape[-1] < 1:
        raise ValueError("Softmax needs a positive element budget and nonempty rows")
    columns = scores.shape[-1]
    rows = scores.reshape(-1, columns)
    rows_per_chunk = max(1, max_elements // columns)
    pieces = torch.split(rows, rows_per_chunk, dim=0)
    if policy is not None:
        policy.softmax_calls += 1
        policy.softmax_chunks += len(pieces)
        policy.maximum_softmax_chunk_elements = max(policy.maximum_softmax_chunk_elements,
                                                    max(piece.numel() for piece in pieces))
    if not torch.is_grad_enabled():
        # Inference needs no CatBackward. Fill the final BF16 storage directly
        # instead of retaining all BF16 chunks beside another complete result.
        result = torch.empty(scores.shape, dtype=output_dtype, device=scores.device)
        destinations = torch.split(result.view(-1, columns), rows_per_chunk, dim=0)
        for piece, destination in zip(pieces, destinations):
            destination.copy_(F.softmax(piece, dim=-1, dtype=torch.float32).to(output_dtype))
        return result
    probabilities = [F.softmax(piece, dim=-1, dtype=torch.float32).to(output_dtype) for piece in pieces]
    result = probabilities[0] if len(probabilities) == 1 else torch.cat(probabilities, dim=0)
    return result.view(scores.shape)


def bounded_eager_attention(module, query, key, value, attention_mask, scaling,
                            dropout=0.0, position_bias=None, **kwargs):
    """Native Inkling eager equations; only the softmax row batching changes."""
    from transformers.models.inkling.modeling_inkling import repeat_kv
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    scores = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if position_bias is not None:
        scores = scores + position_bias
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = bounded_softmax(scores, query.dtype,
        max_elements=getattr(module, "_inkling_softmax_max_elements", SOFTMAX_MAX_ELEMENTS),
        policy=getattr(module, "_inkling_attention_memory_policy", None))
    # One full-shape dropout call preserves the native random-number ordering.
    weights = F.dropout(weights, p=dropout, training=module.training)
    output = torch.matmul(weights, value_states).transpose(1, 2).contiguous()
    return output, weights


@dataclass
class _HostSave:
    device: torch.device
    tensor: torch.Tensor


class InklingActivationOffload:
    """Per-model, local-only policy and accounting; never retains GPU saves."""

    schema_version = "mentor-rl-inkling-activation-offload-v1"

    def __init__(self):
        self.attention_modules = 0
        self.checkpoint_modules = 0
        self.attention_calls = 0
        self.checkpoint_calls = 0
        self.offloaded_tensors = 0
        self.offloaded_bytes = 0
        self.live_host_bytes = 0
        self.peak_live_host_bytes = 0
        self.unpacked_tensors = 0
        self.skipped_nonfloating_tensors = 0
        self.skipped_cpu_tensors = 0
        self.softmax_calls = 0
        self.softmax_chunks = 0
        self.maximum_softmax_chunk_elements = 0

    @staticmethod
    def _eligible(tensor):
        return tensor.is_cuda and tensor.is_floating_point()

    @staticmethod
    def _copy_to_host(tensor):
        # A blocking copy completes before the saved GPU storage may disappear.
        # The returned object has no autograd edge or reference to that storage.
        # Preserve dense transposed layouts: making saved GEMM operands
        # contiguous changes ROCm backward dispatch and BF16 rounding.
        with torch.no_grad():
            host = torch.empty_like(tensor, device="cpu", pin_memory=True,
                                    memory_format=torch.preserve_format)
            host.copy_(tensor.detach(), non_blocking=False)
        return host

    def _release_host(self, size):
        self.live_host_bytes -= size

    def pack(self, tensor):
        if not self._eligible(tensor):
            if not tensor.is_floating_point():
                self.skipped_nonfloating_tensors += 1
            elif not tensor.is_cuda:
                self.skipped_cpu_tensors += 1
            return tensor
        host = self._copy_to_host(tensor)
        size = host.numel() * host.element_size()
        self.offloaded_tensors += 1
        self.offloaded_bytes += size
        self.live_host_bytes += size
        self.peak_live_host_bytes = max(self.peak_live_host_bytes, self.live_host_bytes)
        weakref.finalize(host, self._release_host, size)
        return _HostSave(tensor.device, host)

    def unpack(self, value):
        if not isinstance(value, _HostSave):
            return value
        self.unpacked_tensors += 1
        return value.tensor.to(value.device, non_blocking=True)

    def context(self):
        return torch.autograd.graph.saved_tensors_hooks(self.pack, self.unpack)

    def snapshot(self):
        return {"schema_version": self.schema_version,
            "attention_math": "native_eager_bounded_row_softmax", "softmax_max_elements": SOFTMAX_MAX_ELEMENTS,
            "offload": "floating_cuda_saved_tensors_to_pinned_cpu",
            "floating_save_layout": "preserve_dense_strides",
            "integer_saves": "preserve_original_views", "expert_weights": "outside_offload_scope",
            **{name: getattr(self, name) for name in (
                "attention_modules", "checkpoint_modules", "attention_calls", "checkpoint_calls",
                "offloaded_tensors", "offloaded_bytes", "live_host_bytes", "peak_live_host_bytes",
                "unpacked_tensors", "skipped_nonfloating_tensors", "skipped_cpu_tensors",
                "softmax_calls", "softmax_chunks", "maximum_softmax_chunk_elements")}}


def _wrap_attention(module, policy):
    module._inkling_attention_memory_policy = policy
    original = module.forward
    module._inkling_original_attention_forward = original

    @wraps(original)
    def forward(*args, **kwargs):
        if not torch.is_grad_enabled():
            return original(*args, **kwargs)
        policy.attention_calls += 1
        with policy.context():
            return original(*args, **kwargs)

    module.forward = forward
    policy.attention_modules += 1


def _wrap_checkpoint(module, policy):
    original = module._gradient_checkpointing_func
    module._inkling_original_checkpointing_func = original

    @wraps(original)
    def checkpoint(*args, **kwargs):
        if not torch.is_grad_enabled():
            return original(*args, **kwargs)
        policy.checkpoint_calls += 1
        # Reentrant checkpoint saves its input tensors here, then executes the
        # layer under no_grad. Its later recomputation uses the separate
        # attention scope above, so expert saves are never captured here.
        with policy.context():
            return original(*args, **kwargs)

    module._gradient_checkpointing_func = checkpoint
    policy.checkpoint_modules += 1


def install_inkling_bounded_attention(model):
    """Bound eager softmax temporaries without enabling training or offload.

    This installer also supports resident inference. It changes only each
    attention module's private config copy; outer mask/config semantics remain
    native. Repeated installation preserves the original config references.
    """
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    attention = [m for m in model.modules() if type(m).__name__ == "InklingAttention"]
    if not attention:
        raise ValueError("No Inkling attention modules found")
    ALL_ATTENTION_FUNCTIONS.register(ATTENTION_INTERFACE, bounded_eager_attention)
    for module in attention:
        if not hasattr(module, "_inkling_original_attention_config"):
            module._inkling_original_attention_config = module.config
            module.config = copy.copy(module.config)
        module.config._attn_implementation = ATTENTION_INTERFACE
    return {"attention_modules": len(attention), "attention_math": "native_eager_bounded_row_softmax",
            "softmax_max_elements": SOFTMAX_MAX_ELEMENTS, "training_offload_enabled": False}


def install_inkling_activation_offload(model):
    """Install after enabling reentrant checkpointing; safe to call twice.

    Standalone InklingAttention modules are also supported for memory probes.
    Full models must already have checkpointing enabled on every decoder layer.
    The returned policy exposes JSON-safe local counters through ``snapshot``.
    """
    existing = getattr(model, "_inkling_activation_offload_policy", None)
    if existing is not None:
        return existing
    attention = [m for m in model.modules() if type(m).__name__ == "InklingAttention"]
    layers = [m for m in model.modules() if type(m).__name__ == "InklingDecoderLayer"]
    if not attention:
        raise ValueError("No Inkling attention modules found")
    for layer in layers:
        if not getattr(layer, "gradient_checkpointing", False) or not callable(
                getattr(layer, "_gradient_checkpointing_func", None)):
            raise ValueError("Enable reentrant Inkling activation checkpointing before installing offload")
        if getattr(layer._gradient_checkpointing_func, "keywords", {}).get("use_reentrant") is not True:
            raise ValueError("Inkling offload requires explicitly reentrant checkpointing to exclude expert saves")
    install_inkling_bounded_attention(model)
    policy = InklingActivationOffload()
    for module in attention:
        _wrap_attention(module, policy)
    for module in layers:
        _wrap_checkpoint(module, policy)
    model._inkling_activation_offload_policy = policy
    return policy
