"""Autograd-safe expert-intermediate TP composed with ZeRO data parallelism.

Attention, routers, and embeddings remain replicated within each TP group.
Only expert/dense feed-forward intermediate dimensions are partitioned. The
module deliberately does not import torch until setup, so ROCm allocator
configuration can still happen before the first torch import.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from datetime import timedelta
from typing import Any


@dataclass(frozen=True)
class ParallelTopology:
    global_rank: int
    world_size: int
    tp_size: int
    dp_size: int
    tp_rank: int
    dp_rank: int
    tp_group: Any
    dp_group: Any
    tp_cpu_group: Any

    @property
    def rank(self):
        return self.global_rank

    @property
    def dp_source_rank(self):
        return self.tp_rank

    @property
    def load_dp_rank(self):
        """Data-parallel rank that reads checkpoints for this TP slice.

        TP slice t reads on DP replica t (modulo the DP size). With one TP
        group per node, the tp_size checkpoint readers then sit on different
        nodes, rather than all reading the whole checkpoint on the first node.
        """
        return self.tp_rank % self.dp_size

    @property
    def load_source_rank(self):
        """Global rank of this TP slice's checkpoint reader."""
        return self.load_dp_rank * self.tp_size + self.tp_rank

    def get_model_parallel_group(self):
        return self.tp_group

    def get_model_parallel_rank(self):
        return self.tp_rank

    def get_model_parallel_world_size(self):
        return self.tp_size

    get_tensor_model_parallel_group = get_model_parallel_group
    get_tensor_model_parallel_rank = get_model_parallel_rank
    get_tensor_model_parallel_world_size = get_model_parallel_world_size

    def get_tensor_model_parallel_src_rank(self):
        return self.dp_rank * self.tp_size

    def get_data_parallel_group(self):
        return self.dp_group

    def get_data_parallel_rank(self):
        return self.dp_rank

    def get_data_parallel_world_size(self):
        return self.dp_size

    def get_data_parallel_group_ranks(self):
        return list(range(self.tp_rank, self.world_size, self.tp_size))


def create_parallel_topology(tp_size: int, *, timeout=timedelta(minutes=60)) -> ParallelTopology:
    """Create contiguous TP replicas and strided DP groups on every world rank.

    Pass the world group's timeout. Without one, PyTorch gives each sub-group
    a 10-minute NCCL timeout, which is shorter than the spread in checkpoint
    streaming time across TP slices; every rank then waits for the slowest
    slice at its first TP collective.
    """
    import torch.distributed as dist

    if not dist.is_initialized():
        raise ValueError("Initialize the distributed world before its TP/DP groups")
    world, rank = dist.get_world_size(), dist.get_rank()
    if type(tp_size) is not int or tp_size < 1 or world % tp_size:
        raise ValueError("Positive TP size must divide the initialized world")
    dp_size, tp_rank, dp_rank = world // tp_size, rank % tp_size, rank // tp_size
    tp_group = dp_group = tp_cpu_group = None
    # All world ranks must create process groups in the same order.
    for replica in range(dp_size):
        ranks = list(range(replica * tp_size, (replica + 1) * tp_size))
        group = dist.new_group(ranks, timeout=timeout)
        cpu_group = group if dist.get_backend() == "gloo" else dist.new_group(ranks, timeout=timeout, backend="gloo")
        if replica == dp_rank:
            tp_group, tp_cpu_group = group, cpu_group
    for shard in range(tp_size):
        group = dist.new_group(list(range(shard, world, tp_size)), timeout=timeout)
        if shard == tp_rank:
            dp_group = group
    return ParallelTopology(rank, world, tp_size, dp_size, tp_rank, dp_rank,
                            tp_group, dp_group, tp_cpu_group)


def local_model_config(config, tp_size: int):
    """Build local parameter shapes; callers retain the untouched native config."""
    if type(tp_size) is not int or tp_size < 1:
        raise ValueError("TP size must be a positive integer")
    local = copy.deepcopy(config)
    text = local.get_text_config()
    if local.model_type == "gpt_oss":
        names = ("intermediate_size",)
    elif local.model_type == "inkling_mm_model":
        # Inkling's config loader resolves dense_intermediate_size into
        # intermediate_size. Both routed and shared experts use moe_intermediate_size.
        names = ("intermediate_size", "moe_intermediate_size")
    else:
        raise ValueError(f"Unsupported model type {local.model_type}")
    for name in names:
        value = getattr(text, name)
        if type(value) is not int or value < tp_size or value % tp_size:
            raise ValueError(f"{name}={value} is not divisible by TP={tp_size}")
        setattr(text, name, value // tp_size)
    return local


def parameter_kind(model, name: str) -> tuple[str, str]:
    owner, field = name.rsplit(".", 1) if "." in name else ("", name)
    module = model.get_submodule(owner) if owner else model
    kind = type(module).__name__
    if kind == "Linear" and "." in owner:
        parent, child = owner.rsplit(".", 1)
        if type(model.get_submodule(parent)).__name__ == "InklingMLP":
            return "InklingMLP", f"{child}.{field}"
    return kind, field


def _layout(kind: str, name: str):
    """Return (partition axis, packed gate/up, unique owner)."""
    if kind == "GptOssExperts":
        if name in {"gate_up_proj", "gate_up_proj_bias"}:
            return -1, False, False
        if name == "down_proj":
            return -2, False, False
        if name == "down_proj_bias":
            return None, False, True
    if kind == "InklingExperts":
        if name == "gate_up_proj":
            return -2, True, False
        if name == "down_proj":
            return -1, False, False
    if kind == "InklingSharedExperts":
        if name in {"gate_proj", "up_proj"}:
            return -2, False, False
        if name == "down_proj":
            return -1, False, False
    if kind == "InklingMLP" and name in {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}:
        return -1 if name == "down_proj.weight" else -2, False, False
    return None, False, False


def shard_training_tensor(kind: str, name: str, tensor, parallel: ParallelTopology):
    """Slice native weights, including metadata-only meta tensors, into a TP shard."""
    import torch

    axis, packed, owner = _layout(kind, name)
    if owner:
        return tensor if parallel.tp_rank == 0 else torch.zeros_like(tensor)
    if axis is None or parallel.tp_size == 1:
        return tensor
    if kind == "GptOssExperts" and name in {"gate_up_proj", "gate_up_proj_bias"}:
        if tensor.shape[axis] % (2 * parallel.tp_size):
            raise ValueError("GPT gate/up shards must preserve interleaved pairs")

    def cut(value):
        width = value.shape[axis]
        if width % parallel.tp_size:
            raise ValueError(f"{kind}.{name} dimension {width} is not divisible by TP")
        size = width // parallel.tp_size
        return value.narrow(axis, parallel.tp_rank * size, size)

    if packed:
        if tensor.shape[axis] % 2:
            raise ValueError("Inkling gate/up requires two equally sized projections")
        return torch.cat([cut(part) for part in tensor.chunk(2, dim=axis)], dim=axis)
    return cut(tensor)


def shard_parameter(model, name: str, full_tensor, parallel: ParallelTopology):
    return shard_training_tensor(*parameter_kind(model, name), full_tensor, parallel)


def native_parameter_shape(model, name: str, parallel: ParallelTopology) -> tuple[int, ...]:
    try:
        parameter = model.get_parameter(name)
    except AttributeError:
        parameter = model.get_buffer(name)
    shape = list(getattr(parameter, "ds_shape", parameter.shape))
    axis, _, _ = _layout(*parameter_kind(model, name))
    if axis is not None:
        shape[axis] *= parallel.tp_size
    return tuple(shape)


def gather_training_tensor(kind: str, name: str, tensor, parallel: ParallelTopology):
    """Reconstruct native CPU weights on TP rank zero, within one DP replica.

    All TP ranks in that replica call this in the same parameter order. Other
    DP replicas do not participate. Gloo avoids placing a full expert tensor
    on a GPU during export.
    """
    import torch
    import torch.distributed as dist

    axis, packed, _ = _layout(kind, name)
    value = tensor.detach().to(device="cpu").contiguous()
    if axis is None or parallel.tp_size == 1:
        return value if parallel.tp_rank == 0 else None
    pieces = [torch.empty_like(value) for _ in range(parallel.tp_size)] if parallel.tp_rank == 0 else None
    dist.gather(value, gather_list=pieces, dst=parallel.dp_rank * parallel.tp_size,
                group=parallel.tp_cpu_group)
    if pieces is None:
        return None
    if packed:
        gates, ups = zip(*(part.chunk(2, dim=axis) for part in pieces), strict=True)
        return torch.cat([*gates, *ups], dim=axis)
    return torch.cat(pieces, dim=axis)


def gather_parameter(model, name: str, local_tensor, parallel: ParallelTopology):
    return gather_training_tensor(*parameter_kind(model, name), local_tensor, parallel)


def install_training_tp(model, parallel: ParallelTopology) -> dict:
    """Install model-local gradient boundaries after configuring full/LoRA mode.

    ZeRO must partition over parallel.dp_group. Construct the model using
    local_model_config and load native weights with shard_parameter first.
    """
    import torch
    from scripts.tp_ep_autograd import copy_to_expert_parallel_region, reduce_from_expert_parallel_region

    if getattr(model, "_comparison_training_tp", None) is not None:
        raise ValueError("Training tensor parallelism was already installed")
    handles, modules, owners = [], [], []
    for name, parameter in model.named_parameters():
        axis, _, owner = _layout(*parameter_kind(model, name))
        # DeepSpeed's MP gradient norm counts partitioned parameters on every
        # TP rank, and replicated parameters only on rank zero.
        parameter.model_parallel = axis is not None or owner
        if owner:
            parameter._comparison_tp_owner = 0
            if parallel.tp_rank != 0:
                with torch.no_grad():
                    parameter.zero_()
                    if getattr(parameter, "ds_tensor", None) is not None:
                        parameter.ds_tensor.zero_()
                parameter.requires_grad_(False)
            owners.append(name)

    def inputs_boundary(fields):
        def hook(module, args, kwargs):
            args, kwargs = list(args), dict(kwargs)
            for index, key in fields:
                if index < len(args):
                    if args[index] is not None:
                        args[index] = copy_to_expert_parallel_region(args[index], parallel.tp_group)
                elif kwargs.get(key) is not None:
                    kwargs[key] = copy_to_expert_parallel_region(kwargs[key], parallel.tp_group)
            return tuple(args), kwargs
        return hook

    def output_boundary(module, args, output):
        return reduce_from_expert_parallel_region(output, parallel.tp_group)

    if parallel.tp_size > 1:
        for name, module in model.named_modules():
            kind = type(module).__name__
            fields = None
            if kind == "GptOssExperts":
                fields = ((0, "hidden_states"), (2, "routing_weights"))
            elif kind == "InklingExperts":
                fields = ((0, "hidden_states"), (2, "top_k_weights"))
            elif kind == "InklingSharedExperts":
                fields = ((0, "hidden_states"), (1, "gammas"))
            elif kind == "InklingMLP":
                fields = ((0, "hidden_states"),)
            if fields is None:
                continue
            handles.append(module.register_forward_pre_hook(inputs_boundary(fields), with_kwargs=True))
            # Dense Inkling's replicated global_scale belongs AFTER the sum,
            # so its native derivative sees the entire logical MLP output.
            output_module = module.down_proj if kind == "InklingMLP" else module
            handles.append(output_module.register_forward_hook(output_boundary))
            modules.append(name)
        if not modules:
            raise ValueError("No supported feed-forward modules found for training TP")
    policy = {"schema_version": "mentor-rl-expert-intermediate-training-tp-v1",
              "tp_size": parallel.tp_size, "dp_size": parallel.dp_size,
              "attention": "replicated", "gpt_down_bias_owner": 0,
              "partitioned_modules": modules, "owner_bias_parameters": owners}
    model._comparison_training_tp = policy
    model._comparison_training_tp_handles = handles
    return policy
