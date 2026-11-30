"""Preserve S2 optimization while avoiding GPU scalar reciprocal in clipping.

The norm is still PyTorch's norm over the complete distributed gradients.
Only its scalar coefficient arithmetic runs on the CPU. The scratch optimizer
context exercises real optimizer kernels without advancing the training state.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy

import torch
from torch.distributed.tensor import DTensor


def _local(tensor):
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


@torch.no_grad()
def clip_grad_norm_host_coefficient_(parameters, max_norm, norm_type=2.0,
                                    error_if_nonfinite=False):
    """Apply the original global-norm rule with a CPU scalar coefficient.

Use the same dtype, epsilon, clamp, and nonfinite behavior as PyTorch 2.8.
Materializing ``full_tensor`` is essential: a DTensor reduction can still be
partial, so clipping against an individual shard's norm would change training.
Returning the original norm preserves the caller's distributed norm identity.
"""
    parameters = [parameters] if isinstance(parameters, torch.Tensor) else list(parameters)
    grads = [parameter.grad for parameter in parameters if parameter.grad is not None]
    total_norm = torch.nn.utils.get_total_norm(
        grads, norm_type=norm_type, error_if_nonfinite=error_if_nonfinite, foreach=None)
    if not grads:
        return total_norm
    replicated_norm = total_norm.full_tensor() if isinstance(total_norm, DTensor) else total_norm
    host_norm = replicated_norm.detach().to(device="cpu")
    coefficient = torch.clamp(float(max_norm) / (host_norm + 1e-6), max=1.0)
    coefficients = {}
    for grad in grads:
        local_grad = _local(grad)
        if local_grad.device not in coefficients:
            coefficients[local_grad.device] = coefficient.to(device=local_grad.device)
        local_grad.mul_(coefficients[local_grad.device])
    return total_norm


@contextmanager
def scratch_optimizer(optimizer):
    """Yield an isolated optimizer over backed-up parameters, then restore them.

The scratch instance has copied optimizer state and equivalent parameter groups.
Its step never advances the real optimizer or scheduler. Parameters are restored
on both success and exceptions; gradients remain the caller's responsibility.
"""
    parameters = [parameter for group in optimizer.param_groups for parameter in group["params"]]
    backups = [_local(parameter).detach().clone() for parameter in parameters]
    groups = [{key: list(value) if key == "params" else deepcopy(value)
               for key, value in group.items()} for group in optimizer.param_groups]
    scratch = type(optimizer)(groups)
    scratch.load_state_dict(deepcopy(optimizer.state_dict()))
    try:
        yield scratch
    finally:
        with torch.no_grad():
            for parameter, backup in zip(parameters, backups):
                _local(parameter).copy_(backup)
            if any(not torch.equal(_local(parameter), backup)
                   for parameter, backup in zip(parameters, backups)):
                raise RuntimeError("Scratch optimizer preflight failed to restore parameters exactly")
