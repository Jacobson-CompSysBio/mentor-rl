"""Replay discrete MoE routes inside ZeRO-3 reentrant checkpoints.

The no-grad forward and backward recomputation can round router scores
differently. Retain only top-k indices from each checkpoint invocation. During
recomputation gather values from the current scores at those original indices,
so native router equations and their gradients still run with gathered ZeRO
parameters. No floating activations or parameter views are cached here.
"""
from __future__ import annotations

from functools import wraps

import torch
from torch.overrides import TorchFunctionMode


class _ReplayTopk(TorchFunctionMode):
    def __init__(self, routes, *, recompute):
        self.routes = routes
        self.recompute = recompute
        self.position = 0

    def __torch_function__(self, function, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if function not in (torch.topk, torch.Tensor.topk):
            return function(*args, **kwargs)
        if kwargs.get("out") is not None:
            raise ValueError("Checkpoint route replay does not support topk(out=)")
        scores = args[0] if args else kwargs["input"]
        k = args[1] if len(args) > 1 else kwargs["k"]
        dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
        largest = args[3] if len(args) > 3 else kwargs.get("largest", True)
        sorted_output = args[4] if len(args) > 4 else kwargs.get("sorted", True)
        signature = (tuple(scores.shape), scores.dtype, scores.device, k, dim, largest, sorted_output)
        if self.recompute:
            if self.position >= len(self.routes):
                raise RuntimeError("Activation recomputation added an uncached router top-k")
            expected, indices = self.routes[self.position]
            if signature != expected:
                raise RuntimeError("Router top-k metadata changed during activation recomputation")
            # Gather remains differentiable with respect to the current scores.
            # Reusing detached top-k values would silently lose router gradients.
            result = torch.return_types.topk((scores.gather(dim, indices), indices))
        else:
            result = function(*args, **kwargs)
            self.routes.append((signature, result.indices.detach().clone()))
        self.position += 1
        return result

    def check_complete(self):
        if self.recompute and self.position != len(self.routes):
            raise RuntimeError("Activation recomputation skipped a cached router top-k")


def checkpoint_with_router_replay(checkpoint, function, *args, **kwargs):
    """Keep a separate route cache for each reentrant checkpoint invocation."""
    routes = []

    @wraps(function)
    def forward(*inputs, **forward_kwargs):
        mode = _ReplayTopk(routes, recompute=torch.is_grad_enabled())
        with mode:
            output = function(*inputs, **forward_kwargs)
        mode.check_complete()
        return output

    return checkpoint(forward, *args, **kwargs)


def install_router_replay(model):
    """Wrap the enabled decoder checkpoints after any activation offload."""
    layers = [module for module in model.modules()
              if type(module).__name__ in {"GptOssDecoderLayer", "InklingDecoderLayer"}]
    if not layers:
        raise ValueError("No supported decoder layers found for checkpoint route replay")
    for layer in layers:
        if not getattr(layer, "gradient_checkpointing", False):
            raise ValueError("Enable reentrant checkpointing before route replay")
        original = layer._gradient_checkpointing_func

        @wraps(original)
        def checkpoint(function, *args, _checkpoint=original, **kwargs):
            return checkpoint_with_router_replay(_checkpoint, function, *args, **kwargs)

        layer._gradient_checkpointing_func = checkpoint
