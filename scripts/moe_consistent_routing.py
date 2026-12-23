"""One FP32 router per expert-TP group, with replicated, exact router gradients.

Expert TP already sums derivatives of routing weights (and Inkling shared
gammas) before the router's backward. Consequently the leader differentiates
one complete router loss; broadcasting its derivatives must NOT sum them a
second time. Parameters remain ordinary replicated ZeRO-managed parameters.

The native GPT-OSS/Inkling router equations run unchanged on FP32 copies.
Only the leader evaluates them. Every rank receives identical outputs, and
each reentrant layer invocation retains its own outputs and top-k decisions.
"""
from __future__ import annotations

from contextvars import ContextVar
import copy
import json
import sys
from types import MethodType

import torch
import torch.distributed as dist
from torch.utils._python_dispatch import TorchDispatchMode, _disable_current_modes
from torch.utils.checkpoint import checkpoint


POLICY = "reentrant_with_consistent_routing_v3"
_INVOCATION = ContextVar("moe_router_invocation", default=None)
_ROUTERS = {"GptOssTopKRouter", "InklingTopkRouter"}


class _TopK(TorchDispatchMode):
    """Replay the native top-k below autograd, preserving its scatter backward."""
    def __init__(self, entries, replay=False):
        super().__init__()
        self.entries, self.replay, self.cursor = entries, replay, 0

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if op != torch.ops.aten.topk.default:
            return op(*args, **kwargs)
        signature = (tuple(args[0].shape), args[0].dtype, tuple(args[1:]), tuple(sorted(kwargs.items())))
        if self.replay:
            if self.cursor >= len(self.entries) or self.entries[self.cursor][0] != signature:
                raise RuntimeError("Canonical router top-k metadata changed during backward")
            result = tuple(t.clone() for t in self.entries[self.cursor][1])
        else:
            result = op(*args, **kwargs)
            self.entries.append((signature, tuple(t.detach().clone() for t in result)))
        self.cursor += 1
        return result


def _broadcast(tensor, group):
    if group is not None:
        dist.broadcast(tensor, src=dist.get_global_rank(group, 0), group=group)
    return tensor


def _leader(group):
    return group is None or dist.get_rank(group) == 0


def _native(router, hidden, parameters):
    # Call the original forward directly: the real module's ZeRO hooks have
    # already gathered its parameters. No module or Parameter is replaced in
    # the live model, and autograd still differentiates these explicit tensors.
    proxy = copy.copy(router)
    proxy._parameters = dict(zip(router._consistent_parameter_names, parameters, strict=True))
    proxy._buffers = {name: value.float() if value is not None and value.is_floating_point() else value
                      for name, value in router._buffers.items()}
    return router._consistent_native_forward(proxy, hidden)


def _check_replicas(router, hidden, parameters, group, statistics):
    """Check state, independently of top-k membership, on every invocation.

    Replicated router parameters must agree exactly. Hidden states can incur
    BF16 rounding in replicated attention; bound both RMS and maximum error
    in units of the input dtype's epsilon. Nonfinite values always fail.
    """
    values = (hidden, *parameters)
    failures = torch.zeros(3, dtype=torch.float32, device=hidden.device)
    errors = torch.zeros(2, dtype=torch.float32, device=hidden.device)
    for index, value in enumerate(values):
        reference = _broadcast(value.detach().contiguous().clone(), group)
        failures[0] = torch.maximum(failures[0], (~torch.isfinite(value).all()).float())
        if index:
            failures[1] = torch.maximum(failures[1], (value != reference).any().float())
        else:
            delta, source = value.detach().float() - reference.float(), reference.float()
            rms = delta.square().mean().sqrt() / source.square().mean().sqrt().clamp_min(1e-12)
            peak = delta.abs().amax() / source.abs().amax().clamp_min(1e-12)
            errors = torch.stack((rms, peak))
            epsilon = torch.finfo(value.dtype).eps
            failures[2] = ((rms > 2 * epsilon) | (peak > 8 * epsilon)).float()
    report = torch.cat((failures, errors))
    if group is not None:
        dist.all_reduce(report, op=dist.ReduceOp.MAX, group=group)
    nonfinite, parameter_drift, input_drift, rms, peak = report.tolist()
    statistics["integrity_checks"] = statistics.get("integrity_checks", 0) + 1
    statistics["max_input_relative_rms"] = max(statistics.get("max_input_relative_rms", 0.), rms)
    statistics["max_input_relative_peak"] = max(statistics.get("max_input_relative_peak", 0.), peak)
    if nonfinite or parameter_drift or input_drift:
        detail = dict(event="moe_router_integrity_failure", layer=router._consistent_name,
                      rank=dist.get_rank() if dist.is_initialized() else 0,
                      nonfinite=bool(nonfinite), parameter_drift=bool(parameter_drift),
                      input_drift=bool(input_drift), relative_rms=rms, relative_peak=peak,
                      context=statistics.get("context"))
        print(json.dumps(detail), file=sys.stderr, flush=True)
        raise RuntimeError("MoE router replica integrity failed: " + json.dumps(detail))


class _CanonicalRouter(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, router, group, statistics, track_backward, *parameters):
        ctx.set_materialize_grads(False)
        _check_replicas(router, hidden, parameters, group, statistics)
        state = _INVOCATION.get()
        signature = (router._consistent_name, tuple(hidden.shape), hidden.dtype,
                     tuple(tuple(p.shape) for p in parameters))
        if state is not None and state["recompute"]:
            cursor = state["cursor"]
            if cursor >= len(state["entries"]) or state["entries"][cursor][0] != signature:
                raise RuntimeError("Canonical router invocation changed during checkpoint replay")
            _, outputs, topk, versions = state["entries"][cursor]
            if tuple(t._version for t in outputs) != versions:
                raise RuntimeError("Cached canonical routing tensors were mutated")
            outputs = tuple(t.clone() for t in outputs)
        else:
            topk = []
            if _leader(group):
                with _disable_current_modes(), _TopK(topk):
                    outputs = _native(router, hidden.float(), tuple(p.float() for p in parameters))
            else:
                tokens = hidden.numel() // router.hidden_dim
                experts = router.num_experts
                shapes = [(tokens, experts), (tokens, router.top_k), (tokens, router.top_k)]
                if type(router).__name__ == "InklingTopkRouter":
                    shapes.append((tokens, router.n_shared_experts))
                outputs = tuple(torch.empty(shape, device=hidden.device,
                    dtype=torch.int64 if i == 2 else torch.float32) for i, shape in enumerate(shapes))
            outputs = tuple(_broadcast(t.contiguous(), group) for t in outputs)
            if state is not None:
                saved = tuple(t.detach().clone() for t in outputs)
                state["entries"].append((signature, saved, topk, tuple(t._version for t in saved)))
        if state is not None:
            state["cursor"] += 1
        ctx.router, ctx.group, ctx.topk = router, group, topk
        ctx.specs = [(t.shape, t.dtype, t.requires_grad) for t in (hidden, *parameters)]
        # Small FP32 router weights and one layer's activations only. Clones
        # cannot retain storage that ZeRO releases after the module's forward.
        if track_backward and _leader(group):
            ctx.save_for_backward(*(t.detach().float().clone() for t in (hidden, *parameters)))
        ctx.mark_non_differentiable(outputs[2])
        key = "router_evaluations" if state is None else ("router_replays" if state["recompute"] else "router_forwards")
        statistics[key] = statistics.get(key, 0) + 1
        return tuple(outputs)

    @staticmethod
    def backward(ctx, *output_gradients):
        group = ctx.group
        derivatives = [None] * len(ctx.specs)
        if _leader(group):
            with torch.enable_grad(), _disable_current_modes():
                inputs = tuple(t.detach().requires_grad_(spec[2])
                               for t, spec in zip(ctx.saved_tensors, ctx.specs, strict=True))
                replay = _TopK(ctx.topk, replay=True)
                with replay:
                    outputs = _native(ctx.router, inputs[0], inputs[1:])
                if replay.cursor != len(ctx.topk):
                    raise RuntimeError("Canonical router backward skipped a recorded top-k")
                selected = [(out, grad.float()) for out, grad in zip(outputs, output_gradients, strict=True)
                            if out.requires_grad and grad is not None]
                targets = [t for t in inputs if t.requires_grad]
                if selected and targets:
                    gradients = iter(torch.autograd.grad(tuple(o for o, _ in selected), targets,
                        tuple(g for _, g in selected), allow_unused=True))
                    derivatives = [next(gradients) if t.requires_grad else None for t in inputs]
        device = output_gradients[1].device if output_gradients[1] is not None else next(
            g.device for g in output_gradients if g is not None)
        active = torch.tensor([g is not None for g in derivatives], device=device, dtype=torch.int32)
        _broadcast(active, group)
        for i, ((shape, dtype, _), used) in enumerate(zip(ctx.specs, active.tolist(), strict=True)):
            if used:
                value = derivatives[i].contiguous() if _leader(group) else torch.empty(shape, dtype=torch.float32, device=device)
                derivatives[i] = _broadcast(value, group).to(dtype)
        # The expert input hooks already SUM gate derivatives across TP.
        return derivatives[0], None, None, None, None, *derivatives[1:]


def install_consistent_routing(model, *, tp_group=None, statistics=None):
    """Install on native routers after TP setup and before ZeRO engine setup."""
    statistics = {} if statistics is None else statistics
    installed = []
    for name, module in model.named_modules():
        if type(module).__name__ not in _ROUTERS:
            continue
        if hasattr(module, "_consistent_native_forward"):
            raise ValueError("Canonical routing is already installed")
        module._consistent_native_forward = type(module).forward
        module._consistent_parameter_names = tuple(module._parameters)
        module._consistent_name = name

        def forward(router, hidden_states):
            return _CanonicalRouter.apply(hidden_states, router, tp_group, statistics,
                torch.is_grad_enabled(), *(router._parameters[n] for n in router._consistent_parameter_names))

        module.forward = MethodType(forward, module)
        installed.append(name)
    if not installed:
        raise ValueError("No supported GPT-OSS or Inkling routers found")
    return installed


def consistent_routing_checkpoint(function, *args, statistics=None, use_reentrant=True, expect_routing=True):
    """Bind saved router outputs to this layer/microbatch's reentrant lifetime."""
    if use_reentrant is not True:
        raise ValueError("Canonical routing requires reentrant checkpointing")
    entries = []

    def run(*inputs):
        recompute = torch.is_grad_enabled()
        state = {"entries": entries, "recompute": recompute, "cursor": 0}
        token = _INVOCATION.set(state)
        try:
            result = function(*inputs)
        finally:
            _INVOCATION.reset(token)
        if (expect_routing and state["cursor"] == 0) or (recompute and state["cursor"] != len(entries)):
            raise RuntimeError("Checkpoint did not consume the expected canonical routers")
        if statistics is not None:
            key = "replays" if recompute else "forwards"
            statistics[key] = statistics.get(key, 0) + 1
        return result

    return checkpoint(run, *args, use_reentrant=True, preserve_rng_state=True)
