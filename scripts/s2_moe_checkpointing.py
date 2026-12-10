"""Replay MoE routing decisions (GPT-OSS, Inkling) across activation recomputation.

The router's top-k values and indices determine dynamically sized expert
batches. Small numerical differences when recomputing a decoder layer can
change those batches and invalidate its backward graph. PyTorch selective
checkpointing retains both outputs of top-k while recomputing the remaining
operations, including their autograd graph. Routing equations and gradients
are unchanged; metadata and cached-tensor mutation checks remain enabled.

API: https://docs.pytorch.org/docs/2.8/checkpoint.html
"""
from __future__ import annotations

import torch
from torch.utils.checkpoint import checkpoint, create_selective_checkpoint_contexts
from torch.utils._python_dispatch import TorchDispatchMode


CHECKPOINT_POLICY = "moe_topk_replay_v1"
ZERO3_CHECKPOINT_POLICY = "reentrant_with_routing_replay_v2"


class _ReentrantTopKReplay(TorchDispatchMode):
    """Cache only top-k outputs, below autograd, without retaining parameters.

    On replay the native TopkBackward still scatters gradients into its input
    logits using the recorded indices. Returning both values and indices also
    preserves the original softmax inputs. Unlike nonreentrant selective
    checkpointing, this leaves ZeRO's parameter regathering in the reentrant
    backward forward-pass graph.
    """

    # Limit material disagreement between ranks with replicated routers.
    MAX_TP_ROUTE_DISAGREEMENT = 0.01

    def __init__(self, entries, recompute, tp_group=None, statistics=None):
        super().__init__()
        self.entries, self.recompute, self.tp_group = entries, recompute, tp_group
        self.statistics = statistics
        self.cursor = 0

    def _adopt_leader_routes(self, scores, args, kwargs, result):
        """Make TP rank 0's expert choice authoritative for its whole TP group.

        Every expert-intermediate TP slice must process the same token/expert
        assignments before their partial outputs are summed. Values are this
        rank's own scores at the adopted experts, so TopkBackward scatters
        exact gradients into the local router scores.
        """
        import torch.distributed as dist
        indices = result[1]
        dim = args[2] if len(args) > 2 else kwargs.get("dim", -1)
        leader = indices.clone()
        dist.broadcast(leader, src=dist.get_global_rank(self.tp_group, 0), group=self.tp_group)
        tokens = (indices != leader).any(dim=dim)
        worst = tokens.sum().to(torch.int64)
        dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=self.tp_group)
        disagreeing = int(worst.item())
        if not disagreeing:
            return result
        adopted_scores = scores.gather(dim, leader)
        limit = max(1, self.MAX_TP_ROUTE_DISAGREEMENT * tokens.numel())
        if disagreeing > limit:
            # Count material substitutions, excluding permutations, exact ties
            # and substitutions within one representable score step. In bf16
            # these can occur on many tokens even with a consistent router.
            local_top = result[0].sort(dim=dim).values
            adopted_top = adopted_scores.sort(dim=dim).values
            lower_neighbor = torch.nextafter(local_top, torch.full_like(local_top, -torch.inf))
            material = (~torch.isfinite(local_top) | ~torch.isfinite(adopted_top)
                        | (adopted_top < lower_neighbor)).any(dim=dim)
            worst = (tokens & material).sum()
            dist.all_reduce(worst, op=dist.ReduceOp.MAX, group=self.tp_group)
            material_count = int(worst.item())
            if material_count > limit:
                raise RuntimeError(
                    f"Forward expert routes disagree across tensor-parallel ranks on {disagreeing} "
                    f"of {tokens.numel()} tokens ({material_count} with material score differences)")
        if self.statistics is not None:
            self.statistics["tp_route_adoptions"] = self.statistics.get("tp_route_adoptions", 0) + 1
            self.statistics["tp_route_adopted_tokens"] = (
                self.statistics.get("tp_route_adopted_tokens", 0) + disagreeing)
        return adopted_scores, leader

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if op != torch.ops.aten.topk.default:
            return op(*args, **kwargs)
        tensor = args[0]
        signature = (tuple(tensor.shape), tensor.dtype, tensor.device,
                     tuple(args[1:]), tuple(sorted(kwargs.items())))
        if self.recompute:
            if self.cursor >= len(self.entries):
                raise RuntimeError("Routing replay encountered an extra top-k operation")
            expected, outputs, versions = self.entries[self.cursor]
            if signature != expected:
                raise RuntimeError(f"Routing replay top-k metadata changed: {signature} != {expected}")
            if tuple(value._version for value in outputs) != versions:
                raise RuntimeError("Cached routing tensors were mutated")
            result = tuple(value.clone() for value in outputs)
        else:
            result = op(*args, **kwargs)
            if self.tp_group is not None:
                result = self._adopt_leader_routes(tensor, args, kwargs, result)
            outputs = tuple(value.detach().clone() for value in result)
            self.entries.append((signature, outputs, tuple(value._version for value in outputs)))
        self.cursor += 1
        return result


def reentrant_routing_checkpoint(function, *args, tp_group=None, statistics=None, use_reentrant=True,
                                 expect_routing=True):
    """Use an independent routing cache for each layer/microbatch invocation.

    use_reentrant is explicit so wrappers that require reentrant checkpointing
    (Inkling's activation offload) can recognize this function. A routed layer
    must replay at least one top-k; Inkling's dense leading layers pass
    expect_routing=False.
    """
    if use_reentrant is not True:
        raise ValueError("Routing replay is implemented only for reentrant checkpointing")
    entries = []

    def run(*inputs):
        recompute = torch.is_grad_enabled()
        mode = _ReentrantTopKReplay(entries, recompute, tp_group, statistics)
        with mode:
            result = function(*inputs)
        if (expect_routing and mode.cursor == 0) or (recompute and mode.cursor != len(entries)):
            raise RuntimeError("Routing replay did not consume the expected top-k operations")
        if statistics is not None:
            key = "replays" if recompute else "forwards"
            statistics[key] = statistics.get(key, 0) + 1
            if not recompute:
                statistics["topk_operations"] = statistics.get("topk_operations", 0) + mode.cursor
        return result

    return checkpoint(run, *args, use_reentrant=True, preserve_rng_state=True)


def checkpoint_contexts():
    """Create a fresh forward/recompute cache for each checkpoint invocation.

    The list form means MUST_SAVE for top-k and PREFER_RECOMPUTE otherwise.
    Save the complete operation result: both values (for router-score
    derivatives) and indices (for identical token-to-expert assignments).
    Never share these stateful contexts across layers, batches, or backwards.
    """
    return create_selective_checkpoint_contexts(
        [torch.ops.aten.topk.default], allow_cache_entry_mutation=False
    )


def gradient_checkpointing_kwargs():
    """Arguments supported by the pinned Transformers/PyTorch 2.8 stack."""
    return {
        "use_reentrant": False,
        "context_fn": checkpoint_contexts,
        "determinism_check": "default",
    }
