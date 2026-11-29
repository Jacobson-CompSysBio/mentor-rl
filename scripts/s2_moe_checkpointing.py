"""Replay GPT-OSS routing decisions across activation recomputation.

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

    def __init__(self, entries, recompute, tp_group=None):
        super().__init__()
        self.entries, self.recompute, self.tp_group = entries, recompute, tp_group
        self.cursor = 0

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
                import torch.distributed as dist
                # Every expert-intermediate TP slice must process the same
                # token/expert assignments before summing its partial outputs.
                indices = result[1]
                leader = indices.clone()
                dist.broadcast(leader, src=dist.get_global_rank(self.tp_group, 0), group=self.tp_group)
                mismatch = (indices != leader).any().to(torch.int32)
                dist.all_reduce(mismatch, op=dist.ReduceOp.MAX, group=self.tp_group)
                if mismatch.item():
                    raise RuntimeError("Forward expert routes disagree across tensor-parallel ranks")
            outputs = tuple(value.detach().clone() for value in result)
            self.entries.append((signature, outputs, tuple(value._version for value in outputs)))
        self.cursor += 1
        return result


def reentrant_routing_checkpoint(function, *args, tp_group=None, statistics=None):
    """Use an independent routing cache for each layer/microbatch invocation."""
    entries = []

    def run(*inputs):
        recompute = torch.is_grad_enabled()
        mode = _ReentrantTopKReplay(entries, recompute, tp_group)
        with mode:
            result = function(*inputs)
        if mode.cursor == 0 or (recompute and mode.cursor != len(entries)):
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
