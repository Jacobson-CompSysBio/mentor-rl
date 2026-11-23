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
from torch.utils.checkpoint import create_selective_checkpoint_contexts


CHECKPOINT_POLICY = "moe_topk_replay_v1"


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
