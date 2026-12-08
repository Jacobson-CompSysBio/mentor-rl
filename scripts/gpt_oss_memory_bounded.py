"""Memory-bounded GPT-OSS attention (with sinks) and assistant cross entropy.

S2 v6 trains rows of up to 8,167 tokens. Under TP8 the comparison trainer
replicates attention, so each GCD computes all 64 heads, and HF's eager GPT-OSS
attention materialises about six (1, 64, T, T) tensors per layer (scores,
scaled, masked, sink-concatenated, max-shifted, softmax, plus a contiguous copy
for the value matmul). At T = 8K each is 8.6 GB. The loss upcasts the full
(T, 201,088) logits to fp32 and keeps the fp32 log-softmax for backward
(2 x 6.6 GB at 8K).

Both functions here are exact reformulations that keep O(T) state:

* ``chunked_sink_attention`` processes query blocks; scores and softmax use
  fp32 and are recomputed blockwise in backward (flash-attention style). The
  sink is folded into the log-sum-exp, exactly as concatenating a sink column
  and dropping it after the softmax does.
* ``chunked_token_cross_entropy`` returns per-token NLL in fp32, saving only
  the bf16 logits (already alive) and a per-token log-sum-exp; backward writes
  softmax - one_hot into one bf16 gradient tensor, block by block.

Both differ from the eager path only by rounding: the eager path forms scores
and softmax in bf16; these use fp32 for those steps.
"""
from __future__ import annotations

import torch

# Bound each fp32 (heads, block, keys) intermediate to about this many bytes.
ATTENTION_BLOCK_BYTES = 1 << 30
# Bound each fp32 (block, vocabulary) intermediate to about this many bytes.
LOSS_BLOCK_BYTES = 1 << 30


def _block(rows_total: int, per_row_bytes: int, budget: int, minimum: int = 16) -> int:
    return max(minimum, min(rows_total, budget // max(1, per_row_bytes)))


def _block_bias(mask, start: int, stop: int, keys: int, window: int | None, device):
    """Return (low, high, bias) for queries [start, stop).

    ``bias`` is the fp32 additive mask over keys [low, high), shaped
    (B|1, 1, rows, high - low). With a mask, the key range is read from the
    mask itself (columns not fully masked for these rows), so causal, sliding
    and padding masks are honoured exactly: columns outside the range would
    only contribute exp(-inf) = 0. Without one, attention is causal (and
    windowed: key k is visible from query q when q - window < k <= q, as in
    transformers' sliding-window mask).
    """
    if mask is None:
        low = 0 if window is None else max(0, start - window + 1)
        high = min(keys, stop)
        query = torch.arange(start, stop, device=device).unsqueeze(1)
        key = torch.arange(low, high, device=device).unsqueeze(0)
        allowed = key <= query
        if window is not None:
            allowed &= key > query - window
        bias = torch.zeros(allowed.shape, dtype=torch.float32, device=device)
        return low, high, bias.masked_fill_(~allowed, float("-inf")).view(1, 1, stop - start, high - low)
    rows = mask[:, :, start:stop]
    if rows.dtype == torch.bool:
        allowed_rows = rows
    else:
        allowed_rows = rows > torch.finfo(rows.dtype).min / 2
    columns = allowed_rows.flatten(0, -2).any(dim=0).nonzero()
    if columns.numel() == 0:
        return 0, 0, None
    low, high = int(columns[0]), int(columns[-1]) + 1
    if rows.dtype == torch.bool:
        bias = torch.zeros(rows[..., low:high].shape, dtype=torch.float32, device=device)
        return low, high, bias.masked_fill_(~rows[..., low:high], float("-inf"))
    return low, high, rows[..., low:high].float()


class _ChunkedSinkAttention(torch.autograd.Function):
    @staticmethod
    def forward(ctx, query, key, value, sinks, mask, scaling, window):
        # query (B, H, T, D); key/value (B, Hkv, S, D); sinks (H,); mask (B|1, 1, T, S) additive or None.
        batch, heads, length, dim = query.shape
        kv_heads, keys = key.shape[1], key.shape[2]
        groups = heads // kv_heads
        block = _block(length, heads * keys * 4, ATTENTION_BLOCK_BYTES)
        output = torch.empty_like(query)
        lse = torch.empty((batch, heads, length), dtype=torch.float32, device=query.device)
        # ZeRO-3 may release the sinks parameter after this module's forward,
        # so backward uses this copy (64 values) rather than the parameter.
        sink_values = sinks.detach().float().clone()
        sink = sink_values.view(1, kv_heads, groups, 1)
        for start in range(0, length, block):
            stop = min(length, start + block)
            rows = stop - start
            low, high, bias = _block_bias(mask, start, stop, keys, window, query.device)
            q = query[:, :, start:stop].reshape(batch, kv_heads, groups * rows, dim)
            if high <= low:
                output[:, :, start:stop] = 0
                lse[:, :, start:stop] = sink.view(1, heads, 1).expand(batch, heads, rows)
                continue
            k, v = key[:, :, low:high], value[:, :, low:high]
            scores = torch.matmul(q, k.transpose(-1, -2)).float().mul_(scaling)
            scores = scores.view(batch, kv_heads, groups, rows, high - low).add_(bias.unsqueeze(1))
            peak = torch.maximum(scores.amax(dim=-1), sink)
            scores.sub_(peak.unsqueeze(-1)).exp_()
            total = scores.sum(dim=-1).add_(torch.exp(sink - peak))
            scores.div_(total.unsqueeze(-1))
            probs = scores.view(batch, kv_heads, groups * rows, high - low).to(value.dtype)
            del scores
            output[:, :, start:stop] = torch.matmul(probs, v).view(batch, heads, rows, dim)
            lse[:, :, start:stop] = (peak + total.log()).view(batch, heads, rows)
        ctx.save_for_backward(query, key, value, sink_values, output, lse, mask)
        ctx.scaling, ctx.window, ctx.block, ctx.sinks_dtype = scaling, window, block, sinks.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output):
        query, key, value, sink_values, output, lse, mask = ctx.saved_tensors
        scaling, window, block = ctx.scaling, ctx.window, ctx.block
        batch, heads, length, dim = query.shape
        kv_heads, keys = key.shape[1], key.shape[2]
        groups = heads // kv_heads
        grad_output = grad_output.contiguous()
        grad_query = torch.zeros_like(query) if ctx.needs_input_grad[0] else None
        grad_key = torch.zeros(key.shape, dtype=torch.float32, device=key.device)
        grad_value = torch.zeros(value.shape, dtype=torch.float32, device=value.device)
        grad_sinks = torch.zeros((kv_heads, groups), dtype=torch.float32, device=query.device)
        sink = sink_values.view(1, kv_heads, groups, 1)
        # D_i = sum_j P_ij dP_ij = dO_i . O_i (the sink has no value vector).
        delta = (grad_output.float() * output.float()).sum(dim=-1)
        for start in range(0, length, block):
            stop = min(length, start + block)
            rows = stop - start
            low, high, bias = _block_bias(mask, start, stop, keys, window, query.device)
            row_lse = lse[:, :, start:stop].view(batch, kv_heads, groups, rows)
            row_delta = delta[:, :, start:stop].view(batch, kv_heads, groups, rows)
            # The sink's softmax weight is exp(sink - lse); dL/dsink = -P_sink * D.
            grad_sinks -= (torch.exp(sink - row_lse) * row_delta).sum(dim=(0, 3))
            if high <= low:
                continue
            q = query[:, :, start:stop].reshape(batch, kv_heads, groups * rows, dim)
            do = grad_output[:, :, start:stop].reshape(batch, kv_heads, groups * rows, dim)
            k, v = key[:, :, low:high], value[:, :, low:high]
            scores = torch.matmul(q, k.transpose(-1, -2)).float().mul_(scaling)
            scores = scores.view(batch, kv_heads, groups, rows, high - low).add_(bias.unsqueeze(1))
            probs = scores.sub_(row_lse.unsqueeze(-1)).exp_()
            del scores
            flat_probs = probs.view(batch, kv_heads, groups * rows, high - low)
            grad_value[:, :, low:high] += torch.matmul(
                flat_probs.to(value.dtype).transpose(-1, -2), do).float()
            grad_probs = torch.matmul(do, v.transpose(-1, -2)).float().view_as(probs)
            grad_scores = probs.mul_(grad_probs.sub_(row_delta.unsqueeze(-1))).mul_(scaling)
            del grad_probs
            grad_scores = grad_scores.view(batch, kv_heads, groups * rows, high - low).to(query.dtype)
            if grad_query is not None:
                grad_query[:, :, start:stop] = torch.matmul(grad_scores, k).view(batch, heads, rows, dim)
            grad_key[:, :, low:high] += torch.matmul(grad_scores.transpose(-1, -2), q).float()
            del grad_scores, probs
        return (grad_query, grad_key.to(key.dtype), grad_value.to(value.dtype),
                grad_sinks.view(heads).to(ctx.sinks_dtype), None, None, None)


def chunked_sink_attention(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):
    """Drop-in replacement for transformers' GPT-OSS ``eager_attention_forward``.

    Returns ``(attn_output, None)`` with attn_output shaped (B, T, H, D), as the
    eager function does; attention probabilities are never materialised.
    """
    if dropout and module.training:
        raise ValueError("Chunked sink attention does not implement attention dropout")
    window = kwargs.get("sliding_window", getattr(module, "sliding_window", None))
    output = _ChunkedSinkAttention.apply(query, key, value, module.sinks, attention_mask, float(scaling), window)
    return output.transpose(1, 2).contiguous(), None


class _ChunkedTokenCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, targets):
        # logits (B, T, V) any float dtype; targets (B, T) with -100 = ignored. Returns fp32 (B, T).
        batch, length, vocabulary = logits.shape
        flat = logits.reshape(-1, vocabulary)
        flat_targets = targets.reshape(-1)
        block = _block(flat.shape[0], vocabulary * 4, LOSS_BLOCK_BYTES)
        losses = torch.zeros(flat.shape[0], dtype=torch.float32, device=logits.device)
        lse = torch.empty(flat.shape[0], dtype=torch.float32, device=logits.device)
        for start in range(0, flat.shape[0], block):
            stop = min(flat.shape[0], start + block)
            chunk = flat[start:stop].float()
            lse[start:stop] = torch.logsumexp(chunk, dim=-1)
            chosen = flat_targets[start:stop]
            valid = chosen != -100
            picked = chunk.gather(1, chosen.clamp_min(0).unsqueeze(1)).squeeze(1)
            losses[start:stop] = torch.where(valid, lse[start:stop] - picked, torch.zeros_like(picked))
            del chunk
        ctx.save_for_backward(logits, targets, lse)
        ctx.block = block
        return losses.view(batch, length)

    @staticmethod
    def backward(ctx, grad_losses):
        logits, targets, lse = ctx.saved_tensors
        vocabulary = logits.shape[-1]
        flat = logits.reshape(-1, vocabulary)
        flat_targets = targets.reshape(-1)
        flat_grad = grad_losses.reshape(-1).float()
        grad = torch.empty_like(flat)
        for start in range(0, flat.shape[0], ctx.block):
            stop = min(flat.shape[0], start + ctx.block)
            chosen = flat_targets[start:stop]
            weight = torch.where(chosen != -100, flat_grad[start:stop], torch.zeros_like(flat_grad[start:stop]))
            chunk = flat[start:stop].float().sub_(lse[start:stop].unsqueeze(1)).exp_()
            chunk.scatter_add_(1, chosen.clamp_min(0).unsqueeze(1),
                               -torch.ones((stop - start, 1), dtype=chunk.dtype, device=chunk.device))
            grad[start:stop] = chunk.mul_(weight.unsqueeze(1)).to(grad.dtype)
            del chunk
        return grad.view_as(logits), None


def chunked_token_cross_entropy(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Per-token fp32 NLL, 0 where ``targets == -100``; same values as
    ``F.cross_entropy(logits.float(), targets, ignore_index=-100, reduction="none")``."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError("Logits and targets must align")
    return _ChunkedTokenCrossEntropy.apply(logits, targets)


def bounded_assistant_loss(logits, labels, *, segments=None):
    """``world_model_s0_zero3.assistant_loss`` with the cross entropy computed blockwise."""
    shifted = labels[:, 1:]
    counts = (shifted != -100).sum(dim=1)
    if (counts == 0).any():
        raise ValueError("A training row has no supervised next-token targets")
    # Score every position against a target shifted left (the last position
    # has none), so no sliced copy of the logits is ever made.
    targets = torch.nn.functional.pad(shifted, (0, 1), value=-100)
    losses = chunked_token_cross_entropy(logits, targets)[:, :-1]
    objective = losses.sum(dim=1) / counts
    if segments is None:
        return objective
    if segments.shape != labels.shape:
        raise ValueError("Loss segments must align with unshifted labels")
    from runtime.world_model_loss_metrics import segment_token_totals
    totals = segment_token_totals(token_loss=losses, shift_labels=shifted,
                                  shift_segments=segments[:, 1:], logits=logits[:, :-1])
    return objective, totals


def install_chunked_attention():
    """Route every GPT-OSS eager attention call through ``chunked_sink_attention``.

    GPT-OSS looks up ``eager_attention_forward`` in its module globals at call
    time, so this also covers models that were already constructed.
    """
    from transformers.models.gpt_oss import modeling_gpt_oss
    if getattr(modeling_gpt_oss, "_mentor_original_eager_attention", None) is None:
        modeling_gpt_oss._mentor_original_eager_attention = modeling_gpt_oss.eager_attention_forward
    modeling_gpt_oss.eager_attention_forward = chunked_sink_attention
    return modeling_gpt_oss._mentor_original_eager_attention


def reference_eager_attention():
    from transformers.models.gpt_oss import modeling_gpt_oss
    return getattr(modeling_gpt_oss, "_mentor_original_eager_attention", modeling_gpt_oss.eager_attention_forward)


__all__ = ["chunked_sink_attention", "chunked_token_cross_entropy", "bounded_assistant_loss",
           "install_chunked_attention", "reference_eager_attention"]
