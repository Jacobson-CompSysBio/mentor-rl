"""Exercise routed-token replay and autograd, including the observed crash mode.

The controlled router perturbation models a numerical routing change during
recomputation. It is deliberately applied only after the original forward pass.
"""
from __future__ import annotations

from copy import deepcopy

import pytest
import torch
from torch.utils.checkpoint import CheckpointError, checkpoint

from scripts.s2_moe_checkpointing import (
    CHECKPOINT_POLICY,
    checkpoint_contexts,
    gradient_checkpointing_kwargs,
    reentrant_routing_checkpoint,
)


class RoutedExperts(torch.nn.Module):
    """Small differentiable top-2 MoE with dynamically sized expert inputs."""

    def __init__(self, seed=11):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.router = torch.nn.Parameter(torch.randn(3, 3, generator=generator, dtype=torch.float64) * .01)
        self.experts = torch.nn.Parameter(torch.randn(3, 3, 3, generator=generator, dtype=torch.float64) * .1)
        self.register_buffer("route_bias", torch.tensor([
            [3., 2., -3.], [3., 2., -3.], [-3., 3., 2.],
            [-3., 3., 2.], [2., -3., 3.]], dtype=torch.float64))
        self.perturb_recompute = False
        self.routes = []

    def forward(self, hidden):
        logits = hidden @ self.router + self.route_bias
        if self.perturb_recompute:
            # Move the first token from experts 0/1 to experts 1/2.
            shift = torch.zeros_like(logits)
            shift[0] = torch.tensor([-10., 0., 10.], dtype=logits.dtype)
            logits = logits + shift
        values, indices = torch.topk(logits, 2, dim=-1)
        weights = torch.softmax(values, dim=-1)
        self.routes.append(indices.detach().clone())
        output = torch.zeros_like(hidden)
        for expert in range(3):
            token_indices, slots = torch.where(indices == expert)
            current = hidden[token_indices]
            activated = torch.tanh(current @ self.experts[expert])
            output.index_add_(0, token_indices, activated * weights[token_indices, slots, None])
        return hidden + output


def input_tensor(offset=0.):
    return (torch.arange(15, dtype=torch.float64).reshape(5, 3) / 17 + offset).requires_grad_()


def test_unrepaired_checkpoint_reproduces_routed_tensor_shape_failure():
    model = RoutedExperts()
    output = checkpoint(model, input_tensor(), use_reentrant=False)
    model.perturb_recompute = True
    with pytest.raises(CheckpointError, match="different metadata"):
        output.square().sum().backward()


def test_replay_preserves_routes_loss_and_all_parameter_and_input_gradients():
    reference = RoutedExperts()
    repaired = deepcopy(reference)
    plain_input, checked_input = input_tensor(), input_tensor()
    plain_loss = reference(plain_input).square().sum()
    checked_loss = checkpoint(repaired, checked_input, **gradient_checkpointing_kwargs()).square().sum()
    repaired.perturb_recompute = True
    plain_loss.backward()
    checked_loss.backward()
    torch.testing.assert_close(checked_loss, plain_loss, rtol=0, atol=0)
    torch.testing.assert_close(checked_input.grad, plain_input.grad, rtol=0, atol=0)
    for plain, checked in zip(reference.parameters(), repaired.parameters()):
        assert plain.grad is not None and torch.count_nonzero(plain.grad)
        torch.testing.assert_close(checked.grad, plain.grad, rtol=0, atol=0)
    assert len(repaired.routes) == 2
    torch.testing.assert_close(repaired.routes[0], repaired.routes[1], rtol=0, atol=0)


def test_multiple_layers_and_pending_microbatches_keep_independent_replay_caches():
    reference = torch.nn.ModuleList([RoutedExperts(seed=3), RoutedExperts(seed=7)])
    repaired = deepcopy(reference)
    plain_optimizer = torch.optim.AdamW(reference.parameters(), lr=.01, foreach=False)
    checked_optimizer = torch.optim.AdamW(repaired.parameters(), lr=.01, foreach=False)
    for step in range(3):
        plain_optimizer.zero_grad(set_to_none=True)
        checked_optimizer.zero_grad(set_to_none=True)
        for layer in repaired:
            layer.perturb_recompute = False
        plain_losses, checked_losses = [], []
        for offset in (step * .1, step * .1 + .03):
            plain, checked = input_tensor(offset), input_tensor(offset)
            for plain_layer, checked_layer in zip(reference, repaired):
                plain = plain_layer(plain)
                checked = checkpoint(checked_layer, checked, **gradient_checkpointing_kwargs())
            plain_losses.append(plain.square().sum())
            checked_losses.append(checked.square().sum())
        for layer in repaired:
            layer.perturb_recompute = True
        sum(plain_losses).backward()
        sum(checked_losses).backward()
        for plain, checked in zip(reference.parameters(), repaired.parameters()):
            torch.testing.assert_close(checked.grad, plain.grad, rtol=0, atol=0)
        plain_optimizer.step()
        checked_optimizer.step()
        for plain, checked in zip(reference.parameters(), repaired.parameters()):
            torch.testing.assert_close(checked, plain, rtol=0, atol=0)


def test_unrelated_recompute_metadata_mismatch_still_raises():
    recompute = False

    def inconsistent(hidden):
        active = hidden[:2] if recompute else hidden[:3]
        return active.square().sum()

    loss = checkpoint(inconsistent, input_tensor(), **gradient_checkpointing_kwargs())
    recompute = True
    with pytest.raises(CheckpointError, match="different metadata"):
        loss.backward()


def test_cached_router_tensor_mutation_still_raises():
    def mutating_router(hidden):
        values, _ = torch.topk(hidden, 2, dim=-1)
        with torch.no_grad():
            values.add_(1)
        return values.square().sum()

    loss = checkpoint(mutating_router, input_tensor(), **gradient_checkpointing_kwargs())
    with pytest.raises(RuntimeError, match="mutated"):
        loss.backward()


def test_configuration_uses_nonreentrant_checkpoint_and_default_metadata_checks():
    options = gradient_checkpointing_kwargs()
    assert CHECKPOINT_POLICY == "moe_topk_replay_v1"
    assert options["use_reentrant"] is False
    assert options["context_fn"] is checkpoint_contexts
    assert options.get("determinism_check", "default") == "default"


def test_zero3_reentrant_replay_preserves_routes_and_router_expert_and_input_gradients():
    reference = RoutedExperts()
    repaired = deepcopy(reference)
    plain_input, checked_input = input_tensor(), input_tensor()
    plain_loss = reference(plain_input).square().sum()
    statistics = {}
    checked_loss = reentrant_routing_checkpoint(repaired, checked_input, statistics=statistics).square().sum()
    repaired.perturb_recompute = True
    plain_loss.backward()
    checked_loss.backward()
    torch.testing.assert_close(checked_loss, plain_loss, rtol=0, atol=0)
    torch.testing.assert_close(checked_input.grad, plain_input.grad, rtol=0, atol=0)
    for plain, checked in zip(reference.parameters(), repaired.parameters()):
        assert plain.grad is not None and torch.count_nonzero(plain.grad)
        torch.testing.assert_close(checked.grad, plain.grad, rtol=0, atol=0)
    torch.testing.assert_close(repaired.routes[0], repaired.routes[1], rtol=0, atol=0)
    assert statistics == {"forwards": 1, "replays": 1, "topk_operations": 1}


def test_zero3_reentrant_replay_isolated_between_pending_microbatches_and_optimizer_steps():
    reference = torch.nn.ModuleList([RoutedExperts(seed=3), RoutedExperts(seed=7)])
    repaired = deepcopy(reference)
    optimizers = [torch.optim.AdamW(model.parameters(), lr=.01, foreach=False)
                  for model in (reference, repaired)]
    for step in range(3):
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        for layer in repaired:
            layer.perturb_recompute = False
        losses = [[], []]
        for offset in (step * .1, step * .1 + .03):
            plain, checked = input_tensor(offset), input_tensor(offset)
            for plain_layer, checked_layer in zip(reference, repaired):
                plain = plain_layer(plain)
                checked = reentrant_routing_checkpoint(checked_layer, checked)
            losses[0].append(plain.square().sum())
            losses[1].append(checked.square().sum())
        for layer in repaired:
            layer.perturb_recompute = True
        for values in losses:
            sum(values).backward()
        for plain, checked in zip(reference.parameters(), repaired.parameters()):
            torch.testing.assert_close(checked.grad, plain.grad, rtol=0, atol=0)
        for optimizer in optimizers:
            optimizer.step()
        for plain, checked in zip(reference.parameters(), repaired.parameters()):
            torch.testing.assert_close(checked, plain, rtol=0, atol=0)


def test_zero3_reentrant_replay_rejects_changed_topk_shape():
    k = 2

    def routed(hidden):
        values, _ = torch.topk(hidden, k, dim=-1)
        return values.square()

    loss = reentrant_routing_checkpoint(routed, input_tensor()).sum()
    k = 1
    with pytest.raises(RuntimeError, match="metadata changed"):
        loss.backward()
