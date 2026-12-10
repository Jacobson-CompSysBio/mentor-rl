"""Tensor-parallel ranks adopt rank 0's expert choice on near ties.

Two CPU ranks (gloo) route the same tokens; rank 1's scores are perturbed so
that near-tied experts flip for chosen tokens, as observed on one Inkling TP
group of 1,024. A few flipped tokens are adopted from rank 0 with exact local
gradients. Broad differences beyond a single score step still fail closed.
"""
from __future__ import annotations

import multiprocessing
import tempfile
from pathlib import Path

import pytest
import torch

from scripts.s2_moe_checkpointing import reentrant_routing_checkpoint

TOKENS, EXPERTS = 200, 4


def scores(rank, flipped, dtype):
    generator = torch.Generator().manual_seed(5)
    base = torch.randn(TOKENS, EXPERTS, generator=generator, dtype=dtype)
    base[:, 0] += 10  # expert 0 always wins; the second slot is decided below
    base[:, 1] = 1.0
    gap = torch.finfo(dtype).eps if dtype == torch.bfloat16 else 1e-9
    base[:, 2] = 1.0 + gap
    base[:, 3] = 0.0
    perturb = torch.zeros_like(base)
    if rank == 1:
        perturb[:flipped, 1] = gap
        perturb[:flipped, 2] = -gap  # the near-tied experts swap places
    return base, perturb


def layer_output(logits, indices=None):
    values = logits.gather(-1, indices) if indices is not None else None
    if values is None:
        values, indices = torch.topk(logits, 2, dim=-1, sorted=False)
    return torch.softmax(values, -1) * values, indices


def worker(rank, init_file, flipped, dtype, queue):
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method=f"file://{init_file}", rank=rank, world_size=2)
    try:
        base, perturb = scores(rank, flipped, dtype)
        hidden = base.clone().requires_grad_()
        routes, statistics = [], {}

        def layer(x):
            output, indices = layer_output(x + perturb)
            routes.append(indices.detach().clone())
            return output

        output = reentrant_routing_checkpoint(layer, hidden, tp_group=dist.group.WORLD,
                                              statistics=statistics)
        output.sum().backward()
        leader = routes[0].clone()
        dist.broadcast(leader, src=0)
        reference = base.clone().requires_grad_()
        layer_output(reference + perturb, leader)[0].sum().backward()
        queue.put((rank, {
            "forward_equals_replay": torch.equal(routes[0], routes[1]),
            "routes_equal_leader": torch.equal(routes[0], leader),
            "gradient_matches_leader_routes": torch.allclose(hidden.grad, reference.grad),
            "statistics": statistics,
        }))
    except RuntimeError as error:
        queue.put((rank, {"error": str(error)}))
    finally:
        dist.destroy_process_group()


def run(flipped, dtype=torch.float64):
    context = multiprocessing.get_context("fork")
    queue = context.SimpleQueue()
    with tempfile.TemporaryDirectory() as directory:
        init_file = Path(directory) / "store"
        processes = [context.Process(target=worker, args=(rank, init_file, flipped, dtype, queue))
                     for rank in range(2)]
        for process in processes:
            process.start()
        for process in processes:
            process.join(120)
            assert process.exitcode == 0
        return dict(queue.get() for _ in processes)


def test_rank_zero_routes_are_adopted_with_exact_local_gradients():
    results = run(flipped=1)
    for rank in (0, 1):
        assert results[rank]["routes_equal_leader"]
        assert results[rank]["forward_equals_replay"]
        assert results[rank]["gradient_matches_leader_routes"]
        assert results[rank]["statistics"]["tp_route_adopted_tokens"] == 1
        assert results[rank]["statistics"]["tp_route_adoptions"] == 1


def test_agreeing_ranks_record_no_adoption():
    results = run(flipped=0)
    for rank in (0, 1):
        assert results[rank]["routes_equal_leader"]
        assert "tp_route_adoptions" not in results[rank]["statistics"]


def test_widespread_bfloat16_near_ties_adopt_leader_routes():
    results = run(flipped=53, dtype=torch.bfloat16)
    for result in results.values():
        assert result["routes_equal_leader"]
        assert result["forward_equals_replay"]
        assert result["gradient_matches_leader_routes"]
        assert result["statistics"]["tp_route_adopted_tokens"] == 53


@pytest.mark.parametrize("flipped", [3, 50])
def test_wide_disagreement_still_fails_closed(flipped):
    # The float64 swaps exceed one score step, and at most two such tokens are allowed.
    results = run(flipped=flipped)
    for rank in (0, 1):
        assert "disagree across tensor-parallel ranks" in results[rank]["error"]
