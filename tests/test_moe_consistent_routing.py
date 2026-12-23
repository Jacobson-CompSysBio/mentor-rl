"""Native router math, TP gradient multiplicity, repeated updates, and corruption.

CPU tests use TP2/DP2. The same worker can run under srun with --distributed
on ROCm; --tp-size selects the production TP8 layout.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
import torch.distributed as dist

from scripts.moe_consistent_routing import install_consistent_routing, consistent_routing_checkpoint
from scripts.tp_ep_autograd import copy_to_expert_parallel_region
from scripts.world_model_comparison_parallel import create_parallel_topology


def native_router(kind, dtype, device):
    from transformers import AutoConfig, GptOssConfig
    from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter
    from transformers.models.inkling.modeling_inkling import InklingTopkRouter
    if kind == "gpt_oss":
        router = GptOssTopKRouter(GptOssConfig(hidden_size=16, num_local_experts=4, num_experts_per_tok=2))
    else:
        config = AutoConfig.from_pretrained(Path(__file__).resolve().parents[1] / "../models/Inkling-BF16", local_files_only=True)
        config = config.get_text_config()
        config.hidden_size, config.n_routed_experts, config.n_shared_experts = 16, 4, 1
        config.num_experts_per_tok = 2
        router = InklingTopkRouter(config)
    with torch.no_grad():
        for name, parameter in router.named_parameters():
            parameter.uniform_(-.2, .2)
            if name == "global_scale":
                parameter.fill_(1.1)
    return router.to(device=device, dtype=dtype)


def _worker(rank, world, rendezvous, dtype, output=None, device_kind="cpu", tp=2):
    torch.set_num_threads(1)
    if device_kind == "cuda":
        local = int(os.environ.get("SLURM_LOCALID", "0"))
        local = 0 if torch.cuda.device_count() == 1 else local
        torch.cuda.set_device(local)
        device, backend = torch.device("cuda", local), "nccl"
    else:
        device, backend = torch.device("cpu"), "gloo"
    dist.init_process_group(backend, init_method=f"file://{rendezvous}" if rendezvous else "env://", rank=rank, world_size=world)
    try:
        parallel = create_parallel_topology(tp)
        tolerance = {"rtol": .02, "atol": .0005} if device_kind == "cuda" else {"rtol": 0, "atol": 0}
        cases = []
        for kind in ("gpt_oss", "inkling"):
            torch.manual_seed(7301)
            model = torch.nn.Module()
            model.router = native_router(kind, dtype, device)
            reference = copy.deepcopy(model.router)
            statistics = {}
            install_consistent_routing(model, tp_group=parallel.tp_group, statistics=statistics)
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=0)
            reference_optimizer = torch.optim.AdamW(reference.parameters(), lr=.001, weight_decay=0)
            for step in range(20):
                optimizer.zero_grad(set_to_none=True)
                reference_optimizer.zero_grad(set_to_none=True)
                hidden = (torch.randn(1, 13, 16, device=device).to(dtype) * .3).requires_grad_()
                expected_hidden = hidden.detach().clone().requires_grad_()
                coeff = parallel.tp_rank + 1
                full_coeff = tp * (tp + 1) // 2

                def routed(x):
                    values = model.router(x)
                    assert values[1].dtype == torch.float32
                    loss = copy_to_expert_parallel_region(values[1], parallel.tp_group).square().sum() * coeff
                    if kind == "inkling":
                        loss = loss + copy_to_expert_parallel_region(values[3], parallel.tp_group).square().sum() * coeff
                    return loss

                actual_loss = consistent_routing_checkpoint(routed, hidden, statistics=statistics)
                actual_loss.backward()
                expected_values = torch.func.functional_call(reference,
                    {name: value.float() for name, value in reference.named_parameters()}, (expected_hidden.float(),))
                expected_loss = expected_values[1].square().sum() * full_coeff
                if kind == "inkling":
                    expected_loss = expected_loss + expected_values[3].square().sum() * full_coeff
                expected_loss.backward()
                reduced_loss = actual_loss.detach().clone()
                dist.all_reduce(reduced_loss, group=parallel.tp_group)
                torch.testing.assert_close(reduced_loss, expected_loss,
                    **(tolerance if device_kind == "cuda" else {"rtol": 2e-6, "atol": 2e-6}))
                torch.testing.assert_close(hidden.grad, expected_hidden.grad, **tolerance)
                for (name, actual), (_, expected) in zip(model.router.named_parameters(), reference.named_parameters(), strict=True):
                    assert (actual.grad is None) == (expected.grad is None), name
                    if actual.grad is not None:
                        torch.testing.assert_close(actual.grad, expected.grad, **tolerance, msg=name)
                        dist.all_reduce(actual.grad, group=parallel.dp_group)
                        actual.grad.div_(parallel.dp_size)
                        dist.all_reduce(expected.grad, group=parallel.dp_group)
                        expected.grad.div_(parallel.dp_size)
                optimizer.step()
                reference_optimizer.step()
                for actual, expected in zip(model.router.parameters(), reference.parameters(), strict=True):
                    torch.testing.assert_close(actual, expected, **tolerance)
            assert statistics["forwards"] == statistics["replays"] == 20
            assert statistics["router_replays"] == 20
            assert statistics["integrity_checks"] == 40
            # Permit one BF16 rounding step in an activation, and force all
            # replicas to return exactly the leader's complete routing result.
            hidden = torch.ones((1, 13, 16), device=device, dtype=dtype)
            if parallel.tp_rank == 1:
                hidden[0, 0, 0] = torch.nextafter(hidden[0, 0, 0], torch.full((), float("inf"), device=device, dtype=dtype))
            with torch.no_grad():
                actual = model.router(hidden)
                for tensor in actual:
                    leader = tensor.clone()
                    dist.broadcast(leader, src=parallel.dp_rank * tp, group=parallel.tp_group)
                    torch.testing.assert_close(tensor, leader, rtol=0, atol=0)
            for corruption in ("parameter", "input", "nonfinite"):
                hidden = torch.ones((1, 13, 16), device=device, dtype=dtype)
                original = model.router.weight.detach().clone()
                if parallel.tp_rank == 1:
                    if corruption == "parameter":
                        with torch.no_grad(): model.router.weight.add_(.1)
                    elif corruption == "input": hidden.mul_(3)
                    else: hidden[0, 0, 0] = float("nan")
                try:
                    model.router(hidden)
                    raise AssertionError("Corrupt replica was accepted: " + corruption)
                except RuntimeError as error:
                    assert "replica integrity failed" in str(error)
                finally:
                    with torch.no_grad(): model.router.weight.copy_(original)
            cases.append({"model": kind, "dtype": str(dtype), "updates": 20, "statistics": statistics})
        dist.barrier()
        if rank == 0 and output:
            sources = ["scripts/moe_consistent_routing.py", "tests/test_moe_consistent_routing.py"]
            Path(output).write_text(json.dumps({"passed": True, "tp": tp, "dp": world // tp,
                "device": device_kind, "cases": cases,
                "code_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in sources}}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_router_replay_gradients_optimizer_and_replica_integrity(dtype):
    with tempfile.TemporaryDirectory() as directory:
        torch.multiprocessing.spawn(_worker, args=(4, str(Path(directory) / "store"), dtype), nprocs=4, join=True)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tp-size", type=int, default=8)
    args = parser.parse_args()
    _worker(int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"]), None,
            torch.bfloat16, args.output, "cuda", args.tp_size)
