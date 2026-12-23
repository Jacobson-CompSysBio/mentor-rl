"""Distributed training parity for native GPT/Inkling intermediate TP."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import torch
from transformers import AutoConfig

from scripts.world_model_comparison_parallel import (
    ParallelTopology, create_parallel_topology, gather_parameter, install_training_tp,
    local_model_config, native_parameter_shape, parameter_kind, shard_parameter,
    shard_training_tensor,
)
from scripts.world_model_s0_zero3 import configure_fine_tuning, enable_activation_checkpointing, model_loader, tiny_config


def _config(model_name):
    matrix = json.loads((REPO / "config/world_model_s0_model_comparison.json").read_text())
    path = REPO / matrix["models"][model_name]["path"]
    return tiny_config(AutoConfig.from_pretrained(path, local_files_only=True), vocab_size=64), matrix


def _worker(rank, world_size, rendezvous, output, device_kind="cpu", policy="reentrant_with_routing_replay_v2"):
    import torch.distributed as dist

    torch.set_num_threads(1)
    if device_kind == "cpu":
        device, dtype, backend = torch.device("cpu"), torch.float32, "gloo"
    else:
        local = 0 if torch.cuda.device_count() == 1 else int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", 0)))
        torch.cuda.set_device(local)
        device, dtype, backend = torch.device("cuda", local), torch.float32, "nccl"
    dist.init_process_group(backend, init_method=f"file://{rendezvous}" if rendezvous else "env://",
                            rank=rank, world_size=world_size)
    results = []
    try:
        parallel = create_parallel_topology(2)
        assert parallel.tp_rank == rank % 2 and parallel.dp_rank == rank // 2
        assert parallel.get_data_parallel_group_ranks() == list(range(rank % 2, world_size, 2))
        assert parallel.get_model_parallel_rank() == rank % 2
        assert parallel.get_tensor_model_parallel_src_rank() == rank // 2 * 2
        assert parallel.load_dp_rank == rank % 2 and parallel.load_source_rank == 3 * (rank % 2)
        for model_name in ("gpt_oss_120b", "inkling"):
            config, matrix = _config(model_name)
            for mode in ("full", "lora"):
                arm = next(item for item in matrix["arms"] if item["model"] == model_name and item["mode"] == mode)
                torch.manual_seed(729)
                reference = model_loader(config).from_config(copy.deepcopy(config), dtype=dtype,
                    attn_implementation="eager", experts_implementation="eager")
                reference = configure_fine_tuning(reference, arm).to(device).eval()
                with torch.no_grad():
                    for name, value in reference.named_parameters():
                        if name.endswith("down_proj_bias"):
                            value.copy_(torch.linspace(-0.05, 0.09, value.numel(), device=device).view_as(value))
                        if "lora_B" in name:
                            torch.nn.init.normal_(value, std=0.02)
                local_config = local_model_config(config, parallel.tp_size)
                candidate = model_loader(local_config).from_config(local_config, dtype=dtype,
                    attn_implementation="eager", experts_implementation="eager")
                candidate = configure_fine_tuning(candidate, arm).to(device).eval()
                expected_parameters = dict(reference.named_parameters())
                with torch.no_grad():
                    for name, value in candidate.named_parameters():
                        assert native_parameter_shape(candidate, name, parallel) == tuple(expected_parameters[name].shape)
                        value.copy_(shard_parameter(candidate, name, expected_parameters[name], parallel))
                    expected_buffers = dict(reference.named_buffers())
                    for name, value in candidate.named_buffers():
                        value.copy_(expected_buffers[name])
                install_training_tp(candidate, parallel)
                if mode == "full" or policy == "reentrant_with_consistent_routing_v3":
                    # Both models replay routes; Inkling's offload wraps the replay.
                    candidate.train()
                    enable_activation_checkpointing(candidate, policy=policy,
                                                    tp_group=parallel.tp_group)
                with unittest.TestCase().assertRaises(ValueError):
                    install_training_tp(candidate, parallel)
                torch.manual_seed(1019)
                whole_input = torch.randn(parallel.dp_size, 7, config.get_text_config().hidden_size,
                                          device=device, dtype=dtype) * 0.07
                reference_input = whole_input.clone().requires_grad_()
                candidate_input = whole_input[parallel.dp_rank:parallel.dp_rank + 1].clone().requires_grad_()
                expected = reference(inputs_embeds=reference_input, use_cache=False).logits
                actual = candidate(inputs_embeds=candidate_input, use_cache=False).logits
                expected_local = expected[parallel.dp_rank:parallel.dp_rank + 1]
                torch.testing.assert_close(actual, expected_local, atol=2e-6, rtol=2e-5)
                target = torch.linspace(-0.3, 0.2, expected.numel(), device=device).view_as(expected)
                reference_loss = (expected - target).square().mean()
                candidate_loss = (actual - target[parallel.dp_rank:parallel.dp_rank + 1]).square().mean()
                reference_loss.backward()
                candidate_loss.backward()
                torch.testing.assert_close(candidate_input.grad / parallel.dp_size,
                    reference_input.grad[parallel.dp_rank:parallel.dp_rank + 1], atol=2e-7, rtol=2e-4)
                # The real engine averages these gradients over this DP group,
                # never over the world (which contains duplicated TP losses).
                for parameter in candidate.parameters():
                    if parameter.grad is not None:
                        dist.all_reduce(parameter.grad, group=parallel.dp_group)
                        parameter.grad.div_(parallel.dp_size)
                max_gradient_error = 0.0
                for name, parameter in candidate.named_parameters():
                    source = expected_parameters[name]
                    nonowner = getattr(parameter, "_comparison_tp_owner", None) == 0 and parallel.tp_rank != 0
                    if nonowner or source.grad is None:
                        assert parameter.grad is None, name
                    else:
                        expected_gradient = shard_parameter(candidate, name, source.grad, parallel)
                        torch.testing.assert_close(parameter.grad, expected_gradient, atol=2e-7, rtol=3e-4,
                                                   msg=lambda msg: f"{model_name}/{mode}/{name}: {msg}")
                        max_gradient_error = max(max_gradient_error, float((parameter.grad - expected_gradient).abs().max()))
                local_squared = torch.zeros((), device=device, dtype=torch.float64)
                for parameter in candidate.parameters():
                    if parameter.grad is not None and (parameter.model_parallel or parallel.tp_rank == 0):
                        local_squared += parameter.grad.double().square().sum()
                dist.all_reduce(local_squared, group=parallel.tp_group)
                norm = local_squared.sqrt()
                expected_norm = torch.stack([p.grad.double().square().sum() for p in reference.parameters()
                                             if p.grad is not None]).sum().sqrt()
                torch.testing.assert_close(norm, expected_norm, atol=2e-7, rtol=2e-5)
                clipping = float(expected_norm) / 2
                torch.nn.utils.clip_grad_norm_(reference.parameters(), clipping)
                coefficient = min(1.0, clipping / (float(norm) + 1e-6))
                for parameter in candidate.parameters():
                    if parameter.grad is not None:
                        parameter.grad.mul_(coefficient)
                expected_optimizer = torch.optim.AdamW([p for p in reference.parameters() if p.requires_grad],
                                                       lr=arm["learning_rate"], eps=1e-8, weight_decay=0, foreach=False)
                optimizer = torch.optim.AdamW([p for p in candidate.parameters() if p.requires_grad],
                                              lr=arm["learning_rate"], eps=1e-8, weight_decay=0, foreach=False)
                expected_optimizer.step()
                optimizer.step()
                for name, parameter in candidate.named_parameters():
                    wanted = shard_parameter(candidate, name, expected_parameters[name], parallel)
                    torch.testing.assert_close(parameter, wanted, atol=3e-7, rtol=3e-5,
                                               msg=lambda msg: f"updated {model_name}/{mode}/{name}: {msg}")
                    # Only DP replica zero participates in native export.
                    if parallel.dp_rank == 0:
                        full = gather_parameter(candidate, name, parameter, parallel)
                        if parallel.tp_rank == 0:
                            torch.testing.assert_close(full, expected_parameters[name].detach().cpu(), atol=3e-7, rtol=3e-5)
                        else:
                            assert full is None
                # Reuse these four workers for the real core export/load path.
                # Its test module lives alongside this script, including when
                # this file is invoked directly by the Slurm qualification.
                if str(Path(__file__).parent) not in sys.path:
                    sys.path.insert(0, str(Path(__file__).parent))
                from test_world_model_comparison_topology_io import check_core_roundtrip
                check_core_roundtrip(reference, candidate, parallel,
                                     Path(output).parent / f"io-{model_name}-{mode}")
                results.append({"model": model_name, "mode": mode, "tp_size": parallel.tp_size,
                                "dp_size": parallel.dp_size, "gradient_norm": float(norm),
                                "max_gradient_error": max_gradient_error, "passed": True})
                dist.barrier()
                del reference, candidate, expected_optimizer, optimizer
        if rank == 0:
            Path(output).write_text(json.dumps({"passed": True, "cases": results}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


class ParallelTrainingTests(unittest.TestCase):
    def test_native_config_and_metadata_shapes(self):
        for model_name in ("gpt_oss_120b", "inkling"):
            config, _ = _config(model_name)
            before = config.to_dict()
            local = local_model_config(config, 2)
            self.assertEqual(config.to_dict(), before)
            self.assertEqual(local.get_text_config().intermediate_size * 2,
                             config.get_text_config().intermediate_size)
            if model_name == "inkling":
                self.assertEqual(local.get_text_config().moe_intermediate_size * 2,
                                 config.get_text_config().moe_intermediate_size)
            with self.assertRaises(ValueError):
                local_model_config(config, 3)
        parallel = ParallelTopology(1, 2, 2, 1, 1, 0, None, None, None)
        tensor = torch.empty(4, 64, 256, device="meta")
        self.assertEqual(shard_training_tensor("GptOssExperts", "gate_up_proj", tensor, parallel).shape,
                         (4, 64, 128))
        packed = torch.empty(4, 64, 64, device="meta")
        self.assertEqual(shard_training_tensor("InklingExperts", "gate_up_proj", packed, parallel).shape,
                         (4, 32, 64))
        module = torch.nn.Module()
        module.child = torch.nn.Module()
        module.child.register_buffer("persistent", torch.ones(3))
        self.assertEqual(native_parameter_shape(module, "child.persistent", parallel), (3,))

    def test_two_tp_by_two_dp_reference_gradients_optimizer_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "parity.json"
            torch.multiprocessing.spawn(_worker, args=(4, str(Path(directory) / "rendezvous"), str(output)),
                                        nprocs=4, join=True)
            report = json.loads(output.read_text())
            self.assertTrue(report["passed"])
            self.assertEqual(len(report["cases"]), 4)

    def test_canonical_router_full_model_gradients_optimizer_and_export(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "parity.json"
            torch.multiprocessing.spawn(_worker, args=(4, str(Path(directory) / "rendezvous"), str(output),
                "cpu", "reentrant_with_consistent_routing_v3"), nprocs=4, join=True)
            self.assertTrue(json.loads(output.read_text())["passed"])


if __name__ == "__main__":
    if "--distributed-output" in sys.argv:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--distributed-output", type=Path, required=True)
        parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
        args = parser.parse_args()
        args.distributed_output.parent.mkdir(parents=True, exist_ok=True)
        rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", 0)))
        world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", 1)))
        _worker(rank, world, None, str(args.distributed_output), args.device)
    else:
        unittest.main()
