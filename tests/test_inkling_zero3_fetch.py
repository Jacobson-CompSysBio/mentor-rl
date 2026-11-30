"""Padding correctness tests and a real distributed ROCm ZeRO-3 regression."""

from __future__ import annotations

import argparse
from datetime import timedelta
import json
import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if "--gpu-padding-probe-dir" in sys.argv:
    from scripts.world_model_comparison_runtime import configure_miopen_environment
    configure_miopen_environment()

import torch

from scripts.inkling_zero3_fetch import install_fetch_padding_guard


def fake_parameter(numel, shard_values, group="test-group"):
    parameter = torch.nn.Parameter(torch.empty(0))
    parameter.ds_numel = numel
    parameter.ds_tensor = torch.tensor(shard_values, dtype=torch.bfloat16)
    parameter.ds_tensor.ds_numel = len(shard_values)
    parameter.ds_process_group = group
    parameter.ds_secondary_tensor = None
    parameter.all_gather_coalesced = lambda parameters, *args, **kwargs: (parameters, args, kwargs)
    return parameter


class FetchPaddingTests(unittest.TestCase):
    def test_mixed_full_partial_and_empty_shards_preserve_real_values_every_fetch(self):
        scalar = fake_parameter(1, [333])
        partial = fake_parameter(7, [8, 333])
        full = fake_parameter(8, [9, 10])
        parameters = [scalar, partial, full]
        model = SimpleNamespace(parameters=lambda: iter(parameters))
        self.assertEqual(install_fetch_padding_guard(model), 3)
        self.assertEqual(install_fetch_padding_guard(model), 0)
        with patch("scripts.inkling_zero3_fetch.dist.get_rank", return_value=3) as rank:
            for poison in (333, -117):
                scalar.ds_tensor.fill_(poison)
                partial.ds_tensor[1] = poison
                observed, args, kwargs = partial.all_gather_coalesced(iter(parameters), True, quantize=False)
                self.assertEqual(observed, parameters)
                self.assertEqual(args, (True,))
                self.assertEqual(kwargs, {"quantize": False})
                self.assertEqual(scalar.ds_tensor.tolist(), [0])
                self.assertEqual(partial.ds_tensor.tolist(), [8, 0])
                self.assertEqual(full.ds_tensor.tolist(), [9, 10])
            rank.assert_called_with("test-group")

    def test_each_wrapper_keeps_its_own_original_callable(self):
        first, second = fake_parameter(2, [1, 2]), fake_parameter(2, [3, 4])
        first.all_gather_coalesced = lambda parameters: "first"
        second.all_gather_coalesced = lambda parameters: "second"
        install_fetch_padding_guard(SimpleNamespace(parameters=lambda: [first, second]))
        with patch("scripts.inkling_zero3_fetch.dist.get_rank", return_value=0):
            self.assertEqual(first.all_gather_coalesced([first]), "first")
            self.assertEqual(second.all_gather_coalesced([second]), "second")
        self.assertEqual(first.ds_tensor.tolist(), [1, 2])
        self.assertEqual(second.ds_tensor.tolist(), [3, 4])

    def test_rejects_uninitialized_quantized_secondary_and_nonresident_partitions(self):
        with self.assertRaisesRegex(ValueError, "after ZeRO-3"):
            install_fetch_padding_guard(torch.nn.Linear(2, 2))
        for variant in ("secondary", "quantized", "nonresident"):
            with self.subTest(variant=variant):
                parameter = fake_parameter(3, [1, 2])
                if variant == "secondary":
                    parameter.ds_secondary_tensor = torch.ones(1)
                elif variant == "quantized":
                    parameter.ds_tensor.ds_quant_scale = torch.ones(1)
                else:
                    parameter.ds_tensor.ds_numel = 4
                install_fetch_padding_guard(SimpleNamespace(parameters=lambda: [parameter]))
                with patch("scripts.inkling_zero3_fetch.dist.get_rank", return_value=0), self.assertRaises(ValueError):
                    parameter.all_gather_coalesced([parameter])

    def test_rejects_explicit_quantized_fetch_flags(self):
        parameter = fake_parameter(2, [1, 2])
        install_fetch_padding_guard(SimpleNamespace(parameters=lambda: [parameter]))
        with patch("scripts.inkling_zero3_fetch.dist.get_rank", return_value=0):
            with self.assertRaises(ValueError):
                parameter.all_gather_coalesced([parameter], quantize=True)
            with self.assertRaises(ValueError):
                parameter.all_gather_coalesced([parameter], False, True)


def gpu_probe(directory):
    import deepspeed
    from deepspeed.utils import set_z3_leaf_modules
    from scripts.qualify_inkling_zero3_memory import local_master_samples, source_sha256, write_json
    from scripts.world_model_s0_zero3 import deepspeed_config, load_matrix

    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    if world < 2 or not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("The padding regression requires at least two ROCm GPU ranks")
    local = 0 if torch.cuda.device_count() == 1 else local
    torch.cuda.set_device(local)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    deepspeed.init_distributed(dist_backend="nccl", auto_mpi_discovery=False,
                              timeout=timedelta(minutes=15))
    directory.mkdir(parents=True, exist_ok=True)
    prior = [bool(list(directory.iterdir())) if rank == 0 else None]
    torch.distributed.broadcast_object_list(prior, src=0)
    if prior[0]:
        raise ValueError("Use a fresh padding-probe output directory")
    matrix, _ = load_matrix(ROOT / "config/world_model_s0_model_comparison.json")
    arm = next(a for a in matrix["arms"] if a["model"] == "inkling" and a["mode"] == "full")
    config = deepspeed_config(matrix, arm, world, smoke=True)
    config.update(train_batch_size=world, gradient_accumulation_steps=1)
    if not config["zero_optimization"].get("stage3_use_all_reduce_for_fetch_params"):
        raise RuntimeError("The regression requires native coalesced all-reduce fetching")

    class ProbeLeaf(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scalar = torch.nn.Parameter(torch.tensor([1.0], dtype=torch.bfloat16))
            self.vector = torch.nn.Parameter(torch.arange(2, world + 5, dtype=torch.bfloat16))
            self.tail = torch.nn.Parameter(torch.arange(3, 2 * world + 4, dtype=torch.bfloat16))

        def forward(self, value):
            return value * self.scalar + self.vector.mean() + self.tail.mean()

    with deepspeed.zero.Init(config_dict_or_path=config, dtype=torch.bfloat16):
        model = torch.nn.Sequential(ProbeLeaf())
    set_z3_leaf_modules(model, ["ProbeLeaf"], raise_if_not_found=True)
    engine, _, _, _ = deepspeed.initialize(model=model, model_parameters=model.parameters(),
                                          config=config, dist_init_required=False)
    parameters = list(model[0].parameters())
    canonical = [torch.tensor([1.0], dtype=torch.bfloat16),
                 torch.arange(2, world + 5, dtype=torch.bfloat16),
                 torch.arange(3, 2 * world + 4, dtype=torch.bfloat16)]
    report = {"schema_version": "inkling-zero3-padding-qualification-v1", "rank": rank,
              "world_size": world, "parameter_numel": [p.ds_numel for p in parameters],
              "config": config, "passed": False, "guarded_cycles": [],
              "source_sha256": {name: source_sha256(ROOT / name) for name in (
                  "scripts/inkling_zero3_fetch.py", "tests/test_inkling_zero3_fetch.py",
                  "scripts/world_model_s0_zero3.py")}}

    def poison_padding(value):
        for parameter in parameters:
            shard = parameter.ds_tensor
            valid = max(0, min(shard.numel(), parameter.ds_numel - rank * shard.ds_numel))
            shard[valid:].fill_(value)

    def fetch(expected):
        parameters[0].all_gather_coalesced(parameters, safe_mode=True).wait()
        exact = all(torch.equal(parameter.detach().cpu(), truth)
                    for parameter, truth in zip(parameters, expected, strict=True))
        same_storage = len({p.untyped_storage().data_ptr() for p in parameters}) == 1
        parameters[0].partition(parameters)
        return exact, same_storage

    try:
        # Prove that poisoned padding actually reaches the neighboring tensor
        # in this installed DeepSpeed branch before testing the guard.
        poison_padding(1024)
        exact, shared = fetch(canonical)
        if exact or not shared:
            raise RuntimeError("The unguarded control did not reproduce overlapping-padding corruption")
        report["unguarded_corruption_reproduced"] = True
        report["wrapped_parameters"] = install_fetch_padding_guard(model)
        if install_fetch_padding_guard(model) != 0:
            raise RuntimeError("Guard installation is not idempotent")
        for cycle, poison in enumerate((1024, -512, 2048)):
            poison_padding(poison)
            exact, shared = fetch(canonical)
            if not exact or not shared:
                raise RuntimeError(f"Guarded fetch failed on cycle {cycle}")
            report["guarded_cycles"].append({"cycle": cycle, "exact": exact, "shared_storage": shared})
        before = local_master_samples(engine)
        poison_padding(4096)
        value = torch.tensor([0.125 + rank / world], device="cuda", dtype=torch.bfloat16, requires_grad=True)
        engine.train()
        loss = engine(value).float().square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite tiny optimizer loss")
        engine.backward(loss)
        engine.step()
        norm = float(engine.get_global_grad_norm())
        if not math.isfinite(norm) or norm <= 0 or engine.global_steps != 1:
            raise RuntimeError("CPUAdam did not complete a finite update")
        after = local_master_samples(engine)
        changed = False
        for name, parameter in model.named_parameters():
            valid = max(0, min(parameter.ds_tensor.numel(),
                               parameter.ds_numel - rank * parameter.ds_tensor.ds_numel))
            # Scalar shards on non-owner ranks contain only padding; changing
            # or NaN padding is not evidence of a real optimizer update.
            changed |= valid > 0 and not torch.equal(before[name][:valid], after[name][:valid])
        changes = [None] * world
        torch.distributed.all_gather_object(changes, changed)
        if not any(changes):
            raise RuntimeError("No real CPU master value changed")
        # Reconstruct the updated reference independently from CPU-owned shards,
        # trimming padding, before poisoning them again for the coalesced fetch.
        local_values = [p.ds_tensor.detach().cpu().tolist() for p in parameters]
        shards = [None] * world
        torch.distributed.all_gather_object(shards, local_values)
        updated = [torch.tensor([item for owner in shards for item in owner[index]][:p.ds_numel],
                                dtype=torch.bfloat16) for index, p in enumerate(parameters)]
        poison_padding(-4096)
        exact, shared = fetch(updated)
        if not exact or not shared:
            raise RuntimeError("Padding corrupted the post-optimizer fetch")
        report.update(passed=True, post_optimizer_exact=exact, post_optimizer_shared_storage=shared,
                      optimizer_updates=int(engine.global_steps), gradient_norm=norm,
                      any_rank_master_changed=any(changes))
        write_json(directory / f"rank-{rank:04d}.json", report)
        reports = [None] * world
        torch.distributed.all_gather_object(reports, report)
        if rank == 0:
            write_json(directory / "report.json", {"passed": all(item["passed"] for item in reports),
                                                  "world_size": world, "ranks": reports})
            print(json.dumps({"passed": True, "report": str(directory / "report.json")}), flush=True)
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        write_json(directory / f"rank-{rank:04d}.json", report)
        raise
    finally:
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    if "--gpu-padding-probe-dir" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--gpu-padding-probe-dir", type=Path, required=True)
        gpu_probe(parser.parse_args().gpu_padding_probe_dir)
    else:
        unittest.main()
