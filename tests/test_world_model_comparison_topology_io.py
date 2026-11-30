"""Grouped ZeRO IO contracts and exact logical batches for hybrid training."""

from contextlib import nullcontext
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import (
    ROOT, deepspeed_config, export_weights, gathered, initialize_tiny_weights, load_matrix,
    load_streamed_weights, local_update_samples, select_arm,
)


class ReceiptTokenizer:
    def save_pretrained(self, directory):
        (Path(directory) / "tokenizer_config.json").write_text('{"diagnostic_only":true}\n')


def check_core_roundtrip(reference, candidate, parallel, directory):
    """Run inside the actual TP2/DP2 numerical-parity test on every rank.

    The test uses ordinary CPU parameters, so ZeRO's gather context is separately
    covered below and by trainer qualification. The TP export collectives, DP
    leader reads, persistent-buffer broadcasts, native shapes/config, and files
    here are real. No original model weights or sealed data are read.
    """
    from safetensors.torch import load_file

    directory = Path(directory)
    candidate._comparison_original_config = reference.config
    before = {name: value.detach().cpu().clone() for name, value in candidate.state_dict().items()}
    adapter = hasattr(candidate, "peft_config")
    export_weights(candidate, ReceiptTokenizer(), directory, parallel.global_rank,
                   {"tiny_model": True, "diagnostic_only": True}, parallel=parallel,
                   shard_bytes=1_000_000)
    if parallel.global_rank == 0:
        receipt = json.loads((directory / "comparison_export.json").read_text())
        assert all(file_sha256(directory / name) == digest for name, digest in receipt["files"].items())
        if adapter:
            from peft import get_peft_model_state_dict
            expected = get_peft_model_state_dict(reference, save_embedding_layers=False)
            actual = load_file(directory / "adapter_model.safetensors")
            assert receipt["weight_layout"] == "peft_adapter"
        else:
            expected = reference.state_dict()
            index = json.loads((directory / "model.safetensors.index.json").read_text())
            actual = {}
            for filename in sorted(set(index["weight_map"].values())):
                actual.update(load_file(directory / filename))
            config = json.loads((directory / "config.json").read_text())
            text = config.get("text_config", config)
            assert text["intermediate_size"] == reference.config.get_text_config().intermediate_size
            assert text["intermediate_size"] != candidate.config.get_text_config().intermediate_size
            if "moe_intermediate_size" in text:
                assert text["moe_intermediate_size"] == reference.config.get_text_config().moe_intermediate_size
            assert receipt["weight_layout"] == "native_model_state_dict"
        assert set(actual) == set(expected)
        for name in expected:
            torch.testing.assert_close(actual[name], expected[name].detach().cpu(), atol=3e-7, rtol=5e-4,
                                       msg=lambda msg: f"native export {name}: {msg}")
    if not adapter:
        # Each TP slice reads on its own DP replica: rank0 for slice0, rank3
        # for slice1; ranks 1/2 use metadata-only conversion. Readers clear
        # every tensor and every rank clears its buffers, so the reload restores
        # native-export bytes only if buffers are broadcast from the reader.
        buffers = {name for name, _ in candidate.named_buffers()}
        with torch.no_grad():
            for name, value in candidate.state_dict(keep_vars=True).items():
                if name in buffers or parallel.dp_rank == parallel.load_dp_rank:
                    value.zero_()
        load_streamed_weights(candidate, directory, parallel.global_rank, parallel=parallel)
        for name, value in candidate.state_dict().items():
            torch.testing.assert_close(value.detach().cpu(), before[name], atol=0, rtol=0,
                                       msg=lambda msg: f"grouped reload {name}: {msg}")
    torch.distributed.barrier()


class HybridTopologyIOTests(unittest.TestCase):
    def test_tiny_initialization_runs_on_each_dp_leader_with_identical_replicas(self):
        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Linear(4, 4, bias=False)
                self.second = torch.nn.Linear(4, 2, bias=False)
                self.calls = []
                with torch.no_grad():
                    for parameter in self.parameters():
                        parameter.fill_(float("nan"))

            def is_remote_code(self):
                return False

            def _initialize_weights(self, module, remote):
                assert not remote and not torch.is_grad_enabled()
                self.calls.append(module)
                for parameter in module.parameters(recurse=False):
                    torch.nn.init.normal_(parameter)

        factory = Mock(side_effect=lambda *args, **kwargs: nullcontext())
        initialized = []
        for global_rank, dp_rank in ((0, 0), (1, 0), (2, 1), (3, 1)):
            model = Tiny()
            torch.manual_seed(741)
            parallel = SimpleNamespace(global_rank=global_rank, dp_rank=dp_rank, dp_group=object())
            with patch("deepspeed.zero.GatheredParameters", factory):
                initialize_tiny_weights(model, parallel=parallel)
            if dp_rank == 0:
                self.assertEqual(len(model.calls), 3)
                self.assertTrue(all(torch.isfinite(parameter).all() for parameter in model.parameters()))
                initialized.append([parameter.detach().clone() for parameter in model.parameters()])
            else:
                # Real GatheredParameters broadcasts DP0's values on exit;
                # the mock isolates the initializer's leader-only callback.
                self.assertEqual(model.calls, [model])
                self.assertTrue(all(torch.isnan(parameter).all() for parameter in model.parameters()))
        self.assertEqual(factory.call_count, 8)
        for first, second in zip(*initialized, strict=True):
            self.assertTrue(torch.equal(first, second))
        with patch("transformers.integrations.deepspeed.initialize_weights_zero3") as native:
            model = Tiny()
            initialize_tiny_weights(model)
            native.assert_called_once_with(model)

    def test_topology_counts_data_replicas_once_and_keeps_pure_dp_compatible(self):
        matrix, _ = load_matrix(ROOT / "config/world_model_s0_model_comparison.json")
        matrix = deepcopy(matrix)
        matrix["shared_settings"]["global_batch_size"] = 184
        for arm in matrix["arms"]:
            arm["proposed_topology"].update(tp=8, dp=184, pp=1, zero_stage=3,
                                           micro_batch_size=1, gradient_accumulation_steps=1)
            self.assertIs(select_arm(matrix, arm["method_id"]), arm)
            config = deepspeed_config(matrix, arm, 184)
            self.assertEqual(config["train_batch_size"], 184)
            self.assertEqual(config["gradient_accumulation_steps"], 1)
            with self.assertRaisesRegex(ValueError, "divide"):
                deepspeed_config(matrix, arm, 1472)
        old = deepcopy(matrix)
        old["shared_settings"]["global_batch_size"] = 1024
        for arm in old["arms"]:
            arm["proposed_topology"].update(tp=1, dp=64, gradient_accumulation_steps=16)
            self.assertIs(select_arm(old, arm["method_id"]), arm)
            self.assertEqual(deepspeed_config(old, arm, 64)["gradient_accumulation_steps"], 16)
        for field, value in (("tp", 0), ("tp", True), ("dp", 0), ("pp", 2), ("gradient_accumulation_steps", 2)):
            broken = deepcopy(matrix)
            broken["arms"][0]["proposed_topology"][field] = value
            with self.assertRaises(ValueError):
                select_arm(broken, broken["arms"][0]["method_id"])

    def test_every_stage_tail_has_the_exact_real_example_gradient(self):
        for real in (8, 76, 80, 184):
            order = list(range(184 + real))
            expected = torch.tensor(.17, dtype=torch.float64, requires_grad=True)
            objective = torch.stack([(expected * (index + 1) - 2).square() for index in order[184:]]).mean()
            objective.backward()
            actual = torch.tensor(.17, dtype=torch.float64, requires_grad=True)
            true_indices, dummy_count = [], 0
            for dp_rank in range(184):
                samples = list(local_update_samples(order, 1, 184, dp_rank, 184))
                self.assertEqual(len(samples), 1)
                for index, weight in samples:
                    if weight:
                        true_indices.append(index)
                    else:
                        dummy_count += 1
                    ((actual * (index + 1) - 2).square() * weight / 184).backward()
            self.assertEqual(true_indices, order[184:])
            self.assertEqual(dummy_count, 184 - real)
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-10, rtol=1e-12)

    def test_grouped_zero_gather_uses_local_leader_and_rejects_wrong_group(self):
        group = object()
        parameter = torch.nn.Parameter(torch.ones(3))
        parameter.ds_id, parameter.ds_process_group = 4, group
        factory = Mock(return_value=nullcontext())
        fake = SimpleNamespace(zero=SimpleNamespace(GatheredParameters=factory))
        with patch.dict("sys.modules", {"deepspeed": fake}):
            with gathered(parameter, parallel=SimpleNamespace(dp_group=group)):
                pass
            factory.assert_called_once_with([parameter], modifier_rank=0)
            with self.assertRaisesRegex(ValueError, "wrong data-parallel group"):
                gathered(parameter, parallel=SimpleNamespace(dp_group=object()))


if __name__ == "__main__":
    unittest.main()
