"""Native gradient parity and optional real-width 8K Inkling attention probe."""
from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import weakref

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if "--gpu-attention-probe-dir" in sys.argv or "--gpu-attention-parity-dir" in sys.argv:
    from scripts.world_model_comparison_runtime import configure_training_environment
    configure_training_environment("inkling")

import torch
from transformers import AutoConfig

from scripts.inkling_training_memory import (
    ATTENTION_INTERFACE, InklingActivationOffload, bounded_eager_attention,
    install_inkling_activation_offload, install_inkling_bounded_attention,
)
from scripts.world_model_s0_zero3 import configure_fine_tuning, enable_activation_checkpointing, model_loader, tiny_config


def inkling_config():
    matrix = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())
    return AutoConfig.from_pretrained(ROOT / matrix["models"]["inkling"]["path"], local_files_only=True)


class InklingMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_integer_expanded_views_and_cpu_saves_preserve_storage(self):
        policy = InklingActivationOffload()
        base = torch.arange(7)
        index = base.view(1, 7).expand(64, 7)
        packed = policy.pack(index)
        self.assertIs(packed, index)
        self.assertIs(policy.unpack(packed), index)
        self.assertEqual(packed.stride(), (0, 1))
        self.assertEqual(packed.untyped_storage().nbytes(), base.untyped_storage().nbytes())
        floating = torch.randn(7)
        self.assertIs(policy.pack(floating), floating)
        self.assertEqual(policy.snapshot()["offloaded_bytes"], 0)

    def test_chunked_native_attention_outputs_gradients_and_dropout_match(self):
        from transformers.models.inkling.modeling_inkling import eager_attention_forward
        for dtype in (torch.float32, torch.bfloat16):
            for dropout in (0.0, 0.25):
                with self.subTest(dtype=dtype, dropout=dropout):
                    torch.manual_seed(888)
                    values = [torch.randn(2, heads, 11, width, dtype=dtype) for heads, width in
                              [(4, 8), (2, 8), (2, 8), (4, 11)]]
                    mask = torch.triu(torch.full((1, 1, 11, 11), torch.finfo(dtype).min, dtype=dtype), 1)
                    module = SimpleNamespace(num_key_value_groups=2, training=True,
                                             _inkling_softmax_max_elements=33)
                    results = []
                    for function in (eager_attention_forward, bounded_eager_attention):
                        query, key, value, bias = [x.clone().requires_grad_() for x in values]
                        torch.manual_seed(123)
                        output, weights = function(module, query, key, value, mask, scaling=0.125,
                                                   dropout=dropout, position_bias=bias)
                        output.float().square().mean().backward()
                        results.append((output, weights, [x.grad for x in (query, key, value, bias)]))
                    for left, right in zip(results[0][:2], results[1][:2]):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    for left, right in zip(results[0][2], results[1][2]):
                        torch.testing.assert_close(left, right, rtol=0, atol=0)
                    with torch.no_grad():
                        torch.manual_seed(123)
                        inference_output, inference_weights = bounded_eager_attention(
                            module, *values[:3], mask, scaling=0.125, dropout=dropout, position_bias=values[3])
                    torch.testing.assert_close(inference_output, results[0][0], rtol=0, atol=0)
                    torch.testing.assert_close(inference_weights, results[0][1], rtol=0, atol=0)

    def test_bounded_only_install_does_not_change_model_config_or_enable_training(self):
        from transformers.models.inkling.modeling_inkling import InklingAttention
        config = tiny_config(inkling_config(), vocab_size=64).get_text_config()
        config._attn_implementation = "eager"
        model = torch.nn.ModuleList([InklingAttention(config, 0), InklingAttention(config, 1)]).eval()
        forwards = [module.forward for module in model]
        report = install_inkling_bounded_attention(model)
        private_configs = [module.config for module in model]
        self.assertEqual(install_inkling_bounded_attention(model), report)
        self.assertEqual(config._attn_implementation, "eager")
        self.assertFalse(report["training_offload_enabled"])
        for module, original, private_config in zip(model, forwards, private_configs):
            self.assertEqual(module.forward, original)
            self.assertIs(module.config, private_config)
            self.assertIsNot(module.config, config)
            self.assertEqual(module.config._attn_implementation, ATTENTION_INTERFACE)
            self.assertFalse(module.training)

    def test_offloaded_save_does_not_retain_source_and_releases_accounting(self):
        policy = InklingActivationOffload()
        source = torch.randn(3, 5, requires_grad=True)
        expected = source.detach().clone()
        source_ref = weakref.ref(source)
        # Exercise ownership on a CPU-only login node; the GPU probe exercises
        # the real pinned allocation and device transfer implementation.
        with patch.object(policy, "_eligible", return_value=True), \
                patch.object(policy, "_copy_to_host", side_effect=lambda tensor: tensor.detach().clone()):
            packed = policy.pack(source)
        del source
        gc.collect()
        self.assertIsNone(source_ref())
        torch.testing.assert_close(policy.unpack(packed), expected)
        self.assertEqual(policy.live_host_bytes, expected.numel() * expected.element_size())
        del packed
        gc.collect()
        self.assertEqual(policy.live_host_bytes, 0)

    def test_host_copy_preserves_dense_transposed_layout_and_detaches(self):
        source = torch.randn(3, 5, requires_grad=True).transpose(0, 1)
        allocate = torch.empty_like
        def unpinned_for_cpu_test(value, **kwargs):
            self.assertTrue(kwargs.pop("pin_memory"))
            self.assertIs(kwargs["memory_format"], torch.preserve_format)
            return allocate(value, **kwargs)
        with patch("scripts.inkling_training_memory.torch.empty_like", side_effect=unpinned_for_cpu_test):
            host = InklingActivationOffload._copy_to_host(source)
        self.assertEqual(host.stride(), source.stride())
        self.assertFalse(host.requires_grad)
        self.assertNotEqual(host.untyped_storage().data_ptr(), source.untyped_storage().data_ptr())
        torch.testing.assert_close(host, source, rtol=0, atol=0)

    def test_full_and_lora_reentrant_outputs_and_gradients_match(self):
        config = tiny_config(inkling_config(), vocab_size=64)
        matrix = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())
        for mode in ("full", "lora"):
            with self.subTest(mode=mode):
                arm = next(a for a in matrix["arms"] if a["model"] == "inkling" and a["mode"] == mode)
                torch.manual_seed(711)
                first = model_loader(config).from_config(copy.deepcopy(config), dtype=torch.float32,
                    attn_implementation="eager", experts_implementation="eager")
                first = configure_fine_tuning(first, arm)
                second = copy.deepcopy(first)
                with patch("scripts.inkling_training_memory.install_inkling_activation_offload", return_value=None):
                    enable_activation_checkpointing(first)
                enable_activation_checkpointing(second)
                before_keys = tuple(second.state_dict())
                before_parameters = {name: id(value) for name, value in second.named_parameters()}
                policy = install_inkling_activation_offload(second)
                self.assertIs(install_inkling_activation_offload(second), policy)
                self.assertEqual((policy.attention_modules, policy.checkpoint_modules), (2, 2))
                self.assertEqual(tuple(second.state_dict()), before_keys)
                self.assertEqual(second.config.get_text_config()._attn_implementation, "eager")
                for module in second.modules():
                    if type(module).__name__ == "InklingAttention":
                        module._inkling_softmax_max_elements = 27
                self.assertEqual({n: id(v) for n, v in second.named_parameters()}, before_parameters)
                tokens = torch.tensor([[1, 5, 7, 12, 19, 3, 15, 6, 21]])
                outputs = []
                copied_shapes = []
                def host_copy(tensor):
                    copied_shapes.append(tuple(tensor.shape))
                    return tensor.detach().clone()
                for model in (first, second):
                    model.train()
                    if model is second:
                        # Force lossless host copies on CPU to exercise actual
                        # hook pack/unpack across reentrant recomputation.
                        with patch.object(policy, "_eligible", side_effect=lambda t: t.is_floating_point()), \
                                patch.object(policy, "_copy_to_host", side_effect=host_copy):
                            output = model(input_ids=tokens, labels=tokens, use_cache=False)
                            output.loss.backward()
                    else:
                        output = model(input_ids=tokens, labels=tokens, use_cache=False)
                        output.loss.backward()
                    outputs.append(output.logits.detach())
                torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
                left = dict(first.named_parameters())
                for name, param in second.named_parameters():
                    self.assertEqual(param.grad is None, left[name].grad is None, name)
                    if param.grad is not None:
                        torch.testing.assert_close(param.grad, left[name].grad, rtol=0, atol=0, msg=name)
                self.assertGreater(policy.offloaded_tensors, 0)
                self.assertGreater(policy.unpacked_tensors, 0)
                self.assertEqual(policy.checkpoint_calls, 2)
                self.assertEqual(policy.attention_calls, 2)
                for name, parameter in second.named_parameters():
                    if ".experts." in name:
                        self.assertNotIn(tuple(parameter.shape), copied_shapes, name)
                before = policy.offloaded_tensors
                before_calls = policy.attention_calls
                second.eval()
                with torch.no_grad():
                    second(input_ids=tokens, use_cache=False)
                self.assertEqual(policy.offloaded_tensors, before)
                self.assertEqual(policy.attention_calls, before_calls)
                del first, second, output, outputs
                gc.collect()

    def test_routing_replay_keeps_offload_and_matches_checked_gradients(self):
        # Replay sets each layer's checkpoint function; the offload must then wrap it.
        config = tiny_config(inkling_config(), vocab_size=64)
        matrix = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())
        for mode in ("full", "lora"):
            with self.subTest(mode=mode):
                arm = next(a for a in matrix["arms"] if a["model"] == "inkling" and a["mode"] == mode)
                torch.manual_seed(907)
                checked = model_loader(config).from_config(copy.deepcopy(config), dtype=torch.float32,
                    attn_implementation="eager", experts_implementation="eager")
                checked = configure_fine_tuning(checked, arm)
                replayed = copy.deepcopy(checked)
                enable_activation_checkpointing(checked)
                self.assertEqual(enable_activation_checkpointing(replayed, policy="reentrant_with_routing_replay_v2"), [])
                policy = replayed._inkling_memory_policy
                self.assertEqual(policy.checkpoint_modules, 2)
                tokens = torch.tensor([[1, 5, 7, 12, 19, 3, 15, 6, 21]])
                outputs = []
                for model in (checked, replayed):
                    model.train()
                    with patch.object(model._inkling_memory_policy, "_eligible", side_effect=lambda t: t.is_floating_point()), \
                            patch.object(model._inkling_memory_policy, "_copy_to_host", side_effect=lambda t: t.detach().clone()):
                        output = model(input_ids=tokens, labels=tokens, use_cache=False)
                        output.loss.backward()
                    outputs.append(output.logits.detach())
                torch.testing.assert_close(outputs[1], outputs[0], rtol=0, atol=0)
                left = dict(checked.named_parameters())
                for name, param in replayed.named_parameters():
                    self.assertEqual(param.grad is None, left[name].grad is None, name)
                    if param.grad is not None:
                        torch.testing.assert_close(param.grad, left[name].grad, rtol=0, atol=0, msg=name)
                self.assertGreater(policy.offloaded_tensors, 0)
                self.assertEqual(policy.checkpoint_calls, 2)
                replay = replayed._routing_replay_statistics
                self.assertEqual((replay["forwards"], replay["replays"]), (2, 2))
                routed = sum(type(m).__name__ == "InklingMoE" for m in replayed.modules())
                self.assertGreaterEqual(routed, 1)
                self.assertEqual(replay["topk_operations"], routed)
                del checked, replayed, output, outputs
                gc.collect()

    def test_install_requires_configured_checkpointing(self):
        config = tiny_config(inkling_config(), vocab_size=64)
        model = model_loader(config).from_config(config, dtype=torch.float32,
            attn_implementation="eager", experts_implementation="eager")
        with self.assertRaisesRegex(ValueError, "Enable reentrant"):
            install_inkling_activation_offload(model)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with self.assertRaisesRegex(ValueError, "explicitly reentrant"):
            install_inkling_activation_offload(model)


def gpu_attention_probe(directory, sequence_length, ballast_gib):
    from transformers.models.inkling.modeling_inkling import InklingAttention
    if not torch.cuda.is_available():
        raise RuntimeError("The attention probe requires a GPU allocation")
    if sequence_length < 1 or ballast_gib < 0:
        raise ValueError("Invalid sequence length or ballast")
    local = 0 if torch.cuda.device_count() == 1 else int(os.environ.get("SLURM_LOCALID", "0"))
    torch.cuda.set_device(local)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    device = torch.device("cuda", local)
    config = inkling_config().get_text_config()
    config._attn_implementation = "eager"
    config.attention_dropout = 0.0
    if (config.hidden_size, config.num_attention_heads, config.swa_num_attention_heads) != (6144, 64, 64):
        raise ValueError("Probe must retain production Inkling attention dimensions")
    ballast = torch.zeros(int(ballast_gib * 2**30), device=device, dtype=torch.uint8)
    records = []
    for layer_type in ("hybrid", "hybrid_sliding"):
        torch.manual_seed(991)
        layer_index = config.layer_types.index(layer_type)
        layer = InklingAttention(config, layer_index).to(device=device, dtype=torch.bfloat16)
        # Relative-logit banks are raw empty parameters in the standalone
        # constructor; initialize them with the native model initializer scale.
        with torch.no_grad():
            layer.rel_logits_proj.proj.normal_(mean=0, std=config.initializer_range)
        # Compare the complete native attention module before introducing the
        # real8K memory load. Force several softmax chunks even at33 tokens.
        reference = copy.deepcopy(layer)
        policy = install_inkling_activation_offload(layer)
        layer._inkling_softmax_max_elements = 4096
        parity_input = torch.randn(1, 33, config.hidden_size, device=device, dtype=torch.bfloat16)
        parity_mask = torch.triu(torch.full((1, 1, 33, 33), torch.finfo(torch.bfloat16).min,
                                           device=device, dtype=torch.bfloat16), 1)
        parity_results = []
        for item in (reference, layer):
            item.train()
            small = parity_input.clone().requires_grad_()
            value, weights = item(small, attention_mask=parity_mask, past_key_values=None)
            del weights
            value.float().square().mean().backward()
            parity_results.append((value.detach().cpu(), small.grad.detach().cpu(),
                {name: param.grad.detach().cpu() for name, param in item.named_parameters()}))
            item.zero_grad(set_to_none=True)
        for left, right in zip(parity_results[0][:2], parity_results[1][:2]):
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        for name in parity_results[0][2]:
            torch.testing.assert_close(parity_results[0][2][name], parity_results[1][2][name], rtol=0, atol=0, msg=name)
        del reference, small, value, parity_input, parity_mask, parity_results, item
        del layer._inkling_softmax_max_elements
        gc.collect()
        torch.cuda.empty_cache()
        inputs = torch.randn(1, sequence_length, config.hidden_size, device=device,
                             dtype=torch.bfloat16, requires_grad=True)
        positions = torch.arange(sequence_length, device=device)
        distance = positions[:, None] - positions[None, :]
        allowed = distance >= 0
        if layer.is_sliding:
            allowed.logical_and_(distance < config.sliding_window_size)
        mask = torch.zeros((1, 1, sequence_length, sequence_length), device=device, dtype=torch.bfloat16)
        mask.masked_fill_(~allowed[None, None], torch.finfo(torch.bfloat16).min)
        del distance, allowed, positions
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        layer.eval()
        prior_offloaded = policy.offloaded_tensors
        with torch.no_grad():
            output, weights = layer(inputs, attention_mask=mask, past_key_values=None)
            if not torch.isfinite(output).all().item():
                raise FloatingPointError("Nonfinite initial native attention output")
        del output, weights
        torch.cuda.synchronize()
        forward_seconds = time.monotonic() - start
        forward_peak = torch.cuda.max_memory_allocated()
        if policy.offloaded_tensors != prior_offloaded:
            raise AssertionError("No-grad initial validation copied activation saves")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        layer.train()
        output, weights = layer(inputs, attention_mask=mask, past_key_values=None)
        del weights
        loss = output.float().square().mean()
        loss.backward()
        torch.cuda.synchronize()
        if not torch.isfinite(loss).item() or inputs.grad is None or not torch.isfinite(inputs.grad).all().item():
            raise FloatingPointError("Nonfinite native attention loss/input gradient")
        gradients = {name: param.grad for name, param in layer.named_parameters() if param.requires_grad}
        if not gradients or any(value is None or not torch.isfinite(value).all().item() for value in gradients.values()):
            raise FloatingPointError("Missing/nonfinite native attention parameter gradient")
        if not policy.offloaded_tensors or not policy.unpacked_tensors or not policy.skipped_nonfloating_tensors:
            raise AssertionError("Probe did not exercise floating offload, restoration, and integer preservation")
        records.append({"layer_type": layer_type, "sequence_length": sequence_length,
            "small_native_output_and_gradient_parity": "exact",
            "hidden_size": config.hidden_size, "attention_heads": layer.num_heads,
            "no_grad_forward_seconds": forward_seconds, "no_grad_forward_peak_allocated_bytes": forward_peak,
            "forward_backward_seconds": time.monotonic() - start,
            "forward_backward_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "forward_backward_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "loss": float(loss.detach()), "finite_parameter_gradient_count": len(gradients),
            "policy": policy.snapshot()})
        del output, loss, gradients, layer, inputs, mask
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        records[-1]["policy_after_release"] = policy.snapshot()
        if policy.live_host_bytes:
            raise AssertionError("Attention saves retained pinned host memory after graph release")
        (directory / f"{layer_type}.json").write_text(json.dumps(records[-1], indent=2) + "\n")
        print(json.dumps(records[-1]), flush=True)
    report = {"passed": True, "diagnostic_only": True, "promotion_eligible": False,
        "device": torch.cuda.get_device_name(), "ballast_bytes": ballast.numel(),
        "sequence_length": sequence_length, "checks": records}
    (directory / "attention_memory_probe.json").write_text(json.dumps(report, indent=2) + "\n")


def _tensor_difference(reference, actual):
    """Numerical diagnostics only; this function does not choose tolerances."""
    left, right = reference.float(), actual.float()
    delta = (right - left).abs()
    ref_norm = float(torch.linalg.vector_norm(left))
    delta_norm = float(torch.linalg.vector_norm(delta))
    result = {"shape": list(reference.shape), "dtype": str(reference.dtype),
        "numel": reference.numel(), "unequal": int(torch.count_nonzero(delta)),
        "max_absolute": float(delta.max()), "l2_absolute": delta_norm,
        "reference_l2": ref_norm, "l2_relative": delta_norm / max(ref_norm, 1e-30),
        "reference_max_absolute": float(left.abs().max()),
        "finite": bool(torch.isfinite(left).all() and torch.isfinite(right).all())}
    if reference.dtype == torch.bfloat16:
        def ordered(value):
            bits = value.contiguous().view(torch.int16).to(torch.int32)
            return torch.where(bits < 0, -32768 - bits, bits)
        distance = (ordered(reference) - ordered(actual)).abs()
        result.update({"max_bfloat16_ulp": int(distance.max()),
            "more_than_one_bfloat16_ulp": int(torch.count_nonzero(distance > 1)),
            "more_than_two_bfloat16_ulp": int(torch.count_nonzero(distance > 2))})
    return result


def gpu_attention_parity_probe(directory):
    """Isolate backend numerical differences without relaxing qualification."""
    from transformers.models.inkling.modeling_inkling import InklingAttention
    if not torch.cuda.is_available():
        raise RuntimeError("The parity diagnostic requires a GPU allocation")
    local = 0 if torch.cuda.device_count() == 1 else int(os.environ.get("SLURM_LOCALID", "0"))
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    config = inkling_config().get_text_config()
    config._attn_implementation = "eager"
    config.attention_dropout = 0.0
    records = []
    for layer_type in ("hybrid", "hybrid_sliding"):
        torch.manual_seed(991)
        original = InklingAttention(config, config.layer_types.index(layer_type)).to(
            device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            original.rel_logits_proj.proj.normal_(mean=0, std=config.initializer_range)
        inputs = torch.randn(1, 33, config.hidden_size, device=device, dtype=torch.bfloat16)
        mask = torch.triu(torch.full((1, 1, 33, 33), torch.finfo(torch.bfloat16).min,
                                   device=device, dtype=torch.bfloat16), 1)
        baseline = None
        variants = {}
        for name in ("native", "native_repeat", "bounded_only", "offload_only", "combined", "combined_preserve_strides"):
            layer = copy.deepcopy(original).train()
            policy = None
            copied_layouts = {}
            if name == "bounded_only":
                install_inkling_bounded_attention(layer)
            elif name in ("offload_only", "combined", "combined_preserve_strides"):
                policy = install_inkling_activation_offload(layer)
                if name == "offload_only":
                    layer.config._attn_implementation = "eager"
                original_copy = policy._copy_to_host
                def measured_copy(tensor):
                    if name == "combined_preserve_strides":
                        with torch.no_grad():
                            host = torch.empty_like(tensor, device="cpu", pin_memory=True,
                                                    memory_format=torch.preserve_format)
                            host.copy_(tensor.detach(), non_blocking=False)
                    else:
                        host = original_copy(tensor)
                    key = str((tuple(tensor.shape), tensor.stride(), host.stride()))
                    copied_layouts[key] = copied_layouts.get(key, 0) + 1
                    return host
                policy._copy_to_host = measured_copy
            layer._inkling_softmax_max_elements = 4096
            small = inputs.clone().requires_grad_()
            output, weights = layer(small, attention_mask=mask, past_key_values=None)
            output.float().square().mean().backward()
            actual = {"output": output.detach().cpu(), "input_gradient": small.grad.detach().cpu(),
                **{"parameter_gradient/" + key: value.grad.detach().cpu()
                   for key, value in layer.named_parameters()}}
            if baseline is None:
                baseline = actual
            variants[name] = {key: _tensor_difference(baseline[key], value) for key, value in actual.items()}
            variants[name]["saved_layouts_shape_source_stride_host_stride"] = copied_layouts
            (directory / f"{layer_type}.json").write_text(json.dumps({"layer_type": layer_type,
                "diagnostic_only": True, "promotion_eligible": False, "variants": variants}, indent=2) + "\n")
            print(json.dumps({"layer_type": layer_type, "variant": name,
                "output": variants[name]["output"], "input_gradient": variants[name]["input_gradient"]}), flush=True)
            del layer, small, output, weights, actual, policy
            gc.collect()
            torch.cuda.empty_cache()
        records.append({"layer_type": layer_type, "variants": variants})
        del original, baseline, inputs, mask
        gc.collect()
        torch.cuda.empty_cache()
    (directory / "attention_parity_diagnostic.json").write_text(json.dumps({
        "diagnostic_only": True, "promotion_eligible": False, "sequence_length": 33,
        "checks": records}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-attention-probe-dir", type=Path)
    parser.add_argument("--gpu-attention-parity-dir", type=Path)
    parser.add_argument("--sequence-length", type=int, default=8192)
    parser.add_argument("--ballast-gib", type=float, default=8)
    args, remaining = parser.parse_known_args()
    if args.gpu_attention_probe_dir and args.gpu_attention_parity_dir:
        parser.error("Choose one GPU probe")
    if args.gpu_attention_probe_dir or args.gpu_attention_parity_dir:
        if remaining:
            parser.error(f"Unknown probe arguments: {remaining}")
        if args.gpu_attention_parity_dir:
            gpu_attention_parity_probe(args.gpu_attention_parity_dir)
        else:
            gpu_attention_probe(args.gpu_attention_probe_dir, args.sequence_length, args.ballast_gib)
    else:
        unittest.main(argv=[sys.argv[0], *remaining])
