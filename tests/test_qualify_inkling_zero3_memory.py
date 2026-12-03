"""CPU math and configuration checks for the native-size GPU qualification."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.qualify_inkling_zero3_memory import (
    GIB, NATIVE_SHAPE, allocator_statistics, local_master_samples, make_layer,
    qualification_config, routed_experts, tensor_bytes,
)
from scripts.world_model_s0_zero3 import ROOT, load_matrix


def test_native_tensor_sizes_and_routes_touch_each_owned_shard():
    assert tensor_bytes() == {"gate_up": 18 * GIB, "down": 9 * GIB, "total": 27 * GIB}
    for world in (8, 16, 32):
        for rank in range(world):
            experts = routed_experts(rank, world)
            assert len(set(experts)) == 6
            assert all(rank * 256 // world <= expert < (rank + 1) * 256 // world for expert in experts)
    with pytest.raises(ValueError):
        routed_experts(0, 1)


def test_allocator_report_keeps_policy_and_current_peak_fragmentation():
    values = {"max_split_size": 256 * 1024 ** 2, "num_ooms": 1,
              "inactive_split_bytes.all.current": 22 * GIB,
              "inactive_split_bytes.all.peak": 27 * GIB,
              "active_bytes.all.current": 32 * GIB,
              "unrelated_counter": 99}
    assert allocator_statistics(values) == {key: value for key, value in values.items()
                                            if key != "unrelated_counter"}


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_qualification_keeps_production_zero_memory_policy_and_declares_own_batch(mode):
    from deepspeed.runtime.zero.config import DeepSpeedZeroConfig
    matrix, _ = load_matrix(ROOT / "config/world_model_s0_model_comparison.json")
    original = deepcopy(matrix)
    config, identity = qualification_config(matrix, mode, 16, 2)
    zero = DeepSpeedZeroConfig(**config["zero_optimization"])
    assert zero.use_all_reduce_for_fetch_params
    assert zero.offload_param.device == "cpu" and zero.offload_param.pin_memory
    assert zero.offload_optimizer.device == "cpu" and zero.offload_optimizer.pin_memory
    assert config["data_types"]["grad_accum_dtype"] == "fp32"
    assert config["bf16"]["enabled"]
    assert config["train_batch_size"] == 32 and config["gradient_accumulation_steps"] == 2
    assert identity["production_global_batch"] == 1024
    assert identity["qualification_only_overrides"] == {
        "train_batch_size": 32, "gradient_accumulation_steps": 2}
    assert matrix == original


def test_full_32_rank_probe_explicitly_preserves_native_buffers_and_production_batch():
    matrix, _ = load_matrix(ROOT / "config/world_model_s0_model_comparison.json")
    config, identity = qualification_config(matrix, "full", 32, 2)
    assert config["train_batch_size"] == 64
    assert identity["production_global_batch"] == 1024
    assert identity["production_topology"]["dp"] == 1024
    assert identity["expert_gradients"] == {
        "full_bf16_gradient_bytes": 27 * GIB,
        "probe_gate_fp32_partition_bytes": 1152 * 1024 ** 2,
        "production_gate_fp32_partition_bytes": 36 * 1024 ** 2,
        "probe_accumulation": 2, "production_accumulation": 1,
    }


def small_config():
    from transformers.models.inkling.configuration_inkling import InklingTextConfig
    config = InklingTextConfig(hidden_size=8, moe_intermediate_size=5, n_routed_experts=4,
                               num_experts_per_tok=2, hidden_act="silu")
    config._experts_implementation = "eager"
    return config


@pytest.mark.parametrize("frozen", [False, True])
def test_bounded_expert_values_and_every_required_gradient_match_native(frozen):
    from transformers.models.inkling.modeling_inkling import InklingExperts
    from scripts.s0_zero3_experts import install_bounded_expert_gradients
    torch.set_num_threads(1)
    torch.manual_seed(21)
    native = InklingExperts(small_config()).double()
    for parameter in native.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
        parameter.requires_grad_(not frozen)
    bounded = deepcopy(native)
    install_bounded_expert_gradients(bounded)
    hidden = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    routing = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 1], [1, 0], [2, 0]])
    reference, actual = native(hidden, indices, routing), bounded(hidden, indices, routing)
    torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
    derivative = torch.randn_like(actual)
    native_inputs = (hidden, routing, *(p for p in native.parameters() if p.requires_grad))
    bounded_inputs = (hidden, routing, *(p for p in bounded.parameters() if p.requires_grad))
    expected = torch.autograd.grad(reference, native_inputs, derivative)
    observed = torch.autograd.grad(actual, bounded_inputs, derivative)
    for actual_grad, expected_grad in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)
    if not frozen:
        assert torch.count_nonzero(observed[-2][3]) == 0
        assert torch.count_nonzero(observed[-1][3]) == 0


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_checkpointed_qualification_layer_propagates_upstream_gradients(mode):
    torch.set_num_threads(1)
    torch.manual_seed(9)
    layer = make_layer(small_config(), mode).double().train()
    for parameter in layer.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    hidden = torch.randn(6, 8, dtype=torch.float64)
    indices = torch.tensor([[0, 1]] * 6)
    routing = torch.full((6, 2), 0.5, dtype=torch.float64)
    layer(hidden, indices, routing).square().mean().backward()
    assert len(layer.input_gradient_samples) == 1 and layer.input_gradient_samples[0] > 0
    assert torch.count_nonzero(layer.lora_a.weight.grad) > 0
    assert torch.count_nonzero(layer.lora_b.weight.grad) > 0
    for parameter in layer.experts.parameters():
        assert (parameter.grad is None) == (mode == "lora")


@pytest.mark.parametrize("frozen", [False, True])
def test_actual_saved_parameters_release_partitioned_storage_and_regather_exactly(frozen):
    from torch.multiprocessing.reductions import StorageWeakRef
    from transformers.models.inkling.modeling_inkling import InklingExperts
    from scripts.s0_zero3_experts import install_bounded_expert_gradients
    torch.set_num_threads(1)
    torch.manual_seed(31)
    native = InklingExperts(small_config()).double()
    for parameter in native.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
        parameter.requires_grad_(not frozen)
    bounded = deepcopy(native)
    install_bounded_expert_gradients(bounded)
    hidden = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    routing = torch.randn(6, 2, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([[0, 1], [1, 2], [0, 2], [2, 1], [1, 0], [2, 0]])
    reference = native(hidden, indices, routing)
    actual = bounded(hidden, indices, routing)
    restored = [p.detach().clone() for p in bounded.parameters()]
    old_storage = [StorageWeakRef(p.untyped_storage()) for p in bounded.parameters()]
    # Match ZeRO's partition/regather contract: change .data, preserve the
    # Parameter object and its version counter, then restore equal values.
    for parameter in bounded.parameters():
        parameter.data = torch.empty(0, dtype=parameter.dtype)
    assert all(storage.expired() for storage in old_storage)
    for parameter, values in zip(bounded.parameters(), restored, strict=True):
        parameter.data = values
    derivative = torch.randn_like(actual)
    expected = torch.autograd.grad(reference, (hidden, routing, *(p for p in native.parameters() if p.requires_grad)), derivative)
    observed = torch.autograd.grad(actual, (hidden, routing, *(p for p in bounded.parameters() if p.requires_grad)), derivative)
    for actual_grad, expected_grad in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_native_frozen_linear_views_retain_the_old_gathered_buffer():
    from torch.multiprocessing.reductions import StorageWeakRef
    weight = torch.nn.Parameter(torch.randn(5, 8), requires_grad=False)
    hidden = torch.randn(6, 8, requires_grad=True)
    old_storage = StorageWeakRef(weight.untyped_storage())
    output = torch.nn.functional.linear(hidden, weight)
    weight.data = torch.empty(0)
    assert not old_storage.expired()
    del output
    assert old_storage.expired()


@pytest.mark.parametrize("mode", ["lora", "full"])
def test_bounded_backward_preserves_pytorch_inplace_version_guard(mode):
    layer = make_layer(small_config(), mode).double().eval()
    for parameter in layer.parameters():
        torch.nn.init.normal_(parameter, std=0.1)
    hidden = torch.randn(6, 8, dtype=torch.float64, requires_grad=True)
    indices = torch.tensor([[0, 1]] * 6)
    routing = torch.full((6, 2), 0.5, dtype=torch.float64)
    output = layer.experts(hidden, indices, routing)
    with torch.no_grad():
        layer.experts.gate_up_proj.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        output.sum().backward()


def test_master_sampling_stays_on_cpu_and_copies_only_small_views():
    parameter = torch.nn.Parameter(torch.ones(3))
    master = torch.arange(5000, dtype=torch.float32)
    optimizer = SimpleNamespace(grad_position={7: (0, 100, 4000)},
                                get_param_id=lambda p: 7, fp32_partitioned_groups_flat=[master])
    module = SimpleNamespace(named_parameters=lambda: [("experts.gate_up_proj", parameter)])
    sampled = local_master_samples(SimpleNamespace(optimizer=optimizer, module=module))
    value = sampled["experts.gate_up_proj"]
    assert value.device.type == "cpu" and value.numel() == 2048
    torch.testing.assert_close(value, master[100:2148])
    master.zero_()
    assert value[0] == 100
