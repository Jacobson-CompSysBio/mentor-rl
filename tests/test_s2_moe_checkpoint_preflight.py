"""Run the real versioned preflight bodies on CPU with GPU transport stubbed.

Scratch AdamW, clipping, autograd, RNG, and the training row permutation remain
real operations. The full-model GPU path must additionally pass on Frontier.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager, nullcontext
from copy import deepcopy
import json
from pathlib import Path
import random
from types import SimpleNamespace
import time

import pytest
import torch

from runtime.world_model_training import epoch_training_indices_with_replica_padding
from scripts.s2_moe_checkpointing import CHECKPOINT_POLICY
from scripts.s2_retry1_optimization import clip_grad_norm_host_coefficient_, scratch_optimizer


TRAINER = Path(__file__).resolve().parents[1] / "scripts/train_sft_s2_v2_nl_retry1_dp_tp_ep.py"


def load_preflight_functions(namespace):
    functions = [node for node in ast.parse(TRAINER.read_text()).body
                 if isinstance(node, ast.FunctionDef)
                 and node.name in {"gpu_preflight_row_plan", "gpu_max_trace_preflight"}]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(TRAINER), "exec"), namespace)
    return namespace


def test_probe_covers_failed_replica_first_batch_and_next_two_batches():
    namespace = load_preflight_functions({
        "epoch_training_indices_with_replica_padding": epoch_training_indices_with_replica_padding})
    args = SimpleNamespace(seed=900913, preserve_dataset_order=False)
    topology = SimpleNamespace(data_parallel_size=184)
    state = SimpleNamespace(epoch=0, batches_consumed_in_epoch=0)
    plan = namespace["gpu_preflight_row_plan"](308920, 97440, args, topology,
                                               dp_rank=179, state=state)
    # Independently construct the actual failing replica's first epoch rows.
    order = list(range(308920))
    random.Random(900913).shuffle(order)
    assert plan == [("longest_trace", 97440)] + [
        (f"training_batch_{offset}", order[179 + 184 * offset]) for offset in range(3)]


@pytest.mark.parametrize("consumed,expected", [(1, [7, 11, 3]), (3, [3]), (4, [])])
def test_resumed_probe_uses_only_remaining_rows_including_declared_padding(consumed, expected):
    namespace = load_preflight_functions({
        "epoch_training_indices_with_replica_padding": epoch_training_indices_with_replica_padding})
    plan = namespace["gpu_preflight_row_plan"](13, 12,
        SimpleNamespace(seed=7, preserve_dataset_order=True), SimpleNamespace(data_parallel_size=4),
        dp_rank=3, state=SimpleNamespace(epoch=2, batches_consumed_in_epoch=consumed))
    assert plan == [("longest_trace", 12)] + [
        (f"training_batch_{consumed + offset}", index) for offset, index in enumerate(expected)]


def assert_nested_equal(first, second):
    if torch.is_tensor(first):
        torch.testing.assert_close(first, second, rtol=0, atol=0)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (list, tuple)):
        assert len(first) == len(second)
        for one, two in zip(first, second):
            assert_nested_equal(one, two)
    else:
        assert first == second


@pytest.mark.parametrize("fail_after_update", [False, True])
def test_diverse_probe_restores_weights_rng_optimizer_scheduler_and_mode(tmp_path, fail_after_update):
    model = torch.nn.Linear(2, 1, bias=False)
    model.eval()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.01, foreach=False, fused=False)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1. / (step + 1))
    model.weight.grad = torch.ones_like(model.weight)
    optimizer.step()
    scheduler.step()
    model.weight.grad = None
    events, receipts, checked_rows = [], [], []

    def tensor(*args, **kwargs):
        kwargs.pop("device", None)
        return torch.tensor(*args, **kwargs)

    cuda = SimpleNamespace(current_device=lambda: 0, reset_peak_memory_stats=lambda: None,
        synchronize=lambda: None, max_memory_allocated=lambda: 0,
        max_memory_reserved=lambda: 0, empty_cache=lambda: None)
    proxy = SimpleNamespace(cuda=cuda,
        random=SimpleNamespace(fork_rng=lambda devices: torch.random.fork_rng(devices=[])),
        autocast=lambda **kwargs: nullcontext(), autograd=torch.autograd,
        tensor=tensor, float64=torch.float64, bfloat16=torch.bfloat16)

    def objective(model, batch, contract):
        events.append("forward_backward")
        return {"loss": model(batch).square().sum() + torch.rand(()) * 0}

    @contextmanager
    def checked_scratch(optimizer):
        before = model.weight.detach().clone()
        with scratch_optimizer(optimizer) as scratch:
            yield scratch
        torch.testing.assert_close(model.weight, before, rtol=0, atol=0)
        events.append("parameters_restored")

    def finite_parameters(*args):
        events.append("scratch_adamw_step")
        if fail_after_update:
            raise RuntimeError("injected failure after scratch update")

    namespace = load_preflight_functions({"torch": proxy, "json": json, "time": time,
        "CHECKPOINT_POLICY": CHECKPOINT_POLICY,
        "epoch_training_indices_with_replica_padding": epoch_training_indices_with_replica_padding,
        "arrow_length_statistics": lambda dataset: {"longest_row_index": 15, "rows": 16, "max_input_tokens": 2},
        "move_batch": lambda batch: batch, "compute_loss_objective": objective,
        "assert_identical_tp_batch": lambda *args, **kwargs: checked_rows.append(kwargs["batch_index"]),
        "average_lora_gradients": lambda *args: None,
        "assert_first_step_gradient_contract": lambda *args: None,
        "assert_tp_replicated_lora_parity": lambda *args, **kwargs: None,
        "assert_finite_lora_parameters": finite_parameters,
        "assert_dp_lora_parameter_parity": lambda *args: None,
        "scratch_optimizer": checked_scratch,
        "clip_grad_norm_host_coefficient_": clip_grad_norm_host_coefficient_,
        "_optimizer_parameters": lambda optimizer: [p for group in optimizer.param_groups for p in group["params"]],
        "dist": SimpleNamespace(barrier=lambda: None, all_reduce=lambda *args, **kwargs: None,
                                ReduceOp=SimpleNamespace(MAX=1)),
        "_write_json": lambda path, payload: receipts.append(payload), "asdict": vars})
    weight = model.weight.detach().clone()
    optimizer_state, schedule_state = deepcopy(optimizer.state_dict()), deepcopy(scheduler.state_dict())
    rng = torch.get_rng_state().clone()
    state = SimpleNamespace(epoch=0, batches_consumed_in_epoch=0, global_step=0)
    execute = lambda: namespace["gpu_max_trace_preflight"](
        model, [torch.tensor([[float(i + 1), float(i + 2)]]) for i in range(16)],
        lambda rows: rows[0], optimizer,
        SimpleNamespace(seed=31, preserve_dataset_order=False, loss_contract="multiplex_sft_v3",
                        autograd_multithreading=True, max_grad_norm=1.),
        SimpleNamespace(data_parallel_size=4), rank=0, dp_rank=3, state=state,
        output_dir=tmp_path, tp_group=None, dp_group=None)
    if fail_after_update:
        with pytest.raises(RuntimeError, match="injected failure"):
            execute()
        assert not receipts
    else:
        execute()
        assert events.count("scratch_adamw_step") == 4
        assert events.count("parameters_restored") == 4
        assert len(checked_rows) == 4 and len(set(checked_rows)) > 1
        assert receipts[0]["status"] == "passed"
        assert receipts[0]["scratch_optimizer_steps"] == 4
        assert receipts[0]["activation_checkpoint_policy"] == CHECKPOINT_POLICY
        assert receipts[0]["optimizer_updates"] == 0
    torch.testing.assert_close(model.weight, weight, rtol=0, atol=0)
    assert_nested_equal(optimizer.state_dict(), optimizer_state)
    assert_nested_equal(scheduler.state_dict(), schedule_state)
    assert torch.equal(torch.get_rng_state(), rng)
    assert model.training is False and model.weight.grad is None
    assert vars(state) == {"epoch": 0, "batches_consumed_in_epoch": 0, "global_step": 0}
