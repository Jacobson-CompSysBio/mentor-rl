"""Verify unchanged clipping math and a nonmutating full-update preflight."""
from __future__ import annotations

import ast
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts.s2_retry1_optimization import clip_grad_norm_host_coefficient_, scratch_optimizer


def parameters(values, dtype):
    result = []
    for value in values:
        parameter = torch.nn.Parameter(torch.zeros(len(value), dtype=dtype))
        parameter.grad = torch.tensor(value, dtype=dtype)
        result.append(parameter)
    return result


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("values,maximum", [([[3.,4.],[2.,-1.]],1.), ([[.02,.03],[.01]],1.),
                                         ([[0.,0.],[0.]],1.), ([[3.,4.]],0.)])
def test_clipping_matches_pytorch_exactly(values, maximum, dtype):
    original, fixed = parameters(values,dtype), parameters(values,dtype)
    expected = torch.nn.utils.clip_grad_norm_(original, maximum)
    actual = clip_grad_norm_host_coefficient_(iter(fixed), maximum)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for before,after in zip(original,fixed):
        torch.testing.assert_close(after.grad,before.grad,rtol=0,atol=0)


@pytest.mark.parametrize("value", [float("nan"),float("inf"),float("-inf")])
@pytest.mark.parametrize("fail", [False,True])
def test_nonfinite_behavior_matches_pytorch(value,fail):
    original,fixed = parameters([[value,2.]],torch.float32),parameters([[value,2.]],torch.float32)
    if fail:
        with pytest.raises(RuntimeError,match="non-finite"):
            torch.nn.utils.clip_grad_norm_(original,1.,error_if_nonfinite=True)
        with pytest.raises(RuntimeError,match="non-finite"):
            clip_grad_norm_host_coefficient_(fixed,1.,error_if_nonfinite=True)
    else:
        expected=torch.nn.utils.clip_grad_norm_(original,1.)
        actual=clip_grad_norm_host_coefficient_(fixed,1.)
        torch.testing.assert_close(actual,expected,rtol=0,atol=0,equal_nan=True)
    torch.testing.assert_close(fixed[0].grad,original[0].grad,rtol=0,atol=0,equal_nan=True)


def test_empty_and_missing_gradients_and_mixed_dtypes():
    assert clip_grad_norm_host_coefficient_([],1.).item()==0.
    no_gradient=torch.nn.Parameter(torch.ones(2))
    assert clip_grad_norm_host_coefficient_(no_gradient,1.).item()==0.
    assert no_gradient.grad is None
    original=parameters([[3.,4.]],torch.float32)+parameters([[5.,-6.]],torch.float64)
    fixed=parameters([[3.,4.]],torch.float32)+parameters([[5.,-6.]],torch.float64)
    expected=torch.nn.utils.clip_grad_norm_(original,1.)
    actual=clip_grad_norm_host_coefficient_(fixed,1.)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
    for p,q in zip(original,fixed):
        torch.testing.assert_close(p.grad,q.grad,rtol=0,atol=0)


def assert_nested_equal(first,second):
    if torch.is_tensor(first):
        torch.testing.assert_close(first,second,rtol=0,atol=0)
    elif isinstance(first,dict):
        assert first.keys()==second.keys()
        for key in first: assert_nested_equal(first[key],second[key])
    elif isinstance(first,(list,tuple)):
        assert len(first)==len(second)
        for one,two in zip(first,second): assert_nested_equal(one,two)
    else:
        assert first==second


@pytest.mark.parametrize("populated", [False,True])
@pytest.mark.parametrize("fail", [False,True])
def test_scratch_adamw_preserves_weights_optimizer_and_scheduler(populated,fail):
    parameter=torch.nn.Parameter(torch.tensor([1.,-2.,3.]))
    optimizer=torch.optim.AdamW([parameter],lr=.01,weight_decay=0.,foreach=False,fused=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda step:1./(step+1))
    parameter.grad=torch.tensor([3.,4.,5.])
    if populated:
        optimizer.step(); scheduler.step()
    weight=parameter.detach().clone()
    state=deepcopy(optimizer.state_dict())
    schedule=deepcopy(scheduler.state_dict())
    def execute():
        with scratch_optimizer(optimizer) as scratch:
            clip_grad_norm_host_coefficient_([parameter],1.)
            scratch.step()
            assert not torch.equal(parameter,weight)
            if fail: raise ValueError("exercise rollback")
    if fail:
        with pytest.raises(ValueError,match="rollback"): execute()
    else: execute()
    torch.testing.assert_close(parameter,weight,rtol=0,atol=0)
    assert_nested_equal(optimizer.state_dict(),state)
    assert_nested_equal(scheduler.state_dict(),schedule)


def test_actual_preflight_exercises_update_and_restores_rng_and_state(tmp_path):
    """Run the real preflight body on CPU; the separate GPU probe covers kernels."""
    import json
    import time
    source=Path(__file__).resolve().parents[1]/"scripts/train_sft_s2_v2_retry1_dp_tp_ep.py"
    function=next(node for node in ast.parse(source.read_text()).body
                  if isinstance(node,ast.FunctionDef) and node.name=="gpu_max_trace_preflight")
    model=torch.nn.Linear(2,1,bias=False)
    model.eval()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0.,foreach=False,fused=False)
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda _:1.)
    events=[]; receipts=[]
    cuda=SimpleNamespace(current_device=lambda:0,reset_peak_memory_stats=lambda:None,
        synchronize=lambda:events.append("synchronize"),max_memory_allocated=lambda:0,
        max_memory_reserved=lambda:0,empty_cache=lambda:None)
    def tensor(*args,**kwargs):
        kwargs.pop("device",None);return torch.tensor(*args,**kwargs)
    proxy=SimpleNamespace(cuda=cuda,random=SimpleNamespace(fork_rng=lambda devices:torch.random.fork_rng(devices=[])),
        autocast=lambda **_:nullcontext(),autograd=torch.autograd,tensor=tensor,float64=torch.float64,bfloat16=torch.bfloat16)
    def objective(model,batch,contract):
        return {"loss":model(batch).square().sum()+torch.rand(())*.0}
    def checked_step(optimizer):
        events.append("scratch_context")
        return scratch_optimizer(optimizer)
    namespace={"torch":proxy,"json":json,"time":time,
        "arrow_length_statistics":lambda dataset:{"longest_row_index":0,"rows":1,"max_input_tokens":2},
        "move_batch":lambda batch:batch,"compute_loss_objective":objective,
        "average_lora_gradients":lambda *args:events.append("dp_average"),
        "assert_first_step_gradient_contract":lambda *args:events.append("gradient_contract"),
        "assert_tp_replicated_lora_parity":lambda *args,**kw:events.append("tp_parity"),
        "assert_finite_lora_parameters":lambda *args:events.append("finite_parameters"),
        "assert_dp_lora_parameter_parity":lambda *args:events.append("dp_parity"),
        "scratch_optimizer":checked_step,"clip_grad_norm_host_coefficient_":clip_grad_norm_host_coefficient_,
        "_optimizer_parameters":lambda opt:[p for group in opt.param_groups for p in group["params"]],
        "dist":SimpleNamespace(barrier=lambda:None,all_reduce=lambda *a,**kw:None,ReduceOp=SimpleNamespace(MAX=1)),
        "_write_json":lambda path,payload:receipts.append(payload),"asdict":lambda x:vars(x)}
    exec(compile(ast.Module(body=[function],type_ignores=[]),str(source),"exec"),namespace)
    weight=model.weight.detach().clone();state=deepcopy(optimizer.state_dict());schedule=deepcopy(scheduler.state_dict())
    rng=torch.get_rng_state().clone()
    namespace["gpu_max_trace_preflight"](model,[torch.tensor([[1.,2.]])],lambda rows:rows[0],optimizer,
        SimpleNamespace(loss_contract="multiplex_sft_v3",autograd_multithreading=True,max_grad_norm=1.),
        SimpleNamespace(data_parallel_size=2),rank=0,output_dir=tmp_path,tp_group=None,dp_group=None)
    assert events.index("dp_average")<events.index("gradient_contract")<events.index("scratch_context")
    assert "finite_parameters" in events and "dp_parity" in events
    torch.testing.assert_close(model.weight,weight,rtol=0,atol=0)
    assert_nested_equal(optimizer.state_dict(),state);assert_nested_equal(scheduler.state_dict(),schedule)
    assert torch.equal(torch.get_rng_state(),rng)
    assert model.training is False and model.weight.grad is None
    assert receipts[0]["status"]=="passed" and receipts[0]["scratch_optimizer_steps"]==1
