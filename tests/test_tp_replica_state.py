"""TP2 x DP2 ZeRO-3 CPU-offload check of replicated-state canonicalization.

The toy model is real expert-intermediate TP: replicated input/output layers
around a column/row-sharded feed-forward whose output is summed over the TP
group. Gradients of the replicated layers are therefore identical on both TP
ranks unless a hook on TP rank 1 perturbs them, which stands in for a
nondeterministic replicated backward.
"""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
os.environ.setdefault("DS_ACCELERATOR", "cpu")

import torch


class Tiny(torch.nn.Module):
    def __init__(self, parallel):
        super().__init__()
        self.group = parallel.tp_group
        self.inp = torch.nn.Linear(16, 32)
        up, down = torch.nn.Linear(32, 64), torch.nn.Linear(64, 32, bias=False)
        width = 64 // parallel.tp_size
        self.up = torch.nn.Linear(32, width)
        self.down = torch.nn.Linear(width, 32, bias=False)
        rows = slice(parallel.tp_rank * width, (parallel.tp_rank + 1) * width)
        with torch.no_grad():
            self.up.weight.copy_(up.weight[rows])
            self.up.bias.copy_(up.bias[rows])
            self.down.weight.copy_(down.weight[:, rows])
        self.out = torch.nn.Linear(32, 3)  # 3-element bias: DP rank 1 holds 1 real + 1 padding
        for name, parameter in self.named_parameters():
            parameter.model_parallel = name.startswith(("up.", "down."))

    def forward(self, x):
        from scripts.tp_ep_autograd import copy_to_expert_parallel_region, reduce_from_expert_parallel_region

        hidden = self.inp(x)
        expert = self.down(torch.relu(self.up(copy_to_expert_parallel_region(hidden, self.group))))
        return self.out(hidden + reduce_from_expert_parallel_region(expert, self.group))


def _train(parallel, *, perturb, canonicalize, updates, bf16):
    import deepspeed
    from scripts.tp_replica_state import TPReplicaState

    torch.manual_seed(11)
    model = Tiny(parallel)
    if bf16:
        model = model.bfloat16()
    if perturb and parallel.tp_rank == 1:
        for parameter in model.parameters():
            if not parameter.model_parallel:
                parameter.register_hook(lambda gradient: gradient * (1 + 2 ** -7))
    config = {"train_batch_size": parallel.dp_size, "train_micro_batch_size_per_gpu": 1,
              "gradient_accumulation_steps": 1, "bf16": {"enabled": bf16},
              "data_types": {"grad_accum_dtype": "fp32"}, "gradient_clipping": 0.05,
              "zero_optimization": {"stage": 3, "offload_optimizer": {"device": "cpu"},
                                    "contiguous_gradients": True, "overlap_comm": False,
                                    "stage3_param_persistence_threshold": 0, "sub_group_size": 200},
              "zero_force_ds_cpu_optimizer": False, "steps_per_print": 10 ** 9}
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2, betas=(0.9, 0.95), eps=1e-8,
                                  weight_decay=0.0, foreach=False)
    engine, _, _, _ = deepspeed.initialize(model=model, optimizer=optimizer, config=config,
                                           mpu=parallel, dist_init_required=False)
    state = TPReplicaState(model, parallel)
    state.verify("initial", moments=False)
    changes = []
    for update in range(updates):
        generator = torch.Generator().manual_seed(1000 * update + parallel.dp_rank)
        x = torch.randn(1, 5, 16, generator=generator).to(next(iter(model.parameters())).dtype)
        loss = engine(x).float().square().mean()
        engine.backward(loss)
        if canonicalize:
            assert engine.is_gradient_accumulation_boundary()
            changes.append(state.canonicalize_gradients())
        engine.step()
        state.verify(f"update {update + 1}")
    return engine, model, state, changes


def _leader_state(state):
    from deepspeed.utils import safe_get_local_fp32_param, safe_get_local_optimizer_state

    # Real elements only: ZeRO-3 padding is uninitialized and differs run to run.
    return {"fp32_weight": state._flat([safe_get_local_fp32_param(p) for p in state.parameters])[state.real],
            "exp_avg": state._flat([safe_get_local_optimizer_state(p, "exp_avg") for p in state.parameters])[state.real],
            "exp_avg_sq": state._flat([safe_get_local_optimizer_state(p, "exp_avg_sq")
                                       for p in state.parameters])[state.real]}


def _worker(rank, world_size, rendezvous, output, bf16):
    import torch.distributed as dist
    import deepspeed

    torch.set_num_threads(1)
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world_size), LOCAL_RANK="0")
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=world_size)
    deepspeed.init_distributed(dist_backend="gloo", auto_mpi_discovery=False)
    from scripts.world_model_comparison_parallel import create_parallel_topology

    parallel = create_parallel_topology(2)
    report = {}
    try:
        # 1. Without the fix, perturbed replicated gradients diverge the replicas
        #    at the first update, and the check reports it on every rank.
        try:
            _train(parallel, perturb=True, canonicalize=False, updates=1, bf16=bf16)
            report["unfixed_detected"] = False
        except RuntimeError as error:
            report["unfixed_detected"] = "diverged" in str(error)
        # 2. Consistent gradients: canonicalization is an exact no-op.
        _, _, reference, reference_changes = _train(parallel, perturb=False, canonicalize=True,
                                                    updates=3, bf16=bf16)
        report["reference_max_change"] = max(change["max_abs_change"] for change in reference_changes)
        expected = _leader_state(reference)
        # 3. Perturbed gradients with the fix: replicas stay bitwise equal, and
        #    the leader's trajectory equals the unperturbed reference exactly.
        engine, model, fixed, fixed_changes = _train(parallel, perturb=True, canonicalize=True,
                                                     updates=3, bf16=bf16)
        report["fixed_min_change"] = min(change["max_abs_change"] for change in fixed_changes)
        actual = _leader_state(fixed)
        report["leader_matches_reference"] = all(torch.equal(expected[key], actual[key]) for key in expected)
        # 4. Injected one-element corruption of each field, alone, stops every
        #    rank; restoring it exactly makes the check pass again.
        from deepspeed.utils import (safe_get_local_fp32_param, safe_get_local_optimizer_state,
                                     safe_set_local_fp32_param, safe_set_local_optimizer_state)

        parameter, name = fixed.parameters[-1], fixed.names[-1]
        located = {}
        for field in ("fp32_weight", "working_weight", "exp_avg_sq"):
            if parallel.global_rank == 3:
                if field == "fp32_weight":
                    original = safe_get_local_fp32_param(parameter).clone()
                    changed = original.clone()
                    changed.view(-1)[0] += 1e-3
                    safe_set_local_fp32_param(parameter, changed)
                elif field == "working_weight":
                    original = parameter.ds_tensor.detach().clone()
                    with torch.no_grad():
                        parameter.ds_tensor.view(-1)[0] += 1
                else:
                    original = safe_get_local_optimizer_state(parameter, field).clone()
                    changed = original.clone()
                    changed.view(-1)[0] = changed.view(-1)[0] * 2 + 1e-30
                    safe_set_local_optimizer_state(parameter, changed, field)
            try:
                fixed.verify(f"corrupt {field}")
                located[field] = False
            except RuntimeError:
                located[field] = True
            if parallel.global_rank == 3:
                if field == "fp32_weight":
                    safe_set_local_fp32_param(parameter, original)
                elif field == "working_weight":
                    with torch.no_grad():
                        parameter.ds_tensor.copy_(original)
                else:
                    safe_set_local_optimizer_state(parameter, original, field)
            fixed.verify(f"restored {field}")
        report["corruption_detected"] = located
        # 5. Different garbage in ZeRO-3 padding (out.bias on DP rank 1) is ignored.
        if parallel.global_rank == 3:
            assert parameter.ds_numel == 3 and parameter.ds_tensor.numel() == 2
            with torch.no_grad():
                parameter.ds_tensor.view(-1)[1] = 123
            for key in ("exp_avg", "exp_avg_sq"):
                value = safe_get_local_optimizer_state(parameter, key).clone()
                value.view(-1)[1] = 7
                safe_set_local_optimizer_state(parameter, value, key)
            value = safe_get_local_fp32_param(parameter).clone()
            value.view(-1)[1] = -5
            safe_set_local_fp32_param(parameter, value)
        fixed.verify("padding garbage")
        report["padding_ignored"] = True
        report["corrupted_parameter"] = name
        everything = [None] * world_size
        dist.all_gather_object(everything, report)
        if rank == 0:
            Path(output).write_text(json.dumps({"bf16": bf16, "ranks": everything}, indent=2) + "\n")
    finally:
        dist.destroy_process_group()


class TPReplicaStateTests(unittest.TestCase):
    def _run(self, bf16):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "report.json"
            torch.multiprocessing.spawn(_worker, args=(4, str(Path(directory) / "rendezvous"), str(output), bf16),
                                        nprocs=4, join=True)
            report = json.loads(output.read_text())
        print(json.dumps(report))
        for rank, result in enumerate(report["ranks"]):
            self.assertTrue(result["unfixed_detected"], rank)
            self.assertEqual(result["reference_max_change"], 0.0, rank)
            self.assertGreater(result["fixed_min_change"], 0.0, rank)
            self.assertTrue(result["leader_matches_reference"], rank)
            self.assertTrue(all(result["corruption_detected"].values()), (rank, result))
            self.assertTrue(result["padding_ignored"], rank)

    def test_fp32(self):
        self._run(False)

    def test_bf16(self):
        self._run(True)


if __name__ == "__main__":
    unittest.main()
