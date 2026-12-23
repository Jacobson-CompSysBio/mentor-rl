"""Keep replicated ZeRO-3 training state identical across tensor-parallel ranks.

Expert-intermediate TP (``install_training_tp``) replicates attention,
embeddings, norms, and routers on every TP rank. Each TP rank reduces those
gradients over its own data-parallel group and steps its own optimizer
partition; nothing made the replicas agree afterwards. S4 batch-1882 job
6193009 saved step-1 Adam moments that differed on TP ranks 1 and 3 while the
weights still matched. Update 2 turned that into different BF16 weights, and
update 3's forward tripped the layer-19 router input-drift guard.

The TP leader is canonical, as in the routing repair. After the DP reduction
and before clipping and the optimizer step, every TP rank adopts the leader's
replicated FP32 gradient partitions. DeepSpeed already clips with the leader's
replicated norms (it counts non-model-parallel parameters on TP rank 0 only),
so the leader's own update does not change. After each update, the replicated
FP32 weights, Adam moments, and BF16 partitions are compared bitwise with the
leader's, so a later divergence stops the run at the update that caused it.
"""
from __future__ import annotations

import bisect
import json
import zlib

import torch
import torch.distributed as dist

MOMENTS = ("exp_avg", "exp_avg_sq")
_BITS = {torch.float32: torch.int32, torch.bfloat16: torch.int16, torch.float16: torch.int16}


class TPReplicaState:
    def __init__(self, model, parallel):
        from deepspeed.accelerator import get_accelerator

        self.parallel = parallel
        self.device = torch.device(get_accelerator().current_device_name())
        self.leader = parallel.get_tensor_model_parallel_src_rank()
        self.names, self.parameters = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad and not getattr(parameter, "model_parallel", False):
                self.names.append(name)
                self.parameters.append(parameter)
        sizes = [parameter.ds_tensor.numel() for parameter in self.parameters]
        self.offsets = [0]
        for size in sizes:
            self.offsets.append(self.offsets[-1] + size)
        # ZeRO-3 allocates partitions with torch.empty and fills only real
        # elements; padding bytes are arbitrary and may differ between ranks.
        partition = dist.get_rank(group=parallel.dp_group)
        self.real = torch.zeros(self.offsets[-1], dtype=torch.bool, device=self.device)
        for parameter, start, size in zip(self.parameters, self.offsets, sizes):
            self.real[start:start + max(0, min(size, parameter.ds_numel - partition * size))] = True
        names = zlib.crc32("\n".join(self.names).encode())
        layout = torch.tensor([len(sizes), self.offsets[-1], names], dtype=torch.int64, device=self.device)
        leader = layout.clone()
        dist.broadcast(leader, src=self.leader, group=parallel.tp_group)
        if self._any(not torch.equal(layout, leader)):
            raise ValueError("TP ranks hold different replicated parameter partitions")

    def _any(self, local: bool) -> bool:
        """True on every rank if it is true on any rank, so all ranks raise together."""
        flag = torch.tensor([int(local)], dtype=torch.int32, device=self.device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _flat(self, values):
        return torch.cat([value.reshape(-1).to(self.device) for value in values])

    def canonicalize_gradients(self) -> dict:
        """Adopt the leader's reduced replicated gradients; return the largest change, world-wide."""
        from deepspeed.utils import safe_get_local_grad, safe_set_local_grad

        if not self.parameters:
            return {"max_abs_change": 0.0, "max_abs_gradient": 0.0}
        flat = self._flat([safe_get_local_grad(parameter) for parameter in self.parameters])
        own = flat.clone()
        dist.broadcast(flat, src=self.leader, group=self.parallel.tp_group)
        for parameter, start, end in zip(self.parameters, self.offsets, self.offsets[1:]):
            safe_set_local_grad(parameter, flat[start:end])
        drift = torch.stack([torch.where(self.real, (own - flat).abs(), 0).max(),
                             torch.where(self.real, flat.abs(), 0).max()]).double()
        dist.all_reduce(drift, op=dist.ReduceOp.MAX)
        return {"max_abs_change": float(drift[0]), "max_abs_gradient": float(drift[1])}

    def verify(self, context: str, *, moments: bool = True) -> None:
        """Stop every rank unless replicated state equals the leader's, bit for bit."""
        from deepspeed.utils import safe_get_local_fp32_param, safe_get_local_optimizer_state

        if not self.parameters:
            return
        fields = {"fp32_weight": [safe_get_local_fp32_param(p) for p in self.parameters],
                  "working_weight": [p.ds_tensor for p in self.parameters]}
        if moments:
            for key in MOMENTS:
                fields[key] = [safe_get_local_optimizer_state(p, key) for p in self.parameters]
        failures = []
        for field, values in fields.items():
            own = self._flat(values)
            leader = own.clone()
            dist.broadcast(leader, src=self.leader, group=self.parallel.tp_group)
            bits = _BITS[own.dtype]
            different = (own.view(bits) != leader.view(bits)) & self.real
            count = int(different.sum())
            if count:
                first = int(different.nonzero()[0])
                index = bisect.bisect_right(self.offsets, first) - 1
                failures.append({"field": field, "elements": count, "first_parameter": self.names[index],
                                 "first_offset": first - self.offsets[index],
                                 "max_abs_difference": float(torch.where(
                                     different, (own.float() - leader.float()).abs(), 0).max())})
        if failures:
            print(json.dumps({"event": "tp_replica_state_divergence", "context": context,
                              "rank": dist.get_rank(), "tp_rank": self.parallel.tp_rank,
                              "dp_rank": self.parallel.dp_rank, "failures": failures}), flush=True)
        if self._any(bool(failures)):
            raise RuntimeError(f"Replicated TP state diverged from the TP leader ({context})")
