#!/usr/bin/env python3
"""Check fresh CPU Adam builds and GPU collectives without loading model weights.

Record the old node-wide cache without changing it. Run once per GPU rank in
an allocation; a shell timeout bounds extension build and communicator setup.
"""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    from scripts.world_model_comparison_runtime import configure_runtime_environment

    started = time.monotonic()
    rank = int(os.environ["SLURM_PROCID"])
    world = int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    runtime = configure_runtime_environment()
    legacy = Path("/mnt/bb") / os.environ["USER"] / "mentor-zero3-extensions/cpu_adam"
    record = dict(rank=rank, node=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"],
                  runtime_environment=runtime, passed=False, diagnostic_only=True,
                  legacy_cache={f.name: {"bytes": f.stat().st_size, "mtime": f.stat().st_mtime}
                                for f in legacy.glob("*") if f.is_file()},
                  phase="import")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / f"rank-{rank:06d}.json"

    def update(phase, **values):
        record.update(phase=phase, elapsed_seconds=time.monotonic() - started, **values)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(path)

    update("import")
    import torch
    import torch.distributed as dist
    from deepspeed.ops.adam import DeepSpeedCPUAdam

    local = 0 if torch.cuda.device_count() == 1 else local
    torch.cuda.set_device(local)
    update("cpu_adam")
    parameter = torch.nn.Parameter(torch.tensor([1.0, 2.0]))
    reference = torch.nn.Parameter(parameter.detach().clone())
    optimizer = DeepSpeedCPUAdam([parameter], lr=1e-3, weight_decay=0, adamw_mode=True)
    expected = torch.optim.AdamW([reference], lr=1e-3, weight_decay=0, foreach=False)
    for item in (parameter, reference):
        item.grad = torch.tensor([0.25, -0.5])
    optimizer.step()
    expected.step()
    torch.testing.assert_close(parameter, reference, atol=1e-7, rtol=1e-6)
    update("gpu_collective", cpu_adam_seconds=time.monotonic() - started)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3), device_id=torch.device("cuda", local))
    try:
        value = torch.tensor(float(rank + 1), device="cuda")
        dist.all_reduce(value)
        torch.testing.assert_close(value.cpu(), torch.tensor(float(world * (world + 1) // 2)), atol=0, rtol=0)
        dist.barrier(device_ids=[local])
        update("complete", passed=True, world_size=world, collective_sum=float(value))
        if rank == 0:
            print(json.dumps({"passed": True, "world_size": world, "output_dir": str(args.output_dir)}), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
