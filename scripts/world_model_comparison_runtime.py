#!/usr/bin/env python3
"""Isolate comparison runtime caches from other jobs and interrupted builds.

MIOpen's user database rewrites a fixed temporary filename. Sharing that path
across ranks can abort a job during convolution autotuning. Configure these
paths before importing the GPU stack or executing a child training process.
PyTorch extension builds share a cache within each node's current job step.
An interrupted job's FileBaton lock must never block a later allocation.
"""

from __future__ import annotations

import argparse
import getpass
import os
from pathlib import Path
import re
import tempfile


def _component(value, name):
    value = str(value)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", value) or value in {".", ".."}:
        raise ValueError(f"Unsafe runtime directory component: {name}")
    return value


def configure_miopen_environment(*, environ=None, node_root=None) -> dict[str, str]:
    """Create isolated caches without changing HOME or loading torch.

    Slurm tasks use node-local storage, separated by job, step, and global rank.
    Other processes use a UID/PID directory under the system temporary root.
    ``environ`` and ``node_root`` permit filesystem-only qualification tests.
    """
    env = os.environ if environ is None else environ
    rank = _component(env.get("RANK", env.get("SLURM_PROCID", "0")), "rank")
    job = env.get("SLURM_JOB_ID")
    if job:
        storage = Path("/mnt/bb" if node_root is None else node_root)
        if not storage.is_dir():
            raise ValueError(f"Node-local runtime storage is unavailable: {storage}")
        user = _component(env.get("USER") or getpass.getuser(), "user")
        job = _component(job, "job")
        step = _component(env.get("SLURM_STEP_ID", env.get("SLURM_STEPID", "batch")), "step")
        root = storage / user / "mentor-comparison" / f"job-{job}" / f"step-{step}" / f"rank-{rank}"
    else:
        storage = Path(tempfile.gettempdir() if node_root is None else node_root)
        root = storage / f"mentor-comparison-uid-{os.getuid()}" / f"pid-{os.getpid()}" / f"rank-{rank}"
    paths = {"MIOPEN_USER_DB_PATH": str(root / "miopen-db"),
             "MIOPEN_CUSTOM_CACHE_DIR": str(root / "miopen-cache")}
    for name, value in paths.items():
        Path(value).mkdir(parents=True, exist_ok=True, mode=0o700)
        env[name] = value
    return paths


def configure_training_environment(model, *, environ=None, node_root=None):
    """Configure before importing torch; keep Inkling's large buffers intact.

    Splitting a cached 18/27 GiB block for small activations can strand most of
    that block, leaving no contiguous allocation for full expert gradients.
    The allocator limit changes storage reuse, not tensor math or batch sizes.
    """
    env = os.environ if environ is None else environ
    runtime = configure_runtime_environment(environ=env, node_root=node_root)
    if model == "inkling":
        # Remove a competing alias so the qualified setting is unambiguous.
        env.pop("PYTORCH_ALLOC_CONF", None)
        env["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:256"
        runtime["PYTORCH_CUDA_ALLOC_CONF"] = env["PYTORCH_CUDA_ALLOC_CONF"]
    return runtime


def configure_runtime_environment(*, environ=None, node_root=None):
    """Keep MIOpen per rank and extension builds per node/job/step/attempt.

    FileBaton does not detect abandoned locks. Do not reuse or remove locks in
    the old node-wide extension cache: another job may still own that build.
    Local ranks share the new directory so CPU Adam compiles once per node.
    """
    env = os.environ if environ is None else environ
    runtime = configure_miopen_environment(environ=env, node_root=node_root)
    rank_root = Path(runtime["MIOPEN_USER_DB_PATH"]).parent
    root = rank_root.parent
    attempt = _component(env.get("SLURM_RESTART_COUNT", "0"), "restart")
    extension = root / f"attempt-{attempt}" / "torch-extensions"
    extension.mkdir(parents=True, exist_ok=True, mode=0o700)
    env["TORCH_EXTENSIONS_DIR"] = str(extension)
    runtime["TORCH_EXTENSIONS_DIR"] = str(extension)
    return runtime


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER,
                        help="Command to execute after -- with isolated runtime caches.")
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("Supply a command after --")
    configure_runtime_environment()
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
