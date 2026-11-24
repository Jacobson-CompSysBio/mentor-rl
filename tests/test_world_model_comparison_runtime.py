"""MIOpen path isolation and an optional real multi-rank convolution probe."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.world_model_comparison_runtime import configure_miopen_environment, configure_runtime_environment


class ComparisonRuntimeTests(unittest.TestCase):
    def test_home_access_failure_stops_before_training_and_success_is_job_scoped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            srun = root / "srun"
            calls = root / "calls"
            srun.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$CALLS"\nexit "${PROBE_EXIT:-0}"\n')
            srun.chmod(0o700)
            env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", CALLS=str(calls),
                       SLURM_JOB_ID="100", SLURM_JOB_NUM_NODES="184", SLURM_NNODES="184")
            env.pop("COMPARISON_NODE_PREFLIGHT_JOB", None)
            script = ROOT / "scripts/check_comparison_nodes.sh"
            command = f'source "{script}"; source "{script}"; echo trainer-started'
            failed = subprocess.run(["bash", "-c", command], env=dict(env, PROBE_EXIT="73"),
                                    capture_output=True, text=True)
            self.assertNotEqual(failed.returncode, 0)
            self.assertNotIn("trainer-started", failed.stdout)
            self.assertIn("stopping before model initialization", failed.stderr)
            calls.unlink()
            passed = subprocess.run(["bash", "-c", command], env=env, capture_output=True, text=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertIn("trainer-started", passed.stdout)
            self.assertEqual(len(calls.read_text().splitlines()), 1)
            self.assertIn("--nodes=184", calls.read_text())
            self.assertIn("--ntasks-per-node=1", calls.read_text())
            self.assertIn("/usr/bin/timeout -k 5s 30s", calls.read_text())
            passed = subprocess.run(["bash", "-c", command],
                                    env=dict(env, COMPARISON_NODE_PREFLIGHT_JOB="99"),
                                    capture_output=True, text=True)
            self.assertEqual(passed.returncode, 0, passed.stderr)
            self.assertEqual(len(calls.read_text().splitlines()), 2)

    def test_abandoned_extension_lock_is_not_reused_or_removed(self):
        with tempfile.TemporaryDirectory() as directory:
            legacy = Path(directory) / "legacy/cpu_adam"
            legacy.mkdir(parents=True)
            lock = legacy / "lock"
            lock.touch()
            observed = set()
            for job, step, restart in (("100", "0", "0"), ("100", "1", "0"),
                                       ("101", "0", "0"), ("100", "0", "1")):
                local_paths = set()
                for rank in range(8):
                    env = {"SLURM_JOB_ID": job, "SLURM_STEP_ID": step,
                           "SLURM_RESTART_COUNT": restart, "SLURM_PROCID": str(rank),
                           "USER": "tester", "TORCH_EXTENSIONS_DIR": str(legacy.parent)}
                    paths = configure_runtime_environment(environ=env, node_root=directory)
                    extension = paths["TORCH_EXTENSIONS_DIR"]
                    self.assertEqual(env["TORCH_EXTENSIONS_DIR"], extension)
                    self.assertTrue(Path(extension).is_dir())
                    self.assertNotEqual(extension, str(legacy.parent))
                    self.assertEqual(paths, configure_runtime_environment(environ=env, node_root=directory))
                    local_paths.add(extension)
                self.assertEqual(len(local_paths), 1)
                self.assertFalse(observed & local_paths)
                observed.update(local_paths)
            self.assertTrue(lock.exists())

    def test_inkling_allocator_is_set_before_torch_and_other_models_keep_their_settings(self):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("SLURM_") and key not in {"RANK", "WORLD_SIZE", "LOCAL_RANK"}}
        env.update(PYTORCH_ALLOC_CONF="max_split_size_mb:64", PYTORCH_CUDA_ALLOC_CONF="max_split_size_mb:64")
        program = """
import json, os, sys
from scripts.world_model_comparison_runtime import configure_training_environment
metadata = configure_training_environment('inkling')
other = {'PYTORCH_ALLOC_CONF': 'max_split_size_mb:64',
         'PYTORCH_CUDA_ALLOC_CONF': 'max_split_size_mb:128'}
configure_training_environment('gpt_oss_120b', environ=other)
print(json.dumps({'torch_imported': 'torch' in sys.modules,
 'allocator': os.environ['PYTORCH_CUDA_ALLOC_CONF'],
 'alias_present': 'PYTORCH_ALLOC_CONF' in os.environ,
 'recorded_allocator': metadata['PYTORCH_CUDA_ALLOC_CONF'],
 'other_alias': other['PYTORCH_ALLOC_CONF'],
 'other_allocator': other['PYTORCH_CUDA_ALLOC_CONF']}))
"""
        result = subprocess.run([sys.executable, "-c", program], cwd=ROOT, env=env,
                                check=True, capture_output=True, text=True)
        value = json.loads(result.stdout)
        self.assertFalse(value["torch_imported"])
        self.assertFalse(value["alias_present"])
        self.assertEqual(value["allocator"], "max_split_size_mb:256")
        self.assertEqual(value["recorded_allocator"], value["allocator"])
        self.assertEqual(value["other_alias"], "max_split_size_mb:64")
        self.assertEqual(value["other_allocator"], "max_split_size_mb:128")

    def test_sixty_four_ranks_and_job_steps_have_disjoint_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            observed = set()
            for job, step in (("100", "0"), ("100", "1"), ("101", "0")):
                for rank in range(64):
                    env = {"SLURM_JOB_ID": job, "SLURM_STEP_ID": step,
                           "SLURM_PROCID": str(rank), "USER": "tester", "HOME": "/original/home"}
                    paths = configure_miopen_environment(environ=env, node_root=directory)
                    self.assertEqual(env["HOME"], "/original/home")
                    self.assertEqual(paths, configure_miopen_environment(environ=env, node_root=directory))
                    self.assertEqual(len(set(paths.values())), 2)
                    for path in paths.values():
                        self.assertNotIn(path, observed)
                        self.assertTrue(Path(path).is_dir())
                        observed.add(path)
            self.assertEqual(len(observed), 64 * 3 * 2)

    def test_rank_and_non_slurm_process_identity_are_preserved(self):
        with tempfile.TemporaryDirectory() as directory, patch("os.getpid", return_value=12345):
            env = {"RANK": "9", "SLURM_PROCID": "2", "HOME": "/original/home"}
            paths = configure_miopen_environment(environ=env, node_root=directory)
            self.assertIn("/pid-12345/rank-9/", paths["MIOPEN_USER_DB_PATH"])
            self.assertEqual(env["HOME"], "/original/home")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                configure_miopen_environment(environ={"SLURM_JOB_ID": "1", "USER": "../bad"}, node_root=directory)

    def test_exec_wrapper_sets_environment_before_child_imports_and_preserves_arguments(self):
        env = {key: value for key, value in os.environ.items()
               if not key.startswith("SLURM_") and key not in {"RANK", "WORLD_SIZE", "LOCAL_RANK"}}
        env.update(HOME="/original/home", MIOPEN_USER_DB_PATH="/old/shared/path",
                   MIOPEN_CUSTOM_CACHE_DIR="/old/shared/path", TORCH_EXTENSIONS_DIR="/old/extensions")
        program = ("import json,os,pathlib,sys; print(json.dumps({'torch_imported':'torch' in sys.modules,"
                   "'home':os.environ['HOME'],'args':sys.argv[1:],'paths':"
                   "{k:os.environ[k] for k in ('MIOPEN_USER_DB_PATH','MIOPEN_CUSTOM_CACHE_DIR','TORCH_EXTENSIONS_DIR')}}))")
        result = subprocess.run([sys.executable, str(ROOT / "scripts/world_model_comparison_runtime.py"),
                                 "--", sys.executable, "-c", program, "argument with spaces", "literal-$value"],
                                env=env, check=True, capture_output=True, text=True)
        value = json.loads(result.stdout)
        self.assertFalse(value["torch_imported"])
        self.assertEqual(value["home"], "/original/home")
        self.assertEqual(value["args"], ["argument with spaces", "literal-$value"])
        for path in value["paths"].values():
            self.assertTrue(Path(path).is_dir())
            self.assertNotEqual(path, "/old/shared/path")


def gpu_convolution_probe(destination):
    """Exercise the native Inkling MIOpen call on every allocated GPU rank."""
    paths = configure_miopen_environment()
    import torch
    import torch.distributed as dist
    from transformers.models.inkling.modeling_inkling import InklingShortConvolution

    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    world = int(os.environ.get("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1")))
    local = int(os.environ.get("LOCAL_RANK", os.environ.get("SLURM_LOCALID", "0")))
    local = 0 if torch.cuda.device_count() == 1 else local
    os.environ.update(RANK=str(rank), WORLD_SIZE=str(world), LOCAL_RANK=str(local))
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError("The convolution qualification requires ROCm GPUs")
    torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    checks = []
    try:
        torch.manual_seed(137)
        model = InklingShortConvolution(6144, 4, 0, 0).cuda(local).bfloat16()
        for length in (128, 256, 257, 512, 513, 1024):
            dist.barrier()
            inputs = torch.randn(1, length, 6144, device=f"cuda:{local}", dtype=torch.bfloat16, requires_grad=True)
            first = model(inputs)
            loss = first.float().square().mean()
            loss.backward()
            if not (torch.isfinite(loss) and torch.isfinite(inputs.grad).all()
                    and torch.isfinite(model.conv1d.weight.grad).all()):
                raise FloatingPointError("Nonfinite native convolution forward/backward")
            with torch.no_grad():
                second = model(inputs)
                torch.testing.assert_close(first, second, atol=0, rtol=0)
            checks.append({"sequence_length": length, "loss": float(loss)})
            model.zero_grad(set_to_none=True)
            del inputs, first, second, loss
        torch.cuda.synchronize(local)
        records = [None] * world
        cache_files = {name: sorted(str(item.relative_to(path)) for item in Path(path).rglob("*")
                                   if item.is_file()) for name, path in paths.items()}
        dist.all_gather_object(records, {"rank": rank, "runtime_environment": paths, "checks": checks,
            "cache_files": {name: len(files) for name, files in cache_files.items()},
            "cache_file_names": cache_files})
        errors = []
        for name in paths:
            if len({record["runtime_environment"][name] for record in records}) != world:
                errors.append(f"GPU ranks share {name}")
        for record in records:
            if sum(record["cache_files"].values()) < 1:
                errors.append(f"Rank {record['rank']} wrote no isolated MIOpen cache files")
        if rank == 0:
            destination = Path(destination)
            destination.mkdir(parents=True, exist_ok=True)
            with (destination / "miopen_convolution_probe.json").open("x") as output:
                json.dump({"passed": not errors, "diagnostic_only": True, "world_size": world,
                           "errors": errors, "ranks": records}, output, indent=2)
                output.write("\n")
        dist.barrier()
        if errors:
            raise AssertionError("; ".join(errors))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "--gpu-convolution-probe-dir" in sys.argv:
        import argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--gpu-convolution-probe-dir", type=Path, required=True)
        args = parser.parse_args()
        gpu_convolution_probe(args.gpu_convolution_probe_dir)
    else:
        unittest.main()
