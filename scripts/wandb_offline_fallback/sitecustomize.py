"""Offline W&B fallback for comparison training allocations.

world_model_comparison_pipeline.slurm puts this directory on PYTHONPATH, and
Python imports sitecustomize at startup. The first ``import wandb`` then gets a
wrapped ``wandb.init`` that changes only the trainer's primary writer
(``x_label="training"`` in scripts/world_model_comparison_tracking.py).

Before that writer starts, W&B's health endpoint is polled for up to
WANDB_FALLBACK_PROBE_SECONDS. If W&B answers, the run starts online as before.
If it never answers, training continues on an offline W&B run in the same
directory, and ``wandb_offline_fallback-<job>.json`` there records it for
scripts/sync_offline_training_metrics.py, which publishes the metrics after the
training step.

The decision comes before any online attempt because a failed online start
leaves W&B's service process retrying that run, and every later wandb.init in
the process, offline included, then waits forever. If W&B answers the probe but
the online start still fails, the error propagates as before. Offline runs
finish with x_update_finish_state=True; with False, run.finish() never returns.

The fallback lives here, not in world_model_comparison_tracking.py, because
the trainer's files are part of each run's code identity and must stay
byte-for-byte unchanged for a resumed run.
"""
import importlib.abc
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request


def _wandb_answers():
    """Poll W&B's health endpoint (through the job's proxy) until it answers or time runs out."""
    url = os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai").rstrip("/") + "/healthz"
    deadline = time.monotonic() + int(os.environ.get("WANDB_FALLBACK_PROBE_SECONDS", "600"))
    errors = []
    while True:
        try:
            urllib.request.urlopen(url, timeout=20).close()
            return True, errors
        except urllib.error.HTTPError:
            return True, errors  # the server answered, if not with 200
        except Exception as error:  # connection refused, DNS, proxy, or timeout
            errors.append(f"{type(error).__name__}: {error}")
            print(f"W&B health check failed: {errors[-1]}", file=sys.stderr, flush=True)
            if time.monotonic() >= deadline:
                return False, errors
            time.sleep(30)


def _record(kwargs, errors, run):
    job = os.environ.get("SLURM_JOB_ID", str(os.getpid()))
    path = Path(kwargs["dir"]) / f"wandb_offline_fallback-{job}.json"
    path.write_text(json.dumps({
        "schema_version": "mentor-rl-wandb-offline-fallback-v1",
        "run_id": kwargs["id"], "entity": kwargs["entity"], "project": kwargs["project"],
        "job_id": job, "fell_back_at_unix": int(time.time()), "health_check_errors": errors[-5:],
        "offline_run_dir": str(run.settings.sync_dir), "synced": False}, indent=2) + "\n")
    print(f"W&B unreachable; training continues offline. Recorded in {path}", file=sys.stderr, flush=True)


def _wrap(wandb):
    initialize = wandb.init

    def init(*args, **kwargs):
        settings = kwargs.get("settings")
        if getattr(settings, "x_label", None) != "training" or kwargs.get("mode") in {"offline", "disabled"}:
            return initialize(*args, **kwargs)
        answered, errors = _wandb_answers()
        if answered:
            return initialize(*args, **kwargs)
        values = {name: getattr(settings, name) for name in settings.model_fields_set}
        run = initialize(*args, **dict(kwargs, mode="offline",
                                       settings=wandb.Settings(**dict(values, x_update_finish_state=True))))
        _record(kwargs, errors, run)
        return run

    wandb.init = init


class _WandbImportHook(importlib.abc.MetaPathFinder):
    """Wrap wandb.init right after wandb's first import, without importing it early."""

    def find_spec(self, name, path, target=None):
        if name != "wandb":
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None:
            return None  # let the import fail as it would without the hook
        execute = spec.loader.exec_module

        def exec_module(module):
            execute(module)
            _wrap(module)

        spec.loader.exec_module = exec_module
        return spec


if os.environ.get("WANDB_OFFLINE_FALLBACK") == "1" and "wandb" not in sys.modules:
    sys.meta_path.insert(0, _WandbImportHook())
