#!/usr/bin/env python3
"""Exercise repaired Inkling training/resume/export and shared online alarms.

Run once from a two-node Slurm batch shell, never from each GPU rank. This
diagnostic launches only steps inside its existing allocation and cannot submit
jobs or produce a curriculum promotion report.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.world_model_comparison_alarm_allocation import (
    run_alarm_allocation, step_command, step_environment,
)
from scripts.world_model_comparison_handoff import _read_export
from scripts.world_model_comparison_tracking import ALARM_METRICS, COHORT_METRICS, GENERATION_METRICS, GENERATION_STEP, METRIC_NAMES, STEP, TRAIN_METRICS, metric_values
from scripts.world_model_s0_comparison import file_sha256


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


@contextmanager
def tracking_environment(mode):
    keys = ("WANDB_MODE", "WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT", "COMPARISON_ALARM_TINY")
    old = {name: os.environ.get(name) for name in keys}
    os.environ.update(WANDB_MODE=mode, COMPARISON_ALARM_TINY="1")
    os.environ.pop("WANDB_SERVICE", None)
    os.environ.pop("WANDB_SERVICE_TRANSPORT", None)
    try:
        yield
    finally:
        for name, value in old.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_step(nodes, command, log):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("xb", buffering=0) as stream:
        subprocess.run(step_command(nodes, command), cwd=ROOT, env=step_environment(nodes, 2),
                       stdout=stream, stderr=subprocess.STDOUT, check=True)


def verify_export(path):
    report, _ = _read_export(path, allow_tiny=True, allow_incomplete=True)
    if not report["tiny_model"]:
        raise ValueError("The training memory integration probe must use tiny models")
    return report


def verify_roundtrip(original, restored):
    before, after = verify_export(original), verify_export(restored)
    tensor_files = {name: sha for name, sha in before["files"].items() if name.endswith(".safetensors")}
    other = {name: sha for name, sha in after["files"].items() if name.endswith(".safetensors")}
    if not tensor_files or tensor_files != other:
        raise AssertionError("Checkpoint reload/export changed model or adapter tensor bytes")
    for field in ("run_id", "method_id", "model", "mode", "step", "code_sha256", "memory_policy"):
        if before[field] != after[field]:
            raise AssertionError(f"Export-only restoration changed {field}")
    return {"original_export_receipt_sha256": file_sha256(original / "comparison_export.json"),
            "restored_export_receipt_sha256": file_sha256(restored / "comparison_export.json"),
            "exact_tensor_file_hashes": tensor_files}


def checkpoint_metadata(checkpoint, *, frozen=False):
    import torch
    paths = sorted(checkpoint.glob("zero_pp_rank_*_mp_rank_00_model_states.pt"))
    if len(paths) != 8:
        raise AssertionError("Expected eight complete model-state checkpoint shards")
    result = {"global_steps": [], "frozen_fragment_sha256": {}}
    for path in paths:
        state = torch.load(path, map_location="cpu", weights_only=False)
        result["global_steps"].append(state["global_steps"])
        if frozen:
            fragments = state.get("frozen_param_fragments", {})
            if not fragments:
                raise AssertionError("LoRA checkpoint omitted frozen base fragments")
            for name, tensor in fragments.items():
                byte_tensor = tensor.detach().contiguous().view(torch.uint8)
                result["frozen_fragment_sha256"][f"{path.name}:{name}"] = hashlib.sha256(
                    byte_tensor.numpy().tobytes()).hexdigest()
        del state
    return result


def verify_training(training, first_summary, *, mode):
    summary = read(training / "training_summary.json")
    for name in ("run_id", "code_sha256", "matrix_sha256", "cache_key", "memory_policy", "tracking", "alarm_policy"):
        if summary[name] != first_summary[name]:
            raise AssertionError(f"Resume changed {name}")
    if (summary["step"], summary["invocation_updates"], summary["world_size"]) != (6, 5, 8):
        raise AssertionError("Resume did not complete exactly five further optimizer updates")
    if not summary["completed_training"] or (summary["logical_rows_seen"], summary["physical_row_exposures"],
            summary["padding_rows_seen"]) != (93, 96, 3):
        raise AssertionError("Resume changed logical row or padding exposure")
    if summary["curriculum_promotion_eligible"] or summary["sealed_test_opened"]:
        raise AssertionError("A tiny memory probe cannot promote or open sealed tests")
    memory = summary["activation_offload"]
    if memory["attention_modules"] != 2 or memory["checkpoint_modules"] != 2:
        raise AssertionError("Tiny model did not install offload at both layers")
    if not memory["offloaded_tensors"] or not memory["unpacked_tensors"]:
        raise AssertionError("Actual GPU training did not offload and restore saved tensors")
    if summary["runtime_environment"].get("PYTORCH_CUDA_ALLOC_CONF") != "max_split_size_mb:256":
        raise AssertionError("Actual GPU training did not use the qualified allocator policy")
    config = read(training / "deepspeed_config.json")["zero_optimization"]
    if config["offload_param"]["device"] != "cpu" or config["stage3_use_all_reduce_for_fetch_params"] is not True:
        raise AssertionError("Memory repair settings were not used by the trainer")
    metrics = [json.loads(line) for line in (training / "metrics.jsonl").read_text().splitlines()]
    updates = [row for row in metrics if "train/loss" in row]
    if [row["step"] for row in updates] != list(range(1, 7)):
        raise AssertionError("Resume repeated or skipped a training step")
    if sum(row.get("event") == "validation_before_training" for row in metrics) != 1:
        raise AssertionError("Resume repeated initial validation")
    if any(not math.isfinite(row[key]) for row in metrics for key in
           (*TRAIN_METRICS, "train/learning_rate") if row.get(key) is not None):
        raise FloatingPointError("Training emitted nonfinite loss or learning rate")
    observed_losses = {key for row in metrics for key in TRAIN_METRICS if row.get(key) is not None}
    if observed_losses != set(TRAIN_METRICS):
        raise AssertionError("Tiny training did not measure all eight stratified training/validation losses")
    return summary


def verify_alarm(alarms, summary):
    requests = [read(path) for path in sorted((alarms / "requests").glob("step-*.json"))]
    if [row["step"] for row in requests] != list(range(1, 7)):
        raise AssertionError("Alarm snapshots were skipped across checkpoint resume")
    if [row["step"] for row in requests if row["is_final"]] != [6]:
        raise AssertionError("Unexpected final alarm snapshot")
    if any(row["run_id"] != summary["run_id"] or row["wandb"]["run_id"] != summary["run_id"] for row in requests):
        raise AssertionError("Alarm and resumed training run identities differ")
    report_path = alarms / "results/step-000006/report.json"
    report, published, finalized = (read(report_path), read(report_path.parent / "published.json"),
                                   read(alarms / "finalized.json"))
    if not report["is_final"] or report["overall"]["row_count"] != 2:
        raise AssertionError("Final canonical tiny alarm coverage is incomplete")
    if set(report["metrics"]) != set(ALARM_METRICS) or any(not math.isfinite(x) for x in report["metrics"].values()):
        raise AssertionError("Final alarm metrics differ from the seven allowed alarm metrics")
    if set(report["generation_metrics"]) != set(GENERATION_METRICS):
        raise AssertionError("Final alarm lacks S2 v3 generation metrics")
    metric_values(report["generation_metrics"], 6, alarm=True)
    if published != finalized or published["report_sha256"] != file_sha256(report_path):
        raise AssertionError("Final alarm publication is not bound to its report")
    return {"final_report_path": str(report_path), "final_report_sha256": file_sha256(report_path),
            "alarm_request_steps": list(range(1, 7)), "final_alarm_rows": 2}


def verify_online_run(summary, generation_metrics):
    import wandb
    tracking = summary["tracking"]
    path = "/".join((tracking["entity"], tracking["project"], summary["run_id"]))
    absent = {key for key in COHORT_METRICS if generation_metrics[key] is None}
    expected = set(METRIC_NAMES) - absent
    for attempt in range(12):
        remote = wandb.Api(timeout=20).run(path)
        history = list(remote.scan_history(page_size=100))
        names = {key for row in history for key in row
                 if key.startswith(("train/", "eval/", "generation/", "validation/", "alarm/"))}
        train_steps = {row[STEP] for row in history if "train/loss" in row}
        alarm_steps = {row[GENERATION_STEP] for row in history if "generation/structured_accuracy" in row}
        if names == expected and train_steps == set(range(1, 7)) and 6 in alarm_steps and remote.state == "finished":
            return {"wandb_run_url": remote.url, "wandb_remote_state": remote.state,
                    "wandb_metric_names": sorted(names), "declared_metric_names": list(METRIC_NAMES),
                    "absent_cohort_metrics": sorted(absent), "wandb_training_steps": sorted(train_steps),
                    "wandb_alarm_steps": sorted(alarm_steps)}
        time.sleep(5)
    raise AssertionError("Shared online W&B run lacks the S2 v3 metrics, all resumed steps, final alarm, or finished state")


def qualify(output, alarm_run_seconds):
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_NODELIST"):
        raise RuntimeError("Run this diagnostic once inside an existing two-node Slurm allocation")
    nodes = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                           check=True, capture_output=True, text=True).stdout.split()
    if len(nodes) < 2:
        raise RuntimeError("Training/alarm qualification needs two distinct nodes")
    output.mkdir(parents=True, exist_ok=False)
    python = os.environ.get("COMPARISON_PYTHON", sys.executable)
    matrix = ROOT / "config/world_model_s0_model_comparison.json"
    results = []
    for mode in ("lora", "full"):
        method = "inkling-s0-lora-r32" if mode == "lora" else "inkling-s0-full"
        run = output / method
        training, alarms = run / "training", run / "alarms"
        command = [python, str(ROOT / "scripts/train_sft_s0_zero3.py"), "--config", str(matrix),
                   "--method-id", method, "--tiny-model", "--output-dir", str(training)]
        if mode == "full":
            command += ["--alarm-every-updates", "1", "--alarm-root", str(alarms)]
        with tracking_environment("online" if mode == "full" else "disabled"):
            run_step(nodes[:1], [*command, "--max-updates", "1"], run / "initial.log")
            first = read(training / "training_summary.json")
            if first["step"] != 1 or first["completed_training"]:
                raise AssertionError("Initial invocation must stop after one optimizer update")
            checkpoint = training / first["final_checkpoint"]
            first_metadata = checkpoint_metadata(checkpoint, frozen=mode == "lora")
            if first_metadata["global_steps"] != [1] * 8:
                raise AssertionError("Initial checkpoint optimizer step differs across ranks")
            write(run / "initial_checkpoint_metadata.json", first_metadata)
            restored = training / "export-reloaded-step-000001"
            run_step(nodes[:1], [*command, "--resume-from-checkpoint", str(checkpoint),
                     "--export-only", "--export-dir", str(restored)], run / "export_reload.log")
            roundtrip = verify_roundtrip(training / f"export-{checkpoint.name}", restored)
            resumed = [*command, "--max-updates", "6", "--resume-from-checkpoint", str(checkpoint)]
            if mode == "full":
                controller = run_alarm_allocation(matrix_path=matrix, method_id=method,
                    training_command=resumed, alarm_root=alarms, nodes_per_replica=1, replicas=1,
                    training_nodes=1, run_seconds=alarm_run_seconds)
                if not controller["complete"] or not controller["final_complete"]:
                    raise AssertionError("Resumed trainer and final generation alarm did not drain")
            else:
                run_step(nodes[:1], resumed, run / "resume.log")
                controller = None
            summary = verify_training(training, first, mode=mode)
            final_checkpoint = training / summary["final_checkpoint"]
            last_metadata = checkpoint_metadata(final_checkpoint, frozen=mode == "lora")
            if last_metadata["global_steps"] != [6] * 8:
                raise AssertionError("Resumed checkpoint optimizer steps differ across ranks")
            if mode == "lora" and first_metadata["frozen_fragment_sha256"] != last_metadata["frozen_fragment_sha256"]:
                raise AssertionError("Resume changed frozen LoRA base model fragments")
            verify_export(training / f"export-{final_checkpoint.name}")
            result = {"method_id": method, "run_id": summary["run_id"], "training_steps": 6,
                "resumed_updates": 5, "logical_rows": 93, "physical_rows": 96,
                "exact_checkpoint_export_roundtrip": roundtrip,
                "frozen_lora_base_preserved": mode == "lora", "activation_offload": summary["activation_offload"],
                "training_summary_sha256": file_sha256(training / "training_summary.json"),
                "checkpoint_global_steps": last_metadata["global_steps"], "controller": controller}
            if mode == "full":
                result.update(verify_alarm(alarms, summary))
                result.update(verify_online_run(summary, read(alarms / "results/step-000006/report.json")["generation_metrics"]))
            results.append(result)
            write(run / "qualification.json", dict(passed=True, diagnostic_only=True, **result))
            print(json.dumps({"method_id": method, "passed": True, "run_id": summary["run_id"]}), flush=True)
    report = {"passed": True, "diagnostic_only": True, "promotion_eligible": False,
              "sealed_test_opened": False, "training_resume_export_checks": results}
    write(output / "qualification.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alarm-run-seconds", type=int, default=900)
    args = parser.parse_args()
    qualify(args.output_dir.resolve(), args.alarm_run_seconds)
