#!/usr/bin/env python3
"""Qualify TP8/DP2 training, native exports, parent handoff, and shared alarms.

Run once from a two-node batch shell. All GPU work stays inside that allocation;
every model is tiny, every corpus panel is training/validation, and no scheduler
submission or curriculum promotion occurs here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.qualify_inkling_training_memory import (
    read, write, run_step, tracking_environment, verify_export, verify_roundtrip,
    verify_alarm, verify_online_run,
)
from scripts.train_sft_s0_zero3 import code_identity
from scripts.world_model_comparison_alarm_allocation import run_alarm_allocation
from scripts.world_model_comparison_tracking import (
    METRIC_NAMES, TRAIN_METRICS, TRACKING_SCHEMA, STEP, GENERATION_STEP,
)
from scripts.world_model_s0_comparison import file_sha256

METHODS = ("oss120b-s0-full", "inkling-s0-lora-r32", "inkling-s0-full")
PARENT_METHODS = ("oss120b-s0-full", "inkling-s0-lora-r32")
TP, DP, WORLD = 8, 2, 16


def checkpoint_files(checkpoint):
    """Require the complete Cartesian DP/MP checkpoint grid, not mp_rank_00 only."""
    checkpoint = Path(checkpoint)
    patterns = {
        "model": ("zero_pp_rank_*_mp_rank_*_model_states.pt",
                  r"zero_pp_rank_(\d+)_mp_rank_(\d+)_model_states\.pt"),
        "optimizer": ("*zero_pp_rank_*_mp_rank_*_optim_states.pt",
                      r"(?:bf16_)?zero_pp_rank_(\d+)_mp_rank_(\d+)_optim_states\.pt"),
    }
    expected = {(dp, tp) for dp in range(DP) for tp in range(TP)}
    result = {}
    for kind, (glob, pattern) in patterns.items():
        files = sorted(checkpoint.glob(glob))
        matches = [re.fullmatch(pattern, path.name) for path in files]
        if any(match is None for match in matches):
            raise AssertionError(f"Unexpected {kind} checkpoint filename")
        pairs = [(int(match[1]), int(match[2])) for match in matches]
        if len(files) != WORLD or set(pairs) != expected:
            raise AssertionError(f"Expected all sixteen DP2/MP8 {kind} checkpoint shards")
        result[kind] = files
    if not (checkpoint / "CHECKPOINT_COMPLETE").is_file():
        raise AssertionError("Checkpoint lacks its atomic completion marker")
    if len(list(checkpoint.glob("rng-rank-*.pt"))) != WORLD:
        raise AssertionError("Checkpoint omitted per-rank RNG state")
    return result


def checkpoint_metadata(checkpoint, *, frozen=False):
    import torch
    files = checkpoint_files(checkpoint)
    result = {"model_global_steps": [], "optimizer_steps": {}, "frozen_fragment_sha256": {},
              "model_files": [path.name for path in files["model"]],
              "optimizer_files": [path.name for path in files["optimizer"]]}
    for path in files["model"]:
        state = torch.load(path, map_location="cpu", weights_only=False)
        result["model_global_steps"].append(state["global_steps"])
        if frozen:
            fragments = state.get("frozen_param_fragments", {})
            if not fragments:
                raise AssertionError("LoRA checkpoint omitted frozen base fragments")
            for name, tensor in fragments.items():
                data = tensor.detach().contiguous().view(torch.uint8).numpy().tobytes()
                result["frozen_fragment_sha256"][f"{path.name}:{name}"] = hashlib.sha256(data).hexdigest()
        del state
    for path in files["optimizer"]:
        state = torch.load(path, map_location="cpu", weights_only=False)["optimizer_state_dict"]
        if state["partition_count"] != DP:
            raise AssertionError("Optimizer checkpoint has a different data-parallel partition count")
        entries = state["optimizer_state_dict"]["state"]
        if not entries or any("step" not in entry for entry in entries.values()):
            raise AssertionError("CPUAdam checkpoint lacks actual optimizer step state")
        result["optimizer_steps"][path.name] = sorted({int(entry["step"]) for entry in entries.values()})
        del state
    return result


def require_steps(metadata, step):
    if (metadata["model_global_steps"] != [step] * WORLD
            or any(values != [step] for values in metadata["optimizer_steps"].values())):
        raise AssertionError(f"Model/CPUAdam checkpoint shards disagree with optimizer step {step}")


def verify_training(training, first, expected_code):
    summary = read(training / "training_summary.json")
    for name in ("run_id", "code_sha256", "matrix_sha256", "cache_key", "memory_policy",
                 "tracking", "alarm_policy", "parallelism", "loss_telemetry"):
        if summary[name] != first[name]:
            raise AssertionError(f"TP checkpoint resume changed {name}")
    if summary["code_sha256"] != expected_code:
        raise AssertionError("Training sources differ from the frozen qualification sources")
    parallel = summary["parallelism"]
    if (summary["world_size"], parallel["tp_size"], parallel["dp_size"]) != (WORLD, TP, DP):
        raise AssertionError("Tiny training did not use TP8/DP2 across sixteen GPU ranks")
    if (summary["step"], summary["invocation_updates"], summary["total_training_steps"],
            summary["updates_per_epoch"], summary["global_batch_size"]) != (6, 5, 6, 2, 4):
        raise AssertionError("Resume did not preserve the six-update logical batch-four schedule")
    if (summary["logical_rows_seen"], summary["physical_row_exposures"],
            summary["padding_rows_seen"]) != (21, 24, 3) or not summary["completed_training"]:
        raise AssertionError("TP replicated ranks changed real or padding example exposure")
    if summary["curriculum_promotion_eligible"] or summary["sealed_test_opened"]:
        raise AssertionError("Tiny qualification cannot promote a checkpoint or open sealed tests")
    if (summary["tracking"]["schema_version"] != TRACKING_SCHEMA
            or set(summary["tracking"]["metrics"]) != set(METRIC_NAMES)):
        raise AssertionError("Tiny training did not declare the S2 v3 eighteen-metric standard")
    config = read(training / "deepspeed_config.json")
    if (config["train_batch_size"], config["gradient_accumulation_steps"],
            config["train_micro_batch_size_per_gpu"]) != (4, 2, 1):
        raise AssertionError("DeepSpeed used global GPU count instead of DP replica count for batch math")
    metrics = [json.loads(line) for line in (training / "metrics.jsonl").read_text().splitlines()]
    updates = [row for row in metrics if "train/loss" in row]
    if [row["step"] for row in updates] != list(range(1, 7)):
        raise AssertionError("TP resume repeated or skipped a logged optimizer update")
    if sum(row.get("event") == "validation_before_training" for row in metrics) != 1:
        raise AssertionError("TP resume repeated initial validation")
    observed = {key for row in metrics for key in TRAIN_METRICS if row.get(key) is not None}
    if observed != set(TRAIN_METRICS):
        raise AssertionError("Tiny panel did not measure all eight training/validation loss curves")
    if any(not math.isfinite(row[key]) for row in metrics for key in (*TRAIN_METRICS, "train/learning_rate")
           if row.get(key) is not None):
        raise FloatingPointError("TP training emitted nonfinite telemetry")
    if summary["model"] == "inkling":
        memory = summary["activation_offload"]
        if not memory["offloaded_tensors"] or not memory["unpacked_tensors"] or memory["live_host_bytes"]:
            raise AssertionError("Inkling TP training failed to exercise/release activation offload")
        if summary["runtime_environment"].get("PYTORCH_CUDA_ALLOC_CONF") != "max_split_size_mb:256":
            raise AssertionError("Inkling TP training changed the qualified allocator policy")
        zero = config["zero_optimization"]
        if zero["offload_param"]["device"] != "cpu" or zero["stage3_use_all_reduce_for_fetch_params"] is not True:
            raise AssertionError("Inkling TP did not use the qualified CPU-offload/fetch policy")
    return summary


def trainer_command(python, stage, method, training):
    return [python, str(ROOT / "scripts/train_sft_s0_zero3.py"), "--config",
            str(ROOT / f"config/world_model_{stage}_model_comparison.json"), "--method-id", method,
            "--tiny-model", "--tensor-parallel-size", str(TP), "--output-dir", str(training)]


def qualify_arm(output, nodes, python, method, expected_code, alarm_seconds):
    run = output / method
    training, alarms = run / "training", run / "alarms"
    online = method == "inkling-s0-full"
    lora = "-lora-" in method
    command = trainer_command(python, "s0", method, training)
    if online:
        command += ["--alarm-every-updates", "1", "--alarm-root", str(alarms)]
    phase_wall = {}
    def launch(name, arguments):
        started = time.monotonic()
        run_step(nodes, arguments, run / f"{name}.log")
        phase_wall[name] = time.monotonic() - started
    with tracking_environment("online" if online else "disabled"):
        launch("initial", [*command, "--max-updates", "1"])
        first = read(training / "training_summary.json")
        if first["step"] != 1 or first["completed_training"]:
            raise AssertionError("Initial TP invocation must stop after one update")
        checkpoint = training / first["final_checkpoint"]
        first_metadata = checkpoint_metadata(checkpoint, frozen=lora)
        require_steps(first_metadata, 1)
        write(run / "initial_checkpoint_metadata.json", first_metadata)
        restored = training / "export-reloaded-step-000001"
        launch("export_reload", [*command, "--resume-from-checkpoint", str(checkpoint),
                                 "--export-only", "--export-dir", str(restored)])
        roundtrip = verify_roundtrip(training / f"export-{checkpoint.name}", restored)
        launch("resume", [*command, "--max-updates", "6", "--resume-from-checkpoint", str(checkpoint)])
        summary = verify_training(training, first, expected_code)
        checkpoint = training / summary["final_checkpoint"]
        final_metadata = checkpoint_metadata(checkpoint, frozen=lora)
        require_steps(final_metadata, 6)
        if lora and first_metadata["frozen_fragment_sha256"] != final_metadata["frozen_fragment_sha256"]:
            raise AssertionError("TP LoRA changed frozen base fragments across checkpoint resume")
        write(run / "final_checkpoint_metadata.json", final_metadata)
        exported = training / f"export-{checkpoint.name}"
        export = verify_export(exported)
        if not export["completed_training"] or export.get("parallelism") != summary["parallelism"]:
            raise AssertionError("Final native export lost completed training or TP identity")
        result = {"method_id": method, "passed": True, "run_id": summary["run_id"],
            "world_size": WORLD, "tp_size": TP, "dp_size": DP,
            "training_steps": 6, "resumed_updates": 5, "logical_rows": 21, "physical_rows": 24,
            "padding_rows": 3, "checkpoint_global_steps": final_metadata["model_global_steps"],
            "optimizer_steps": final_metadata["optimizer_steps"], "frozen_lora_base_preserved": lora,
            "exact_checkpoint_export_roundtrip": roundtrip,
            "training_summary_sha256": file_sha256(training / "training_summary.json"),
            "final_export": str(exported), "final_export_sha256": file_sha256(exported / "comparison_export.json"),
            "phase_wall_seconds": phase_wall, "trainer_phase_seconds": summary["phase_seconds"],
            "code_sha256": summary["code_sha256"]}
        if online:
            started = time.monotonic()
            controller = run_alarm_allocation(
                matrix_path=ROOT / "config/world_model_s0_model_comparison.json", method_id=method,
                training_command=None, alarm_root=alarms, nodes_per_replica=1, replicas=2,
                training_nodes=0, run_seconds=alarm_seconds)
            if not controller["complete"] or not controller["final_complete"]:
                raise AssertionError("Separate alarm-only phase did not drain the canonical final panel")
            result["phase_wall_seconds"]["alarm_drain"] = time.monotonic() - started
            result["controller"] = controller
            result.update(verify_alarm(alarms, summary))
            result.update(verify_online_run(summary, read(alarms / "results/step-000006/report.json")["generation_metrics"]))
        write(run / "qualification.json", dict(result, diagnostic_only=True, promotion_eligible=False,
                                               sealed_test_opened=False))
        return result


def qualify_parent(output, nodes, python, parent, expected_code):
    method = parent["method_id"].replace("-s0-", "-s1-")
    run = output / method
    training = run / "training"
    command = trainer_command(python, "s1", method, training)
    started = time.monotonic()
    with tracking_environment("disabled"):
        run_step(nodes, [*command, "--parent-export", parent["final_export"], "--max-updates", "1"],
                 run / "parent_handoff.log")
    summary = read(training / "training_summary.json")
    identity = summary["initialization"]
    if (identity["parent_export_sha256"] != parent["final_export_sha256"]
            or identity["run_id"] != parent["run_id"] or identity["method_id"] != parent["method_id"]
            or identity["stage"] != "s0" or identity["validation"] != {"skipped_for_tiny_test": True}):
        raise AssertionError("S1 did not bind the completed same-arm S0 parent export")
    if (summary["step"], summary["invocation_updates"], summary["logical_rows_seen"],
            summary["world_size"], summary["parallelism"]["tp_size"], summary["parallelism"]["dp_size"]) != (1, 1, 4, WORLD, TP, DP):
        raise AssertionError("S1 parent handoff did not start a fresh TP8/DP2 optimizer")
    if summary["code_sha256"] != expected_code or summary["sealed_test_opened"]:
        raise AssertionError("S1 parent handoff changed code identity or opened sealed tests")
    metadata = checkpoint_metadata(training / summary["final_checkpoint"], frozen="-lora-" in method)
    require_steps(metadata, 1)
    result = {"passed": True, "method_id": method, "run_id": summary["run_id"],
              "parent_identity": identity, "fresh_optimizer_steps": metadata["model_global_steps"],
              "optimizer_steps": metadata["optimizer_steps"], "wall_seconds": time.monotonic() - started,
              "training_summary_sha256": file_sha256(training / "training_summary.json")}
    write(run / "qualification.json", dict(result, diagnostic_only=True, promotion_eligible=False,
                                           sealed_test_opened=False))
    return result


def qualify(output, alarm_seconds):
    if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("SLURM_JOB_NODELIST"):
        raise RuntimeError("Run once inside the two-node GPU qualification allocation")
    nodes = subprocess.run(["scontrol", "show", "hostnames", os.environ["SLURM_JOB_NODELIST"]],
                           check=True, capture_output=True, text=True).stdout.split()
    if len(nodes) != 2:
        raise RuntimeError("TP8/DP2 qualification requires exactly two allocated nodes")
    output.mkdir(parents=True, exist_ok=False)
    python = os.environ.get("COMPARISON_PYTHON", sys.executable)
    expected_code = code_identity()
    results, handoffs, errors = [], [], []
    for method in METHODS:
        try:
            results.append(qualify_arm(output, nodes, python, method, expected_code, alarm_seconds))
        except Exception as error:
            errors.append(f"{method}: {type(error).__name__}: {error}")
            write(output / method / "qualification.json", {"passed": False, "error": errors[-1],
                  "traceback": traceback.format_exc(), "diagnostic_only": True, "promotion_eligible": False})
        print(json.dumps({"method_id": method, "passed": bool(results and results[-1]["method_id"] == method)}), flush=True)
    for method in PARENT_METHODS:
        parent = next((row for row in results if row["method_id"] == method), None)
        if parent is None:
            errors.append(f"{method}: S1 handoff unavailable because S0 qualification failed")
            continue
        try:
            handoffs.append(qualify_parent(output, nodes, python, parent, expected_code))
        except Exception as error:
            errors.append(f"{method} S1 handoff: {type(error).__name__}: {error}")
    report = {"passed": not errors, "job_id": os.environ["SLURM_JOB_ID"], "snapshot": str(ROOT),
              "diagnostic_only": True, "promotion_eligible": False, "sealed_test_opened": False,
              "world_size": WORLD, "tp_size": TP, "dp_size": DP, "training_global_batch_size": 4,
              "code_sha256": expected_code, "tracking_schema": TRACKING_SCHEMA,
              "declared_metric_names": list(METRIC_NAMES), "training_axis": STEP, "generation_axis": GENERATION_STEP,
              "training_resume_export_checks": results, "parent_handoffs": handoffs, "errors": errors,
              "limitation": "Tiny models qualify TP/DP state handling and telemetry; native184-node throughput and full-model memory still require dedicated pilots."}
    write(output / "qualification.json", report)
    if errors:
        raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--alarm-run-seconds", type=int, default=900)
    args = parser.parse_args()
    qualify(args.output_dir.resolve(), args.alarm_run_seconds)
