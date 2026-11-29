#!/usr/bin/env python3
"""Verify native TP8/DP184 pilots, including S1 routing and checkpoint resume.

This diagnostic never submits jobs, changes a training recipe, or qualifies a
checkpoint for curriculum promotion. Full-size inference is a separate check.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.world_model_s0_comparison import file_sha256

ARMS = {"oss120b-s0-full", "oss120b-s1-full", "inkling-s0-lora-r32", "inkling-s0-full"}


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def preflight(config_path, method_id, snapshot_sha256, matrix_sha256, parent_export=None, parent_report=None):
    from scripts.train_sft_s0_zero3 import code_identity
    from scripts.world_model_s0_zero3 import cache_location, load_matrix, read_cache, select_arm

    started = time.monotonic()
    require(method_id in ARMS, "Unsupported native qualification arm")
    require(os.environ.get("SLURM_JOB_ID", "").isdigit(), "A native pilot requires an actual Slurm job")
    require(int(os.environ.get("SLURM_JOB_NUM_NODES", os.environ.get("SLURM_NNODES", "0"))) == 184,
            "Native qualification requires exactly 184 nodes")
    require(int(os.environ.get("SLURM_NTASKS", "0")) == 1472, "Native qualification requires 1472 ranks")
    identity_path = ROOT / "snapshot_identity.json"
    require(file_sha256(identity_path) == snapshot_sha256, "The pinned snapshot identity changed")
    snapshot = read(identity_path)
    require(Path(snapshot["snapshot_path"]).resolve() == ROOT, "Snapshot source path differs from this launcher")
    sources = snapshot["file_sha256"]
    require(bool(sources), "Snapshot has no source inventory")
    for name, digest in sources.items():
        path = ROOT / name
        require(not Path(name).is_absolute() and path.resolve().is_relative_to(ROOT) and name != ".env",
                f"Unexpected frozen source path: {name}")
        require(file_sha256(path) == digest, f"Frozen source changed: {name}")
    config_path = Path(config_path).resolve()
    require(config_path.is_relative_to(ROOT), "Use the matrix copied into this frozen snapshot")
    require(sources.get(str(config_path.relative_to(ROOT))) == matrix_sha256, "Matrix is absent from pinned source inventory")
    matrix, baseline = load_matrix(config_path, matrix_sha256)
    arm = select_arm(matrix, method_id)
    settings, topology = matrix["shared_settings"], arm["proposed_topology"]
    stage = matrix.get("stage", "s0")
    require(stage in {"s0", "s1"}, "Unsupported native qualification stage")
    require((settings["global_batch_size"], settings["num_train_epochs"]) == (184, 3 if stage == "s0" else 1),
            "Native recipe must use batch 184 and its stage's epoch count")
    require((topology["tp"], topology["dp"], topology["pp"], topology["micro_batch_size"],
             topology["gradient_accumulation_steps"]) == (8, 184, 1, 1, 1), "Native topology must be TP8/DP184/GAS1")
    cache_path, cache_identity = cache_location(matrix, baseline, arm["model"])
    pinned_cache = snapshot["cache_contracts"][stage][arm["model"]]
    require(pinned_cache["key"] == cache_path.name and pinned_cache["identity"] == cache_identity
            and Path(pinned_cache["path"]).resolve() == cache_path.resolve(), "Native S0 cache differs from frozen cache contract")
    data, cache_key = read_cache(matrix, baseline, arm["model"], verify_files=True)
    require(len(data["train"]) == baseline["corpus"]["train_rows"], "Native pilot cache has the wrong training rows")
    parent = None
    if stage == "s1":
        from scripts.world_model_comparison_handoff import validate_parent_export
        require(parent_export is not None and parent_report is not None, "S1 qualification requires its validated S0 parent")
        parent = validate_parent_export(Path(parent_export), matrix, arm,
                                       parent_validation_report=Path(parent_report))
    current_code = code_identity()
    require(current_code == snapshot["trainer_code_sha256"], "Trainer source identity differs from frozen receipt")
    return {"passed": True, "job_id": os.environ["SLURM_JOB_ID"], "method_id": method_id,
            "model": arm["model"], "mode": arm["mode"], "stage": stage, "parent": parent,
            "snapshot": str(ROOT), "snapshot_identity_sha256": snapshot_sha256,
            "matrix_path": str(config_path), "matrix_sha256": matrix_sha256,
            "code_sha256": current_code, "cache_key": cache_key,
            "cache_path": str(cache_path.resolve()),
            "cache_manifest_sha256": file_sha256(cache_path / "manifest.json"),
            "train_rows": len(data["train"]), "validation_rows": len(data["validation"]),
            "global_batch_size": 184, "tp_size": 8, "dp_size": 184, "world_size": 1472,
            "epochs": settings["num_train_epochs"],
            "expected_full_updates": math.ceil(len(data["train"]) / 184) * settings["num_train_epochs"],
            "verification_seconds": time.monotonic() - started}


def estimate_s0_walltime(summary, update_seconds, *, alarm_every_updates=90):
    """Extrapolate disjoint measured phases; a slow estimate does not fail training."""
    require(len(update_seconds) == 3 and all(math.isfinite(x) and x > 0 for x in update_seconds),
            "Expected three positive finite optimizer-update timings")
    seconds, counts = summary["phase_seconds"], summary["phase_counts"]
    for name in ("initialization", "initial_validation", "validation", "checkpoint", "export", "training"):
        require(type(counts.get(name)) is int and counts[name] > 0, f"Missing measured phase count: {name}")
        require(isinstance(seconds.get(name), (int, float)) and math.isfinite(seconds[name]) and seconds[name] > 0,
                f"Missing positive finite phase timing: {name}")
    require(counts["initialization"] == counts["initial_validation"] == 1 and counts["training"] == 3,
            "Native pilot phase counts do not describe one fresh three-update run")
    require(counts["validation"] == 1 and counts["checkpoint"] == 2 and counts["export"] == 1,
            "Pilot must have one stop-validation, its checkpoint plus final duplicate-save, and one export")
    require(alarm_every_updates == 90, "S0 extrapolation requires the frozen 90-update alarm cadence")
    components = {
        "initialization": float(seconds["initialization"]),
        "initial_validation": float(seconds["initial_validation"]),
        "training_270_updates": max(update_seconds) * 270,
        "three_epoch_validations": seconds["validation"] / counts["validation"] * 3,
        # The final save reuses the checkpoint just written by stop-validation.
        # Excluding that duplicate from the denominator avoids underestimating IO.
        "three_epoch_checkpoints": seconds["checkpoint"] / (counts["checkpoint"] - 1) * 3,
        "three_generation_exports": seconds["export"] / counts["export"] * 3,
    }
    raw_seconds = sum(components.values())
    estimate = raw_seconds * 1.3
    recommended = next((hours for hours in (2, 4, 6, 12) if estimate <= hours * 3600), None)
    return {"target_stage": "s0", "target_updates": 270, "epochs": 3,
            "global_batch_size": 184, "alarm_every_updates": 90,
            "observed_update_seconds": update_seconds, "update_seconds_used": max(update_seconds),
            "measured_phase_seconds": seconds, "measured_phase_counts": counts,
            "estimated_components_seconds": components, "unmargined_seconds": raw_seconds,
            "safety_multiplier": 1.3, "estimated_seconds": estimate,
            "estimated_hours": estimate / 3600, "recommended_walltime_hours": recommended,
            "exceeds_12_hours": recommended is None,
            "excluded_separate_jobs": ["generation alarm evaluation/drain", "selected-checkpoint export",
                                       "full structured validation and sealed evaluation"],
            "limitations": "Three native S0 updates are a conservative sample, not a throughput guarantee; S1/S2 sequence lengths and corpus sizes require separate estimates."}


def verify_native(training_dir, preflight_report):
    from scripts.train_sft_s0_zero3 import code_identity
    from scripts.world_model_comparison_handoff import _read_export
    from scripts.world_model_comparison_tracking import TRAIN_METRICS

    training = Path(training_dir).resolve()
    summary_path = training / "training_summary.json"
    summary = read(summary_path)
    is_s1 = preflight_report["stage"] == "s1"
    step = 4 if is_s1 else 3
    expected = {"step": step, "invocation_updates": 1 if is_s1 else 3, "world_size": 1472, "global_batch_size": 184,
                "logical_rows_seen": 552, "row_exposures": 552, "physical_row_exposures": 552,
                "padding_rows_seen": 0, "total_training_steps": 270, "updates_per_epoch": 90,
                "completed_training": False, "stopped_for_walltime": False,
                "tiny_model": False, "execution_device": "rocm", "curriculum_promotion_eligible": False,
                "sealed_test_opened": False, "initialization": None}
    if is_s1:
        expected.update(logical_rows_seen=step * 184, row_exposures=step * 184, physical_row_exposures=step * 184,
            total_training_steps=preflight_report["expected_full_updates"],
            updates_per_epoch=preflight_report["expected_full_updates"], initialization=preflight_report["parent"],
            activation_checkpointing="reentrant_with_routing_replay_v2")
    for key, value in expected.items():
        require(summary.get(key) == value, f"Native training summary has unexpected {key}")
    for key in ("method_id", "model", "mode", "stage", "matrix_sha256", "cache_key", "code_sha256"):
        require(summary.get(key) == preflight_report[key], f"Native run differs from preflight: {key}")
    require(code_identity() == preflight_report["code_sha256"], "Trainer files changed during native training")
    require(summary["run_id"].endswith("-" + preflight_report["job_id"]), "Training run belongs to a different job")
    require(summary["parallelism"]["tp_size"] == 8 and summary["parallelism"]["dp_size"] == 184,
            "Actual trainer did not use TP8/DP184")
    config = read(training / "deepspeed_config.json")
    require((config["train_batch_size"], config["train_micro_batch_size_per_gpu"],
             config["gradient_accumulation_steps"], config["zero_optimization"]["stage"]) == (184, 1, 1, 3),
            "Actual DeepSpeed configuration differs from qualified topology")
    identity = read(training / "run_identity.json")
    for key in ("code_sha256", "matrix_sha256", "cache_key", "parallelism", "method_id", "model", "mode"):
        require(identity[key] == summary[key], f"Training changed its initial identity: {key}")
    metrics_path = training / "metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    updates = [row for row in metrics if "train/loss" in row]
    require([row["step"] for row in updates] == list(range(1, step + 1)), "Native pilot repeated or skipped optimizer updates")
    if is_s1:
        require(identity["tracking"]["mode"] == "disabled", "Qualification must stay local")
        require(len(identity.get("diagnostic_longest_batch") or []) == 184, "S1 qualification omitted longest-sequence coverage")
        replay = summary.get("routing_replay") or {}
        require(replay.get("forwards", 0) > 0 and replay.get("forwards") == replay.get("replays"),
                "Resumed S1 did not replay every checkpointed layer")
        resumed = read(training.parent / "resume_source.json")
        require(resumed["step"] == 3 and resumed["run_id"] == summary["run_id"], "Resume did not start from this pilot's step three")
        restored = summary.get("resume_verification") or {}
        require(restored.get("global_steps") == 3 and restored.get("optimizer_steps") == [3],
                "Native resume did not restore actual Adam update counters")
    observed = {key for row in metrics for key in TRAIN_METRICS if row.get(key) is not None}
    require(observed == set(TRAIN_METRICS), "Native pilot did not measure all eight stratified loss curves")
    for row in metrics:
        for key in (*TRAIN_METRICS, "train/learning_rate"):
            if row.get(key) is not None:
                require(isinstance(row[key], (int, float)) and math.isfinite(row[key]), f"Nonfinite native metric: {key}")
    checkpoint = training / summary["final_checkpoint"]
    require(checkpoint.parent == training and checkpoint.name == f"checkpoint-step-{step:06d}",
            "Native final checkpoint has the wrong optimizer step")
    require((checkpoint / "CHECKPOINT_COMPLETE").read_text().strip() == "complete", "Native checkpoint is incomplete")
    state = read(checkpoint / "comparison_state.json")
    for key in ("step", "run_id", "code_sha256", "matrix_sha256", "cache_key", "parallelism"):
        require(state[key] == summary[key], f"Checkpoint state differs from training summary: {key}")
    export_path = training / f"export-{checkpoint.name}"
    export, receipt_sha = _read_export(export_path, allow_incomplete=True)
    for key in ("step", "run_id", "method_id", "model", "mode", "code_sha256", "matrix_sha256", "cache_key", "parallelism"):
        require(export[key] == summary[key], f"Canonical export differs from trained checkpoint: {key}")
    require(export["tiny_model"] is False and export["completed_training"] is False
            and not export.get("training_run_completed", False), "Native pilot export incorrectly claims a complete training run")
    require(export["weight_layout"] == ("peft_adapter" if summary["mode"] == "lora" else "native_model_state_dict"),
            "Native pilot exported an unsupported tensor layout")
    timings = [float(row["train/update_seconds"]) for row in updates]
    estimate = None if is_s1 else estimate_s0_walltime(summary, timings)
    return {"passed": True, "diagnostic_only": True, "promotion_eligible": False, "sealed_test_opened": False,
            "schema_version": "mentor-rl-native-tp184-qualification-v1",
            "created_at_utc": datetime.now(timezone.utc).isoformat(), "job_id": preflight_report["job_id"],
            "method_id": summary["method_id"], "model": summary["model"], "mode": summary["mode"],
            "run_id": summary["run_id"], "snapshot": str(ROOT),
            "snapshot_identity_sha256": preflight_report["snapshot_identity_sha256"],
            "matrix_sha256": summary["matrix_sha256"], "code_sha256": summary["code_sha256"],
            "cache_key": summary["cache_key"], "cache_manifest_sha256": preflight_report["cache_manifest_sha256"],
            "tp_size": 8, "dp_size": 184, "world_size": 1472, "global_batch_size": 184,
            "optimizer_updates": step, "logical_rows_seen": step * 184, "loss_metric_names": sorted(observed),
            "training_dir": str(training), "training_summary_path": str(summary_path),
            "training_summary_sha256": file_sha256(summary_path),
            "metrics_path": str(metrics_path), "metrics_sha256": file_sha256(metrics_path),
            "checkpoint_path": str(checkpoint), "checkpoint_state_sha256": file_sha256(checkpoint / "comparison_state.json"),
            "checkpoint_complete_sha256": file_sha256(checkpoint / "CHECKPOINT_COMPLETE"),
            "export_path": str(export_path), "export_receipt_sha256": receipt_sha,
            "export_files_verified": len(export["files"]), "preflight": preflight_report,
            "s0_walltime_estimate": estimate,
            "recommended_walltime_hours": estimate["recommended_walltime_hours"] if estimate else 12,
            "exceeds_12_hours": estimate["exceeds_12_hours"] if estimate else None,
            "limitation": "This verifies native training and canonical artifacts only. Full-size export-bound inference and curriculum gates remain separate prerequisites."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method-id", required=True, choices=sorted(ARMS))
    parser.add_argument("--snapshot-sha256", required=True)
    parser.add_argument("--matrix-sha256", required=True)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--parent-export", type=Path)
    parser.add_argument("--parent-validation-report", type=Path)
    args = parser.parse_args()
    if args.preflight_only:
        result = preflight(args.config, args.method_id, args.snapshot_sha256, args.matrix_sha256,
                           args.parent_export, args.parent_validation_report)
    else:
        require(args.preflight_report is not None, "Post-training verification requires its actual preflight report")
        report = read(args.preflight_report)
        require(report["snapshot_identity_sha256"] == args.snapshot_sha256
                and report["matrix_sha256"] == args.matrix_sha256 and report["method_id"] == args.method_id
                and report["job_id"] == os.environ.get("SLURM_JOB_ID"), "Preflight report belongs to a different launch")
        result = verify_native(args.training_dir, report)
        result["preflight_report_path"] = str(args.preflight_report.resolve())
        result["preflight_report_sha256"] = file_sha256(args.preflight_report)
    write_new(args.output, result)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
