#!/usr/bin/env python3
"""Queue repaired Inkling S0 runs behind real-weight and native qualification.

Requires the committed snapshot produced by launch.py. The two production
runs retain batch 184 and three S0 epochs; only the loading-only diagnostic
uses a smaller allocation. Every scheduler submission is recorded as it occurs.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ARMS = ("inkling-s0-lora-r32", "inkling-s0-full")
NATIVE_LAUNCHER = "diagnostics/model_comparison_production/tp184_transition/native_pilot.slurm"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def submit(snapshot, receipt_dir, label, *, nodes, hours, script, environment, dependency=None):
    command = ["sbatch", "--parsable", "--partition=batch", "--account=SYB114",
               f"--nodes={nodes}", f"--ntasks={nodes * 8}", "--ntasks-per-node=8",
               "--gpus-per-node=8", "--cpus-per-task=7", f"--time={hours}:00:00",
               f"--job-name={label}", "--export=ALL"]
    if dependency:
        command.append(f"--dependency=afterok:{dependency}")
    command.append(str(snapshot / script))
    env = dict(os.environ, **{key: str(value) for key, value in environment.items()})
    env["SBATCH_KILL_ON_INVALID_DEP"] = "yes"
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT"):
        env.pop(name, None)
    result = subprocess.run(command, cwd=snapshot, env=env, check=True, capture_output=True, text=True)
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise ValueError(f"Unrecognized scheduler response: {result.stdout}")
    receipt = dict(job_id=job_id, label=label, command=command, cwd=str(snapshot),
                   environment=environment, dependency=dependency,
                   submitted_at_utc=datetime.now(timezone.utc).isoformat())
    write_new(receipt_dir / f"{job_id}.json", receipt)
    print(json.dumps(dict(submitted=job_id, label=label, dependency=dependency)), flush=True)
    return job_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--receipt-dir", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    snapshot = args.snapshot.resolve()
    identity_path = snapshot / "snapshot_identity.json"
    identity = read(identity_path)
    if Path(identity["snapshot_path"]).resolve() != snapshot:
        raise ValueError("Snapshot identity points to a different directory")
    for name, digest in identity["file_sha256"].items():
        if sha(snapshot / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    for name in (NATIVE_LAUNCHER, "world_model_comparison_load_check.slurm",
                 "world_model_comparison_inference_diagnostic.slurm",
                 "scripts/qualify_comparison_weight_load.py",
                 "diagnostics/model_comparison_production/s0_validation_inkling_prompt.txt"):
        if name not in identity["file_sha256"]:
            raise ValueError(f"Required source is not pinned: {name}")
    sys.path.insert(0, str(snapshot))
    from scripts.world_model_s0_zero3 import load_matrix, select_arm
    from scripts.world_model_comparison_pipeline import submit as submit_production, verify_plan
    matrix_path = snapshot / "config/world_model_s0_model_comparison.json"
    matrix, _ = load_matrix(matrix_path)
    for arm_id in ARMS:
        arm = select_arm(matrix, arm_id)
        if (arm["proposed_topology"]["tp"], arm["proposed_topology"]["dp"],
                matrix["shared_settings"]["global_batch_size"], matrix["shared_settings"]["num_train_epochs"]) != (8, 184, 184, 3):
            raise ValueError("The repaired production recipe must retain TP8/DP184, batch184, and three S0 epochs")
    if args.dry_run:
        print(json.dumps(dict(snapshot=str(snapshot), arms=ARMS,
             chain="16-node real-weight check -> per-arm 184-node native pilot -> 16-node export inference -> 184-node S0",
             source_files=len(identity["file_sha256"]), output_root=str(args.output_root.resolve()))))
        return
    previous_path = Path(identity["source_repository"]) / "diagnostics/model_comparison_production/tp184_transition/production_plan.json"
    previous = read(previous_path)
    required_policies = ("evaluation", "max_evaluation_allocations", "max_alarm_drain_allocations",
                         "training_allocation", "generation_alarms")
    for key in required_policies:
        if key not in previous:
            raise ValueError(f"Previous production policy is missing: {key}")
    receipt_dir = args.receipt_dir.resolve()
    if receipt_dir.exists() or args.output_root.exists():
        raise FileExistsError("Use fresh receipts and production outputs")
    receipt_dir.mkdir(parents=True)
    output = args.output_root.resolve()
    write_new(receipt_dir / "launch_identity.json", dict(snapshot=str(snapshot),
              snapshot_identity_sha256=sha(identity_path), source_commit=identity.get("source_git_commit"),
              source_repository=identity["source_repository"], output_root=str(output)))
    load_report = receipt_dir / "real_weight_load.json"
    loader = submit(snapshot, receipt_dir, "inkling_tp8_load_fixed", nodes=16, hours=2,
        script="world_model_comparison_load_check.slurm",
        environment=dict(METHOD_ID="inkling-s0-full", OUTPUT=str(load_report), WANDB_MODE="disabled"))
    jobs = {}
    native_root = receipt_dir / "native_pilots"
    prompt = snapshot / "diagnostics/model_comparison_production/s0_validation_inkling_prompt.txt"
    for arm in ARMS:
        pilot = submit(snapshot, receipt_dir, f"fixed_{arm}_pilot", nodes=184, hours=12,
            script=NATIVE_LAUNCHER, dependency=loader,
            environment=dict(METHOD_ID=arm, MATRIX_SHA256=sha(matrix_path),
                RUN_CONFIG=str(matrix_path),
                SNAPSHOT_IDENTITY_SHA256=sha(identity_path), NATIVE_OUTPUT_ROOT=str(native_root), WANDB_MODE="disabled"))
        directory = native_root / arm / f"job-{pilot}"
        export = directory / "training/export-checkpoint-step-000003"
        inference_path = directory / "inference.json"
        inference = submit(snapshot, receipt_dir, f"fixed_{arm}_inference", nodes=16, hours=2,
            script="world_model_comparison_inference_diagnostic.slurm", dependency=pilot,
            environment=dict(DIAGNOSTIC_METHOD_ID=arm, DIAGNOSTIC_EXPORT_DIR=str(export),
                DIAGNOSTIC_PROMPT_FILE=str(prompt), DIAGNOSTIC_OUTPUT=str(inference_path), WANDB_MODE="disabled"))
        jobs[arm] = dict(pilot_job_id=pilot, inference_job_id=inference,
            qualification_path=str(directory / "qualification.json"), export_path=str(export),
            inference_path=str(inference_path), summary_path=str(directory / "training/training_summary.json"))
    plan = {key: previous[key] for key in required_policies}
    plan.update(schema_version="mentor-rl-tp184-inkling-s0-recovery-v1",
        created_at_utc=datetime.now(timezone.utc).isoformat(), snapshot=str(snapshot),
        snapshot_identity_sha256=sha(identity_path), source_commit=identity.get("source_git_commit"),
        source_sha256=dict(identity["file_sha256"], **{"snapshot_identity.json": sha(identity_path)}),
        output_root=str(output), arms=list(ARMS),
        requested_runs=[dict(stage="s0", method_id=arm) for arm in ARMS],
        training_walltime_hours={arm: 12 for arm in ARMS}, max_training_allocations=1,
        qualification_dependencies={arm: jobs[arm]["inference_job_id"] for arm in ARMS},
        qualification_receipts=dict(real_weight_load_job_id=loader, real_weight_load_report=str(load_report),
            previous_gpu_parity_job_id="5980104", full_size_models=jobs),
        expected_cache_contracts=identity["cache_contracts"], cache_dependencies={},
        previous_plan=dict(path=str(previous_path), sha256=sha(previous_path)),
        reference_baseline="Reuse existing GPT-OSS-120B LoRA checkpoints; no duplicate LoRA training.",
        sealed_test_opened=False)
    plan_path = receipt_dir / "production_plan.json"
    write_new(plan_path, plan)
    verify_plan(plan_path)
    for name in ("RUN_CONFIG", "MODE", "STAGE", "METHOD_ID", "MATRIX_SHA256", "OUTPUT_DIR",
                 "PARENT_EXPORT", "PARENT_VALIDATION_REPORT", "PARENT_EXPORT_SHA256", "PARENT_VALIDATION_SHA256",
                 "RESUME_CHECKPOINT", "RESUME_STATE_SHA256", "RESUME_COMPLETE_SHA256", "EXPORT_ONLY", "EXPORT_DIR"):
        os.environ.pop(name, None)
    os.environ.update(WANDB_MODE="online", SBATCH_KILL_ON_INVALID_DEP="yes")
    for arm in ARMS:
        jobs[arm]["production_job_id"] = submit_production(plan_path, plan, arm, "s0", "train",
            dependency=jobs[arm]["inference_job_id"])
    write_new(receipt_dir / "submissions.json", dict(real_weight_load_job_id=loader, real_weight_load_report=str(load_report),
        snapshot=str(snapshot), snapshot_identity_sha256=sha(identity_path), source_commit=identity.get("source_git_commit"),
        plan=str(plan_path), plan_sha256=sha(plan_path), output_root=str(output), arms=jobs))


if __name__ == "__main__":
    main()
