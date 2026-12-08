#!/usr/bin/env python3
"""Recover the jobs interrupted by Frontier's simultaneous node failure.

Prepare committed source, submit replacements held, verify dependencies, then
cancel obsolete pending jobs and release replacements. Completed S2 training
and the passed Inkling weight-loading qualification are reused.
"""
import argparse
import copy
from datetime import datetime, timezone
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RETRY = HERE / "node_failure_retry"
S2_JOB = "5984453"
S2_RUN = ROOT / "data/world_model_v4/checkpoints/s2_v4_184n/oss120b-plain-base-tokenizer-lora-r32" / f"slurm-{S2_JOB}"


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare():
    if RETRY.exists():
        raise FileExistsError("Recovery receipt already exists; inspect it before another submission")
    RETRY.mkdir()
    # Reuse the committed source packager with a separate receipt destination.
    spec = importlib.util.spec_from_file_location("comparison_launch", HERE / "launch.py")
    packager = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(packager)
    packager.HERE = RETRY
    snapshot_receipt = packager.freeze()
    snapshot = Path(snapshot_receipt["snapshot"])
    identity = read(snapshot / "snapshot_identity.json")
    old_identity = read(Path(read(HERE / "snapshot.json")["snapshot"]) / "snapshot_identity.json")
    for name, digest in old_identity["trainer_code_sha256"].items():
        if identity["file_sha256"].get(name) != digest:
            raise ValueError(f"Qualified training code changed: {name}")
    load_path = HERE / "inkling/real_weight_load.json"
    load = read(load_path)
    if load.get("passed") is not True or (load["tp_size"], load["dp_size"]) != (8, 16):
        raise ValueError("The prior full-size Inkling loading check did not pass")
    evaluation = read(snapshot / "config/world_model_s2_120b_test_v4_512n.json")
    evaluator_pins = {item["path"]: item["sha256"] for item in evaluation["implementation_files"]}
    if evaluator_pins["scripts/validate_world_model_s2_eval_contract.py"] != sha(snapshot / "scripts/validate_world_model_s2_eval_contract.py"):
        raise ValueError("The snapshot data-path compatibility fix is not pinned")
    compatibility_files = {"scripts/validate_world_model_s2_eval_contract.py", "config/world_model_s2_120b_test_v4_512n.json"}
    for entry in read(S2_RUN / "run_contract/submission_preparation.json")["files"]:
        if entry["path"] in compatibility_files:
            continue
        if sha(snapshot / entry["path"]) != entry["sha256"]:
            raise ValueError(f"S2 source differs from its original submission: {entry['path']}")
    alarm_binding = read(S2_RUN / "validation_alarm/execution.json")
    for name, digest in alarm_binding["code_sha256"].items():
        if sha(snapshot / name) != digest:
            raise ValueError(f"S2 alarm resume code changed: {name}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = ROOT / "data/world_model_v4/checkpoints/node_failure_recovery" / stamp
    old_gpt = read(HERE / "gpt_s1_plan.json")
    parent = Path(old_gpt["output_root"]) / "oss120b-s0-full/s0"
    export = Path(read(parent / "selection.json")["export_dir"])
    if (sha(export / "comparison_export.json") != old_gpt["parent_export_receipt_sha256"]
            or sha(parent / "validation-s0/report.json") != old_gpt["parent_validation_report_sha256"]):
        raise ValueError("The validated GPT S0 parent changed")
    for name in ("selection.json", "validation-s0/report.json"):
        target = output / "gpt/oss120b-s0-full/s0" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent / name, target)
    gpt = copy.deepcopy(old_gpt)
    gpt.update(snapshot=str(snapshot), source_git_commit=identity["source_git_commit"],
        source_sha256=dict(identity["file_sha256"], **{"snapshot_identity.json": sha(snapshot / "snapshot_identity.json")}),
        output_root=str(output / "gpt"), recovery_of_job=read(HERE / "gpt_submissions.json")["training"]["job_id"])
    save(RETRY / "gpt_plan.json", gpt)
    preparation = dict(snapshot=str(snapshot), source_git_commit=identity["source_git_commit"],
        output_root=str(output), reused_load_report=str(load_path), reused_load_report_sha256=sha(load_path),
        s2_run_root=str(S2_RUN), s2_training_job=S2_JOB, jobs={}, held=True)
    save(RETRY / "recovery.json", preparation)
    return preparation


def base_environment():
    env = dict(os.environ)
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT",
                 "MODE", "STAGE", "METHOD_ID", "RUN_CONFIG", "MATRIX_SHA256", "OUTPUT_DIR", "EXPORT_DIR",
                 "PARENT_EXPORT", "PARENT_VALIDATION_REPORT", "RESUME_CHECKPOINT", "EXPORT_ONLY"):
        env.pop(name, None)
    env.update(PYTHONDONTWRITEBYTECODE="1", http_proxy="http://proxy.ccs.ornl.gov:3128",
               https_proxy="http://proxy.ccs.ornl.gov:3128")
    return env


def submit():
    state = read(RETRY / "recovery.json")
    snapshot = Path(state["snapshot"])
    identity = read(snapshot / "snapshot_identity.json")
    for name, digest in identity["file_sha256"].items():
        if sha(snapshot / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    if sha(state["reused_load_report"]) != state["reused_load_report_sha256"]:
        raise ValueError("The reused loading qualification changed")
    sys.path.insert(0, str(snapshot))
    from scripts.world_model_comparison_pipeline import verify_plan
    verify_plan(RETRY / "gpt_plan.json")

    def queue(role, script, nodes, hours, values, dependency=None, per_node=8):
        if role in state["jobs"]:
            return state["jobs"][role]["job_id"]
        if state.get("pending_submission"):
            raise ValueError("Reconcile the pending scheduler response before retrying")
        command = ["sbatch", "--parsable", "--hold", "--account=SYB114", "--partition=batch",
            f"--nodes={nodes}", f"--ntasks={nodes * per_node}", f"--ntasks-per-node={per_node}",
            "--gpus-per-node=8", f"--cpus-per-task={56 if per_node == 1 else 7}",
            f"--time={hours}:00:00", f"--job-name=retry_{role}", "--kill-on-invalid-dep=yes", "--export=ALL"]
        if dependency:
            command.append(f"--dependency=afterok:{dependency}")
        command.append(str(snapshot / script))
        state["pending_submission"] = dict(role=role, command=command)
        save(RETRY / "recovery.json", state)
        env = dict(base_environment(), **{k: str(v) for k, v in values.items()})
        result = subprocess.run(command, cwd=snapshot, env=env, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise ValueError(f"Unexpected scheduler response: {result.stdout}")
        state["jobs"][role] = dict(job_id=job_id, dependency=dependency, nodes=nodes,
            ranks=nodes * per_node, command=command, environment=values,
            submitted_at_utc=datetime.now(timezone.utc).isoformat())
        state.pop("pending_submission")
        save(RETRY / "recovery.json", state)
        print(json.dumps(dict(role=role, job_id=job_id, dependency=dependency)), flush=True)
        return job_id

    gpt_plan = RETRY / "gpt_plan.json"
    gpt_train = queue("gpt_s1_train", "world_model_comparison_pipeline.slurm", 184, 12,
        dict(COMPARISON_PLAN=str(gpt_plan), COMPARISON_PLAN_SHA256=sha(gpt_plan),
            COMPARISON_ARM="oss120b-s0-full", COMPARISON_STAGE="s1", COMPARISON_ACTION="train", WANDB_MODE="online"))
    directory = Path(state["output_root"]) / "gpt/oss120b-s0-full/s1"
    validation = None
    for split, stage in (("validation", "s1"), ("test", "s0"), ("test", "s1")):
        job = queue(f"gpt_s1_{split}_{stage}", "world_model_comparison_validation_eval.slurm", 64, 2,
            dict(STAGE="s1", METHOD_ID="oss120b-s1-full", TRAINING_DIR=str(directory / "training"),
                 SPLIT=split, EVALUATED_STAGE=stage, OUTPUT_DIR=str(directory / f"{split}-{stage}"),
                 NODES_PER_REPLICA="1", WANDB_MODE="disabled",
                 VALIDATION_REPORT="" if split == "validation" else str(directory / "validation-s1/report.json")),
            dependency=gpt_train if split == "validation" else validation)
        if split == "validation":
            validation = job

    old_inkling = read(HERE / "inkling/production_plan.json")
    inkling = copy.deepcopy(old_inkling)
    inkling.update(snapshot=str(snapshot), snapshot_identity_sha256=sha(snapshot / "snapshot_identity.json"),
        source_commit=identity["source_git_commit"],
        source_sha256=dict(identity["file_sha256"], **{"snapshot_identity.json": sha(snapshot / "snapshot_identity.json")}),
        output_root=str(Path(state["output_root"]) / "inkling"))
    matrix = snapshot / "config/world_model_s0_model_comparison.json"
    native = {}
    for arm in inkling["arms"]:
        pilot = queue(f"{arm}_pilot", "diagnostics/model_comparison_production/tp184_transition/native_pilot.slurm", 184, 12,
            dict(METHOD_ID=arm, MATRIX_SHA256=sha(matrix), RUN_CONFIG=str(matrix),
                 SNAPSHOT_IDENTITY_SHA256=sha(snapshot / "snapshot_identity.json"),
                 NATIVE_OUTPUT_ROOT=str(RETRY / "native_pilots"), WANDB_MODE="disabled"))
        pilot_dir = RETRY / "native_pilots" / arm / f"job-{pilot}"
        export = pilot_dir / "training/export-checkpoint-step-000003"
        inference = queue(f"{arm}_inference", "world_model_comparison_inference_diagnostic.slurm", 16, 2,
            dict(DIAGNOSTIC_METHOD_ID=arm, DIAGNOSTIC_EXPORT_DIR=str(export), WANDB_MODE="disabled",
                 DIAGNOSTIC_PROMPT_FILE=str(snapshot / "diagnostics/model_comparison_production/s0_validation_inkling_prompt.txt"),
                 DIAGNOSTIC_OUTPUT=str(pilot_dir / "inference.json")), dependency=pilot)
        native[arm] = dict(pilot_job_id=pilot, inference_job_id=inference,
            qualification_path=str(pilot_dir / "qualification.json"), export_path=str(export),
            inference_path=str(pilot_dir / "inference.json"), summary_path=str(pilot_dir / "training/training_summary.json"))
    inkling["qualification_dependencies"] = {arm: d["inference_job_id"] for arm, d in native.items()}
    inkling["qualification_receipts"] = dict(old_inkling["qualification_receipts"], full_size_models=native,
        real_weight_load_report_sha256=state["reused_load_report_sha256"], reused_successful_load=True)
    inkling_path = RETRY / "inkling_plan.json"
    if inkling_path.exists() and read(inkling_path) != inkling:
        raise ValueError("Inkling retry plan differs from its recorded native pilot jobs")
    save(inkling_path, inkling)
    verify_plan(inkling_path)
    for arm in inkling["arms"]:
        queue(f"{arm}_train", "world_model_comparison_pipeline.slurm", 184, 12,
            dict(COMPARISON_PLAN=str(inkling_path), COMPARISON_PLAN_SHA256=sha(inkling_path),
                COMPARISON_ARM=arm, COMPARISON_STAGE="s0", COMPARISON_ACTION="train", WANDB_MODE="online"),
            dependency=native[arm]["inference_job_id"])

    training = read(snapshot / "config/world_model_s2_120b_training_v4_184n.json")
    policy = training["validation_alarm"]
    alarm = queue("s2_v4_final_alarm", "world_model_s2_validation_alarm.slurm", policy["nodes"], 2,
        dict(S2_ALARM_RUN_ROOT=str(S2_RUN), S2_ALARM_OUTPUT=str(S2_RUN / "validation_alarm"),
             S2_ALARM_PANEL=str(ROOT / Path(policy["panel_manifest"]["path"]).parent),
             S2_ALARM_NODES=str(policy["nodes"]), S2_ALARM_BATCH_SIZE=str(policy["batch_size"]),
             S2_ALARM_POLL_SECONDS=str(policy["poll_seconds"]), S2_ALARM_PUBLISH_WANDB="1",
             S2_WANDB_SHARED_RUN="1", WANDB_MODE="online", S2_ALARM_DRY_RUN="0"), per_node=1)
    queue("s2_v4_eval", "world_model_s2_v4_eval.slurm", 520, 8,
        dict(S2_TRAIN_JOB_ID=S2_JOB, RUN_CONFIG="config/world_model_s2_120b_test_v4_512n.json",
             EXPECTED_EVAL_CONFIG_SHA256=sha(snapshot / "config/world_model_s2_120b_test_v4_512n.json"),
             PREFLIGHT_ONLY="0", CONTRACT_ONLY="0", PUBLISH_WANDB="1", S2_RESUME_SHARDS_ROOT=""),
        dependency=alarm, per_node=1)
    return state


def release():
    state = read(RETRY / "recovery.json")
    if len(state["jobs"]) != 12 or state.get("pending_submission"):
        raise ValueError("The replacement graph is incomplete")
    ids = [job["job_id"] for job in state["jobs"].values()]
    verification = {}
    for role, job in state["jobs"].items():
        status = subprocess.check_output(["scontrol", "show", "job", job["job_id"], "-o"], text=True)
        for expected in ("JobState=PENDING", f"NumTasks={job['ranks']}",
                         f"WorkDir={state['snapshot']}", "Reason=JobHeldUser"):
            if expected not in status:
                raise ValueError(f"Unexpected replacement job state for {role}: {expected}")
        if job["dependency"] and f"afterok:{job['dependency']}" not in status:
            raise ValueError(f"Replacement dependency differs for {role}")
        verification[role] = status.strip()
    save(RETRY / "held_job_verification.json", verification)
    # Old workers are gone. Remove stale liveness records so the coordinator
    # does not mistake node-local staging on new workers for an old dead worker.
    alarm = S2_RUN / "validation_alarm"
    locks = []
    try:
        for path in alarm.glob("worker-*.lock"):
            stream = path.open("a")
            locks.append(stream)
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("heartbeats", "errors"):
            if (alarm / name).exists():
                target = RETRY / "interrupted_alarm_state" / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(alarm / name), str(target))
    finally:
        for stream in locks:
            stream.close()
    old_gpt = read(HERE / "gpt_submissions.json")
    old_inkling = read(HERE / "inkling/submissions.json")
    obsolete = [v["job_id"] for k, v in old_gpt.items() if k != "training"]
    for value in old_inkling["arms"].values():
        obsolete.extend((value["inference_job_id"], value["production_job_id"]))
    obsolete.extend(("5984454", "5986606"))
    if set(obsolete) & set(ids):
        raise ValueError("Replacement and obsolete jobs overlap")
    active = subprocess.check_output(["squeue", "-u", os.environ["USER"], "-h", "-o", "%i|%T|%j"], text=True)
    active = {parts[0]: parts for parts in (line.split("|") for line in active.splitlines())}
    canceled = []
    for old in obsolete:
        if old not in active:
            continue
        if active[old][1] != "PENDING" and not (old == "5986606" and active[old][2].endswith("_alarm_watch")):
            raise ValueError(f"Obsolete job unexpectedly active: {active[old]}")
        subprocess.run(["scancel", old], check=True)
        canceled.append(old)
    save(RETRY / "obsolete_jobs.json", dict(canceled=canceled, expected_obsolete=obsolete))
    state["released_job_ids"] = []
    for job_id in reversed(ids):
        subprocess.run(["scontrol", "release", job_id], check=True)
        state["released_job_ids"].append(job_id)
        save(RETRY / "recovery.json", state)
    state["held"] = False
    state["released_at_utc"] = datetime.now(timezone.utc).isoformat()
    save(RETRY / "recovery.json", state)
    return dict(released=ids, canceled_obsolete=canceled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "submit", "release"))
    args = parser.parse_args()
    result = {"prepare": prepare, "submit": submit, "release": release}[args.action]()
    if args.action != "submit":
        print(json.dumps(result, indent=2))
