#!/usr/bin/env python3
"""Submit and continue the frozen train/validation/test curriculum experiment."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.world_model_s0_zero3 import load_matrix, select_arm, cache_location, read_cache
from scripts.world_model_s0_comparison import file_sha256


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def stage_method(base, stage):
    return base.replace("-s0-", f"-{stage}-")


def job_name(plan, arm, stage, action):
    """Keep concurrent experiments' jobs and alarm watchers independent."""
    suffix = plan.get("job_name_suffix", "")
    if not isinstance(suffix, str) or (suffix and re.fullmatch(r"[A-Za-z0-9_-]+", suffix) is None):
        raise ValueError("Job name suffix must contain only letters, digits, underscores or hyphens")
    return f"cmp_{stage_method(arm, stage)}_{action}" + (f"_{suffix}" if suffix else "")


def stage_config(plan, stage):
    """Resolve a version's pinned matrix without changing historical plans."""
    pin = plan.get("stage_configs", {}).get(stage)
    if pin is None:
        return ROOT / f"config/world_model_{stage}_model_comparison.json"
    if set(pin) != {"path", "sha256"}:
        raise ValueError("A stage matrix requires an exact path/hash pin")
    path = ROOT / pin["path"]
    if not path.resolve().is_relative_to(ROOT.resolve()) or file_sha256(path) != pin["sha256"]:
        raise ValueError("The queued stage matrix changed or escaped the source root")
    return path


def curriculum_parent(plan, arm, stage):
    """Reuse a verified preceding-stage export in a stage-only experiment."""
    pin = plan.get("curriculum_parents", {}).get(stage_method(arm, stage))
    if pin is not None:
        if stage == "s0" or set(pin) != {"export", "export_sha256", "validation_report", "validation_sha256"}:
            raise ValueError("An external curriculum parent requires exact export and gate pins")
        export, report = Path(pin["export"]), Path(pin["validation_report"])
        if (file_sha256(export / "comparison_export.json") != pin["export_sha256"]
                or file_sha256(report) != pin["validation_sha256"]):
            raise ValueError("The queued curriculum parent changed")
        return export, report
    previous = f"s{int(stage[1:]) - 1}"
    return selected_export(plan, arm, previous), run_directory(plan, arm, previous) / f"validation-{previous}" / "report.json"


def training_requested(plan, arm, stage):
    requested = plan.get("requested_runs")
    return requested is None or {"stage": stage, "method_id": stage_method(arm, stage)} in requested


def run_directory(plan, arm, stage):
    return Path(plan["output_root"]) / arm / stage


def selected_export(plan, arm, stage):
    return Path(json.loads((run_directory(plan, arm, stage) / "selection.json").read_text())["export_dir"])


def validation_gate(plan, arm, stage):
    """The validation evidence that opens this stage's sealed tests.

    A user-approved gate override (world_model_comparison_handoff.py
    create_gate_override) stands in for a complete validation report that
    missed its gate; otherwise the report itself must pass.
    """
    directory = run_directory(plan, arm, stage)
    override = directory / f"validation-{stage}-gate-override.json"
    return override if override.is_file() else directory / f"validation-{stage}" / "report.json"


def completed_training_export(training_directory, stage, method_id):
    """Resolve the actual validation-selected export after a queued run finishes.

    Selection reads completed training metadata rather than assuming the final
    update is best. Inference additionally verifies the export's file hashes.
    """
    from scripts.world_model_comparison_handoff import validate_completed_run_summary

    training = Path(training_directory).resolve()
    summary = json.loads((training / "training_summary.json").read_text())
    best = summary.get("best_tag", "")
    if (summary.get("completed_training") is not True
            or not isinstance(best, str) or not re.fullmatch(r"checkpoint-step-\d{6,}", best)):
        raise ValueError("Evaluation requires completed training and a selected checkpoint")
    destination = training / f"export-{best}"
    export = json.loads((destination / "comparison_export.json").read_text())
    if (export.get("stage") != stage or export.get("method_id") != method_id
            or export.get("tiny_model") is not False
            or not isinstance(export.get("run_id"), str) or not export["run_id"]):
        raise ValueError("Selected export differs from the requested production run")
    validate_completed_run_summary(export, summary)
    if export["step"] != int(best.removeprefix("checkpoint-step-")):
        raise ValueError("Selected export step differs from the validation-selected checkpoint")
    return destination


def verify_plan(path, expected_sha256=None):
    if expected_sha256 is not None and file_sha256(Path(path)) != expected_sha256:
        raise ValueError("The queued production plan changed")
    plan = json.loads(Path(path).read_text())
    if Path(plan["snapshot"]).resolve() != ROOT:
        raise ValueError("Launch source differs from the frozen snapshot")
    for name, digest in plan["source_sha256"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    return plan


def cache_is_ready(matrix, baseline, model):
    path, _ = cache_location(matrix, baseline, model)
    if not (path / "manifest.json").is_file():
        return False
    # Publication is atomic. Validate identity/counts here; the training ranks
    # verify every data-file hash before model construction. Completed Slurm
    # IDs can age out of the controller and cannot remain future dependencies.
    read_cache(matrix, baseline, model, verify_files=False)
    return True


def generation_alarm_settings(plan, model, stage):
    alarms = plan.get("generation_alarms", {})
    if alarms.get("enabled") is not True:
        return None
    model_settings = alarms["models"][model]
    settings = {"every_updates": alarms["cadence_updates"][stage],
                "nodes_per_replica": model_settings["nodes_per_replica"],
                "replicas": model_settings["replicas"]}
    if any(type(value) is not int or value < 1 for value in settings.values()):
        raise ValueError("Generation alarm cadence and resources must be positive integers")
    return settings


def allocation_resources(plan, spec, stage, action):
    topology = spec["proposed_topology"]
    training_ranks = topology["dp"] * topology["tp"]
    if training_ranks % 8:
        raise ValueError("Production training requires complete eight-GPU nodes")
    training_nodes = training_ranks // 8
    alarms = generation_alarm_settings(plan, spec["model"], stage)
    alarm_nodes = alarms["nodes_per_replica"] * alarms["replicas"] if alarms else 0
    separate_alarms = plan.get("generation_alarms", {}).get("allocation") == "separate"
    if action == "train":
        nodes = training_nodes + (0 if separate_alarms else alarm_nodes)
    elif action == "export":
        nodes = training_nodes
    elif action in {"alarm_drain", "alarm_watch"}:
        if not alarms:
            raise ValueError("Alarm drain requires enabled generation alarms")
        nodes = alarm_nodes
    elif action == "evaluate":
        nodes = plan["evaluation"][spec["model"]]["nodes_per_replica"]
    elif action in {"merge", "start_evaluation", "native_lora_export"}:
        nodes = 1
    else:
        raise ValueError(f"Unknown action {action}")
    hours = 2 if action in {"alarm_drain", "alarm_watch"} else (12 if action == "train" and nodes >= 192 else (6 if nodes >= 96 else 2))
    if action == "train" and "training_walltime_hours" in plan:
        hours = plan["training_walltime_hours"][spec["method_id"]]
        if type(hours) is not int or hours not in {2, 4, 6, 12}:
            raise ValueError("Training walltime must use a validated batch allocation duration")
    return {"nodes": nodes, "ranks": nodes * 8 if action not in {"merge", "start_evaluation", "native_lora_export"} else 1,
            "hours": hours, "training_nodes": training_nodes if action == "train" else 0,
            "alarm_nodes": alarm_nodes if action in {"alarm_drain", "alarm_watch"} or (
                action == "train" and not separate_alarms) else 0}


def run_alarm_allocation(**kwargs):
    from scripts.world_model_comparison_alarm_allocation import run_alarm_allocation as run
    return run(**kwargs)


def node_exclusions(plan, extra=()):
    excluded = [*plan.get("exclude_nodes", []), *extra]
    if not isinstance(plan.get("exclude_nodes", []), list) or any(not isinstance(name, str)
            or re.fullmatch(r"[A-Za-z0-9_-]+", name) is None for name in excluded):
        raise ValueError("Excluded nodes must be an explicit list of hostnames")
    return ["--exclude=" + ",".join(dict.fromkeys(excluded))] if excluded else []


def run_exclusions(plan, arm, stage):
    """Nodes that failed earlier allocations of this run; later allocations avoid them."""
    path = run_directory(plan, arm, stage) / "excluded_nodes.json"
    return json.loads(path.read_text())["nodes"] if path.is_file() else []


def failed_nodes():
    """Nodes whose tasks exited with an error in this job's srun steps.

    srun --kill-on-bad-exit terminates every other task by signal, so only the
    nodes that failed first report a non-zero exit code in the job's stderr.
    """
    result = subprocess.run(["scontrol", "show", "job", os.environ["SLURM_JOB_ID"]],
                            capture_output=True, text=True)
    match = re.search(r"StdErr=(\S+)", result.stdout)
    if result.returncode or match is None or not Path(match.group(1)).is_file():
        return []
    text = Path(match.group(1)).read_text(errors="replace")
    return sorted(set(re.findall(r"srun: error: ([A-Za-z0-9_-]+): tasks? [0-9,-]+: Exited with exit code [1-9]", text)))


def retry_failed_training(plan_path, plan, arm, stage, directory):
    """Requeue a crashed training allocation without the nodes that failed it.

    Only plans that set max_failure_retries retry. The retry resumes from the
    newest complete checkpoint, so recovery saves bound the lost work.
    """
    failures = list(directory.glob("training-failure-*.json"))
    if len(failures) >= plan.get("max_failure_retries", 0):
        return None
    nodes = failed_nodes()
    excluded = list(dict.fromkeys([*run_exclusions(plan, arm, stage), *nodes]))
    write_json(directory / "excluded_nodes.json", {"nodes": excluded})
    write_json(directory / f"training-failure-{os.environ['SLURM_JOB_ID']}.json",
               {"failed_nodes": nodes, "excluded_nodes": excluded})
    return submit(plan_path, plan, arm, stage, "train")


def latest_complete_checkpoint(training):
    """Newest complete checkpoint, including recovery saves made after the last summary."""
    complete = sorted(path for path in Path(training).glob("checkpoint-step-*")
                      if (path / "CHECKPOINT_COMPLETE").is_file())
    return complete[-1] if complete else None


def submit(plan_path, plan, arm, stage, action, *, dependency=None, indices=None, evaluated_stage=None):
    if action == "train" and not training_requested(plan, arm, stage):
        raise ValueError(f"Training {stage_method(arm, stage)} is outside the requested runs")
    matrix, baseline = load_matrix(stage_config(plan, stage))
    spec = select_arm(matrix, stage_method(arm, stage))
    if action == "train" and not cache_is_ready(matrix, baseline, spec["model"]):
        cache_job = plan["cache_dependencies"][stage][spec["model"]]
        dependency = ":".join(dict.fromkeys(filter(None, (dependency or "").split(":") + [cache_job])))
    resources = allocation_resources(plan, spec, stage, action)
    nodes, ranks, hours = (resources[name] for name in ("nodes", "ranks", "hours"))
    environment = dict(os.environ, COMPARISON_PLAN=str(Path(plan_path).resolve()),
        COMPARISON_PLAN_SHA256=file_sha256(Path(plan_path)),
        COMPARISON_ARM=arm, COMPARISON_STAGE=stage, COMPARISON_ACTION=action,
        COMPARISON_EVALUATED_STAGE=evaluated_stage or stage)
    # A W&B service token identifies a process on this allocation's node. A
    # continuation allocation must create its own service, even for the same run.
    for name in ("WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT"):
        environment.pop(name, None)
    command = ["sbatch", "--parsable", f"--nodes={nodes}", f"--ntasks={ranks}",
        f"--ntasks-per-node={8 if action not in {'merge', 'start_evaluation', 'native_lora_export'} else 1}",
        f"--gpus-per-node={8 if action not in {'merge', 'start_evaluation', 'native_lora_export'} else 0}", f"--time={hours}:00:00",
        f"--job-name={job_name(plan, arm, stage, action)}", "--export=ALL"]
    if action in {"start_evaluation", "native_lora_export"}:
        command.append("--cpus-per-task=1")
    command += node_exclusions(plan, run_exclusions(plan, arm, stage) if action == "train" else ())
    if dependency:
        command += [f"--dependency=afterok:{dependency}", "--kill-on-invalid-dep=yes"]
    if indices is not None:
        command.append("--array=" + ",".join(map(str, indices)))
    command.append(str(ROOT / "world_model_comparison_pipeline.slurm"))
    try:
        result = subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Slurm rejected {arm}/{stage}/{action}: {error.stderr.strip()}") from error
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise ValueError(f"Unrecognized scheduler response: {result.stdout}")
    write_json(Path(plan["output_root"]) / "submissions" / f"{job_id}.json", dict(
        job_id=job_id, arm=arm, stage=stage, action=action, evaluated_stage=evaluated_stage or stage,
        **resources, dependency=dependency, array=list(indices) if indices is not None else None,
        submitted_at=datetime.now(timezone.utc).isoformat(), command=command))
    print(json.dumps({"submitted": job_id, "arm": arm, "stage": stage, "action": action}), flush=True)
    return job_id


def live_jobs(name):
    """This user's pending or running Slurm jobs with the given name."""
    result = subprocess.run(["squeue", "--noheader", "--me", f"--name={name}", "--format=%i"],
                            check=True, capture_output=True, text=True)
    return result.stdout.split()


def srun_python(script, arguments):
    command = ["srun", "--kill-on-bad-exit=1", "--cpu-bind=cores", "--gpu-bind=none", "--accel-bind=none",
               os.environ.get("COMPARISON_PYTHON", sys.executable),
               str(ROOT / "scripts/world_model_comparison_runtime.py"), "--",
               os.environ.get("COMPARISON_PYTHON", sys.executable), str(ROOT / script), *map(str, arguments)]
    subprocess.run(command, cwd=ROOT, check=True)


def completed_selected_export(plan, arm, stage):
    """Require actual completed weights before queuing a large evaluation."""
    from scripts.world_model_comparison_eval import _export_identity

    selection = json.loads((run_directory(plan, arm, stage) / "selection.json").read_text())
    export_dir = Path(selection["export_dir"])
    identity, receipt_sha256, completed = _export_identity(export_dir)
    if (selection.get("completed_training") is not True or not completed
            or identity.get("stage") != stage
            or identity.get("method_id") != stage_method(arm, stage)
            or identity.get("tiny_model") is not False
            or not isinstance(identity.get("run_id"), str) or not identity["run_id"]):
        raise ValueError("Evaluation requires this method's completed selected export")
    if ("export_receipt_sha256" in selection
            and selection["export_receipt_sha256"] != receipt_sha256):
        raise ValueError("Selected export receipt changed after checkpoint selection")
    return export_dir.resolve()


def test_sample(plan, spec, evaluated_stage):
    """A plan may score a sealed test on a stratified sample, per model and stage.

    plan["evaluation"][model]["test_samples"][stage] = {"rows": N, "seed": S}.
    Validation panels are always complete.
    """
    sample = plan["evaluation"][spec["model"]].get("test_samples", {}).get(evaluated_stage)
    if sample is not None and (set(sample) != {"rows", "seed"}
            or any(type(sample[name]) is not int or sample[name] < 0 for name in sample) or sample["rows"] < 1):
        raise ValueError("A test sample is declared by a positive row count and a seed")
    return sample


def submit_evaluation_allocation(plan_path, plan, arm, stage, *, split, evaluated_stage, indices=None):
    """Run a declared panel in one allocation, retaining the replica layout."""
    matrix_path = stage_config(plan, stage)
    matrix, _ = load_matrix(matrix_path)
    spec = select_arm(matrix, stage_method(arm, stage))
    settings = plan["evaluation"][spec["model"]]
    replicas, per_replica = settings["replicas"], settings["nodes_per_replica"]
    hours, seconds = settings["walltime_hours"], settings["run_seconds"]
    if (any(type(value) is not int or value < 1 for value in (replicas, per_replica, hours, seconds))
            or hours not in {2, 4, 6, 12} or seconds >= hours * 3600):
        raise ValueError("Single-allocation evaluation resources or runtime are invalid")
    selected = list(range(replicas)) if indices is None else list(indices)
    if (not selected or len(set(selected)) != len(selected)
            or any(type(index) is not int or not 0 <= index < replicas for index in selected)):
        raise ValueError("Evaluation continuation indices must be unique existing replicas")
    export_dir = completed_selected_export(plan, arm, stage)
    directory = run_directory(plan, arm, stage)
    panel_dir = directory / f"{split}-{evaluated_stage}"
    sample = test_sample(plan, spec, evaluated_stage) if split == "test" else None
    nodes = len(selected) * per_replica
    # Frontier's small-allocation limits apply to partial shard repairs too.
    cap_hours = 2 if nodes < 128 else 6 if nodes < 184 else 12
    hours = min(hours, cap_hours)
    seconds = min(seconds, hours * 3600 - 1800)
    environment = dict(os.environ,
        COMPARISON_PLAN=str(Path(plan_path).resolve()), COMPARISON_PLAN_SHA256=file_sha256(Path(plan_path)),
        COMPARISON_ARM=arm, COMPARISON_STAGE=stage, COMPARISON_SPLIT=split,
        COMPARISON_EVALUATED_STAGE=evaluated_stage,
        RUN_CONFIG=str(matrix_path.resolve()), MATRIX_SHA256=file_sha256(matrix_path),
        STAGE=stage, METHOD_ID=spec["method_id"], EXPORT_DIR=str(export_dir), TRAINING_DIR="",
        SPLIT=split, EVALUATED_STAGE=evaluated_stage, OUTPUT_DIR=str(panel_dir.resolve()),
        VALIDATION_REPORT=str(validation_gate(plan, arm, stage).resolve()) if split == "test" else "",
        NODES_PER_REPLICA=str(per_replica), REPLICAS=str(replicas),
        REPLICA_LIST=",".join(map(str, selected)) if indices is not None else "", RUN_SECONDS=str(seconds),
        SAMPLE_ROWS=str(sample["rows"]) if sample else "", SAMPLE_SEED=str(sample["seed"]) if sample else "",
        # The dependent pipeline merge verifies complete coverage and publishes
        # once using the same non-blocking W&B helper as the array workflow.
        PUBLISH_FINAL_EVAL="0")
    for name in ("WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT"):
        environment.pop(name, None)
    command = ["sbatch", "--parsable", f"--nodes={nodes}", f"--ntasks={nodes * 8}",
        "--ntasks-per-node=8", "--gpus-per-node=8", f"--time={hours}:00:00",
        f"--job-name={job_name(plan, arm, stage, f'{split}_{evaluated_stage}')}", "--export=ALL",
        *node_exclusions(plan), str(ROOT / "world_model_comparison_validation_eval.slurm")]
    try:
        result = subprocess.run(command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Slurm rejected {arm}/{stage}/{split}-{evaluated_stage}: {error.stderr.strip()}") from error
    job_id = result.stdout.strip().split(";", 1)[0]
    if not job_id.isdigit():
        raise ValueError(f"Unrecognized scheduler response: {result.stdout}")
    write_json(Path(plan["output_root"]) / "submissions" / f"{job_id}.json", {
        "job_id": job_id, "arm": arm, "stage": stage, "action": "evaluate",
        "submission_mode": "single_allocation", "split": split, "evaluated_stage": evaluated_stage,
        "nodes": nodes, "ranks": nodes * 8, "hours": hours, "run_seconds": seconds,
        "replicas": replicas, "replica_indices": selected, "command": command,
        "plan_sha256": environment["COMPARISON_PLAN_SHA256"],
        "matrix_sha256": environment["MATRIX_SHA256"],
        "submitted_at": datetime.now(timezone.utc).isoformat()})
    print(json.dumps({"submitted": job_id, "arm": arm, "stage": stage,
        "action": "evaluate", "submission_mode": "single_allocation", "split": split,
        "evaluated_stage": evaluated_stage}), flush=True)
    return job_id


def schedule_evaluation(plan_path, plan, arm, stage, *, split="validation", evaluated_stage=None, indices=None):
    matrix, _ = load_matrix(stage_config(plan, stage))
    spec = select_arm(matrix, stage_method(arm, stage))
    settings = plan["evaluation"][spec["model"]]
    count = settings["replicas"]
    evaluated_stage = evaluated_stage or stage
    if (split not in {"validation", "test"} or evaluated_stage not in {"s0", "s1", "s2", "s3", "s4"}
            or int(evaluated_stage[1:]) > int(stage[1:])
            or split == "validation" and evaluated_stage != stage):
        raise ValueError("Evaluation split or curriculum stage is invalid")
    if settings.get("submission_mode") not in {None, "array", "single_allocation"}:
        raise ValueError("Unknown evaluation submission mode")
    # Split is recorded in a distinct panel path, never inferred from scheduler state.
    panel_dir = run_directory(plan, arm, stage) / f"{split}-{evaluated_stage}"
    panel_dir.mkdir(parents=True, exist_ok=True)
    write_json(panel_dir / "request.json", {"split": split, "evaluated_stage": evaluated_stage, "replicas": count})
    os.environ["COMPARISON_SPLIT"] = split
    if settings.get("submission_mode") == "single_allocation":
        generation = submit_evaluation_allocation(plan_path, plan, arm, stage,
            split=split, evaluated_stage=evaluated_stage, indices=indices)
    else:
        generation = submit(plan_path, plan, arm, stage, "evaluate",
            indices=range(count) if indices is None else indices, evaluated_stage=evaluated_stage)
    merge = submit(plan_path, plan, arm, stage, "merge", dependency=generation, evaluated_stage=evaluated_stage)
    return {"generation_job_id": generation, "merge_job_id": merge}


def publish_final_eval(panel_dir, export_dir):
    """Log a complete panel's headline scores to the training run's W&B record.

    W&B being unreachable never stops the curriculum: the gate decision, sealed
    tests, and the next stage proceed, and the publisher can be rerun by hand.
    """
    if os.environ.get("PUBLISH_FINAL_EVAL", "1") != "1":
        return
    environment = {key: value for key, value in os.environ.items() if key != "WANDB_MODE"}
    try:
        # An unreachable W&B makes the client retry until the walltime; bound it.
        result = subprocess.run([sys.executable, str(ROOT / "scripts/publish_comparison_final_eval.py"),
            "--metrics", str(Path(panel_dir) / "metrics.json"), "--export-dir", str(export_dir)], env=environment,
            timeout=int(os.environ.get("FINAL_EVAL_PUBLISH_TIMEOUT", "900")))
        failed = result.returncode != 0
    except subprocess.TimeoutExpired:
        failed = True
    if failed:
        print("W&B final-eval publish failed; rerun scripts/publish_comparison_final_eval.py", file=sys.stderr, flush=True)


def _alarm_completion(directory, summary, settings, *, result=None):
    """Bind final-drain completion to this run's actual immutable final request."""
    alarm_root = directory / "generation_alarm"
    path = directory / "final_alarm_complete.json"
    request_path = alarm_root / "requests" / f"step-{summary['step']:06d}.json"
    request = json.loads(request_path.read_text())
    if (request.get("is_final") is not True or request.get("run_id") != summary["run_id"]
            or request.get("step") != summary["step"]):
        raise ValueError("Final alarm request does not identify completed training")
    receipt = Path(request["export_dir"]) / "comparison_export.json"
    if file_sha256(receipt) != request["checkpoint_identity_sha256"]:
        raise ValueError("Final alarm export receipt changed")
    result_dir = alarm_root / "results" / f"step-{summary['step']:06d}"
    report_path = result_dir / "report.json"
    report = json.loads(report_path.read_text())
    request_sha = file_sha256(request_path)
    if (report.get("request_sha256") != request_sha or report.get("is_final") is not True
            or report.get("step") != summary["step"] or report.get("run_id") != summary["run_id"]
            or report.get("checkpoint_identity_sha256") != request["checkpoint_identity_sha256"]):
        raise ValueError("Final generation report does not identify this snapshot")
    expected_publication = {"report_sha256": file_sha256(report_path), "request_sha256": request_sha,
                            "wandb": request["wandb"], "step": summary["step"]}
    for completed in (result_dir / "published.json", alarm_root / "finalized.json"):
        if json.loads(completed.read_text()) != expected_publication:
            raise ValueError("Final generation alarm was not published and finalized for this report")
    identity = {"run_id": summary["run_id"], "step": summary["step"], "settings": settings,
                "final_request_sha256": request_sha, "final_report_sha256": file_sha256(report_path),
                "finalized_sha256": file_sha256(alarm_root / "finalized.json"), "final_complete": True}
    if result is not None:
        if result.get("final_complete") is not True:
            raise ValueError("Final generation alarm has not completed")
        write_json(path, dict(identity, completed_reports=result["completed_reports"]))
    else:
        saved = json.loads(path.read_text())
        if any(saved.get(key) != value for key, value in identity.items()):
            raise ValueError("Final generation alarm completion belongs to another snapshot")


def advance_completed_training(plan_path, plan, arm, stage, directory, summary, settings):
    if not summary["completed_training"] or not summary.get("best_tag"):
        raise ValueError("Selection requires completed training and validation")
    if plan.get("evaluation_submission") == "explicit":
        # Prequeued evaluation allocations depend on training directly; alarm
        # workers retain metric publication without submitting duplicate stages.
        return
    if settings:
        _alarm_completion(directory, summary, settings)
    best = summary["best_tag"]
    if best == summary["final_checkpoint"]:
        destination = directory / "training" / f"export-{best}"
        if not (destination / "comparison_export.json").is_file():
            raise ValueError("The selected final export has not been published")
        write_json(directory / "selection.json", {"export_dir": str(destination), "checkpoint": best,
            "selection": "lowest_validation_assistant_loss", "completed_training": True})
        schedule_evaluation(plan_path, plan, arm, stage)
    else:
        submit(plan_path, plan, arm, stage, "export")


def _run_generation_alarms(plan, spec, stage, action, matrix_path, directory, command):
    settings = generation_alarm_settings(plan, spec["model"], stage)
    resources = allocation_resources(plan, spec, stage, action)
    extra = {}
    if action == "alarm_watch":
        extra["external_training_status"] = directory / "external_training_status.json"
    result = run_alarm_allocation(matrix_path=matrix_path, method_id=spec["method_id"],
        training_command=command, alarm_root=directory / "generation_alarm",
        nodes_per_replica=settings["nodes_per_replica"], replicas=settings["replicas"],
        training_nodes=resources["training_nodes"], run_seconds=resources["hours"] * 3600 - 1200,
        **extra)
    if (not isinstance(result, dict) or type(result.get("complete")) is not bool
            or type(result.get("final_complete")) is not bool or not isinstance(result.get("completed_reports"), list)):
        raise ValueError("Alarm controller returned an incomplete allocation receipt")
    write_json(directory / f"alarm-allocation-{os.environ['SLURM_JOB_ID']}.json", dict(result, action=action))
    return result


def verify_routing_qualification(plan, matrix_path, spec):
    """Check native evidence or an explicit user waiver pinned to this launch."""
    from scripts.train_sft_s0_zero3 import code_identity
    waiver = plan.get("qualification_waiver")
    if waiver is not None:
        if (waiver.get("authorized_by") != "user" or not waiver.get("instruction")
                or waiver.get("method_id") != spec["method_id"]
                or waiver.get("matrix_sha256") != file_sha256(matrix_path)
                or waiver.get("source_receipt_sha256") != plan.get("source_receipt", {}).get("sha256")):
            raise ValueError("User qualification waiver differs from the production launch")
        return {"status": "waived", **waiver}
    pin = plan.get("qualification_evidence", {})
    path = Path(pin.get("path", "missing-routing-qualification"))
    if not path.is_file():
        raise ValueError("Canonical routing requires a passed native qualification before production")
    report = json.loads(path.read_text())
    preflight = report.get("preflight", {})
    if (report.get("passed") is not True or report.get("method_id") != spec["method_id"]
            or report.get("matrix_sha256") != file_sha256(matrix_path)
            or report.get("code_sha256") != code_identity()
            or report.get("source_receipt_sha256") != plan.get("source_receipt", {}).get("sha256")
            or preflight.get("activation_checkpointing") != "reentrant_with_consistent_routing_v3"
            or preflight.get("pilot_updates", 0) < 20
            or report.get("optimizer_updates", 0) < preflight["pilot_updates"] + 1):
        raise ValueError("Native routing qualification differs from the production code, recipe, or required updates")
    return {"path": str(path.resolve()), "sha256": file_sha256(path), "job_id": report["job_id"]}


def execute(plan_path, plan, arm, stage, action):
    directory = run_directory(plan, arm, stage)
    directory.mkdir(parents=True, exist_ok=True)
    matrix_path = stage_config(plan, stage)
    matrix, _ = load_matrix(matrix_path)
    spec = select_arm(matrix, stage_method(arm, stage))
    training = directory / "training"
    summary_path = training / "training_summary.json"
    alarm_settings = generation_alarm_settings(plan, spec["model"], stage)
    separate_alarms = bool(alarm_settings and plan.get("generation_alarms", {}).get("allocation") == "separate")
    arguments = ["--config", matrix_path, "--expected-config-sha256", file_sha256(matrix_path),
                 "--method-id", spec["method_id"], "--output-dir", training]
    if alarm_settings:
        arguments += ["--alarm-every-updates", alarm_settings["every_updates"],
                      "--alarm-root", directory / "generation_alarm"]
    if action == "native_lora_export":
        if stage != "s2" or spec["mode"] != "lora":
            raise ValueError("The native adapter bridge is restricted to the S2 LoRA arm")
        pin = plan["native_lora_training_config"]
        native_path = ROOT / pin["path"]
        if file_sha256(native_path) != pin["sha256"]:
            raise ValueError("The queued native LoRA training configuration changed")
        job_id = os.environ.get("S2_NATIVE_TRAIN_JOB_ID", "")
        if re.fullmatch(r"[1-9][0-9]*", job_id) is None:
            raise ValueError("Native LoRA export requires its completed training job ID")
        native = json.loads(native_path.read_text())
        source = ROOT / native["method"]["output_root"] / f"slurm-{job_id}"
        evaluation_pin = matrix["generation_evaluation_config"]
        evaluation_path = ROOT / evaluation_pin["path"]
        if file_sha256(evaluation_path) != evaluation_pin["sha256"]:
            raise ValueError("The queued native LoRA evaluation configuration changed")
        destination = directory / "native_lora_export"
        subprocess.run([sys.executable, str(ROOT / "scripts/export_world_model_s2_lora_comparison.py"),
            "--training-dir", str(source), "--output-dir", str(destination),
            "--training-config", str(native_path), "--evaluation-config", str(evaluation_path)], check=True)
        from scripts.world_model_comparison_handoff import _read_export
        exported, digest = _read_export(destination)
        if (exported["stage"] != stage or exported["method_id"] != spec["method_id"]
                or exported.get("completed_training") is not True
                or exported.get("tiny_model") is not False
                or exported.get("run_id") != f"{native['method']['method_id']}-slurm-{job_id}"):
            raise ValueError("Native bridge did not publish the requested completed export")
        write_json(directory / "selection.json", {"export_dir": str(destination.resolve()),
            "export_receipt_sha256": digest, "source_training_job_id": job_id,
            "native_training_directory": str(source.resolve()), "stage": stage, "method_id": spec["method_id"],
            "completed_training": True})
        return
    if action == "start_evaluation":
        # Native trainers publish selection.json after the completed PEFT
        # handoff. This one-CPU dispatcher can be queued afterok on that job.
        completed_selected_export(plan, arm, stage)
        schedule_evaluation(plan_path, plan, arm, stage)
        return
    if action == "train":
        policy = matrix["shared_settings"].get("activation_checkpointing_overrides", {}).get(
            spec["model"], matrix["shared_settings"].get("activation_checkpointing"))
        if policy == "reentrant_with_consistent_routing_v3":
            write_json(directory / "routing_qualification.json", verify_routing_qualification(plan, matrix_path, spec))
        attempts = list(directory.glob("training-attempt-*.json"))
        if len(attempts) >= plan.get("max_training_allocations", 32):
            raise ValueError("Training continuation limit reached; inspect throughput before resubmission")
        write_json(directory / f"training-attempt-{os.environ['SLURM_JOB_ID']}.json", {"action": "train"})
        previous = json.loads(summary_path.read_text()) if summary_path.is_file() else None
        if previous is not None and previous["completed_training"]:
            raise ValueError("Training already complete")
        resume = latest_complete_checkpoint(training)
        if previous is not None:
            # A crashed later allocation may have saved recovery states after the summary.
            final = training / previous["final_checkpoint"]
            resume = resume if resume is not None and resume.name > final.name else final
        if resume is not None:
            arguments += ["--resume-from-checkpoint", resume]
        else:
            if training.exists():
                # An allocation failed before its first complete checkpoint. Keep its
                # files for inspection and start the run again from its parent.
                abandoned = directory / f"abandoned-before-checkpoint-{os.environ['SLURM_JOB_ID']}"
                alarm_root = directory / "generation_alarm"
                if alarm_root.exists() and any((alarm_root / "requests").glob("*.json")):
                    raise ValueError("Alarm requests exist without a complete training checkpoint")
                abandoned.mkdir()
                training.rename(abandoned / "training")
                if alarm_root.exists():
                    alarm_root.rename(abandoned / "generation_alarm")
            if stage != "s0":
                parent_export, parent_report = curriculum_parent(plan, arm, stage)
                arguments += ["--parent-export", parent_export, "--parent-validation-report", parent_report]
        resources = allocation_resources(plan, spec, stage, action)
        reserve = plan.get("training_shutdown_seconds", {}).get(spec["method_id"], 2400)
        if type(reserve) is not int or not 0 < reserve < resources["hours"] * 3600:
            raise ValueError("Training shutdown reserve must fit within its allocation")
        budget = resources["hours"] * 3600 - reserve
        arguments += ["--run-seconds", budget]
        alarm_result = None
        if separate_alarms:
            if resume is not None:
                run_id = json.loads((resume / "comparison_state.json").read_text())["run_id"] \
                    if (resume / "comparison_state.json").is_file() else previous["run_id"]
            else:
                run_id = f"{spec['method_id']}-train-{os.environ['SLURM_JOB_ID']}"
            watcher = job_name(plan, arm, stage, "alarm_watch")
            status = {"schema_version": "mentor-rl-comparison-external-training-status-v1",
                      "state": "running", "run_id": run_id, "method_id": spec["method_id"],
                      "stage": stage, "matrix_sha256": file_sha256(matrix_path),
                      "training_directory": str(training.resolve()),
                      "job_id": os.environ["SLURM_JOB_ID"]}
            status_path = directory / "external_training_status.json"
            write_json(status_path, status)
            try:
                # One watcher chain follows this logical run across training
                # allocations. A watcher can die on its own (or stop after a
                # failed allocation), so each allocation starts one unless one
                # is already queued or running.
                if not live_jobs(watcher):
                    submit(plan_path, plan, arm, stage, "alarm_watch")
                srun_python("scripts/train_sft_s0_zero3.py", arguments)
                summary = json.loads(summary_path.read_text())
                if summary["run_id"] != run_id:
                    raise ValueError("Training summary changed the logical run identity")
                if not summary["completed_training"]:
                    from scripts.world_model_comparison_alarm_allocation import validate_training_continuation
                    validate_training_continuation(summary, training)
                    if len(attempts) + 1 >= plan.get("max_training_allocations", 32):
                        raise RuntimeError("Training continuation limit reached; resumable checkpoint retained")
                    continuation = submit(plan_path, plan, arm, stage, "train",
                                          dependency=os.environ["SLURM_JOB_ID"])
                    write_json(status_path, dict(status, state="checkpointed",
                        training_summary_sha256=file_sha256(summary_path),
                        continuation_job_id=continuation))
                    return
                write_json(status_path, dict(status, state="completed",
                    training_summary_sha256=file_sha256(summary_path)))
                # Only the watcher validates the final alarm and advances the run.
                if not live_jobs(watcher):
                    submit(plan_path, plan, arm, stage, "alarm_watch")
            except BaseException as error:
                failed = dict(status, state="failed", error=f"{type(error).__name__}: {error}")
                write_json(status_path, failed)
                if isinstance(error, subprocess.CalledProcessError):
                    retry = retry_failed_training(plan_path, plan, arm, stage, directory)
                    if retry is not None:
                        write_json(status_path, dict(failed, retry_job_id=retry))
                raise
            # The independent worker owns final alarm validation and advances
            # this curriculum only after it has published the final snapshot.
            return
        elif alarm_settings:
            command = [os.environ.get("COMPARISON_PYTHON", sys.executable),
                       str(ROOT / "scripts/train_sft_s0_zero3.py"), *map(str, arguments)]
            alarm_result = _run_generation_alarms(plan, spec, stage, action, matrix_path, directory, command)
        else:
            srun_python("scripts/train_sft_s0_zero3.py", arguments)
        summary = json.loads(summary_path.read_text())
        if not summary["completed_training"]:
            if summary.get("invocation_updates", 0) < 1:
                raise ValueError("Training made no progress; refusing an empty continuation")
            submit(plan_path, plan, arm, stage, "train")
            return
        if alarm_settings:
            if not alarm_result["final_complete"]:
                submit(plan_path, plan, arm, stage, "alarm_drain")
                return
            _alarm_completion(directory, summary, alarm_settings, result=alarm_result)
        advance_completed_training(plan_path, plan, arm, stage, directory, summary, alarm_settings)
    elif action == "alarm_watch":
        if not separate_alarms:
            raise ValueError("External alarm watch requires separate alarm allocations")
        attempts = list(directory.glob("alarm-watch-attempt-*.json"))
        if len(attempts) >= plan.get("max_alarm_drain_allocations", 32):
            raise ValueError("External alarm allocation limit reached")
        write_json(directory / f"alarm-watch-attempt-{os.environ['SLURM_JOB_ID']}.json", {"action": action})
        result = _run_generation_alarms(plan, spec, stage, action, matrix_path, directory, None)
        if not result["final_complete"]:
            submit(plan_path, plan, arm, stage, "alarm_watch")
            return
        summary = json.loads(summary_path.read_text())
        _alarm_completion(directory, summary, alarm_settings, result=result)
        advance_completed_training(plan_path, plan, arm, stage, directory, summary, alarm_settings)
    elif action == "alarm_drain":
        if not alarm_settings:
            raise ValueError("Alarm drain requires enabled generation alarms")
        summary = json.loads(summary_path.read_text())
        if summary.get("completed_training") is not True:
            raise ValueError("Alarm-only drain requires completed training")
        attempts = list(directory.glob("alarm-drain-attempt-*.json"))
        if len(attempts) >= plan.get("max_alarm_drain_allocations", 32):
            raise ValueError("Generation alarm drain continuation limit reached")
        write_json(directory / f"alarm-drain-attempt-{os.environ['SLURM_JOB_ID']}.json", {"action": action})
        result = _run_generation_alarms(plan, spec, stage, action, matrix_path, directory, None)
        if not result["final_complete"]:
            submit(plan_path, plan, arm, stage, "alarm_drain")
            return
        _alarm_completion(directory, summary, alarm_settings, result=result)
        advance_completed_training(plan_path, plan, arm, stage, directory, summary, alarm_settings)
    elif action == "export":
        summary = json.loads(summary_path.read_text())
        if not summary["completed_training"] or not summary["best_tag"]:
            raise ValueError("Selection requires completed training and validation")
        if alarm_settings:
            _alarm_completion(directory, summary, alarm_settings)
        destination = training / "export-selected"
        arguments += ["--resume-from-checkpoint", training / summary["best_tag"], "--export-only", "--export-dir", destination]
        srun_python("scripts/train_sft_s0_zero3.py", arguments)
        if not (destination / "comparison_export.json").is_file():
            raise ValueError("The selected best export has not been published")
        write_json(directory / "selection.json", {"export_dir": str(destination), "checkpoint": summary["best_tag"],
            "selection": "lowest_validation_assistant_loss", "completed_training": True})
        schedule_evaluation(plan_path, plan, arm, stage)
    else:
        split = os.environ.get("COMPARISON_SPLIT", "validation")
        evaluated_stage = os.environ.get("COMPARISON_EVALUATED_STAGE", stage)
        panel_dir = directory / f"{split}-{evaluated_stage}"
        arguments = ["--config", matrix_path, "--method-id", spec["method_id"],
            "--export-dir", selected_export(plan, arm, stage), "--evaluated-stage", evaluated_stage,
            "--split", split, "--output-dir", panel_dir,
            "--replicas", plan["evaluation"][spec["model"]]["replicas"]]
        if split != "validation":
            arguments += ["--validation-report", validation_gate(plan, arm, stage)]
            sample = test_sample(plan, spec, evaluated_stage)
            if sample is not None:
                arguments += ["--sample-rows", sample["rows"], "--sample-seed", sample["seed"]]
        if action == "evaluate":
            arguments += ["--replica", os.environ["SLURM_ARRAY_TASK_ID"], "--run-seconds", 5400]
            srun_python("scripts/run_world_model_comparison_eval.py", arguments)
        elif action == "merge":
            arguments += ["--merge"]
            subprocess.run([sys.executable, str(ROOT / "scripts/run_world_model_comparison_eval.py"), *map(str, arguments)], check=True)
            merge = json.loads((panel_dir / "merge_status.json").read_text())
            if merge["complete"]:
                publish_final_eval(panel_dir, selected_export(plan, arm, stage))
            if not merge["complete"]:
                if len(list(panel_dir.glob("continuation-*.json"))) >= plan.get("max_evaluation_allocations", 32):
                    raise ValueError("Evaluation continuation limit reached")
                write_json(panel_dir / f"continuation-{os.environ['SLURM_JOB_ID']}.json", merge)
                if plan["evaluation"][spec["model"]].get("submission_mode") == "single_allocation":
                    schedule_evaluation(plan_path, plan, arm, stage, split=split,
                        evaluated_stage=evaluated_stage, indices=merge["incomplete_replicas"])
                else:
                    array = submit(plan_path, plan, arm, stage, "evaluate", indices=merge["incomplete_replicas"], evaluated_stage=evaluated_stage)
                    submit(plan_path, plan, arm, stage, "merge", dependency=array, evaluated_stage=evaluated_stage)
            elif split == "validation":
                if not merge["gate_passed"]:
                    write_json(directory / "gate_stopped.json", {"stage": stage, "report": str(panel_dir / "report.json"),
                        "reason": "validation_gate_failed", "sealed_test_opened": False})
                    print("Validation gate failed; sealed tests and the next stage remain closed.", flush=True)
                    return
                from scripts.world_model_comparison_handoff import create_parent_validation_receipt
                create_parent_validation_receipt(selected_export(plan, arm, stage), panel_dir / "report.json", directory / "parent_validation_receipt.json")
                for evaluated in range(int(stage[1:]) + 1):
                    schedule_evaluation(plan_path, plan, arm, stage, split="test", evaluated_stage=f"s{evaluated}")
                next_stage = f"s{int(stage[1:]) + 1}"
                if (stage in {"s0", "s1"} or next_stage in plan.get("stage_configs", {})) and training_requested(plan, arm, next_stage):
                    submit(plan_path, plan, arm, next_stage, "train")
        else:
            raise ValueError(f"Unknown action {action}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--expected-plan-sha256")
    parser.add_argument("--submit", action="store_true")
    parser.add_argument("--arm")
    parser.add_argument("--stage", default="s0")
    parser.add_argument("--action", default="train")
    parser.add_argument("--dependency", help="Completed bridge/export job IDs for --submit --action start_evaluation")
    args = parser.parse_args()
    plan = verify_plan(args.plan, args.expected_plan_sha256)
    if args.submit:
        for arm in ([args.arm] if args.arm else plan["arms"]):
            if arm not in plan["arms"]:
                raise ValueError("Unknown experiment arm")
            if args.action in {"start_evaluation", "native_lora_export"}:
                submit(args.plan, plan, arm, args.stage, args.action, dependency=args.dependency)
            else:
                if args.action != "train" or args.dependency:
                    raise ValueError("Only start_evaluation accepts an explicit dispatch dependency")
                # A stage-only plan (for example S1 from a pinned S0 parent) starts at --stage.
                submit(args.plan, plan, arm, args.stage, "train",
                       dependency=plan["qualification_dependencies"][arm])
    else:
        if args.arm not in plan["arms"]:
            raise ValueError("Unknown experiment arm")
        execute(args.plan, plan, args.arm, args.stage, args.action)


if __name__ == "__main__":
    main()
