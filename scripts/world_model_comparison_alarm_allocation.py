"""Run resident alarms with a local trainer or a separately allocated trainer."""

from __future__ import annotations

import json
from contextlib import suppress
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import ROOT, load_matrix, select_arm
from scripts.world_model_comparison_tracking import _immutable_json

GENERATION_MARGIN_SECONDS = 240
TRAINING_SHUTDOWN_RESERVE_SECONDS = 900
EXTERNAL_TRAINING_SCHEMA = "mentor-rl-comparison-external-training-status-v1"
TERMINAL_SLURM_STATES = frozenset({
    "BOOT_FAIL", "CANCELLED", "COMPLETED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "SPECIAL_EXIT", "TIMEOUT",
})


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def validate_training_continuation(summary, training_directory):
    """Require a durable optimizer boundary and actual progress before requeue."""
    tag = summary.get("final_checkpoint")
    if (summary.get("completed_training") is not False
            or summary.get("stopped_for_walltime") is not True
            or type(summary.get("invocation_updates")) is not int
            or summary["invocation_updates"] < 1
            or type(summary.get("step")) is not int or summary["step"] < 1
            or not isinstance(tag, str) or not re.fullmatch(r"checkpoint-step-\d{6,}", tag)
            or tag != f"checkpoint-step-{summary.get('step', -1):06d}"):
        raise ValueError("Training continuation requires walltime progress and a complete checkpoint")
    checkpoint = Path(training_directory) / tag
    if not (checkpoint / "CHECKPOINT_COMPLETE").is_file():
        raise ValueError("Training continuation checkpoint is incomplete")
    state = json.loads((checkpoint / "comparison_state.json").read_text())
    if any(state.get(name) != summary.get(name) for name in (
            "run_id", "step", "epoch", "next_update", "method_id", "stage", "matrix_sha256")):
        raise ValueError("Training continuation checkpoint differs from its summary")


def read_external_training_status(path, root, *, method_id, stage, matrix_sha256):
    """Validate the producer's atomic status and its durable training identity.

    A missing marker or run.json is expected while the trainer is queued/loading.
    Completion requires its real summary; a status flag alone cannot bless a run.
    """
    path, root = Path(path), Path(root)
    if not path.is_file():
        return None
    status = json.loads(path.read_text())
    if (status.get("schema_version") != EXTERNAL_TRAINING_SCHEMA
            or status.get("state") not in {"running", "checkpointed", "completed", "failed"}
            or any(status.get(key) != value for key, value in {
                "method_id": method_id, "stage": stage, "matrix_sha256": matrix_sha256}.items())
            or not isinstance(status.get("run_id"), str) or not status["run_id"]
            or not isinstance(status.get("training_directory"), str)
            or not Path(status["training_directory"]).is_absolute()):
        raise ValueError("External training status has an invalid schema or training identity")
    identity_path = root / "run.json"
    identity = json.loads(identity_path.read_text()) if identity_path.is_file() else None
    names = ("run_id", "method_id", "stage", "matrix_sha256", "training_directory")
    if identity is not None and any(identity.get(name) != status[name] for name in names):
        raise ValueError("External training status differs from the immutable alarm run identity")
    if status["state"] == "failed":
        raise RuntimeError("External training failed: " + str(status.get("error", "inspect training logs")))
    if status["state"] in {"completed", "checkpointed"}:
        if identity is None:
            raise ValueError("External training completed without its immutable alarm run identity")
        summary_path = Path(status["training_directory"]) / "training_summary.json"
        if not summary_path.is_file():
            raise ValueError("External training completed without a training summary")
        if status.get("training_summary_sha256") != file_sha256(summary_path):
            raise ValueError("External training completion changed its training summary SHA256")
        summary = json.loads(summary_path.read_text())
        if any(summary.get(name) != status[name] for name in names[:-1]):
            raise ValueError("External training completion differs from its bound training summary")
        if status["state"] == "checkpointed":
            validate_training_continuation(summary, status["training_directory"])
            if not re.fullmatch(r"[1-9][0-9]*", str(status.get("continuation_job_id", ""))):
                raise ValueError("Checkpointed training lacks its continuation job")
        elif summary.get("completed_training") is not True:
            raise ValueError("External training completion differs from its bound training summary")
    return status


def external_trainer_scheduler_state(status):
    """One bounded read before retrying a watcher whose producer marker is stale.

    Missing/delayed accounting is not proof of death. The orchestration retry
    limit still applies; active polling never calls Slurm accounting.
    """
    if not os.environ.get("SLURM_JOB_ID") or not status or status.get("job_id") is None:
        return None
    job = str(status.get("continuation_job_id") if status.get("state") == "checkpointed"
              else status["job_id"])
    if not re.fullmatch(r"[1-9][0-9]*", job):
        raise ValueError("External trainer marker has an invalid Slurm job ID")
    try:
        result = subprocess.run(["sacct", "-X", "-n", "-P", "-j", job,
                                 "--format=JobIDRaw,State"], text=True, capture_output=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    for line in result.stdout.splitlines():
        fields = line.strip().split("|")
        if len(fields) >= 2 and fields[0] == job:
            return fields[1].split()[0].rstrip("+") if fields[1].strip() else None
    return None


def partition_nodes(nodes, training_nodes, nodes_per_replica, replicas):
    if (type(training_nodes) is not int or training_nodes < 0
            or type(nodes_per_replica) is not int or nodes_per_replica < 1
            or type(replicas) is not int or replicas < 1):
        raise ValueError("Invalid training/alarm node counts")
    required = training_nodes + nodes_per_replica * replicas
    if len(nodes) < required or len(set(nodes)) != len(nodes):
        raise ValueError("Allocation lacks distinct nodes for the requested training and alarm groups")
    training = nodes[:training_nodes]
    alarms = [nodes[training_nodes + index * nodes_per_replica:
                    training_nodes + (index + 1) * nodes_per_replica] for index in range(replicas)]
    return training, alarms


def step_command(nodes, command):
    python = os.environ.get("COMPARISON_PYTHON", sys.executable)
    return ["srun", "--exclusive", "--exact", "--kill-on-bad-exit=1",
        f"--nodes={len(nodes)}", f"--ntasks={len(nodes) * 8}", "--ntasks-per-node=8",
        "--gpus-per-node=8", "--cpus-per-task=7", "--nodelist=" + ",".join(nodes),
        "--cpu-bind=cores", "--gpu-bind=none", "--accel-bind=none",
        python, str(ROOT / "scripts/world_model_comparison_runtime.py"), "--", *map(str, command)]


def step_environment(nodes, group_index):
    environment = dict(os.environ)
    for name in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT"):
        environment.pop(name, None)
    base = int(os.environ.get("MASTER_PORT", "29500"))
    if not 1024 <= base + group_index <= 65535:
        raise ValueError("Alarm replica master port is outside the valid range")
    environment.update(MASTER_ADDR=nodes[0], MASTER_PORT=str(base + group_index))
    return environment


def _launch(nodes, command, group_index, log_path):
    with Path(log_path).open("ab", buffering=0) as log:
        return subprocess.Popen(step_command(nodes, command), cwd=ROOT,
            env=step_environment(nodes, group_index), stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)


def _result_directory(root, request):
    return Path(root) / "results" / f"step-{request['step']:06d}"


def discover_requests(root, method_id, stage):
    from scripts.world_model_comparison_alarm import read_request
    found = []
    for path in sorted((Path(root) / "requests").glob("step-*.json")):
        request, digest = read_request(path, root)
        if request["method_id"] != method_id or request["stage"] != stage:
            raise ValueError("Alarm queue belongs to another training arm or stage")
        found.append({"path": path.resolve(), "request": request, "sha256": digest})
    if sum(item["request"]["is_final"] for item in found) > 1:
        raise ValueError("A training run advertised multiple final alarm requests")
    return found


def _has_partial_rows(root, item):
    directory = _result_directory(root, item["request"])
    return any(directory.glob("replica-*.identity.json")) or any(directory.glob("replica-*.jsonl"))


def _skipped(root, item):
    path = Path(root) / "skipped" / item["path"].name
    if not path.is_file():
        return False
    receipt = json.loads(path.read_text())
    if receipt.get("request_sha256") != item["sha256"] or item["request"]["is_final"]:
        raise ValueError("Invalid skipped alarm request identity")
    return True


def choose_request(root, requests, completed):
    """Resume partial results before selecting the newest untouched request."""
    pending = [item for item in requests if item["sha256"] not in completed]
    partial = [item for item in pending if _has_partial_rows(root, item)]
    if partial:
        return min(partial, key=lambda item: item["request"]["step"])
    ready = [item for item in pending if not _skipped(root, item)]
    if not ready:
        return None
    finals = [item for item in ready if item["request"]["is_final"]]
    selected = finals[0] if finals else max(ready, key=lambda item: item["request"]["step"])
    for item in ready:
        if item is selected or item["request"]["is_final"]:
            continue
        if item["request"]["step"] < selected["request"]["step"]:
            _immutable_json(Path(root) / "skipped" / item["path"].name, {
                "request_sha256": item["sha256"], "request_path": str(item["path"]),
                "step": item["request"]["step"], "reason": "superseded_before_generation",
                "superseded_by_step": selected["request"]["step"]})
    return selected


def _statuses_ready(root, item, replicas):
    directory = _result_directory(root, item["request"])
    paths = [directory / f"replica-{index:04d}.status.json" for index in range(replicas)]
    return all(path.is_file() and json.loads(path.read_text()).get("complete") is True for path in paths)


def _recover_reports(matrix, root, requests, replicas, completed):
    from scripts.world_model_comparison_alarm import merge_alarm_request
    for item in requests:
        if item["sha256"] in completed:
            continue
        directory = _result_directory(root, item["request"])
        if (directory / "report.json").is_file() or _statuses_ready(root, item, replicas):
            report = merge_alarm_request(matrix, item["path"], root, replicas)
            if report is None:
                raise ValueError("An existing alarm report or completed status set has incomplete rows")
            completed[item["sha256"]] = str(directory / "report.json")


def _dispatch_statuses(assignment, sequence, item, replicas):
    paths = [Path(assignment) / f"status-{sequence:06d}-{index:04d}.json" for index in range(replicas)]
    if not all(path.is_file() for path in paths):
        return None
    statuses = [json.loads(path.read_text()) for path in paths]
    for status in statuses:
        if (status.get("request_sha256") != item["sha256"] or type(status.get("complete")) is not bool
                or any(type(status.get(key)) is not int or status[key] < 0
                       for key in ("completed_rows", "invocation_completed_rows"))):
            raise ValueError("Alarm dispatch completion status changed identity or counts")
    return statuses


def _finish_dispatch(matrix, root, item, replicas, statuses, completed):
    from scripts.world_model_comparison_alarm import merge_alarm_request
    report = merge_alarm_request(matrix, item["path"], root, replicas)
    if report is not None:
        completed[item["sha256"]] = str(_result_directory(root, item["request"]) / "report.json")
        return True
    if all(status["complete"] for status in statuses):
        raise ValueError("Alarm workers claimed completion but complete-panel merging failed")
    if sum(status["invocation_completed_rows"] for status in statuses) == 0:
        raise RuntimeError("Alarm allocation completed no new rows; inspect initialization and generation throughput")
    return False


def _check_process(process, label, *, may_exit=False):
    code = process.poll()
    if code is not None and (code != 0 or not may_exit):
        raise RuntimeError(f"{label} exited unexpectedly with status {code}")
    return code


def _wait_process(process, deadline, label):
    while process.poll() is None:
        if time.time() >= deadline:
            raise TimeoutError(f"{label} did not close before the allocation shutdown deadline")
        time.sleep(min(1.0, max(0.01, deadline - time.time())))
    if process.returncode != 0:
        raise RuntimeError(f"{label} exited with status {process.returncode}")


def _terminate_owned(processes):
    """Only terminate process groups created by this controller's Popen calls."""
    live = [process for process in processes if process.poll() is None]
    for process in live:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + 30
    while any(process.poll() is None for process in live) and time.time() < deadline:
        time.sleep(.2)
    for process in live:
        if process.poll() is None:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass


def run_alarm_allocation(*, matrix_path, method_id, training_command, alarm_root,
                         nodes_per_replica, replicas, training_nodes, run_seconds,
                         external_training_status=None):
    """Return completion receipts after orderly worker and trainer shutdown."""
    if type(run_seconds) is not int or run_seconds <= GENERATION_MARGIN_SECONDS:
        raise ValueError("Alarm allocations need more than 240 seconds for generation and shutdown")
    if (training_command is None) != (training_nodes == 0):
        raise ValueError("Training commands and reserved training nodes must be provided together")
    if training_command is not None and not training_command:
        raise ValueError("The training command is empty")
    if external_training_status is not None and training_command is not None:
        raise ValueError("External trainer status cannot accompany a local training command")
    matrix_path, root = Path(matrix_path).resolve(), Path(alarm_root).resolve()
    external_training_status = (Path(external_training_status).resolve()
                                if external_training_status is not None else None)
    matrix_sha256 = file_sha256(matrix_path)
    matrix, _ = load_matrix(matrix_path)
    arm = select_arm(matrix, method_id)
    minimum_dispatch_seconds = (30 if os.environ.get("COMPARISON_ALARM_TINY") == "1"
                                else {"gpt_oss_120b": 900, "inkling": 1800}[arm["model"]])
    stage = matrix.get("stage", "s0")
    hostlist = os.environ.get("SLURM_JOB_NODELIST")
    if not hostlist:
        raise ValueError("Generation alarm allocations require SLURM_JOB_NODELIST")
    hostnames = subprocess.run(["scontrol", "show", "hostnames", hostlist], check=True,
                              capture_output=True, text=True).stdout.split()
    training_group, groups = partition_nodes(hostnames, training_nodes, nodes_per_replica, replicas)
    job = os.environ.get("SLURM_JOB_ID", "local")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", job):
        raise ValueError("Unsafe allocation identity")
    allocation = root / "allocations" / f"job-{job}-pid-{os.getpid()}-{time.time_ns()}"
    assignment = allocation / "assignment"
    assignment.mkdir(parents=True, exist_ok=False)
    deadline = time.time() + run_seconds
    generation_deadline = deadline - GENERATION_MARGIN_SECONDS
    _write_json(allocation / "identity.json", {"matrix_sha256": matrix_sha256,
        "method_id": method_id, "training_nodes": training_group, "alarm_nodes": groups,
        "generation_deadline": generation_deadline, "controller_deadline": deadline,
        "minimum_dispatch_seconds": minimum_dispatch_seconds,
        "external_training_status": str(external_training_status) if external_training_status else None})
    python = os.environ.get("COMPARISON_PYTHON", sys.executable)
    processes, workers, trainer, active, sequence, completed = [], [], None, None, 0, {}
    try:
        if training_command is not None:
            trainer = _launch(training_group, training_command, 0, allocation / "training.log")
            processes.append(trainer)
        for index, nodes in enumerate(groups):
            command = [python, str(ROOT / "scripts/world_model_comparison_alarm.py"),
                "--config", matrix_path, "--method-id", method_id, "--alarm-root", root,
                "--assignment-dir", assignment, "--replica", index, "--replicas", replicas]
            worker = _launch(nodes, command, index + 1, allocation / f"alarm-{index:04d}.log")
            workers.append(worker)
            processes.append(worker)
        while True:
            external_status = (read_external_training_status(external_training_status, root,
                method_id=method_id, stage=stage, matrix_sha256=matrix_sha256)
                if external_training_status is not None else None)
            training_done = (bool(external_status and external_status["state"] == "completed")
                             if external_training_status is not None else
                             trainer is None or _check_process(trainer, "Training step", may_exit=True) == 0)
            for index, worker in enumerate(workers):
                _check_process(worker, f"Alarm replica {index}")
            requests = discover_requests(root, method_id, stage)
            # A completed report is immutable: finish publication without
            # redispatching and rewriting the shard invocation counters.
            _recover_reports(matrix, root, requests, replicas, completed)
            if (external_training_status is not None and training_done
                    and not any(item["request"]["is_final"] for item in requests)):
                raise RuntimeError("Completed external training has no final alarm request")
            if active is not None:
                statuses = _dispatch_statuses(assignment, sequence - 1, active, replicas)
                if statuses is not None:
                    if not _finish_dispatch(matrix, root, active, replicas, statuses, completed):
                        active = None
                        break
                    active = None
            if (external_training_status is not None and active is None
                    and any(item["request"]["is_final"] and item["sha256"] in completed for item in requests)):
                break
            if time.time() >= generation_deadline:
                break
            if active is None:
                # Export hashing/model loading cannot be interrupted between
                # GPU forwards. Preserve a pending request for the next
                # allocation instead of starting too close to shutdown.
                if generation_deadline - time.time() < minimum_dispatch_seconds:
                    break
                selected = choose_request(root, requests, completed)
                if selected is not None:
                    active = selected
                    _immutable_json(assignment / f"dispatch-{sequence:06d}.json", {
                        "request_path": str(active["path"]), "request_sha256": active["sha256"],
                        "deadline": generation_deadline, "sequence": sequence})
                    sequence += 1
                elif training_done:
                    break
            time.sleep(1)
        _write_json(assignment / "stop.json", {"reason": "allocation_generation_finished"})
        for index, worker in enumerate(workers):
            _wait_process(worker, deadline, f"Alarm replica {index}")
        if active is not None:
            statuses = _dispatch_statuses(assignment, sequence - 1, active, replicas)
            if statuses is None:
                raise RuntimeError("Alarm workers exited without their active dispatch receipts")
            _finish_dispatch(matrix, root, active, replicas, statuses, completed)
        if trainer is not None:
            _wait_process(trainer, deadline + TRAINING_SHUTDOWN_RESERVE_SECONDS, "Training step")
        requests = discover_requests(root, method_id, stage)
        _recover_reports(matrix, root, requests, replicas, completed)
        pending = [item for item in requests if item["sha256"] not in completed
                   and (_has_partial_rows(root, item) or not _skipped(root, item))]
        final = next((item for item in requests if item["request"]["is_final"]), None)
        if training_command is None and external_training_status is None and final is None:
            raise RuntimeError("Alarm drain has no final training request")
        final_complete = bool(final and final["sha256"] in completed)
        if final_complete and not (root / "finalized.json").is_file():
            raise RuntimeError("Final alarm merging did not finalize the shared training run")
        result = {"complete": not pending, "final_complete": final_complete,
                  "completed_reports": list(completed.values())}
        if external_training_status is not None:
            status = read_external_training_status(external_training_status, root,
                method_id=method_id, stage=stage, matrix_sha256=matrix_sha256)
            scheduler_state = None
            if not final_complete and status and status["state"] in {"running", "checkpointed"}:
                observed_job = (status["continuation_job_id"] if status["state"] == "checkpointed"
                                else status.get("job_id"))
                scheduler_state = external_trainer_scheduler_state(status)
                if scheduler_state in TERMINAL_SLURM_STATES:
                    # The producer may have atomically published its terminal
                    # marker after our first read but before sacct returned.
                    status = read_external_training_status(external_training_status, root,
                        method_id=method_id, stage=stage, matrix_sha256=matrix_sha256)
                    current_job = ((status["continuation_job_id"] if status["state"] == "checkpointed"
                                    else status.get("job_id")) if status else None)
                    if status is None or (status["state"] != "completed" and current_job == observed_job):
                        raise RuntimeError(f"External trainer job {observed_job} "
                            f"is {scheduler_state} without a completed training marker; refusing alarm-watch retry")
            if status and status["state"] == "completed" and final is None:
                raise RuntimeError("Completed external training has no final alarm request")
            result.update(complete=final_complete and not pending,
                          external_training_state=status["state"] if status else "awaiting_status")
            if scheduler_state is not None:
                result["external_training_scheduler_state"] = scheduler_state
        _write_json(allocation / "result.json", result)
        return result
    except BaseException as error:
        with suppress(OSError):
            _write_json(assignment / "stop.json", {"reason": "allocation_error", "error": str(error)})
        _terminate_owned(processes)
        with suppress(OSError):
            _write_json(allocation / "error.json", {"type": type(error).__name__, "error": str(error)})
        raise
