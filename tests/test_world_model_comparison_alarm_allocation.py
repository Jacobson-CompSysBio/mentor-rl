"""Allocation scheduling and cleanup without Slurm, model loading, or W&B."""

import json
import os
from pathlib import Path
import signal
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import world_model_comparison_alarm_allocation as allocation


def item(root, step, *, final=False):
    path = root / "requests" / f"step-{step:06d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    request = {"step": step, "is_final": final}
    path.write_text(json.dumps(request))
    return {"path": path, "request": request, "sha256": allocation.file_sha256(path)}


def test_nodes_ports_ranks_and_runtime_wrapper_are_disjoint():
    train, groups = allocation.partition_nodes([f"n{i}" for i in range(6)], 2, 2, 2)
    assert train == ["n0", "n1"] and groups == [["n2", "n3"], ["n4", "n5"]]
    command = allocation.step_command(groups[0], ["python", "trainer.py", "--argument", "literal value"])
    for argument in ("--exclusive", "--exact", "--nodes=2", "--ntasks=16", "--ntasks-per-node=8",
                     "--gpus-per-node=8", "--cpus-per-task=7", "--nodelist=n2,n3"):
        assert argument in command
    assert str(allocation.ROOT / "scripts/world_model_comparison_runtime.py") in command
    assert command[-2:] == ["--argument", "literal value"]
    with patch.dict(os.environ, {"RANK": "21", "WORLD_SIZE": "64", "LOCAL_RANK": "5", "MASTER_PORT": "24000",
                                "WANDB_SERVICE": "parent-service-token", "WANDB_SERVICE_TRANSPORT": "tcp"}):
        first = allocation.step_environment(groups[0], 1)
        second = allocation.step_environment(groups[1], 2)
    assert first["MASTER_ADDR"] == "n2" and second["MASTER_ADDR"] == "n4"
    assert first["MASTER_PORT"] == "24001" and second["MASTER_PORT"] == "24002"
    assert not {"RANK", "WORLD_SIZE", "LOCAL_RANK"} & first.keys()
    assert not {"WANDB_SERVICE", "WANDB_SERVICE_TRANSPORT"} & first.keys()
    with pytest.raises(ValueError, match="distinct nodes"):
        allocation.partition_nodes(["n1", "n1"], 0, 1, 2)


def test_partial_request_precedes_latest_and_final_is_never_skipped(tmp_path):
    requests = [item(tmp_path, step, final=step == 4) for step in (1, 2, 3, 4)]
    partial = tmp_path / "results/step-000001"
    partial.mkdir(parents=True)
    (partial / "replica-0000.identity.json").write_text("{}")
    assert allocation.choose_request(tmp_path, requests, {}) is requests[0]
    assert not (tmp_path / "skipped").exists()
    completed = {requests[0]["sha256"]: "first-report"}
    assert allocation.choose_request(tmp_path, requests, completed) is requests[-1]
    assert sorted(path.name for path in (tmp_path / "skipped").iterdir()) == ["step-000002.json", "step-000003.json"]
    assert not (tmp_path / "skipped/step-000004.json").exists()


def test_completed_report_is_published_without_redispatch(tmp_path):
    request = item(tmp_path, 5, final=True)
    directory = tmp_path / "results/step-000005"
    directory.mkdir(parents=True)
    (directory / "report.json").write_text("{}")
    completed = {}
    with patch("scripts.world_model_comparison_alarm.merge_alarm_request", return_value={"metrics": {}}) as merge:
        allocation._recover_reports({}, tmp_path, [request], 2, completed)
        allocation._recover_reports({}, tmp_path, [request], 2, completed)
    merge.assert_called_once()
    assert allocation.choose_request(tmp_path, [request], completed) is None


def test_incomplete_zero_progress_fails_instead_of_looping(tmp_path):
    request = item(tmp_path, 2)
    statuses = [{"complete": False, "invocation_completed_rows": 0} for _ in range(2)]
    with patch("scripts.world_model_comparison_alarm.merge_alarm_request", return_value=None):
        with pytest.raises(RuntimeError, match="no new rows"):
            allocation._finish_dispatch({}, tmp_path, request, 2, statuses, {})


class FakeProcess:
    def __init__(self, root, *, training=False, failure=None, pid=90001):
        self.root, self.training, self.failure, self.pid = root, training, failure, pid
        self.returncode = None

    def poll(self):
        if self.failure is not None:
            self.returncode = self.failure
        elif self.training or list(self.root.glob("allocations/*/assignment/stop.json")):
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        return self.poll()


def run_mocked(tmp_path, requests, *, run_seconds=2000, fail_worker=False,
               external_status=None, on_sleep=None, expected_error=None):
    matrix_path = tmp_path / "matrix.json"
    matrix_path.write_text("{}")
    clock = SimpleNamespace(now=1000.0)
    processes, dispatched, merged = [], [], []
    original_write = allocation._immutable_json

    def write(path, value):
        result = original_write(path, value)
        if Path(path).name.startswith("dispatch-"):
            dispatched.append(value)
            for replica in range(2):
                allocation._write_json(Path(path).parent / f"status-{value['sequence']:06d}-{replica:04d}.json", {
                    "request_sha256": value["request_sha256"], "complete": True,
                    "completed_rows": 1, "invocation_completed_rows": 1})
        return result

    def launch(nodes, command, group, log):
        process = FakeProcess(tmp_path, training=group == 0,
                              failure=7 if fail_worker and group == 1 else None, pid=90000 + group)
        processes.append(process)
        return process

    def merge(matrix, path, root, replicas):
        current = next(value for value in requests if value["path"] == path)
        merged.append(current["request"]["step"])
        report_path = allocation._result_directory(root, current["request"]) / "report.json"
        allocation._write_json(report_path, {"step": current["request"]["step"]})
        if current["request"]["is_final"]:
            allocation._write_json(tmp_path / "finalized.json", {"done": True})
        return {"step": current["request"]["step"]}

    def sleep(seconds):
        clock.now += seconds
        if on_sleep is not None:
            on_sleep(clock, requests)

    arguments = dict(matrix_path=matrix_path, method_id="arm",
        training_command=None if external_status else ["python", "train.py"],
        alarm_root=tmp_path, nodes_per_replica=1, replicas=2,
        training_nodes=0 if external_status else 1, run_seconds=run_seconds,
        external_training_status=external_status)

    with patch.dict(os.environ, {"SLURM_JOB_NODELIST": "n[0-2]", "SLURM_JOB_ID": "123"}), \
            patch.object(allocation, "load_matrix", return_value=({"stage": "s0"}, {})), \
            patch.object(allocation, "select_arm", return_value={"model": "gpt_oss_120b"}), \
            patch.object(allocation.subprocess, "run", return_value=SimpleNamespace(stdout="n0\nn1\nn2\n")), \
            patch.object(allocation, "discover_requests", return_value=requests), \
            patch.object(allocation, "_launch", side_effect=launch), \
            patch.object(allocation, "_immutable_json", side_effect=write), \
            patch.object(allocation.time, "time", side_effect=lambda: clock.now), \
            patch.object(allocation.time, "time_ns", return_value=123), \
            patch.object(allocation.time, "sleep", side_effect=sleep), \
            patch.object(allocation, "_terminate_owned") as cleanup, \
            patch("scripts.world_model_comparison_alarm.merge_alarm_request", side_effect=merge):
        if fail_worker or expected_error:
            with pytest.raises(RuntimeError, match=expected_error or "status 7"):
                allocation.run_alarm_allocation(**arguments)
            assert cleanup.call_args.args[0] == processes
            return None, dispatched, merged
        result = allocation.run_alarm_allocation(**arguments)
        cleanup.assert_not_called()
    assert len(processes) == (2 if external_status else 3)
    return result, dispatched, merged


def test_resident_workers_finish_partial_then_latest_final(tmp_path):
    requests = [item(tmp_path, step, final=step == 3) for step in (1, 2, 3)]
    directory = tmp_path / "results/step-000001"
    directory.mkdir(parents=True)
    (directory / "replica-0000.identity.json").write_text("{}")
    result, dispatched, merged = run_mocked(tmp_path, requests)
    assert [Path(value["request_path"]).name for value in dispatched] == ["step-000001.json", "step-000003.json"]
    assert merged == [1, 3]
    assert result["complete"] and result["final_complete"]
    assert len(result["completed_reports"]) == 2
    assert all(value["deadline"] == 2760 for value in dispatched)
    assert (tmp_path / "skipped/step-000002.json").is_file()


def test_no_model_load_starts_without_minimum_remaining_budget(tmp_path):
    request = item(tmp_path, 2, final=True)
    result, dispatched, merged = run_mocked(tmp_path, [request], run_seconds=1000)
    assert not dispatched and not merged
    assert result == {"complete": False, "final_complete": False, "completed_reports": []}
    identity = json.loads(next(tmp_path.glob("allocations/*/identity.json")).read_text())
    assert identity["minimum_dispatch_seconds"] == 900


def test_worker_failure_aborts_owned_steps_and_preserves_error(tmp_path):
    run_mocked(tmp_path, [item(tmp_path, 2, final=True)], fail_worker=True)
    error = json.loads(next(tmp_path.glob("allocations/*/error.json")).read_text())
    assert "status 7" in error["error"]


def test_cleanup_signals_only_owned_live_process_groups():
    live = SimpleNamespace(pid=12345, returncode=None)
    live.poll = lambda: live.returncode
    live.wait = lambda timeout=None: live.returncode
    exited = SimpleNamespace(pid=54321, poll=lambda: 0)
    def signal_group(pid, signum):
        assert pid == live.pid and signum == signal.SIGTERM
        live.returncode = -signum
    with patch.object(allocation.os, "killpg", side_effect=signal_group) as kill:
        allocation._terminate_owned([live, exited])
    kill.assert_called_once_with(live.pid, signal.SIGTERM)


def external_marker(root, state="running"):
    matrix = root / "matrix.json"
    matrix.write_text("{}")
    training = root / "training"
    training.mkdir(exist_ok=True)
    identity = {"run_id": "test-training-123", "method_id": "arm", "stage": "s0",
                "matrix_sha256": allocation.file_sha256(matrix), "training_directory": str(training.resolve())}
    allocation._write_json(root / "run.json", identity)
    value = dict(identity, schema_version=allocation.EXTERNAL_TRAINING_SCHEMA, state=state)
    if state in {"completed", "checkpointed"}:
        summary = training / "training_summary.json"
        content = dict(identity, completed_training=state == "completed")
        if state == "checkpointed":
            content.update(step=54, epoch=0, next_update=54, invocation_updates=54,
                stopped_for_walltime=True, final_checkpoint="checkpoint-step-000054")
            checkpoint = training / content["final_checkpoint"]
            allocation._write_json(checkpoint / "comparison_state.json", content)
            (checkpoint / "CHECKPOINT_COMPLETE").write_text("complete\n")
            value["continuation_job_id"] = "456"
        allocation._write_json(summary, content)
        value["training_summary_sha256"] = allocation.file_sha256(summary)
    path = root / "external_status.json"
    allocation._write_json(path, value)
    return path


def read_external(root, path):
    return allocation.read_external_training_status(path, root, method_id="arm", stage="s0",
        matrix_sha256=allocation.file_sha256(root / "matrix.json"))


def test_external_completion_requires_exact_run_and_real_hashed_summary(tmp_path):
    path = external_marker(tmp_path, "completed")
    assert read_external(tmp_path, path)["state"] == "completed"
    value = json.loads(path.read_text())
    value["run_id"] = "unrelated-training"
    allocation._write_json(path, value)
    with pytest.raises(ValueError, match="immutable alarm run identity"):
        read_external(tmp_path, path)
    path = external_marker(tmp_path, "completed")
    summary = tmp_path / "training/training_summary.json"
    value = json.loads(summary.read_text())
    value["completed_training"] = False
    allocation._write_json(summary, value)
    with pytest.raises(ValueError, match="summary SHA256"):
        read_external(tmp_path, path)
    status = json.loads(path.read_text())
    status["training_summary_sha256"] = allocation.file_sha256(summary)
    allocation._write_json(path, status)
    with pytest.raises(ValueError, match="bound training summary"):
        read_external(tmp_path, path)


def test_checkpointed_trainer_keeps_watchers_alive_between_allocations(tmp_path):
    path = external_marker(tmp_path, "checkpointed")
    assert read_external(tmp_path, path)["continuation_job_id"] == "456"
    def advance(clock, requests):
        clock.now += 2000
    with patch.object(allocation, "external_trainer_scheduler_state", return_value="PENDING") as accounting:
        result, dispatched, merged = run_mocked(tmp_path, [], external_status=path, on_sleep=advance)
    assert result["external_training_state"] == "checkpointed"
    assert result["final_complete"] is False
    assert not dispatched and not merged
    accounting.assert_called_once()
    assert accounting.call_args.args[0]["continuation_job_id"] == "456"
    checkpoint = tmp_path / "training/checkpoint-step-000054/CHECKPOINT_COMPLETE"
    checkpoint.unlink()
    with pytest.raises(ValueError, match="checkpoint is incomplete"):
        read_external(tmp_path, path)


def test_checkpointed_trainer_stops_watchers_if_its_queued_continuation_dies(tmp_path):
    path = external_marker(tmp_path, "checkpointed")
    def advance(clock, requests):
        clock.now += 2000
    with patch.object(allocation, "external_trainer_scheduler_state", return_value="CANCELLED"):
        run_mocked(tmp_path, [], external_status=path, on_sleep=advance,
                   expected_error="trainer job 456 is CANCELLED")


def test_completed_allocation_can_publish_a_continuation_during_accounting_probe(tmp_path):
    path = external_marker(tmp_path)
    def advance(clock, requests):
        clock.now += 2000
    def checkpoint(status):
        external_marker(tmp_path, "checkpointed")
        return "COMPLETED"
    with patch.object(allocation, "external_trainer_scheduler_state", side_effect=checkpoint):
        result, _, _ = run_mocked(tmp_path, [], external_status=path, on_sleep=advance)
    assert result["external_training_state"] == "checkpointed"
    assert result["final_complete"] is False


def test_external_worker_waits_for_missing_marker_and_late_final(tmp_path):
    path = tmp_path / "external_status.json"
    ticks = []
    def arrive(clock, requests):
        ticks.append(clock.now)
        if len(ticks) == 1:
            external_marker(tmp_path)
        elif len(ticks) == 2:
            requests.append(item(tmp_path, 3, final=True))
            external_marker(tmp_path, "completed")
    result, dispatched, merged = run_mocked(tmp_path, [], external_status=path, on_sleep=arrive)
    assert len(ticks) >= 2 and len(dispatched) == 1 and merged == [3]
    assert result["complete"] and result["final_complete"]
    assert result["external_training_state"] == "completed"


def test_external_idle_budget_exit_is_incomplete_without_final(tmp_path):
    path = external_marker(tmp_path)
    ticks = []
    def advance(clock, requests):
        ticks.append(clock.now)
        clock.now += 300
    result, dispatched, merged = run_mocked(tmp_path, [], external_status=path, on_sleep=advance)
    assert ticks and not dispatched and not merged
    assert result == {"complete": False, "final_complete": False, "completed_reports": [],
                      "external_training_state": "running"}


def test_external_failure_stops_only_owned_alarm_steps(tmp_path):
    path = external_marker(tmp_path)
    def fail(clock, requests):
        external_marker(tmp_path, "failed")
    run_mocked(tmp_path, [], external_status=path, on_sleep=fail, expected_error="External training failed")
    error = json.loads(next(tmp_path.glob("allocations/*/error.json")).read_text())
    assert "External training failed" in error["error"]


def test_external_completed_without_final_request_fails_closed(tmp_path):
    path = external_marker(tmp_path, "completed")
    run_mocked(tmp_path, [], external_status=path, expected_error="no final alarm request")


def test_external_scheduler_probe_is_bounded_and_uses_only_exact_parent_job():
    status = {"job_id": "123"}
    with patch.dict(os.environ, {"SLURM_JOB_ID": "456"}), \
            patch.object(allocation.subprocess, "run", return_value=SimpleNamespace(
                returncode=0, stdout="123.batch|FAILED|\n123|CANCELLED by 17876|\n")) as accounting:
        assert allocation.external_trainer_scheduler_state(status) == "CANCELLED"
    assert accounting.call_args.kwargs["timeout"] == 30
    assert accounting.call_args.args[0] == ["sacct", "-X", "-n", "-P", "-j", "123", "--format=JobIDRaw,State"]
    with patch.dict(os.environ, {"SLURM_JOB_ID": "456"}), \
            patch.object(allocation.subprocess, "run", side_effect=subprocess.TimeoutExpired("sacct", 30)):
        assert allocation.external_trainer_scheduler_state(status) is None
    with patch.dict(os.environ, {}, clear=True), patch.object(allocation.subprocess, "run") as accounting:
        assert allocation.external_trainer_scheduler_state(status) is None
        accounting.assert_not_called()


@pytest.mark.parametrize("terminal", ["TIMEOUT", "COMPLETED", "OUT_OF_MEMORY"])
def test_stale_running_marker_cannot_retry_after_terminal_scheduler_state(tmp_path, terminal):
    path = external_marker(tmp_path)
    status = json.loads(path.read_text())
    status["job_id"] = "123"
    allocation._write_json(path, status)
    def advance(clock, requests):
        clock.now += 1000
    with patch.object(allocation, "external_trainer_scheduler_state", return_value=terminal) as accounting:
        run_mocked(tmp_path, [], external_status=path, on_sleep=advance,
                   expected_error="refusing alarm-watch retry")
    accounting.assert_called_once()
