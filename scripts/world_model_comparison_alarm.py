#!/usr/bin/env python3
"""Resident, resumable validation alarms attached to a training W&B run.

The allocation controller is the only metric publisher. Replica workers have no
network access after loading their model, and never open sealed test panels.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import load_matrix, select_arm
from scripts.world_model_comparison_eval import generate_trajectory, stable_sha256
from scripts.world_model_comparison_alarm_panel import load_alarm_panel
from scripts.world_model_comparison_tracking import ALARM_SCHEMA, _immutable_json


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def read_request(path, alarm_root, *, expected_sha256=None):
    path, alarm_root = Path(path).resolve(), Path(alarm_root).resolve()
    if path.parent != alarm_root / "requests":
        raise ValueError("Alarm request is outside its training queue")
    digest = file_sha256(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError("Dispatched alarm request changed")
    request = json.loads(path.read_text())
    run = json.loads((alarm_root / "run.json").read_text())
    if (request.get("schema_version") != ALARM_SCHEMA
            or request.get("diagnostic_only") is not True
            or request.get("promotion_eligible") is not False
            or request.get("alarm_policy", {}).get("root") != str(alarm_root)):
        raise ValueError("Invalid diagnostic alarm request")
    for key in ("run_id", "method_id", "stage", "model", "mode", "tiny_model", "alarm_policy"):
        if request.get(key) != run.get(key):
            raise ValueError(f"Alarm request changed training identity: {key}")
    if type(request.get("step")) is not int or request["step"] < 1:
        raise ValueError("Alarm requests require a positive training step")
    if path.name != f"step-{request['step']:06d}.json":
        raise ValueError("Alarm request filename differs from its step")
    tracking = run["tracking"]
    expected_tracking = {"run_id": run["run_id"], "entity": tracking["entity"],
        "project": tracking["project"], "enabled": tracking["mode"] in {"online", "shared"}}
    if request.get("wandb") != expected_tracking:
        raise ValueError("Alarm W&B identity differs from training")
    receipt = Path(request["export_dir"]) / "comparison_export.json"
    if file_sha256(receipt) != request["checkpoint_identity_sha256"]:
        raise ValueError("Alarm export receipt changed")
    export = json.loads(receipt.read_text())
    for key in ("run_id", "method_id", "stage", "model", "mode", "tiny_model", "step", "alarm_policy"):
        if export.get(key) != request.get(key):
            raise ValueError(f"Alarm export differs from request: {key}")
    if type(request.get("is_final")) is not bool or request["is_final"] != export.get("completed_training"):
        raise ValueError("Alarm completion marker differs from training")
    return request, digest


def panel_for(matrix, request):
    panel = load_alarm_panel(matrix, request["stage"])
    if os.environ.get("COMPARISON_ALARM_TINY") == "1":
        if request["tiny_model"] is not True:
            raise ValueError("Reduced alarm panels are restricted to tiny qualification models")
        ids = list(panel.questions)[:2]
        selection = dict(panel.selection, selected_record_ids=ids,
                         qualification_only=True, generation_token_cap=1)
        identity = dict(panel.identity, panel_id=stable_sha256(selection), row_count=len(ids),
                        alarm_selection=selection, qualification_only=True)
        panel = replace(panel, questions={key: panel.questions[key] for key in ids},
            answers={key: panel.answers[key] for key in ids}, selection=selection, identity=identity,
            settings=dict(panel.settings, max_new_tokens=1, max_tool_call_tokens=1))
    return panel


def shard_identity(request, request_digest, panel, replica, replicas):
    files = ("world_model_comparison_alarm.py", "world_model_comparison_alarm_panel.py",
             "world_model_comparison_alarm_metrics.py", "world_model_comparison_eval.py",
             "world_model_comparison_inference.py", "world_model_comparison_tp.py")
    return {"schema_version": "mentor-rl-comparison-generation-alarm-shard-v1",
        "request_sha256": request_digest, "checkpoint_identity_sha256": request["checkpoint_identity_sha256"],
        "panel_identity": panel.identity, "replica": replica, "replicas": replicas,
        "source_sha256": {name: file_sha256(ROOT / "scripts" / name) for name in files},
        "diagnostic_only": True, "promotion_eligible": False}


def result_prefix(alarm_root, request, replica):
    return Path(alarm_root) / "results" / f"step-{request['step']:06d}" / f"replica-{replica:04d}"


def read_predictions(path, *, repair_tail=False):
    path = Path(path)
    if not path.is_file():
        return {}
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        if not repair_tail:
            raise ValueError("Incomplete alarm prediction record")
        end = data.rfind(b"\n") + 1
        with path.open("r+b") as output:
            output.truncate(end)
            output.flush()
            os.fsync(output.fileno())
        data = data[:end]
    rows = {}
    for line in data.splitlines():
        item = json.loads(line)
        key = item["record_id"]
        if key in rows:
            raise ValueError("Duplicate alarm prediction")
        rows[key] = item["prediction"]
    return rows


def generate_shard(args, matrix, arm, backend, dispatch):
    from scripts.world_model_comparison_inference import GenerationDeadlineExceeded
    request, digest = read_request(dispatch["request_path"], args.alarm_root,
                                   expected_sha256=dispatch["request_sha256"])
    panel = panel_for(matrix, request)
    identity = shard_identity(request, digest, panel, args.replica, args.replicas)
    prefix = result_prefix(args.alarm_root, request, args.replica)
    prediction_path = prefix.with_suffix(".jsonl")
    identity_path = prefix.with_suffix(".identity.json")
    if prediction_path.exists() and not identity_path.exists():
        raise ValueError("Unidentified alarm predictions cannot be resumed")
    _immutable_json(identity_path, identity)
    predictions = read_predictions(prediction_path, repair_tail=True)
    expected = list(panel.questions)[args.replica::args.replicas]
    if not set(predictions).issubset(expected):
        raise ValueError("Alarm predictions belong to another shard")
    initial_count = len(predictions)
    backend.generation_deadline = dispatch["deadline"]
    with prediction_path.open("a") as output:
        for record_id in expected:
            if record_id in predictions:
                continue
            if time.time() >= dispatch["deadline"]:
                break
            try:
                prediction = generate_trajectory(panel.stage, panel.questions[record_id], backend=backend,
                    model_name=arm["model"], settings=panel.settings, contract=panel.contract,
                    runtime=panel.runtime, fixture=panel.fixtures.get(record_id),
                    expected_split="validation", network_guarded=True)
            except GenerationDeadlineExceeded:
                break
            output.write(json.dumps({"record_id": record_id, "prediction": prediction},
                                    ensure_ascii=False, allow_nan=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
            predictions[record_id] = prediction
            print(json.dumps({"alarm_step": request["step"], "replica": args.replica,
                              "completed_rows": len(predictions), "expected_rows": len(expected)}), flush=True)
    status = {"complete": set(predictions) == set(expected), "request_sha256": digest,
        "identity_sha256": stable_sha256(identity), "predictions_sha256": file_sha256(prediction_path),
        "completed_rows": len(predictions), "expected_rows": len(expected),
        "invocation_completed_rows": len(predictions) - initial_count}
    write_json(prefix.with_suffix(".status.json"), status)
    write_json(args.assignment_dir / f"status-{dispatch['sequence']:06d}-{args.replica:04d}.json", status)


def wait_dispatch(directory, sequence, *, heartbeat=None, heartbeat_seconds=60):
    """Wait for work while keeping a resident replica's collectives active.

    Non-coordinator ranks wait in the backend RPC broadcast between snapshots.
    A quiet training interval can exceed the process-group timeout, so the
    coordinator periodically issues the backend's existing memory RPC.
    """
    path = Path(directory) / f"dispatch-{sequence:06d}.json"
    next_heartbeat = time.monotonic() + heartbeat_seconds
    while True:
        if path.is_file():
            dispatch = json.loads(path.read_text())
            if dispatch["sequence"] != sequence:
                raise ValueError("Alarm dispatch sequence changed")
            return dispatch
        if (Path(directory) / "stop.json").is_file():
            return None
        if heartbeat is not None and time.monotonic() >= next_heartbeat:
            heartbeat()
            next_heartbeat = time.monotonic() + heartbeat_seconds
        time.sleep(1)


def worker(args):
    from scripts.world_model_comparison_inference import ComparisonInferenceBackend
    matrix, _ = load_matrix(args.config)
    arm = select_arm(matrix, args.method_id)
    dispatch = wait_dispatch(args.assignment_dir, 0)
    if dispatch is None:
        return
    request, _ = read_request(dispatch["request_path"], args.alarm_root,
                              expected_sha256=dispatch["request_sha256"])
    backend = ComparisonInferenceBackend(matrix, arm, Path(request["export_dir"]),
        tiny=request["tiny_model"], diagnostic=True, cpu=args.cpu_smoke)
    if backend.rank != 0:
        backend.worker_loop()
        return
    try:
        from scripts.run_world_model_s1_exact_generation import install_network_guard
        install_network_guard()
        sequence = 0
        while dispatch is not None:
            request, _ = read_request(dispatch["request_path"], args.alarm_root,
                                      expected_sha256=dispatch["request_sha256"])
            if Path(request["export_dir"]).resolve() != backend.export_dir.resolve():
                backend.load_export(request["export_dir"])
            generate_shard(args, matrix, arm, backend, dispatch)
            sequence += 1
            dispatch = wait_dispatch(args.assignment_dir, sequence,
                                     heartbeat=backend.memory_report)
    finally:
        backend.close()


def merge_alarm_request(matrix, request_path, alarm_root, replicas):
    """Verify complete coverage, score locally, and publish once to training's run."""
    from scripts.world_model_comparison_alarm_metrics import summarize_alarm_predictions
    from scripts.world_model_comparison_tracking import publish_alarm_metrics, finalize_shared_run
    request, digest = read_request(request_path, alarm_root)
    panel = panel_for(matrix, request)
    directory = result_prefix(alarm_root, request, 0).parent
    predictions, manifests = {}, []
    for replica in range(replicas):
        prefix = result_prefix(alarm_root, request, replica)
        status_path = prefix.with_suffix(".status.json")
        if not status_path.is_file():
            return None
        identity = shard_identity(request, digest, panel, replica, replicas)
        if json.loads(prefix.with_suffix(".identity.json").read_text()) != identity:
            raise ValueError("Alarm shard identity changed")
        status = json.loads(status_path.read_text())
        prediction_path = prefix.with_suffix(".jsonl")
        if (status["identity_sha256"] != stable_sha256(identity)
                or status["request_sha256"] != digest
                or status["predictions_sha256"] != file_sha256(prediction_path)):
            raise ValueError("Alarm predictions changed after completion")
        rows = read_predictions(prediction_path)
        expected = set(list(panel.questions)[replica::replicas])
        if not set(rows).issubset(expected) or set(rows) & set(predictions):
            raise ValueError("Alarm prediction coverage is invalid")
        complete = set(rows) == expected
        if status["complete"] is not complete or status["completed_rows"] != len(rows):
            raise ValueError("Alarm coverage receipt is incorrect")
        if not complete:
            return None
        predictions.update(rows)
        manifests.append({"identity": identity, "status": status})
    report_path = directory / "report.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text())
        if report["request_sha256"] != digest or report["shards"] != manifests:
            raise ValueError("Published alarm report no longer matches its immutable shards")
    else:
        previous = []
        for path in sorted((Path(alarm_root) / "results").glob("step-*/report.json")):
            value = json.loads(path.read_text())
            if value["step"] < request["step"]:
                previous.append(value)
        best = max(previous, key=lambda value: value["metrics"]["alarm/structured_accuracy"], default=None)
        report = summarize_alarm_predictions(panel, predictions, previous_report=best, previous_reports=previous)
        report.update(request_sha256=digest, step=request["step"], run_id=request["run_id"],
            checkpoint_identity_sha256=request["checkpoint_identity_sha256"], shards=manifests,
            is_final=request["is_final"], diagnostic_only=True, promotion_eligible=False)
        report.pop("report_sha256", None)
        report["report_sha256"] = stable_sha256(report)
        _immutable_json(report_path, report)
    publication = directory / "published.json"
    receipt = {"report_sha256": file_sha256(report_path), "request_sha256": digest,
               "wandb": request["wandb"], "step": request["step"]}
    if publication.is_file():
        if json.loads(publication.read_text()) != receipt:
            raise ValueError("Published alarm identity changed")
    else:
        if request["wandb"]["enabled"]:
            publish_alarm_metrics(report["generation_metrics"], step=request["step"],
                run_id=request["run_id"], entity=request["wandb"]["entity"],
                project=request["wandb"]["project"], directory=directory)
        _immutable_json(publication, receipt)
    if request["is_final"]:
        finalized = Path(alarm_root) / "finalized.json"
        if not finalized.exists():
            if request["wandb"]["enabled"]:
                finalize_shared_run(run_id=request["run_id"], entity=request["wandb"]["entity"],
                    project=request["wandb"]["project"], directory=directory)
            _immutable_json(finalized, receipt)
        elif json.loads(finalized.read_text()) != receipt:
            raise ValueError("Final alarm identity changed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method-id", required=True)
    parser.add_argument("--alarm-root", type=Path, required=True)
    parser.add_argument("--assignment-dir", type=Path, required=True)
    parser.add_argument("--replica", type=int, required=True)
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--cpu-smoke", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.replica < args.replicas:
        parser.error("Invalid alarm replica index/count")
    worker(args)


if __name__ == "__main__":
    main()
