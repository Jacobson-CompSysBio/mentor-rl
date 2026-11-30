"""Alarm integrity, partial-generation recovery and shared-run publication."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from scripts import world_model_comparison_alarm as alarm
from scripts.world_model_comparison_tracking import ALARM_SCHEMA, ALARM_METRICS, GENERATION_METRICS


def test_idle_resident_replica_receives_heartbeat_until_next_dispatch(tmp_path):
    clock = SimpleNamespace(now=0)
    heartbeats = []

    def sleep(seconds):
        clock.now += seconds
        if clock.now == 125:
            alarm.write_json(tmp_path / "dispatch-000001.json", {"sequence": 1})

    with patch.object(alarm.time, "monotonic", side_effect=lambda: clock.now), \
            patch.object(alarm.time, "sleep", side_effect=sleep):
        result = alarm.wait_dispatch(tmp_path, 1,
            heartbeat=lambda: heartbeats.append(clock.now))
    assert result == {"sequence": 1}
    assert heartbeats == [60, 120]


def test_stop_dispatch_exits_without_heartbeat(tmp_path):
    alarm.write_json(tmp_path / "stop.json", {})
    with patch.object(alarm.time, "sleep") as sleep:
        assert alarm.wait_dispatch(tmp_path, 0,
            heartbeat=lambda: pytest.fail("Stopped worker must not issue an RPC")) is None
    sleep.assert_not_called()


@pytest.fixture
def context(tmp_path):
    root = tmp_path / "alarms"
    policy = {"root": str(root), "every_updates": 1}
    common = dict(run_id="training-run", method_id="method", stage="s0", model="gpt_oss_120b",
                  mode="full", tiny_model=True, alarm_policy=policy)
    tracking = dict(entity="test-entity", project="test-project", mode="online")
    alarm.write_json(root / "run.json", dict(common, tracking=tracking))
    export = tmp_path / "export"
    alarm.write_json(export / "comparison_export.json", dict(common, step=6, completed_training=True))
    request = dict(common, schema_version=ALARM_SCHEMA, diagnostic_only=True, promotion_eligible=False,
        step=6, is_final=True, export_dir=str(export),
        checkpoint_identity_sha256=alarm.file_sha256(export / "comparison_export.json"),
        wandb=dict(entity="test-entity", project="test-project", run_id="training-run", enabled=True))
    request_path = root / "requests/step-000006.json"
    alarm.write_json(request_path, request)
    panel = SimpleNamespace(questions={"a": {}, "b": {}}, identity={"panel_id": "fixed"}, stage="s0",
                            settings={}, contract={}, runtime=None, fixtures={})
    return SimpleNamespace(root=root, request=request, path=request_path, panel=panel,
                           digest=alarm.file_sha256(request_path))


def publish_shards(ctx, complete=True):
    for replica, key in enumerate(ctx.panel.questions):
        prefix = alarm.result_prefix(ctx.root, ctx.request, replica)
        identity = alarm.shard_identity(ctx.request, ctx.digest, ctx.panel, replica, 2)
        alarm.write_json(prefix.with_suffix(".identity.json"), identity)
        rows = {"record_id": key, "prediction": {"measured": True}}
        prefix.with_suffix(".jsonl").write_text(json.dumps(rows) + "\n" if complete or replica == 0 else "")
        alarm.write_json(prefix.with_suffix(".status.json"), {
            "request_sha256": ctx.digest, "identity_sha256": alarm.stable_sha256(identity),
            "predictions_sha256": alarm.file_sha256(prefix.with_suffix(".jsonl")),
            "complete": bool(complete or replica == 0), "completed_rows": int(complete or replica == 0),
            "invocation_completed_rows": int(complete or replica == 0)})


def test_final_alarm_is_published_once_to_training_run_after_complete_coverage(context):
    ctx = context
    publish_shards(ctx)
    metrics = {name: 0 for name in ALARM_METRICS}
    generation = {name: 0 for name in GENERATION_METRICS}
    report = dict(metrics=metrics, generation_metrics=generation, panel_identity=ctx.panel.identity, records=[])
    with patch.object(alarm, "panel_for", return_value=ctx.panel), \
            patch("scripts.world_model_comparison_alarm_metrics.summarize_alarm_predictions", return_value=report) as score, \
            patch("scripts.world_model_comparison_tracking.publish_alarm_metrics") as publish, \
            patch("scripts.world_model_comparison_tracking.finalize_shared_run") as finalize:
        first = alarm.merge_alarm_request({}, ctx.path, ctx.root, 2)
        second = alarm.merge_alarm_request({}, ctx.path, ctx.root, 2)
    assert first == second and not first["promotion_eligible"]
    score.assert_called_once()
    publish.assert_called_once()
    assert publish.call_args.args[0] == generation
    assert publish.call_args.kwargs["run_id"] == "training-run"
    assert publish.call_args.kwargs["step"] == 6
    finalize.assert_called_once()
    assert (ctx.root / "finalized.json").is_file()


def test_partial_panel_never_logs_or_completes(context):
    ctx = context
    publish_shards(ctx, complete=False)
    with patch.object(alarm, "panel_for", return_value=ctx.panel), \
            patch("scripts.world_model_comparison_tracking.publish_alarm_metrics") as publish:
        assert alarm.merge_alarm_request({}, ctx.path, ctx.root, 2) is None
    publish.assert_not_called()
    assert not (ctx.root / "finalized.json").exists()


def test_changed_prediction_cannot_be_published(context):
    ctx = context
    publish_shards(ctx)
    alarm.result_prefix(ctx.root, ctx.request, 1).with_suffix(".jsonl").write_text("{}\n")
    with patch.object(alarm, "panel_for", return_value=ctx.panel), \
            patch("scripts.world_model_comparison_tracking.publish_alarm_metrics") as publish:
        with pytest.raises(ValueError, match="predictions changed"):
            alarm.merge_alarm_request({}, ctx.path, ctx.root, 2)
    publish.assert_not_called()


def test_alarm_cannot_redirect_tracking_to_another_run(context):
    ctx = context
    ctx.request["wandb"]["run_id"] = "another-run"
    alarm.write_json(ctx.path, ctx.request)
    with pytest.raises(ValueError, match="W&B identity"):
        alarm.read_request(ctx.path, ctx.root)


def test_deadline_retries_whole_trajectory_without_counting_model_failure(context):
    from scripts.world_model_comparison_inference import GenerationDeadlineExceeded
    ctx = context
    args = SimpleNamespace(alarm_root=ctx.root, assignment_dir=ctx.root / "assignments/1", replica=0, replicas=2)
    backend = SimpleNamespace()
    dispatch = dict(request_path=str(ctx.path), request_sha256=ctx.digest, sequence=0, deadline=10**12)
    with patch.object(alarm, "panel_for", return_value=ctx.panel), \
            patch.object(alarm, "generate_trajectory", side_effect=GenerationDeadlineExceeded):
        alarm.generate_shard(args, {}, {"model": "gpt_oss_120b"}, backend, dispatch)
    prefix = alarm.result_prefix(ctx.root, ctx.request, 0)
    assert alarm.read_predictions(prefix.with_suffix(".jsonl")) == {}
    assert json.loads(prefix.with_suffix(".status.json").read_text())["complete"] is False
    with patch.object(alarm, "panel_for", return_value=ctx.panel), \
            patch.object(alarm, "generate_trajectory", return_value={"measured": True}):
        alarm.generate_shard(args, {}, {"model": "gpt_oss_120b"}, backend, dispatch)
    assert alarm.read_predictions(prefix.with_suffix(".jsonl")) == {"a": {"measured": True}}
    assert json.loads(prefix.with_suffix(".status.json").read_text())["complete"] is True


def test_interrupted_append_preserves_completed_rows_only(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"record_id":"done","prediction":{}}\n{"record_id":"interrupted"')
    with pytest.raises(ValueError, match="Incomplete"):
        alarm.read_predictions(path)
    assert alarm.read_predictions(path, repair_tail=True) == {"done": {}}
    assert path.read_text().endswith("\n")
