"""Shared tracking never uploads extra telemetry or promotes alarm snapshots."""

import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import world_model_comparison_tracking as tracking


class FakeRun:
    disabled = False

    def __init__(self):
        self.definitions, self.history, self.finished = [], [], False

    def define_metric(self, name, **kwargs):
        self.definitions.append((name, kwargs))

    def log(self, values, **kwargs):
        if kwargs:
            raise AssertionError("Shared writers must not pass W&B history step")
        self.history.append(values)

    def finish(self):
        self.finished = True


class ComparisonTrackingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.starts, self.runs = [], []
        def initialize(**kwargs):
            self.starts.append(kwargs)
            run = FakeRun()
            self.runs.append(run)
            return run
        self.fake = SimpleNamespace(init=initialize, Settings=lambda **kwargs: kwargs)
        self.env = patch.dict(os.environ, WANDB_MODE="online", WANDB_ENTITY="example-entity", WANDB_PROJECT="example-project")
        self.env.start()
        self.addCleanup(self.env.stop)

    def state(self, **changes):
        return dict(run_id="same-training-run", stage="s1", method_id="inkling-s1-full",
                    model="inkling", mode="full", step=18, tiny_model=False, completed_training=False,
                    matrix_sha256="matrix", code_sha256={"trainer.py": "source"},
                    tracking=tracking.tracking_identity(),
                    alarm_policy=tracking.alarm_policy(self.root / "alarms", 18), **changes)

    def alarm_metrics(self):
        values = {name: 0.75 for name in tracking.GENERATION_METRICS}
        for name in values:
            if name.endswith(("_rows", "_count")):
                values[name] = 2
        return values

    def fake_export(self, state):
        export = self.root / f"export-{state['step']}"
        export.mkdir()
        (export / "model.safetensors").write_bytes(b"weights")
        value = dict(state, files={"model.safetensors": tracking.file_sha256(export / "model.safetensors")})
        (export / "comparison_export.json").write_text(json.dumps(value))
        return export

    def test_exactly_eighteen_metrics_filter_local_training_diagnostics(self):
        self.assertEqual(len(tracking.METRIC_NAMES), 18)
        self.assertEqual(len(set(tracking.METRIC_NAMES)), 18)
        metrics = {name: 0.1 for name in tracking.TRAIN_METRICS}
        metrics.update(step=18, epoch=2, event="validation", **{
            "train/real_rows": 1024, "train/elapsed_seconds": 999,
            "train/learning_rate": 0.001, "private_prompt": "do not upload"})
        values = tracking.metric_values(metrics, 18)
        self.assertEqual(set(values), {tracking.STEP, *tracking.TRAIN_METRICS})
        self.assertEqual(values[tracking.STEP], 18)
        self.assertEqual(tracking.metric_values({"event": "local"}, 18), {})
        with self.assertRaises(ValueError):
            tracking.metric_values({"train/loss": float("nan")}, 18)

    def test_stratified_contract_omits_empty_segments_and_preserves_measured_zero(self):
        expected_losses = {f"{prefix}/{name}" for prefix in ("train", "eval")
                           for name in ("loss", "nll/reasoning", "nll/tool_call", "nll/structured_final")}
        self.assertEqual(set(tracking.TRAIN_METRICS), expected_losses)
        self.assertEqual(set(tracking.METRIC_NAMES), expected_losses | set(tracking.GENERATION_METRICS))
        self.assertEqual(tracking.tracking_identity()["schema_version"],
                         "mentor-rl-comparison-s2v3-eighteen-metrics-v3")
        metrics = {"train/loss": 0.4, "train/nll/tool_call": None,
                   "train/nll/reasoning": 0.0, "eval/nll/structured_final": None}
        self.assertEqual(tracking.metric_values(metrics, 18), {
            tracking.STEP: 18, "train/loss": 0.4, "train/nll/reasoning": 0.0})
        self.assertIsNone(metrics["train/nll/tool_call"])
        with self.assertRaises(ValueError):
            tracking.metric_values({"train/loss": None}, 18)

    def test_alarm_publishes_ten_standard_metrics_and_omits_absent_cohorts(self):
        metrics = self.alarm_metrics()
        original = copy.deepcopy(metrics)
        self.assertEqual(tracking.metric_values(metrics, 18, alarm=True), {
            tracking.GENERATION_STEP: 18, **metrics})
        absent = dict(metrics, **{name: None for name in tracking.COHORT_METRICS})
        self.assertEqual(set(tracking.metric_values(absent, 18, alarm=True)),
                         {tracking.GENERATION_STEP, *tracking.GENERATION_METRICS} - tracking.COHORT_METRICS)
        self.assertEqual(metrics, original)
        for missing in tracking.GENERATION_METRICS:
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                tracking.metric_values({key: value for key, value in metrics.items() if key != missing},
                                       18, alarm=True)

    def test_primary_and_late_secondary_share_identity_and_completion_is_separate(self):
        with patch.object(tracking, "_wandb", return_value=self.fake):
            state = self.state()
            primary = tracking.initialize_training_run(state, {"metadata": "configuration"}, self.root)
            tracking.log_training_metrics(primary, {"train/loss": 0.2, "extra": 7}, 72)
            tracking.publish_alarm_metrics(self.alarm_metrics(), step=18, run_id=state["run_id"],
                entity=state["tracking"]["entity"], project=state["tracking"]["project"])
            tracking.finalize_shared_run(run_id=state["run_id"], entity=state["tracking"]["entity"],
                                         project=state["tracking"]["project"])
        self.assertTrue(all(start["id"] == "same-training-run" for start in self.starts))
        self.assertTrue(all(start["mode"] == "shared" for start in self.starts))
        self.assertTrue(all(start["entity"] == "example-entity" and start["project"] == "example-project" for start in self.starts))
        self.assertTrue(self.starts[0]["settings"]["x_primary"])
        self.assertFalse(self.starts[0]["settings"]["x_update_finish_state"])
        self.assertFalse(self.starts[1]["settings"]["x_primary"])
        self.assertFalse(self.starts[1]["settings"]["x_update_finish_state"])
        self.assertNotIn("config", self.starts[1])
        self.assertTrue(self.starts[2]["settings"]["x_update_finish_state"])
        self.assertEqual(self.runs[0].history[0][tracking.STEP], 72)
        self.assertEqual(self.runs[1].history[0][tracking.GENERATION_STEP], 18)
        self.assertEqual(set(self.runs[1].history[0]), {tracking.GENERATION_STEP, *tracking.PUBLISHED_ALARM_METRICS})
        self.assertEqual(self.runs[2].history, [])
        for run in self.runs[:2]:
            self.assertEqual(run.definitions[0], (tracking.STEP, {"hidden": True}))
            self.assertEqual(run.definitions[1], (tracking.GENERATION_STEP, {"hidden": True}))
            self.assertEqual({name for name, _ in run.definitions[2:]}, set(tracking.METRIC_NAMES))
            self.assertTrue(all(not opts["step_sync"] for _, opts in run.definitions[2:]))
            for name, opts in run.definitions[2:]:
                self.assertEqual(opts["step_metric"], tracking.STEP if name in tracking.TRAIN_METRICS else tracking.GENERATION_STEP)

    def test_alarm_rejects_extra_text_invalid_rates_and_fractional_counts(self):
        for changes in ({"prompt": "private"}, {"generation/structured_accuracy": 1.1},
                        {"generation/alert_count": 0.5}, {"generation/missing_call_rows": float("inf")},
                        {"generation/structured_accuracy": None}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                tracking.metric_values(dict(self.alarm_metrics(), **changes), 18, alarm=True)

    def test_alarm_identity_and_request_are_immutable_and_export_bound(self):
        state = self.state()
        root = Path(state["alarm_policy"]["root"])
        identity = tracking.write_alarm_run_identity(root, state, self.root / "training")
        self.assertEqual(identity["run_id"], state["run_id"])
        export = self.fake_export(state)
        before = (export / "comparison_export.json").read_bytes()
        request = tracking.publish_alarm_request(root, export, state)
        self.assertFalse(request["is_final"])
        self.assertTrue(request["diagnostic_only"])
        self.assertFalse(request["promotion_eligible"])
        self.assertEqual(request["checkpoint_identity_sha256"], tracking.file_sha256(export / "comparison_export.json"))
        self.assertEqual(request["wandb"]["run_id"], state["run_id"])
        self.assertEqual(tracking.publish_alarm_request(root, export, state), request)
        self.assertEqual((export / "comparison_export.json").read_bytes(), before)
        self.assertEqual(list((root / "requests").glob("*.tmp-*")), [])
        value = json.loads(before)
        value["files"]["model.safetensors"] = "changed"
        (export / "comparison_export.json").write_text(json.dumps(value))
        with self.assertRaisesRegex(ValueError, "Immutable"):
            tracking.publish_alarm_request(root, export, state)

    def test_final_request_reuses_existing_full_export_and_missing_export_is_not_advertised(self):
        state = self.state()
        state["completed_training"] = True
        export = self.fake_export(state)
        request = tracking.publish_alarm_request(state["alarm_policy"]["root"], export, state)
        self.assertTrue(request["is_final"])
        self.assertEqual(request["export_dir"], str(export))
        state["step"] += 1
        with self.assertRaises(FileNotFoundError):
            tracking.publish_alarm_request(state["alarm_policy"]["root"], self.root / "missing-export", state)
        self.assertFalse((Path(state["alarm_policy"]["root"]) / "requests" / f"step-{state['step']:06d}.json").exists())

    def test_changed_resume_policy_cannot_rebind_the_queue(self):
        state = self.state()
        root = Path(state["alarm_policy"]["root"])
        tracking.write_alarm_run_identity(root, state, self.root)
        altered = copy.deepcopy(state)
        altered["alarm_policy"]["every_updates"] = 32
        with self.assertRaisesRegex(ValueError, "Immutable"):
            tracking.write_alarm_run_identity(root, altered, self.root)
        for root_arg, cadence in ((root, None), (None, 10), (root, 0)):
            with self.assertRaises(ValueError):
                tracking.alarm_policy(root_arg, cadence)


if __name__ == "__main__":
    unittest.main()
