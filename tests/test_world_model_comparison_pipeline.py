"""Production continuation, dependency and gate behavior without scheduler writes."""
import json
import copy
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import world_model_comparison_pipeline as pipeline
from scripts import run_world_model_comparison_eval as runner


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.arm = "oss120b-s0-full"
        self.plan = {"output_root": str(self.root), "arms": [self.arm],
            "evaluation": {"gpt_oss_120b": {"nodes_per_replica": 1, "replicas": 2}},
            "cache_dependencies": {stage: {"gpt_oss_120b": "123"} for stage in ("s0", "s1", "s2")}}
        self.env = patch.dict(os.environ, {"SLURM_JOB_ID": "999", "COMPARISON_SPLIT": "validation", "COMPARISON_EVALUATED_STAGE": "s0"})
        self.env.start()
        self.addCleanup(self.env.stop)
        # Keep legacy continuation coverage independent of the new production
        # defaults; existing frozen plans still use these pure-DP allocations.
        original_loader = pipeline.load_matrix
        def legacy_matrix(path):
            matrix, baseline = original_loader(path)
            matrix = copy.deepcopy(matrix)
            matrix["shared_settings"]["global_batch_size"] = 1024
            for arm in matrix["arms"]:
                dp = (64 if arm["mode"] == "lora" else 128) if arm["model"] == "gpt_oss_120b" else (
                    256 if arm["mode"] == "lora" else 1024)
                arm["proposed_topology"].update(tp=1, dp=dp, gradient_accumulation_steps=1024 // dp)
            return matrix, baseline
        loader_patch = patch.object(pipeline, "load_matrix", side_effect=legacy_matrix)
        loader_patch.start()
        self.addCleanup(loader_patch.stop)

    def test_scheduler_pins_explicit_dependency_and_resources(self):
        pipeline.write_json(self.root / "plan.json", self.plan)
        with patch.object(pipeline, "cache_is_ready", return_value=False), \
                patch.object(pipeline.subprocess, "run", return_value=SimpleNamespace(stdout="567;frontier\n")) as run:
            pipeline.submit(self.root / "plan.json", self.plan, self.arm, "s0", "train", dependency="456")
        command = run.call_args.args[0]
        self.assertIn("--dependency=afterok:456:123", command)
        self.assertIn("--nodes=16", command)
        self.assertIn("--ntasks=128", command)
        self.assertIn("--time=2:00:00", command)
        self.assertEqual(run.call_args.kwargs["env"]["COMPARISON_PLAN_SHA256"], pipeline.file_sha256(self.root / "plan.json"))

    def test_ready_cache_does_not_depend_on_expired_scheduler_id(self):
        pipeline.write_json(self.root / "plan.json", self.plan)
        with patch.object(pipeline, "cache_is_ready", return_value=True), \
                patch.object(pipeline.subprocess, "run", return_value=SimpleNamespace(stdout="568\n")) as run:
            pipeline.submit(self.root / "plan.json", self.plan, self.arm, "s0", "train", dependency="456")
        self.assertIn("--dependency=afterok:456", run.call_args.args[0])
        self.assertNotIn("--dependency=afterok:456:123", run.call_args.args[0])

    def test_submission_does_not_export_local_wandb_service(self):
        pipeline.write_json(self.root / "plan.json", self.plan)
        with patch.dict(os.environ, {"WANDB_SERVICE": "local-service-token",
                "WANDB_SERVICE_TRANSPORT": "local-transport", "WANDB_MODE": "online"}), \
                patch.object(pipeline, "cache_is_ready", return_value=True), \
                patch.object(pipeline.subprocess, "run", return_value=SimpleNamespace(stdout="570\n")) as run:
            pipeline.submit(self.root / "plan.json", self.plan, self.arm, "s0", "train")
            self.assertEqual(os.environ["WANDB_SERVICE"], "local-service-token")
        environment = run.call_args.kwargs["env"]
        self.assertNotIn("WANDB_SERVICE", environment)
        self.assertNotIn("WANDB_SERVICE_TRANSPORT", environment)
        self.assertEqual(environment["WANDB_MODE"], "online")

    def test_changed_plan_fails_before_scheduler_or_data_access(self):
        path = self.root / "plan.json"
        pipeline.write_json(path, self.plan)
        with self.assertRaisesRegex(ValueError, "queued production plan changed"):
            pipeline.verify_plan(path, "wrong")

    def test_unrequested_stage_fails_before_scheduler_or_data_access(self):
        self.plan["requested_runs"] = [{"stage": "s0", "method_id": self.arm}]
        with patch.object(pipeline.subprocess, "run") as run:
            with self.assertRaisesRegex(ValueError, "outside the requested runs"):
                pipeline.submit(self.root / "plan.json", self.plan, self.arm, "s1", "train")
        run.assert_not_called()
        self.assertTrue(pipeline.training_requested(self.plan, self.arm, "s0"))
        self.assertFalse(pipeline.training_requested(self.plan, self.arm, "s1"))

    def _completed_export(self):
        from scripts.world_model_comparison_handoff import COMPLETION_IDENTITY_FIELDS
        identity = dict.fromkeys(COMPLETION_IDENTITY_FIELDS)
        identity.update(run_id="s1-production", stage="s1", model="gpt_oss_120b",
                        mode="full", tiny_model=False, execution_device="rocm")
        identity.update(method_id="oss120b-s1-full", step=301)
        summary = dict(identity, completed_training=True,
                       best_tag="checkpoint-step-000301", final_checkpoint="checkpoint-step-000301")
        training = self.root / "training"
        destination = training / "export-checkpoint-step-000301"
        pipeline.write_json(training / "training_summary.json", summary)
        pipeline.write_json(destination / "comparison_export.json", identity)
        return training, destination, summary, identity

    def test_queued_evaluation_resolves_the_completed_runs_selected_export(self):
        training, destination, _, _ = self._completed_export()
        self.assertEqual(pipeline.completed_training_export(training, "s1", "oss120b-s1-full"), destination)

    def test_evaluation_rejects_incomplete_training_and_missing_best_export(self):
        training, destination, summary, _ = self._completed_export()
        summary["completed_training"] = False
        pipeline.write_json(training / "training_summary.json", summary)
        with self.assertRaisesRegex(ValueError, "requires completed training"):
            pipeline.completed_training_export(training, "s1", "oss120b-s1-full")
        summary["completed_training"] = True
        summary["best_tag"] = "checkpoint-step-000200"
        pipeline.write_json(training / "training_summary.json", summary)
        with self.assertRaises(FileNotFoundError):
            pipeline.completed_training_export(training, "s1", "oss120b-s1-full")

    def test_evaluation_rejects_export_from_another_run_method_stage_or_step(self):
        training, destination, _, identity = self._completed_export()
        for key, changed in (("run_id", "another-run"), ("method_id", "inkling-s1-full"),
                             ("stage", "s0"), ("step", 300)):
            with self.subTest(key=key):
                pipeline.write_json(destination / "comparison_export.json", dict(identity, **{key: changed}))
                with self.assertRaises(ValueError):
                    pipeline.completed_training_export(training, "s1", "oss120b-s1-full")

    def test_explicit_evaluation_plan_does_not_let_alarm_workers_submit_stages(self):
        plan = dict(self.plan, evaluation_submission="explicit")
        with patch.object(pipeline, "_alarm_completion") as completion, \
                patch.object(pipeline, "schedule_evaluation") as evaluate, \
                patch.object(pipeline, "submit") as submit:
            pipeline.advance_completed_training(self.root / "plan.json", plan, self.arm, "s1", self.root,
                {"completed_training": True, "best_tag": "checkpoint-step-000301"}, {"replicas": 8})
        completion.assert_not_called()
        evaluate.assert_not_called()
        submit.assert_not_called()
        self.assertFalse((self.root / "selection.json").exists())

    def test_standalone_test_preflight_requires_this_exports_passing_validation(self):
        training, destination, _, identity = self._completed_export()
        launcher = pipeline.ROOT / "world_model_comparison_validation_eval.slurm"
        preflight = launcher.read_text().split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]
        report = self.root / "validation.json"
        metrics = dict(stage="s1", split="validation", method_id=identity["method_id"],
                       train_run_id=identity["run_id"],
                       checkpoint_identity_sha256=pipeline.file_sha256(destination / "comparison_export.json"),
                       evaluation_contract="unit-test", evaluator_manifest_sha256="a" * 64,
                       overall={"row_count": 4},
                       gate={"passed": True, "checks": {"structured_answer_accuracy": True}})
        command = [sys.executable, "-", str(training), "", "s1", identity["method_id"], "test", str(report)]
        for change, expected in (({}, 0), ({"checkpoint_identity_sha256": "wrong-export"}, 1),
                                 ({"gate": {"passed": False, "checks": {"structured_answer_accuracy": False}}}, 1)):
            with self.subTest(change=change):
                pipeline.write_json(report, dict(metrics, **change))
                result = subprocess.run(command, input=preflight, cwd=pipeline.ROOT,
                                        text=True, capture_output=True)
                self.assertEqual(result.returncode, expected, result.stderr)
                if expected == 0:
                    self.assertEqual(result.stdout.strip(), str(destination))

    def _selection(self):
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        pipeline.write_json(directory / "selection.json", {"export_dir": str(self.root / "export")})
        return directory

    def test_failed_gate_never_submits_test_or_next_training(self):
        directory = self._selection()
        pipeline.write_json(directory / "validation-s0/merge_status.json", {"complete": True, "gate_passed": False})
        with patch.object(pipeline.subprocess, "run"), patch.object(pipeline, "submit") as submit, patch.object(pipeline, "schedule_evaluation") as evaluate:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "merge")
        submit.assert_not_called()
        evaluate.assert_not_called()
        self.assertFalse(json.loads((directory / "gate_stopped.json").read_text())["sealed_test_opened"])

    def test_partial_evaluation_only_requeues_unfinished_replicas(self):
        directory = self._selection()
        pipeline.write_json(directory / "validation-s0/merge_status.json", {"complete": False, "incomplete_replicas": [1]})
        with patch.object(pipeline.subprocess, "run"), patch.object(pipeline, "submit", return_value="456") as submit:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "merge")
        self.assertEqual(submit.call_count, 2)
        self.assertEqual(submit.call_args_list[0].kwargs["indices"], [1])
        self.assertEqual(submit.call_args_list[1].kwargs["dependency"], "456")

    def test_training_continuation_resumes_same_checkpoint(self):
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        summary = {"completed_training": False, "final_checkpoint": "checkpoint-step-000003", "invocation_updates": 3}
        pipeline.write_json(directory / "training/training_summary.json", summary)
        with patch.object(pipeline, "srun_python") as srun, patch.object(pipeline, "submit") as submit:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        args = srun.call_args.args[1]
        self.assertEqual(args[args.index("--resume-from-checkpoint")+1], directory / "training/checkpoint-step-000003")
        self.assertNotIn("--parent-export", args)
        self.assertEqual(submit.call_args.args[-1], "train")

    def test_empty_progress_does_not_loop_allocations(self):
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        pipeline.write_json(directory / "training/training_summary.json", {"completed_training": False,
            "final_checkpoint": "checkpoint-step-000003", "invocation_updates": 0})
        with patch.object(pipeline, "srun_python"), patch.object(pipeline, "submit") as submit:
            with self.assertRaisesRegex(ValueError, "no progress"):
                pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        submit.assert_not_called()

    def enable_alarms(self):
        self.plan["generation_alarms"] = {"enabled": True,
            "cadence_updates": {"s0": 16, "s1": 18, "s2": 32},
            "models": {"gpt_oss_120b": {"replicas": 8, "nodes_per_replica": 1},
                       "inkling": {"replicas": 4, "nodes_per_replica": 16}}}

    def completed_training(self, *, earlier_best=False, final_request=True):
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        summary = {"completed_training": True, "final_checkpoint": "checkpoint-step-000048",
                   "best_tag": "checkpoint-step-000032" if earlier_best else "checkpoint-step-000048",
                   "step": 48, "run_id": "same-logical-run", "invocation_updates": 16}
        pipeline.write_json(directory / "training/training_summary.json", summary)
        export = directory / "training/export-checkpoint-step-000048"
        pipeline.write_json(export / "comparison_export.json", {"run_id": summary["run_id"], "step": 48})
        if final_request:
            request_path = directory / "generation_alarm/requests/step-000048.json"
            request = {
                "is_final": True, "run_id": summary["run_id"], "step": 48,
                "export_dir": str(export), "checkpoint_identity_sha256": pipeline.file_sha256(export / "comparison_export.json"),
                "wandb": {"run_id": summary["run_id"], "enabled": False}}
            pipeline.write_json(request_path, request)
            report_path = directory / "generation_alarm/results/step-000048/report.json"
            pipeline.write_json(report_path, {"run_id": summary["run_id"], "step": 48, "is_final": True,
                "request_sha256": pipeline.file_sha256(request_path),
                "checkpoint_identity_sha256": request["checkpoint_identity_sha256"]})
            publication = {"report_sha256": pipeline.file_sha256(report_path),
                "request_sha256": pipeline.file_sha256(request_path), "step": 48, "wandb": request["wandb"]}
            pipeline.write_json(report_path.parent / "published.json", publication)
            pipeline.write_json(directory / "generation_alarm/finalized.json", publication)
        return directory, summary

    def test_combined_and_drain_resources_cover_all_four_arms(self):
        self.enable_alarms()
        matrix, _ = pipeline.load_matrix(pipeline.ROOT / "config/world_model_s0_model_comparison.json")
        expected = {"oss120b-s0-lora-r32": (16, 2), "oss120b-s0-full": (24, 2),
                    "inkling-s0-lora-r32": (96, 6), "inkling-s0-full": (192, 12)}
        for arm in matrix["arms"]:
            resources = pipeline.allocation_resources(self.plan, arm, "s0", "train")
            nodes, hours = expected[arm["method_id"]]
            self.assertEqual((resources["nodes"], resources["hours"]), (nodes, hours))
            self.assertEqual(resources["ranks"], nodes * 8)
            self.assertEqual(resources["training_nodes"] + resources["alarm_nodes"], nodes)
            drained = pipeline.allocation_resources(self.plan, arm, "s0", "alarm_drain")
            self.assertEqual(drained["nodes"], 8 if arm["model"] == "gpt_oss_120b" else 64)
            self.assertEqual((drained["hours"], drained["training_nodes"]), (2, 0))
        self.assertEqual(pipeline.generation_alarm_settings(self.plan, "gpt_oss_120b", "s1")["every_updates"], 18)
        self.assertEqual(pipeline.generation_alarm_settings(self.plan, "inkling", "s2")["every_updates"], 32)

    def test_scheduler_requests_combined_nodes_and_explicit_qualification_dependency(self):
        self.enable_alarms()
        pipeline.write_json(self.root / "plan.json", self.plan)
        with patch.object(pipeline, "cache_is_ready", return_value=True), \
                patch.object(pipeline.subprocess, "run", return_value=SimpleNamespace(stdout="569\n")) as run:
            pipeline.submit(self.root / "plan.json", self.plan, self.arm, "s0", "train", dependency="456")
        self.assertIn("--nodes=24", run.call_args.args[0])
        self.assertIn("--ntasks=192", run.call_args.args[0])
        self.assertIn("--dependency=afterok:456", run.call_args.args[0])

    def test_alarm_training_resume_keeps_policy_and_separate_runtime_budgets(self):
        self.enable_alarms()
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        summary = {"completed_training": False, "final_checkpoint": "checkpoint-step-000003", "invocation_updates": 3}
        pipeline.write_json(directory / "training/training_summary.json", summary)
        result = {"complete": True, "final_complete": False, "completed_reports": []}
        with patch.object(pipeline, "run_alarm_allocation", return_value=result) as alarms, \
                patch.object(pipeline, "srun_python") as old_srun, patch.object(pipeline, "submit") as submit:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        old_srun.assert_not_called()
        call = alarms.call_args.kwargs
        self.assertEqual((call["training_nodes"], call["nodes_per_replica"], call["replicas"], call["run_seconds"]), (16, 1, 8, 6000))
        command = call["training_command"]
        self.assertEqual(command[1], str(pipeline.ROOT / "scripts/train_sft_s0_zero3.py"))
        self.assertEqual(command[command.index("--alarm-every-updates") + 1], "16")
        self.assertEqual(command[command.index("--alarm-root") + 1], str(directory / "generation_alarm"))
        self.assertEqual(command[command.index("--resume-from-checkpoint") + 1], str(directory / "training/checkpoint-step-000003"))
        self.assertEqual(command[command.index("--run-seconds") + 1], "4800")
        self.assertEqual(submit.call_args.args[-1], "train")

    def test_completed_training_waits_for_final_alarm_before_any_selection(self):
        self.enable_alarms()
        def finish_training(**kwargs):
            self.completed_training()
            return {"complete": False, "final_complete": False, "completed_reports": []}
        with patch.object(pipeline, "run_alarm_allocation", side_effect=finish_training), \
                patch.object(pipeline, "submit") as submit, patch.object(pipeline, "schedule_evaluation") as evaluate:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        self.assertEqual(submit.call_args.args[-1], "alarm_drain")
        evaluate.assert_not_called()
        self.assertFalse((pipeline.run_directory(self.plan, self.arm, "s0") / "selection.json").exists())

    def test_final_drain_selects_only_after_bound_final_report_and_export_exist(self):
        self.enable_alarms()
        directory, summary = self.completed_training()
        result = {"complete": True, "final_complete": True, "completed_reports": ["final/report.json"]}
        with patch.object(pipeline, "run_alarm_allocation", return_value=result) as alarms, \
                patch.object(pipeline, "submit") as submit, patch.object(pipeline, "schedule_evaluation") as evaluate:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "alarm_drain")
        self.assertIsNone(alarms.call_args.kwargs["training_command"])
        self.assertEqual(alarms.call_args.kwargs["training_nodes"], 0)
        self.assertEqual(alarms.call_args.kwargs["run_seconds"], 6000)
        submit.assert_not_called()
        evaluate.assert_called_once()
        self.assertTrue((directory / "final_alarm_complete.json").is_file())
        self.assertEqual(json.loads((directory / "selection.json").read_text())["checkpoint"], summary["final_checkpoint"])

    def test_best_checkpoint_export_keeps_alarm_policy_after_drain(self):
        self.enable_alarms()
        directory, summary = self.completed_training(earlier_best=True)
        settings = pipeline.generation_alarm_settings(self.plan, "gpt_oss_120b", "s0")
        pipeline._alarm_completion(directory, summary, settings, result={"final_complete": True, "completed_reports": []})
        def export(script, arguments):
            pipeline.write_json(directory / "training/export-selected/comparison_export.json", {"published": True})
        with patch.object(pipeline, "srun_python", side_effect=export) as srun, \
                patch.object(pipeline, "schedule_evaluation") as evaluate:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "export")
        args = srun.call_args.args[1]
        self.assertEqual(args[args.index("--alarm-every-updates") + 1], 16)
        self.assertEqual(args[args.index("--alarm-root") + 1], directory / "generation_alarm")
        self.assertIn("--export-only", args)
        evaluate.assert_called_once()

    def test_final_alarm_cannot_be_assumed_and_drain_has_a_continuation_limit(self):
        self.enable_alarms()
        self.completed_training(final_request=False)
        with patch.object(pipeline, "run_alarm_allocation", return_value={"complete": True,
                "final_complete": True, "completed_reports": []}), patch.object(pipeline, "submit") as submit:
            with self.assertRaises(FileNotFoundError):
                pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "alarm_drain")
        submit.assert_not_called()
        self.plan["max_alarm_drain_allocations"] = 1
        with patch.object(pipeline, "run_alarm_allocation") as alarms:
            with self.assertRaisesRegex(ValueError, "continuation limit"):
                pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "alarm_drain")
        alarms.assert_not_called()

    def test_final_report_publication_and_finalization_must_match_immutable_request(self):
        self.enable_alarms()
        directory, summary = self.completed_training()
        settings = pipeline.generation_alarm_settings(self.plan, "gpt_oss_120b", "s0")
        result = {"final_complete": True, "completed_reports": []}
        report = directory / "generation_alarm/results/step-000048/report.json"
        value = json.loads(report.read_text())
        value["extra_changed_after_publication"] = True
        pipeline.write_json(report, value)
        with self.assertRaisesRegex(ValueError, "published and finalized"):
            pipeline._alarm_completion(directory, summary, settings, result=result)
        self.assertFalse((directory / "final_alarm_complete.json").exists())
        del value["extra_changed_after_publication"]
        pipeline.write_json(report, value)
        (directory / "generation_alarm/finalized.json").unlink()
        with self.assertRaises(FileNotFoundError):
            pipeline._alarm_completion(directory, summary, settings, result=result)

    def test_separate_alarm_training_uses_all_184_nodes_and_waits_for_worker(self):
        self.enable_alarms()
        self.plan["generation_alarms"]["allocation"] = "separate"
        self.plan["training_walltime_hours"] = {self.arm: 12}
        matrix, baseline = pipeline.load_matrix(pipeline.ROOT / "config/world_model_s0_model_comparison.json")
        matrix["shared_settings"]["global_batch_size"] = 184
        for spec in matrix["arms"]:
            spec["proposed_topology"].update(tp=8, dp=184, gradient_accumulation_steps=1)
        spec = pipeline.select_arm(matrix, self.arm)
        resources = pipeline.allocation_resources(self.plan, spec, "s0", "train")
        self.assertEqual((resources["nodes"], resources["ranks"], resources["hours"], resources["alarm_nodes"]),
                         (184, 1472, 12, 0))
        worker = pipeline.allocation_resources(self.plan, spec, "s0", "alarm_watch")
        self.assertEqual((worker["nodes"], worker["training_nodes"]), (8, 0))
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        def finish(script, arguments):
            pipeline.write_json(directory / "training/training_summary.json", {
                "run_id": f"{self.arm}-train-999", "completed_training": True})
        with patch.object(pipeline, "load_matrix", return_value=(matrix, baseline)), \
                patch.object(pipeline, "srun_python", side_effect=finish), \
                patch.object(pipeline, "submit") as submit, \
                patch.object(pipeline, "advance_completed_training") as advance:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        self.assertEqual(submit.call_args.args[-1], "alarm_watch")
        self.assertEqual(submit.call_count, 1)
        advance.assert_not_called()
        status = json.loads((directory / "external_training_status.json").read_text())
        self.assertEqual(status["state"], "completed")
        self.assertEqual(status["training_summary_sha256"], pipeline.file_sha256(directory / "training/training_summary.json"))

    def test_separate_training_failure_marks_worker_terminal_without_restart(self):
        self.enable_alarms()
        self.plan["generation_alarms"]["allocation"] = "separate"
        with patch.object(pipeline, "srun_python", side_effect=RuntimeError("failed training")), \
                patch.object(pipeline, "submit") as submit:
            with self.assertRaisesRegex(RuntimeError, "failed training"):
                pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(submit.call_args.args[-1], "alarm_watch")
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        self.assertEqual(json.loads((directory / "external_training_status.json").read_text())["state"], "failed")

    def checkpointed_training(self, directory, *, step, updates):
        tag = f"checkpoint-step-{step:06d}"
        state = {"run_id": f"{self.arm}-train-999", "method_id": self.arm,
            "stage": "s0", "matrix_sha256": "fixture", "step": step,
            "epoch": 0, "next_update": step, "completed_training": False}
        pipeline.write_json(directory / "training" / tag / "comparison_state.json", state)
        (directory / "training" / tag / "CHECKPOINT_COMPLETE").write_text("complete\n")
        pipeline.write_json(directory / "training/training_summary.json", dict(state,
            final_checkpoint=tag, invocation_updates=updates, stopped_for_walltime=True))

    def test_separate_training_resumes_one_run_and_one_watcher_chain(self):
        self.enable_alarms()
        self.plan["generation_alarms"]["allocation"] = "separate"
        self.plan["training_walltime_hours"] = {self.arm: 12}
        self.plan["training_shutdown_seconds"] = {self.arm: 7200}
        self.plan["max_training_allocations"] = 3
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        with patch.object(pipeline, "srun_python", side_effect=lambda *args:
                self.checkpointed_training(directory, step=54, updates=54)) as srun, \
                patch.object(pipeline, "submit", return_value="1000") as submit:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        self.assertEqual([call.args[-1] for call in submit.call_args_list], ["alarm_watch", "train"])
        self.assertEqual(submit.call_args.kwargs["dependency"], "999")
        args = srun.call_args.args[1]
        self.assertEqual(args[args.index("--run-seconds") + 1], 36000)
        status = json.loads((directory / "external_training_status.json").read_text())
        self.assertEqual((status["state"], status["continuation_job_id"]), ("checkpointed", "1000"))
        with patch.dict(os.environ, {"SLURM_JOB_ID": "1000"}), \
                patch.object(pipeline, "srun_python", side_effect=lambda *args:
                    self.checkpointed_training(directory, step=108, updates=54)) as srun, \
                patch.object(pipeline, "submit", return_value="1001") as submit:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        self.assertEqual(submit.call_count, 1)
        self.assertEqual(submit.call_args.args[-1], "train")
        self.assertEqual(submit.call_args.kwargs["dependency"], "1000")
        self.assertIn(directory / "training/checkpoint-step-000054", srun.call_args.args[1])
        self.assertEqual(json.loads((directory / "external_training_status.json").read_text())["run_id"],
                         f"{self.arm}-train-999")

    def test_resume_after_failed_allocation_restarts_one_watcher_chain(self):
        # The first allocation ran out of time with a code version that could not
        # hand off: its status says failed and its watcher stopped with it.
        self.enable_alarms()
        self.plan["generation_alarms"]["allocation"] = "separate"
        self.plan["max_training_allocations"] = 5
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        self.checkpointed_training(directory, step=94, updates=94)
        pipeline.write_json(directory / "training-attempt-999.json", {"action": "train"})
        failed = {"schema_version": "mentor-rl-comparison-external-training-status-v1", "state": "failed",
                  "run_id": f"{self.arm}-train-999", "job_id": "999"}
        for live, expected in (([], ["alarm_watch", "train"]), (["4242"], ["train"])):
            with self.subTest(live_watchers=live):
                pipeline.write_json(directory / "external_training_status.json", failed)
                with patch.dict(os.environ, {"SLURM_JOB_ID": "1000"}), \
                        patch.object(pipeline, "live_jobs", return_value=live) as lookup, \
                        patch.object(pipeline, "srun_python", side_effect=lambda *args:
                            self.checkpointed_training(directory, step=188, updates=94)) as srun, \
                        patch.object(pipeline, "submit", return_value="1001") as submit:
                    pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
                lookup.assert_called_once_with(f"cmp_{self.arm}_alarm_watch")
                self.assertEqual([call.args[-1] for call in submit.call_args_list], expected)
                self.assertIn(directory / "training/checkpoint-step-000094", srun.call_args.args[1])
                status = json.loads((directory / "external_training_status.json").read_text())
                self.assertEqual((status["state"], status["run_id"], status["continuation_job_id"]),
                                 ("checkpointed", f"{self.arm}-train-999", "1001"))
                self.checkpointed_training(directory, step=94, updates=94)
        # A queued continuation keeps its chain without asking the scheduler.
        with patch.dict(os.environ, {"SLURM_JOB_ID": "1002"}), \
                patch.object(pipeline, "live_jobs") as lookup, \
                patch.object(pipeline, "srun_python", side_effect=lambda *args:
                    self.checkpointed_training(directory, step=188, updates=94)), \
                patch.object(pipeline, "submit", return_value="1003") as submit:
            pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        lookup.assert_not_called()
        self.assertEqual([call.args[-1] for call in submit.call_args_list], ["train"])

    def test_separate_continuation_rejects_incomplete_or_unbounded_restart(self):
        self.enable_alarms()
        self.plan["generation_alarms"]["allocation"] = "separate"
        self.plan["max_training_allocations"] = 1
        directory = pipeline.run_directory(self.plan, self.arm, "s0")
        def finish(*args):
            self.checkpointed_training(directory, step=54, updates=54)
        with patch.object(pipeline, "srun_python", side_effect=finish), \
                patch.object(pipeline, "submit") as submit:
            with self.assertRaisesRegex(RuntimeError, "continuation limit"):
                pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        self.assertEqual([call.args[-1] for call in submit.call_args_list], ["alarm_watch"])
        self.plan["max_training_allocations"] = 3
        (directory / "training/checkpoint-step-000054/CHECKPOINT_COMPLETE").unlink()
        with patch.object(pipeline, "srun_python"), patch.object(pipeline, "live_jobs", return_value=[]), \
                patch.object(pipeline, "submit") as submit:
            with self.assertRaisesRegex(ValueError, "checkpoint is incomplete"):
                pipeline.execute(self.root / "plan.json", self.plan, self.arm, "s0", "train")
        # The failed allocation's watcher stopped, so the resume starts one; no continuation is queued.
        self.assertEqual([call.args[-1] for call in submit.call_args_list], ["alarm_watch"])


class EvaluationMergeTests(unittest.TestCase):
    def test_changed_predictions_cannot_be_scored(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            args = SimpleNamespace(output_dir=root, replicas=1, replica=0)
            prefix = root / "replica-0000"
            pipeline.write_json(prefix.with_suffix(".identity.json"), {"checkpoint": "fixed"})
            pipeline.write_json(prefix.with_suffix(".status.json"), {"identity_sha256": runner.stable_sha256({"checkpoint": "fixed"}),
                "predictions_sha256": "old"})
            prefix.with_suffix(".jsonl").write_text('{"record_id":"row1","prediction":{}}\n')
            with patch.object(runner, "panel_for", return_value=SimpleNamespace(questions={"row1": {}})), \
                    patch.object(runner, "shard_identity", return_value={"checkpoint": "fixed"}), \
                    patch.object(runner, "score_panel") as score:
                with self.assertRaisesRegex(ValueError, "content changed"):
                    runner.merge(args, {})
                score.assert_not_called()


if __name__ == "__main__":
    unittest.main()
