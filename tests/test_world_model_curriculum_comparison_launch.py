"""CPU checks for stage selection, resource requests, and queued artifact pins."""

import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
HELPER = ROOT / "scripts/submit_world_model_comparison.sh"
LAUNCHER = ROOT / "world_model_comparison.slurm"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CurriculumComparisonLaunchTests(unittest.TestCase):
    def environment(self, **overrides):
        env = dict(os.environ)
        for name in (
            "RUN_CONFIG", "PARENT_EXPORT", "PARENT_VALIDATION_REPORT", "PARENT_EXPORT_SHA256",
            "PARENT_VALIDATION_SHA256", "PILOT_UPDATES", "WALLTIME", "MODE", "STAGE",
            "METHOD_ID", "MATRIX_SHA256", "OUTPUT_DIR", "RESUME_CHECKPOINT", "EXPORT_ONLY",
            "RESUME_STATE_SHA256", "RESUME_COMPLETE_SHA256",
            "SLURM_SUBMIT_DIR", "CONTRACT_ONLY", "COMPARISON_OUTPUT_ROOT",
        ):
            env.pop(name, None)
        env.update(PLANNER_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
        env.update(overrides)
        return env

    def run_helper(self, mode, stage, method, **env):
        return subprocess.run(
            ["bash", str(HELPER), mode, stage, method, "--dry-run"],
            cwd=ROOT, env=self.environment(**env), text=True, capture_output=True,
        )

    def test_smoke_launches_all_stage_branches_without_a_parent(self):
        for stage in ("s0", "s1", "s2"):
            matrix_path = ROOT / f"config/world_model_{stage}_model_comparison.json"
            matrix = json.loads(matrix_path.read_text())
            for arm in matrix["arms"]:
                with self.subTest(stage=stage, method=arm["method_id"]):
                    result = self.run_helper("smoke", stage, arm["method_id"])
                    self.assertEqual(result.returncode, 0, result.stderr)
                    args = shlex.split(result.stdout)
                    self.assertIn("--nodes=1", args)
                    self.assertIn("--ntasks=2", args)
                    self.assertIn("--gpus-per-node=2", args)
                    self.assertIn(f"MATRIX_SHA256={digest(matrix_path)}", args)
                    self.assertIn(f"STAGE={stage}", args)
                    self.assertIn("PARENT_EXPORT=", args)
                    self.assertIn("world_model_comparison.slurm", args)

    def test_full_size_s0_pilots_request_each_arms_production_topology(self):
        matrix = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())
        for arm in matrix["arms"]:
            with self.subTest(method=arm["method_id"]):
                result = self.run_helper("pilot", "s0", arm["method_id"], PILOT_UPDATES="3")
                self.assertEqual(result.returncode, 0, result.stderr)
                args = shlex.split(result.stdout)
                ranks = arm["proposed_topology"]["dp"] * arm["proposed_topology"]["tp"]
                self.assertIn(f"--nodes={ranks // 8}", args)
                self.assertIn(f"--ntasks={ranks}", args)
                self.assertIn("--gpus-per-node=8", args)
                self.assertIn("PILOT_UPDATES=3", args)

    def test_curriculum_production_requires_explicit_parent_for_one_arm(self):
        for stage in ("s1", "s2"):
            for mode in ("pilot", "train"):
                with self.subTest(stage=stage, mode=mode):
                    result = self.run_helper(mode, stage, f"inkling-{stage}-full")
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("requires PARENT_EXPORT and PARENT_VALIDATION_REPORT", result.stderr)
                    self.assertNotIn("sbatch", result.stdout)

    def test_validated_parent_is_pinned_and_wrong_branch_is_rejected_before_submission(self):
        for stage in ("s1", "s2"):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as temp:
                matrix = json.loads((ROOT / f"config/world_model_{stage}_model_comparison.json").read_text())
                arm = next(arm for arm in matrix["arms"] if arm["model"] == "gpt_oss_120b" and arm["mode"] == "full")
                spec = matrix["models"][arm["model"]]
                model_path = ROOT / spec["path"]
                parent = Path(temp) / "parent"
                parent.mkdir()
                index = parent / "model.safetensors.index.json"
                index.write_text('{"weight_map": {}}\n')
                receipt = parent / "comparison_export.json"
                receipt.write_text(json.dumps({
                    "stage": matrix["parent_stage"], "model": arm["model"], "mode": "full", "lora": None,
                    "method_id": arm["parent_method_id"], "run_id": "synthetic-launch-unit-test",
                    "tiny_model": False, "completed_training": True, "format": "huggingface_full",
                    "weight_layout": "native_model_state_dict", "files": {index.name: digest(index)},
                    "model_identity": {key: spec[key] for key in ("config_sha256", "index_sha256")},
                    "tokenizer_hashes": {
                        p.name: digest(p) for p in model_path.iterdir()
                        if p.is_file() and (p.name.startswith("tokenizer")
                            or p.name in {"chat_template.jinja", "special_tokens_map.json"})
                    },
                }))
                report = Path(temp) / "validation.json"
                report.write_text(json.dumps({
                    "stage": matrix["parent_stage"], "split": "validation",
                    "method_id": arm["parent_method_id"], "train_run_id": "synthetic-launch-unit-test",
                    "checkpoint_identity_sha256": digest(receipt), "evaluation_contract": "synthetic_unit_test",
                    "evaluator_manifest_sha256": "a" * 64, "overall": {"row_count": 3},
                    "gate": {"passed": True, "checks": {"structured_answer_accuracy": True}},
                }))
                result = self.run_helper(
                    "pilot", stage, arm["method_id"],
                    PARENT_EXPORT=str(parent), PARENT_VALIDATION_REPORT=str(report),
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                args = shlex.split(result.stdout)
                self.assertIn(f"PARENT_EXPORT_SHA256={digest(receipt)}", args)
                self.assertIn(f"PARENT_VALIDATION_SHA256={digest(report)}", args)
                wrong_branch = self.run_helper(
                    "train", stage, f"inkling-{stage}-full",
                    PARENT_EXPORT=str(parent), PARENT_VALIDATION_REPORT=str(report),
                )
                self.assertNotEqual(wrong_branch.returncode, 0)
                self.assertIn("differs from this curriculum arm", wrong_branch.stderr)
                self.assertNotIn("sbatch", wrong_branch.stdout)

    def test_stage_config_mismatch_and_unknown_arm_are_rejected(self):
        wrong_stage = self.run_helper(
            "smoke", "s1", "oss120b-s0-full", RUN_CONFIG="config/world_model_s0_model_comparison.json",
        )
        self.assertNotEqual(wrong_stage.returncode, 0)
        self.assertIn("different stage", wrong_stage.stderr)
        unknown = self.run_helper("smoke", "s0", "inkling-s1-full")
        self.assertNotEqual(unknown.returncode, 0)
        self.assertNotIn("sbatch", unknown.stdout)

    def test_stage_recipes_preserve_pins_and_use_corrected_s2_validation(self):
        for stage, parent, context in (("s1", "s0", 4096), ("s2", "s1", 8192)):
            matrix = json.loads((ROOT / f"config/world_model_{stage}_model_comparison.json").read_text())
            self.assertEqual(matrix["baseline_config_sha256"], digest(ROOT / matrix["baseline_config"]))
            self.assertEqual(matrix["shared_settings"]["max_length"], context)
            self.assertEqual(matrix["shared_settings"]["num_train_epochs"], 1)
            self.assertEqual(matrix["shared_settings"]["global_batch_size"], 184)
            self.assertEqual(matrix["parent_stage"], parent)
            for arm in matrix["arms"]:
                self.assertEqual(arm["parent_method_id"], arm["method_id"].replace(f"-{stage}-", f"-{parent}-"))
        override = matrix["corpus_overrides"]
        manifest_path = ROOT / override["validation_manifest"]
        self.assertEqual(override["validation_manifest_sha256"], digest(manifest_path))
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(override["validation_rows"], 25128)
        self.assertEqual(override["validation_sha256"], manifest["files"]["validation.jsonl"]["sha256"])

    def test_changed_queued_matrix_stops_before_running_trainer(self):
        result = subprocess.run(
            ["bash", str(LAUNCHER)], cwd=ROOT,
            env=self.environment(
                MODE="smoke", STAGE="s1", METHOD_ID="oss120b-s1-full",
                MATRIX_SHA256="0" * 64, CONTRACT_ONLY="1", COMPARISON_PYTHON="/bin/false",
            ), text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("queued matrix changed", result.stderr)

    def test_changed_parent_report_stops_before_running_trainer(self):
        with tempfile.TemporaryDirectory() as temp:
            parent = Path(temp) / "parent"
            parent.mkdir()
            receipt = parent / "comparison_export.json"
            receipt.write_text("{}\n")
            report = Path(temp) / "validation.json"
            report.write_text("{}\n")
            expected = digest(report)
            report.write_text('{"changed":true}\n')
            matrix = ROOT / "config/world_model_s1_model_comparison.json"
            result = subprocess.run(
                ["bash", str(LAUNCHER)], cwd=ROOT,
                env=self.environment(
                    MODE="train", STAGE="s1", METHOD_ID="inkling-s1-full",
                    MATRIX_SHA256=digest(matrix), CONTRACT_ONLY="1", COMPARISON_PYTHON="/bin/false",
                    PARENT_EXPORT=str(parent), PARENT_VALIDATION_REPORT=str(report),
                    PARENT_EXPORT_SHA256=digest(receipt), PARENT_VALIDATION_SHA256=expected,
                ), text=True, capture_output=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("queued parent validation report changed", result.stderr)

    def test_resume_export_uses_same_run_without_parent_and_pins_state(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / "run"
            checkpoint = run / "checkpoint-step-000200"
            checkpoint.mkdir(parents=True)
            marker = checkpoint / "CHECKPOINT_COMPLETE"
            marker.write_text("complete\n")
            state = checkpoint / "comparison_state.json"
            matrix = ROOT / "config/world_model_s2_model_comparison.json"
            state.write_text(json.dumps({
                "matrix_sha256": digest(matrix), "method_id": "inkling-s2-full",
                "stage": "s2", "world_size": 1472, "execution_device": "rocm", "tiny_model": False,
            }))
            result = self.run_helper(
                "train", "s2", "inkling-s2-full", RESUME_CHECKPOINT=str(checkpoint), EXPORT_ONLY="1",
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            args = shlex.split(result.stdout)
            self.assertIn(f"RESUME_STATE_SHA256={digest(state)}", args)
            self.assertIn(f"RESUME_COMPLETE_SHA256={digest(marker)}", args)
            self.assertIn(f"OUTPUT_DIR={run}", args)
            self.assertIn("PARENT_EXPORT=", args)
            self.assertIn("EXPORT_ONLY=1", args)
            wrong_output = self.run_helper(
                "train", "s2", "inkling-s2-full", RESUME_CHECKPOINT=str(checkpoint), OUTPUT_DIR=str(Path(temp) / "new-run"),
            )
            self.assertNotEqual(wrong_output.returncode, 0)
            self.assertIn("existing run directory", wrong_output.stderr)
            submitted_environment = dict(argument.split("=", 1) for argument in args[1:args.index("sbatch")])
            state.write_text(state.read_text() + "\n")
            launched = subprocess.run(
                ["bash", str(LAUNCHER)], cwd=ROOT,
                env=self.environment(**dict(submitted_environment, CONTRACT_ONLY="1", COMPARISON_PYTHON="/bin/false")),
                text=True, capture_output=True,
            )
            self.assertEqual(launched.returncode, 2)
            self.assertIn("queued resume state changed", launched.stderr)


if __name__ == "__main__":
    unittest.main()
