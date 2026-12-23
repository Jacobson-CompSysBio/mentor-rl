"""Curriculum identity rejection and real tiny-model weight/adapter continuity."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from transformers import AutoConfig

from scripts.world_model_comparison_handoff import (
    _validate_gate, create_gate_override, create_parent_validation_receipt, load_parent_adapter, load_parent_full_weights,
    validate_parent_export,
)
from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_s0_zero3 import (
    ROOT, configure_fine_tuning, export_weights, model_loader, tiny_config,
)


class MinimalTokenizer:
    def save_pretrained(self, path):
        (Path(path) / "tokenizer_config.json").write_text('{"fixture": true}')


class CurriculumHandoffTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.original = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        self.matrix = copy.deepcopy(self.original)
        self.matrix.update(stage="s1", parent_stage="s0", initialization="previous_stage_export")
        self.arm = copy.deepcopy(next(arm for arm in self.original["arms"] if arm["mode"] == "full"))
        self.arm["parent_method_id"] = self.arm["method_id"]
        self.arm["method_id"] = self.arm["method_id"].replace("-s0-", "-s1-")

    def identity(self, arm, *, tiny=True):
        spec = self.original["models"][arm["model"]]
        path = ROOT / spec["path"]
        return {
            "stage": "s0", "model": arm["model"], "mode": arm["mode"],
            "method_id": arm.get("parent_method_id", arm["method_id"]), "run_id": "fixture-run",
            "lora": arm["lora"], "tiny_model": tiny, "completed_training": True,
            "model_identity": {key: spec[key] for key in ("config_sha256", "index_sha256")},
            "tokenizer_hashes": {
                p.name: file_sha256(p) for p in path.iterdir()
                if p.is_file() and (p.name.startswith("tokenizer")
                    or p.name in {"chat_template.jinja", "special_tokens_map.json"})
            },
        }

    def seal(self, path, identity):
        receipt = path / "comparison_export.json"
        identity = dict(identity,
                        files={p.name: file_sha256(p) for p in path.iterdir() if p != receipt})
        receipt.write_text(json.dumps(identity))

    def fixture_export(self):
        path = self.directory / "parent"
        path.mkdir()
        (path / "model.safetensors.index.json").write_text('{"weight_map": {}}')
        identity = dict(self.identity(self.arm, tiny=False), format="huggingface_full",
                        weight_layout="native_model_state_dict")
        self.seal(path, identity)
        return path

    def validation(self, path):
        report = self.directory / "validation.json"
        report.write_text(json.dumps({
            "split": "validation", "stage": "s0", "method_id": self.arm["parent_method_id"],
            "train_run_id": "fixture-run", "checkpoint_identity_sha256": file_sha256(path / "comparison_export.json"),
            "evaluation_contract": "synthetic_unit_test", "evaluator_manifest_sha256": "a" * 64,
            "overall": {"row_count": 3}, "gate": {"passed": True, "checks": {"structured_answer_accuracy": True}},
        }))
        return report

    def test_passed_validation_binds_exact_export_and_source_bytes(self):
        parent = self.fixture_export()
        report = self.validation(parent)
        gate_path = self.directory / "gate.json"
        create_parent_validation_receipt(parent, report, gate_path)
        identity = validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=gate_path)
        self.assertEqual(identity["parent_export_sha256"], file_sha256(parent / "comparison_export.json"))
        report.write_text(report.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "report changed"):
            validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=gate_path)

    def test_gate_cannot_rebind_wrong_checkpoint_or_accept_failed_or_test_scores(self):
        parent = self.fixture_export()
        report = self.validation(parent)
        original = json.loads(report.read_text())
        changes = [
            {"checkpoint_identity_sha256": "b" * 64}, {"split": "test"},
            {"method_id": "other-method"}, {"stage": "s1"},
            {"gate": {"passed": True, "checks": {"structured": False}}},
            {"gate": {"passed": True, "checks": {}}}, {"overall": {"row_count": 0}},
            {"gate": {"passed": True, "checks": {"teacher_forced_loss": True}}},
        ]
        for change in changes:
            with self.subTest(change=change):
                report.write_text(json.dumps(dict(original, **change)))
                with self.assertRaises(ValueError):
                    create_parent_validation_receipt(parent, report, self.directory / "must-not-exist.json")
                self.assertFalse((self.directory / "must-not-exist.json").exists())

    def test_override_accepts_only_its_named_failed_checks_with_approval(self):
        parent = self.fixture_export()
        report = self.validation(parent)
        original = json.loads(report.read_text())
        failed = dict(original, complete_coverage=True, gate={"passed": False, "checks": {
            "family_final_answer_accuracy": True, "family_payload_accuracy": False, "status_exact": False}})
        report.write_text(json.dumps(failed))
        approval = dict(approved_by="user", approved_on="2026-12-02", reason="fixture")
        with self.assertRaisesRegex(ValueError, "did not pass"):
            create_parent_validation_receipt(parent, report, self.directory / "plain.json")
        with self.assertRaisesRegex(ValueError, "approved"):
            create_gate_override(parent, report, self.directory / "no-reason.json", **dict(approval, reason=" "))
        gate_path = self.directory / "override.json"
        receipt = create_gate_override(parent, report, gate_path, **approval)
        self.assertEqual(receipt["overridden_checks"], ["family_payload_accuracy", "status_exact"])
        identity = validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=gate_path)
        self.assertEqual(identity["validation"]["gate_override"]["approval"]["reason"], "fixture")
        # A receipt cannot be stretched to cover a different set of failures.
        stored = json.loads(gate_path.read_text())
        for checks in (["family_payload_accuracy"], ["family_payload_accuracy", "status_exact", "extra"]):
            gate_path.write_text(json.dumps(dict(stored, overridden_checks=checks)))
            with self.assertRaisesRegex(ValueError, "exactly the failed"):
                validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=gate_path)
        gate_path.write_text(json.dumps(dict(stored, approval={})))
        with self.assertRaisesRegex(ValueError, "approval"):
            validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=gate_path)
        # Coverage failures and passing gates are never overridable.
        for change in ({"gate": {"passed": False, "checks": {"family_final_answer_accuracy": True,
                                                              "complete_coverage": False}}},
                       {"complete_coverage": False}, {"gate": original["gate"]}):
            with self.subTest(change=change):
                report.write_text(json.dumps(dict(failed, **change)))
                with self.assertRaises(ValueError):
                    create_gate_override(parent, report, self.directory / "must-not-exist.json", **approval)
                self.assertFalse((self.directory / "must-not-exist.json").exists())

    def test_s4_tiered_gate_requires_all_family_and_near_cutoff_checks(self):
        from runtime.world_model.s4.evaluation import tiered_gate

        config = json.loads((ROOT / "config/world_model_s4_generation.json").read_text())
        settings = config["gate"]
        records, answers = [], {}
        for family in settings["family_floors"]:
            records.append({"row_id": family, "question_family": family, "valid_trajectory": True,
                            "exact_tool_calls": True, "structured_accuracy": True})
            answers[family] = {"scoring_metadata": {
                "catalog_case_id": settings["banded_types"][0], "stratum": "just_beyond"}}
        gate = tiered_gate(records, answers, settings)
        gate["checks"].update(network_used_false=True, complete_coverage=True, promotion_eligible=True)
        export = {"stage": "s4", "method_id": "fixture-s4-full", "run_id": "fixture-run"}
        metrics = dict(export, train_run_id=export["run_id"], split="validation",
                       checkpoint_identity_sha256="a" * 64, evaluation_contract=config["evaluation_contract"],
                       evaluator_manifest_sha256="b" * 64, complete_coverage=True, diagnostic=False,
                       overall={"row_count": len(records)}, families={family: {} for family in answers}, gate=gate)
        report = self.directory / "s4-validation.json"
        report.write_text(json.dumps({"metrics": metrics}))
        self.assertTrue(_validate_gate(report, export, "a" * 64)["gate"]["passed"])

        changes = [{"complete_coverage": False}, {"diagnostic": True}, {"families": {}},
                   {"evaluation_contract": "other"}, {"checkpoint_identity_sha256": "other"}]
        for name in (*settings["family_floors"], "just_beyond", "family_coverage", "complete_coverage"):
            failed = copy.deepcopy(gate)
            failed["checks"][name] = False
            changes.append({"gate": failed})
            missing = copy.deepcopy(gate)
            del missing["checks"][name]
            changes.append({"gate": missing})
        for change in changes:
            with self.subTest(change=change):
                report.write_text(json.dumps(dict(metrics, **change)))
                with self.assertRaises(ValueError):
                    _validate_gate(report, export, "a" * 64)

    def test_production_requires_same_stage_model_mode_tokenizer_and_complete_weights(self):
        parent = self.fixture_export()
        receipt = parent / "comparison_export.json"
        original = json.loads(receipt.read_text())
        changes = [
            {"stage": "s1"}, {"model": "inkling"}, {"mode": "lora"},
            {"lora": {"rank": 8}}, {"completed_training": False}, {"tiny_model": True},
            {"model_identity": {}}, {"tokenizer_hashes": {}}, {"weight_layout": "original_checkpoint"},
        ]
        for change in changes:
            with self.subTest(change=change):
                receipt.write_text(json.dumps(dict(original, **change)))
                with self.assertRaises(ValueError):
                    validate_parent_export(parent, self.matrix, self.arm)
        receipt.write_text(json.dumps(original))
        with self.assertRaisesRegex(ValueError, "validation report is required"):
            validate_parent_export(parent, self.matrix, self.arm, allow_tiny=True)
        (parent / "model.safetensors.index.json").write_text("changed")
        with self.assertRaisesRegex(ValueError, "file changed"):
            validate_parent_export(parent, self.matrix, self.arm)

    def test_explicit_tiny_chains_skip_only_completion_and_gate(self):
        parent = self.fixture_export()
        receipt = parent / "comparison_export.json"
        identity = json.loads(receipt.read_text())
        identity.update(tiny_model=True, completed_training=False)
        receipt.write_text(json.dumps(identity))
        checked = validate_parent_export(parent, self.matrix, self.arm, allow_tiny=True)
        self.assertTrue(checked["validation"]["skipped_for_tiny_test"])
        self.matrix.update(stage="s2", parent_stage="s1")
        self.arm["parent_method_id"] = self.arm["method_id"]
        self.arm["method_id"] = self.arm["method_id"].replace("-s1-", "-s2-")
        identity.update(stage="s1", method_id=self.arm["parent_method_id"])
        receipt.write_text(json.dumps(identity))
        self.assertEqual(validate_parent_export(parent, self.matrix, self.arm, allow_tiny=True)["stage"], "s1")
        self.matrix["parent_stage"] = "s0"
        with self.assertRaisesRegex(ValueError, "adjacent"):
            validate_parent_export(parent, self.matrix, self.arm, allow_tiny=True)

    def test_best_checkpoint_requires_completed_same_run_evidence(self):
        parent = self.fixture_export()
        receipt_path = parent / "comparison_export.json"
        export = json.loads(receipt_path.read_text())
        export.update(completed_training=False, step=16, matrix_sha256="matrix", cache_key="cache",
                      code_sha256={"trainer": "code"}, stack={"torch": "test"}, world_size=128,
                      execution_device="rocm", initialization=None)
        summary = dict(export, completed_training=True, step=48,
                       best_tag="checkpoint-step-000016", final_checkpoint="checkpoint-step-000048")
        summary.pop("files")
        summary_path = parent / "completed_run_summary.json"

        def write_evidence(candidate):
            summary_path.write_text(json.dumps(candidate))
            self.seal(parent, dict(export, training_run_completed=True,
                                   training_run_summary_file=summary_path.name,
                                   training_run_summary_sha256=file_sha256(summary_path)))

        write_evidence(summary)
        report = self.validation(parent)
        checked = validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=report)
        self.assertEqual(checked["run_id"], "fixture-run")
        changes = [
            {"completed_training": False}, {"run_id": "other-run"},
            {"matrix_sha256": "other-matrix"}, {"code_sha256": {"trainer": "other-code"}},
            {"step": 8}, {"best_tag": "checkpoint-step-000032"},
            {"final_checkpoint": "checkpoint-step-000032"},
        ]
        for change in changes:
            with self.subTest(change=change):
                write_evidence(dict(summary, **change))
                with self.assertRaises(ValueError):
                    validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=report)
        write_evidence(summary)
        summary_path.write_text(summary_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "file changed"):
            validate_parent_export(parent, self.matrix, self.arm, parent_validation_report=report)

    def make_model(self, arm):
        config = AutoConfig.from_pretrained(ROOT / self.original["models"][arm["model"]]["path"], local_files_only=True)
        return model_loader(config).from_config(tiny_config(config, vocab_size=64),
                                               attn_implementation="eager", experts_implementation="eager")

    def test_both_full_architectures_load_native_export_without_conversion(self):
        for arm in self.original["arms"]:
            if arm["mode"] != "full":
                continue
            with self.subTest(model=arm["model"]):
                torch.manual_seed(31)
                source = configure_fine_tuning(self.make_model(arm), arm).eval()
                destination = self.make_model(arm).eval()
                path = self.directory / arm["method_id"]
                export_weights(source, MinimalTokenizer(), path, 0, self.identity(arm), shard_bytes=16000)
                load_parent_full_weights(destination, path, 0)
                for name, value in source.state_dict().items():
                    torch.testing.assert_close(destination.state_dict()[name], value, atol=0, rtol=0)
                ids = torch.tensor([[1, 2, 3, 4]])
                with torch.no_grad():
                    torch.testing.assert_close(source(input_ids=ids, use_cache=False).logits,
                                               destination(input_ids=ids, use_cache=False).logits)
                # Malformed native names must be rejected before any destination mutation.
                index_path = path / "model.safetensors.index.json"
                index = json.loads(index_path.read_text())
                index["weight_map"].pop(next(iter(index["weight_map"])))
                index_path.write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, "tensor keys"):
                    load_parent_full_weights(destination, path, 0)

    def test_both_adapters_continue_training_without_changing_the_base(self):
        for arm in self.original["arms"]:
            if arm["mode"] != "lora":
                continue
            with self.subTest(model=arm["model"]):
                torch.manual_seed(47)
                base = self.make_model(arm)
                source = configure_fine_tuning(copy.deepcopy(base), arm).eval()
                destination = configure_fine_tuning(copy.deepcopy(base), arm).eval()
                for name, value in source.named_parameters():
                    if "lora_B" in name:
                        torch.nn.init.normal_(value, std=0.02)
                path = self.directory / arm["method_id"]
                export_weights(source, MinimalTokenizer(), path, 0, self.identity(arm))
                receipt = json.loads((path / "comparison_export.json").read_text())
                self.seal(path, receipt)
                child_arm = dict(arm, parent_method_id=arm["method_id"],
                                 method_id=arm["method_id"].replace("-s0-", "-s1-"))
                validate_parent_export(path, self.matrix, child_arm, allow_tiny=True)
                load_parent_adapter(destination, path, 0)
                ids = torch.tensor([[1, 2, 3, 4]])
                with torch.no_grad():
                    torch.testing.assert_close(source(input_ids=ids, use_cache=False).logits,
                                               destination(input_ids=ids, use_cache=False).logits)
                original = {name: value.clone() for name, value in destination.named_parameters()}
                optimizer = torch.optim.AdamW([p for p in destination.parameters() if p.requires_grad], lr=0.01)
                destination.train()
                destination(input_ids=ids, use_cache=False).logits.square().mean().backward()
                optimizer.step()
                changed = {name for name, value in destination.named_parameters() if not torch.equal(value, original[name])}
                self.assertTrue(changed)
                self.assertTrue(all("lora_" in name for name in changed))
                adapter_path = path / "adapter_config.json"
                adapter = json.loads(adapter_path.read_text())
                adapter["r"] = 8
                adapter_path.write_text(json.dumps(adapter))
                self.seal(path, receipt)
                with self.assertRaisesRegex(ValueError, "adapter configuration"):
                    validate_parent_export(path, self.matrix, child_arm, allow_tiny=True)


if __name__ == "__main__":
    unittest.main()
