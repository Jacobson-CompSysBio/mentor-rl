"""Final evaluation scores join the existing training run and never score the summary."""

import hashlib
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import publish_comparison_final_eval as final_eval


def s1_section(correct, total, summary_correct):
    return {"row_count": total, "structured_answer_accuracy_count": correct,
            "structured_answer_accuracy_total": total, "valid_trajectory_count": total,
            "valid_trajectory_total": total, "exact_tool_arguments_count": total - 1,
            "exact_tool_arguments_total": total, "summary_accuracy_count": summary_correct,
            "summary_accuracy_total": total, "exact_behavior_rate": summary_correct / total}


class FakeRun:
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


class FinalEvalTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.export = self.root / "export"
        self.export.mkdir()
        receipt = self.export / "comparison_export.json"
        receipt.write_text(json.dumps({"run_id": "train-run", "step": 301}))
        self.metrics = {
            "stage": "s1", "split": "test", "checkpoint_stage": "s1", "method_id": "arm",
            "train_run_id": "train-run", "test_panel_id": "panel", "complete_coverage": True,
            "diagnostic": False, "gate": {"passed": True},
            "checkpoint_identity_sha256": hashlib.sha256(receipt.read_bytes()).hexdigest(),
            "overall": s1_section(190, 200, 20),
            "families": {"a": s1_section(99, 100, 10), "b": s1_section(91, 100, 10)},
        }

    def write(self, **changes):
        path = self.root / "metrics.json"
        path.write_text(json.dumps({**self.metrics, **changes}))
        return path

    def test_values_use_structured_accuracy_and_its_standard_error(self):
        values = final_eval.payload(self.write(), self.export)["values"]
        self.assertEqual(values["final_eval/s1_test/structured_accuracy"], 0.95)
        self.assertAlmostEqual(values["final_eval/s1_test/structured_accuracy_se"], (0.95 * 0.05 / 200) ** 0.5)
        self.assertEqual(values["final_eval/s1_test/worst_family_accuracy"], 0.91)
        self.assertEqual(values["final_eval/s1_test/exact_tool_calls"], 199 / 200)
        self.assertEqual(values["final_eval/s1_test/gate_passed"], 1)
        self.assertFalse(any("summary" in name or "behavior" in name for name in values))

    def test_s0_reads_structured_payload_counts(self):
        section = {"record_count": 50, "final_answer_exact_count": 49, "valid_tool_trajectory_count": 50,
                   "exact_tool_argument_count": 50, "final_explanation_exact_count": 1}
        path = self.write(stage="s0", split="validation", overall=section, families={"f": section})
        values = final_eval.payload(path, self.export)["values"]
        self.assertEqual(values["final_eval/s0_validation/structured_accuracy"], 0.98)
        self.assertEqual(values["final_eval/s0_validation/rows"], 50)

    def test_incomplete_diagnostic_or_foreign_export_is_refused(self):
        for changes in ({"complete_coverage": False}, {"diagnostic": True},
                        {"checkpoint_identity_sha256": "other"}, {"train_run_id": "other-run"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                final_eval.payload(self.write(**changes), self.export)

    def test_s4_publishes_structured_counts_and_family_accuracy(self):
        def section(correct, rows):
            return {"row_count": rows, "structured_accuracy_count": correct,
                    "valid_trajectory_count": rows, "exact_tool_calls_count": rows}

        path = self.write(stage="s4", split="validation", checkpoint_stage="s4",
                          overall=section(195, 200),
                          families={"S4.1": section(100, 100), "S4.4": section(95, 100)})
        values = final_eval.payload(path, self.export)["values"]
        self.assertEqual(values["final_eval/s4_validation/structured_accuracy"], 0.975)
        self.assertEqual(values["final_eval/s4_validation/worst_family_accuracy"], 0.95)
        self.assertEqual(values["final_eval/s4_validation/exact_tool_calls"], 1.0)
        self.assertEqual(values["final_eval/s4_validation/gate_passed"], 1)

    def publish(self, state):
        record = final_eval.payload(self.write(), self.export)
        starts, runs, looked_up = [], [], []
        def initialize(**kwargs):
            starts.append(kwargs)
            runs.append(FakeRun())
            return runs[-1]
        def lookup(path):
            looked_up.append(path)
            return SimpleNamespace(state=state)
        fake = SimpleNamespace(init=initialize, Settings=lambda **kwargs: kwargs,
                               Api=lambda **kwargs: SimpleNamespace(run=lookup))
        with patch("scripts.world_model_comparison_tracking._wandb", return_value=fake):
            result = final_eval.publish(record, entity="entity", project="project")
        self.assertEqual(result, ("entity/project/train-run", state))
        self.assertEqual(looked_up, ["entity/project/train-run"])
        self.assertEqual(starts[0]["id"], "train-run")
        self.assertEqual(starts[0]["mode"], "shared")
        self.assertFalse(starts[0]["settings"]["x_primary"])
        self.assertFalse(starts[0]["settings"]["x_update_finish_state"])
        self.assertEqual(runs[0].history, [{final_eval.STEP: 301, **record["values"]}])
        self.assertTrue(all(run.finished for run in runs))
        return starts

    def test_publish_refinishes_only_a_finished_run(self):
        starts = self.publish("finished")
        self.assertEqual(len(starts), 2)
        self.assertTrue(starts[1]["settings"]["x_primary"])
        self.assertTrue(starts[1]["settings"]["x_update_finish_state"])
        self.assertEqual(len(self.publish("running")), 1)


if __name__ == "__main__":
    unittest.main()
