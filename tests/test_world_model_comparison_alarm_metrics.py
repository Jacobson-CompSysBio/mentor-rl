"""Fixed validation selection and canonical perfect/failed alarm summaries."""

from copy import deepcopy
import json

import pytest

from scripts.world_model_comparison_alarm_metrics import (
    ALARM_METRIC_NAMES, GENERATION_METRIC_NAMES, _generation_alerts,
    _generation_groups, s2_cohort_mapping, summarize_alarm_predictions,
)
from scripts.world_model_comparison_alarm_panel import (
    ALARM_SEED, ROWS_PER_TYPE, load_alarm_panel, select_alarm_panel, selection_rank,
)
from scripts.world_model_s0_zero3 import ROOT, load_matrix


@pytest.fixture(scope="module")
def panels():
    return {stage: load_alarm_panel(load_matrix(ROOT / f"config/world_model_{stage}_model_comparison.json")[0])
            for stage in ("s0", "s1", "s2")}


def test_fixed_panels_cover_every_available_type_without_sealed_rows(panels):
    for stage, expected in (("s0", 56), ("s1", 65), ("s2", 393)):
        panel = panels[stage]
        assert panel.split == "validation" and len(panel.questions) == expected
        assert panel.selection["seed"] == ALARM_SEED
        assert set(panel.selection["type_counts"].values()) == {ROWS_PER_TYPE[stage]}
        assert panel.selection["source_row_count"] > expected
        assert set(panel.questions).issubset(panel.source_questions)
        assert panel.selection["diagnostic_only"] is True
    assert panels["s2"].selection["unavailable_types"] == ["S2.7.14"]
    assert len(panels["s1"].selection["family_counts"]) == 8


def test_hash_selection_is_reproducible_and_is_not_first_id_selection(panels):
    panel = panels["s0"]
    type_id = next(iter(panel.selection["type_counts"]))
    candidates = [key for key, row in panel.source_questions.items() if row["metadata"]["source_trace"] == type_id]
    selected = [key for key in panel.questions if key in candidates]
    expected = sorted(candidates, key=lambda key: (selection_rank(key, type_id), key))[:8]
    assert set(selected) == set(expected)
    assert set(selected) != set(sorted(candidates)[:8])
    with pytest.raises(ValueError, match="supported validation panel"):
        select_alarm_panel(type("TestPanel", (), {"split": "test", "stage": "s0"})())


def _replace_strings(value, replacements):
    if isinstance(value, str):
        return replacements.get(value, value)
    if isinstance(value, dict):
        return {key: _replace_strings(item, replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_replace_strings(item, replacements) for item in value]
    return value


def golden_predictions(panel):
    predictions = {}
    original_indexes = {key: index for index, key in enumerate(panel.source_questions)}
    for key, answer in panel.answers.items():
        if panel.stage == "s0":
            call, thought = answer["expected_tool_call"], answer["expected_assistant_thinking"]
            encoded = ("<|channel|>analysis<|message|>" + thought + "<|end|><|start|>assistant to=functions."
                + call["name"] + "<|channel|>commentary json<|message|>"
                + json.dumps(call["arguments"], separators=(",", ":")) + "<|call|>")
            final = ("<|channel|>analysis<|message|>" + answer["expected_final_explanation"]
                + "<|end|><|start|>assistant<|channel|>final<|message|>" + answer["expected_final_answer"] + "<|return|>")
            predictions[key] = {"record_id": key, "encoded_prediction": encoded, "raw_generation": encoded,
                "assistant_thinking": thought, "trajectory_parse_error": None,
                "tool_payload": answer["expected_tool_payload"], "tool_error": None, "network_used_false": True,
                "encoded_final_answer": final, "raw_final_generation": final,
                "assistant_final": answer["expected_final_answer"], "assistant_final_explanation": answer["expected_final_explanation"],
                "final_generation_error": None, "disallowed_special_tokens": [], "final_disallowed_special_tokens": [],
                "prompt_tokens": 100, "generated_tokens": 11, "final_prompt_tokens": 200, "final_generated_tokens": 17}
            continue
        if panel.stage == "s1":
            from scripts.evaluate_world_model_s1 import _validate_provenance
            from scripts.run_world_model_s1_exact_generation import deterministic_evidence_id
            messages = deepcopy(answer["expected_messages"])
            replacements, call_index = {}, -1
            for message in messages:
                if "tool_call" in message:
                    call_index += 1
                if message["role"] == "tool" and message["content"].get("status") != "error":
                    valid, _, blocks = _validate_provenance(message["content"]["provenance"], panel.contract)
                    assert valid and len(blocks) == 1
                    channel, block = next(iter(blocks.items()))
                    replacements[block["evidence_id"]] = deterministic_evidence_id(channel=channel,
                        record_index=original_indexes[key], call_index=call_index, record_id=key)
            messages = _replace_strings(messages, replacements)
        else:
            messages = []
            for step in panel.fixtures[key]["steps"]:
                messages.extend([{"role": "assistant", "thinking": "Use the requested canonical tool.",
                                  "tool_call": deepcopy(step["tool_call"])},
                                 {"role": "tool", **deepcopy(step["tool_response"])}])
            target = answer["target"]
            content = {name: deepcopy(target[name]) for name in ("status", "result", "provenance", "continuation_decision")}
            content.update(blocked_reason="The visible blocker prevents completion." if target["blocked_reason_required"] else None,
                           summary="The structured fields contain the result.")
            messages.append({"role": "assistant", "thinking": "Return the observed structured result.", "content": content})
        calls = sum("tool_call" in message for message in messages)
        predictions[key] = {("row_id" if panel.stage == "s2" else "record_id"): key,
            "generated_messages": messages,
            "generations": [{"raw_generation": "golden fixture<|return|>", "generated_tokens": 13,
                             "prompt_tokens": 100, "parse_error": None}
                            for message in messages if message["role"] == "assistant"],
            "stop_reason": "final", "trajectory_error": None, "tool_call_count": calls,
            "executed_tool_call_count": calls, "network_used_false": True}
        if panel.stage == "s1":
            predictions[key]["injected_failure_count"] = sum(message["role"] == "tool"
                and message["content"].get("status") == "error" for message in messages)
    return predictions


@pytest.mark.parametrize("stage", ["s0", "s1", "s2"])
def test_perfect_canonical_replays_define_all_seven_metrics(panels, stage):
    from scripts.world_model_comparison_tracking import ALARM_METRICS, METRIC_NAMES
    panel = panels[stage]
    predictions = golden_predictions(panel)
    report = summarize_alarm_predictions(panel, predictions)
    assert set(report["metrics"]) == set(ALARM_METRIC_NAMES) == set(ALARM_METRICS)
    assert len(METRIC_NAMES) == 18
    assert all(report["metrics"][key] == 1 for key in ALARM_METRIC_NAMES[:4])
    assert report["metrics"]["alarm/budget_failure_rate"] == 0
    assert report["metrics"]["alarm/regression_warning"] == 0
    expected_tokens = (28 if stage == "s0" else
        sum(13 * len(row["generations"]) for row in predictions.values()) / len(predictions))
    assert report["metrics"]["alarm/mean_generated_tokens"] == expected_tokens
    assert report["overall"]["macro_family_accuracy"] == 1
    assert not report["gate"]["passed"] and report["diagnostic"]
    generated = report["generation_metrics"]
    assert set(generated) == set(GENERATION_METRIC_NAMES)
    assert generated["generation/structured_accuracy"] == generated["generation/exact_tool_calls"] == 1
    assert generated["generation/structured_accuracy_se"] == 0
    assert all(generated["generation/" + name] == 0 for name in
               ("missing_call_rows", "wrong_result_rows", "format_error_rows", "length_limit_rows", "alert_count"))
    for cohort in ("protected", "revised"):
        assert generated[f"generation/{cohort}_structured_accuracy"] == (1 if stage == "s2" else None)
    assert (report["cohort_identity"] is not None) == (stage == "s2")


@pytest.mark.parametrize("stage", ["s0", "s1", "s2"])
def test_failed_and_budget_exhausted_predictions_remain_measured_failures(panels, stage):
    panel = panels[stage]
    golden = golden_predictions(panel)
    previous = summarize_alarm_predictions(panel, golden)
    failed = deepcopy(golden)
    for prediction in failed.values():
        if stage == "s0":
            prediction.update(encoded_prediction="", raw_generation="unfinished", assistant_thinking=None,
                trajectory_parse_error="tool_turn_truncated", tool_payload=None,
                encoded_final_answer=None, raw_final_generation=None, assistant_final=None,
                assistant_final_explanation=None, generated_tokens=1024, final_generated_tokens=None)
        else:
            prediction.update(generated_messages=[], generations=[{"raw_generation": "unfinished", "generated_tokens": 4096,
                "prompt_tokens": 100, "parse_error": "truncated"}], stop_reason="parse_error",
                trajectory_error="truncated", tool_call_count=0, executed_tool_call_count=0)
            if stage == "s1":
                prediction["injected_failure_count"] = 0
    report = summarize_alarm_predictions(panel, failed, previous_report=previous)
    metrics = report["metrics"]
    assert metrics["alarm/structured_accuracy"] == metrics["alarm/valid_trajectory_rate"] == 0
    assert metrics["alarm/budget_failure_rate"] == metrics["alarm/regression_warning"] == 1
    assert metrics["alarm/mean_generated_tokens"] == (1024 if stage == "s0" else 4096)
    assert "structured_accuracy_paired_regression" in report["regression"]["flags"]


def test_paired_regression_requires_size_and_standard_error_thresholds(panels):
    panel = panels["s2"]
    golden = golden_predictions(panel)
    previous = summarize_alarm_predictions(panel, golden)
    changed = deepcopy(golden)
    keys = list(changed)
    changed[keys[0]]["generated_messages"][-1]["content"]["result"]["incorrect_extra_field"] = True
    small = summarize_alarm_predictions(panel, changed, previous_report=previous)
    assert small["metrics"]["alarm/regression_warning"] == 0
    for key in keys[:30]:
        changed[key]["generated_messages"][-1]["content"]["result"]["incorrect_extra_field"] = True
    substantial = summarize_alarm_predictions(panel, changed, previous_report=previous)
    assert substantial["metrics"]["alarm/regression_warning"] == 1
    assert substantial["regression"]["flags"] == ["structured_accuracy_paired_regression"]
    assert substantial["regression"]["structured_accuracy_drop"] == 30 / 393
    assert substantial["regression"]["structured_accuracy_drop"] > 2 * substantial["regression"]["paired_standard_error"]


def test_missing_coverage_or_measurements_are_never_fabricated(panels):
    panel = panels["s0"]
    predictions = golden_predictions(panel)
    first = next(iter(predictions))
    with pytest.raises(ValueError, match="complete selected-panel"):
        summarize_alarm_predictions(panel, {first: predictions[first]})
    predictions[first]["generated_tokens"] = None
    with pytest.raises(ValueError, match="not measured"):
        summarize_alarm_predictions(panel, predictions)


def test_s2_cohort_mapping_matches_frozen_legacy_panel_without_changing_selection(panels):
    mapping, identity = s2_cohort_mapping()
    old = ROOT / "data/world_model_v4/diagnostics/s2_v3_validation_alarm/answers.jsonl"
    historical = {row["scoring_metadata"]["catalog_case_id"]: row["scoring_metadata"]["original_cohort"]
                  for row in map(json.loads, old.read_text().splitlines())}
    current_types = set(panels["s2"].selection["type_counts"])
    assert len(current_types) == 393
    assert all(mapping[key] == historical[key] for key in current_types)
    assert identity["baseline_sha256"] == "00d24ba4cd338fef6ef6f5ac9f3fe36b7ae3f1501e19b14babf720010fb06b87"
    assert identity["revised_label"] == "editable"


def test_s2_projection_and_alerts_equal_legacy_publisher_on_measured_failures(panels):
    from runtime.world_model.s2_validation_alarm_v3 import score_panel, regression_alerts
    from scripts.publish_world_model_s2_validation_alarm import tracking_values
    panel = panels["s2"]
    golden = golden_predictions(panel)
    previous = summarize_alarm_predictions(panel, golden)
    previous["step"] = 10
    changed = deepcopy(golden)
    keys = list(changed)
    for key in keys[:30]:
        changed[key]["generated_messages"][-1]["content"]["result"]["incorrect_extra_field"] = True
    for key, reason in zip(keys[30:34], ("parse_error", "tool_call_token_limit", "generation_limit", "prompt_limit")):
        changed[key].update(generated_messages=[], stop_reason=reason, trajectory_error=reason,
                            tool_call_count=0, executed_tool_call_count=0)
    call_key = next(key for key in keys[34:] if panel.answers[key]["target"]["expected_tool_calls"])
    changed[call_key]["generated_messages"] = [changed[call_key]["generated_messages"][-1]]
    changed[call_key].update(tool_call_count=0, executed_tool_call_count=0)
    common = summarize_alarm_predictions(panel, changed, previous_report=previous, previous_reports=[previous])
    answers = deepcopy(panel.answers)
    cohorts, _ = s2_cohort_mapping()
    for answer in answers.values():
        answer["scoring_metadata"]["original_cohort"] = cohorts[answer["scoring_metadata"]["catalog_case_id"]]
    native = score_panel(list(panel.questions.values()), answers, list(changed.values()))
    old = score_panel(list(panel.questions.values()), answers, list(golden.values()))
    old["step"] = 10
    native.update(step=20, alerts=regression_alerts(native, [old]))
    expected = tracking_values(native)
    expected.pop("generation_global_step")
    assert common["generation_metrics"] == expected
    assert common["generation_alerts"] == native["alerts"]
    assert common["generation_metrics"]["generation/wrong_result_rows"] == 30
    assert common["generation_metrics"]["generation/format_error_rows"] == 1
    assert common["generation_metrics"]["generation/length_limit_rows"] == 3
    assert common["generation_metrics"]["generation/missing_call_rows"] >= 1


def test_generation_regressions_use_each_cohorts_best_previous_report():
    from runtime.world_model.s2_validation_alarm_v3 import regression_alerts
    def records(protected, editable):
        return [{"row_id": str(index), "cohort": "protected" if index < 10 else "editable",
                 "structured_accuracy": protected if index < 10 else editable,
                 "exact_tool_calls": True, "failure_kinds": []} for index in range(20)]
    history = []
    for step, rows in ((10, records(True, False)), (20, records(False, True))):
        history.append({"step": step, "panel_identity": {"panel_id": "fixed"},
                        "generation_records": rows, "generation_groups": _generation_groups(rows)})
    current = records(False, False)
    groups = _generation_groups(current)
    actual = _generation_alerts(current, groups, history, "fixed")
    expected = regression_alerts({"records": current, "groups": groups},
        [{"step": report["step"], "records": report["generation_records"], "groups": report["generation_groups"]}
         for report in history])
    assert actual == expected
    assert next(row for row in actual if row["group"] == "cohort/protected")["reference_step"] == 10
    assert next(row for row in actual if row["group"] == "cohort/editable")["reference_step"] == 20
    with pytest.raises(ValueError, match="comparison panel"):
        _generation_alerts(current, groups, history, "different")
