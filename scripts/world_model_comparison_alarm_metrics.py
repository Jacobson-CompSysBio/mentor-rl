"""Canonical alarm diagnostics and the S2 v3 ten-metric generation projection."""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path

from scripts.world_model_comparison_alarm_panel import family_name, native_type
from scripts.world_model_comparison_eval import ROOT, file_sha256, stable_sha256, token_count

ALARM_METRIC_NAMES = (
    "alarm/structured_accuracy", "alarm/worst_family_accuracy",
    "alarm/valid_trajectory_rate", "alarm/tool_correctness_rate", "alarm/mean_generated_tokens",
    "alarm/budget_failure_rate", "alarm/regression_warning",
)
GENERATION_METRIC_NAMES = tuple("generation/" + name for name in (
    "structured_accuracy", "structured_accuracy_se", "protected_structured_accuracy",
    "revised_structured_accuracy", "exact_tool_calls", "missing_call_rows", "wrong_result_rows",
    "format_error_rows", "length_limit_rows", "alert_count"))
METRIC_DEFINITIONS = {
    "structured_accuracy": {
        "s0": "Canonical final_answer_exact: complete final JSON equality after evidence nonce normalization; includes summary/blocker text.",
        "s1": "Canonical structured_answer_accuracy; excludes summary and blocker wording, retains required blocker presence.",
        "s2": "Canonical structured_accuracy: status/result/continuation/provenance/blocker presence and exact ordered tool calls.",
    },
    "family_accuracy": "Unweighted macro and minimum of the selected examples' canonical structured accuracy by question_family.",
    "valid_trajectory": "Canonical S0 valid_tool_trajectory or S1/S2 valid_trajectory.",
    "tool_correctness": {
        "s0": "Canonical exact_tool_argument AND payload_exact.",
        "s1": "Canonical exact_tool_selection AND exact_tool_arguments AND tool_payload_consistency; includes correct zero-call behavior.",
        "s2": "Canonical exact_tool_calls (requires valid trajectory; scorer verifies exact fixture responses).",
    },
    "mean_generated_tokens": "Mean sum of measured native generated-token counts over every generation invocation for a selected row, including failures.",
    "budget_failure_rate": "Fraction with explicit prompt/token/tool-turn budget errors, or a failed unterminated turn that exhausted its measured token allowance.",
    "regression_warning": "1 when paired structured accuracy drops at least 5 percentage points and more than two paired standard errors, or at least 5% of current rows hit a budget failure or have invalid trajectories; otherwise 0. This diagnostic never promotes a checkpoint.",
}
_BUDGET_ERRORS = {"max_final_prompt_tokens_exceeded", "max_total_tokens_exceeded", "max_tool_call_tokens_exceeded"}
_BUDGET_STOPS = {"prompt_limit", "tool_call_token_limit", "tool_call_limit", "generation_limit"}
_TERMINALS = ("<|call|>", "<|return|>", "<|content_model_end_sampling|>", "<|endoftext|>")


@lru_cache(maxsize=1)
def s2_cohort_mapping():
    """Read the frozen v3 cohort contract, never historical evaluation bodies."""
    from runtime.world_model.s2_training_v3 import S2_CORPUS_MANIFEST_SHA256
    corpus_path = ROOT / "data/world_model_v4/corpora/s2_production_v3_8k/manifest.json"
    if file_sha256(corpus_path) != S2_CORPUS_MANIFEST_SHA256:
        raise ValueError("The S2 v3 cohort source corpus changed")
    corpus = json.loads(corpus_path.read_text())
    pin = corpus["baseline"]
    baseline_path = (ROOT / pin["path"]).resolve()
    if file_sha256(baseline_path) != pin["sha256"]:
        raise ValueError("The frozen S2 cohort classification changed")
    baseline = json.loads(baseline_path.read_text())
    mapping = {case["case_id"]: case["disposition"] for case in baseline["cases"]
               if case["disposition"] in {"protected", "editable"}}
    for cohort in ("protected", "editable"):
        if {key for key, value in mapping.items() if value == cohort} != set(baseline[f"{cohort}_case_ids"]):
            raise ValueError("S2 cohort case inventory is inconsistent")
    return mapping, {"corpus_manifest_sha256": S2_CORPUS_MANIFEST_SHA256,
        "baseline_path": pin["path"], "baseline_sha256": pin["sha256"],
        "mapping_sha256": stable_sha256(mapping), "revised_label": "editable"}


def _generation_record(stage, key, answer, prediction, score, structured, trajectory, tools, cohort):
    """Apply the legacy S2 failure definitions to canonical native row scores."""
    if stage == "s0":
        expected = [answer["expected_tool_call"]]
        calls = [score["parsed_tool_call"]] if score.get("parsed_tool_call") is not None else []
        format_error = bool(score.get("parse_error") or score.get("final_parse_error")
                            or score.get("structured_answer_error") or prediction.get("disallowed_special_tokens")
                            or prediction.get("final_disallowed_special_tokens"))
        errors = {prediction.get("trajectory_parse_error"), prediction.get("final_generation_error")}
        tool_length = "max_tool_call_tokens_exceeded" in errors
        context_length = bool(errors & {"max_final_prompt_tokens_exceeded", "max_total_tokens_exceeded"})
        result_correct = score["result_exact"]
    else:
        expected = (answer["target"]["expected_tool_calls"] if stage in {"s2", "s3", "s4"} else
                    [message["tool_call"] for message in answer["expected_messages"] if "tool_call" in message])
        calls = [message["tool_call"] for message in prediction["generated_messages"] if "tool_call" in message]
        # These exact stop categories are the S2 v3 publisher's definitions.
        format_error = prediction.get("stop_reason") == "parse_error"
        tool_length = prediction.get("stop_reason") == "tool_call_token_limit"
        context_length = prediction.get("stop_reason") in {"prompt_limit", "generation_limit"}
        result_correct = score["result_accuracy"]
    failures = []
    if len(calls) < len(expected): failures.append("missing_call")
    if len(calls) > len(expected): failures.append("extra_call")
    if any(left != right for left, right in zip(calls, expected)): failures.append("wrong_call_or_arguments")
    if tool_length: failures.append("tool_call_length_limit")
    if format_error: failures.append("invalid_assistant_json_or_format")
    if context_length: failures.append("generation_or_context_limit")
    if trajectory and not result_correct: failures.append("wrong_result")
    if stage in {"s2", "s3", "s4"}:
        for field, label in (("status_accuracy", "wrong_status"),
                ("continuation_decision_accuracy", "wrong_continuation"),
                ("provenance_accuracy", "wrong_provenance"),
                ("blocked_reason_presence_accuracy", "wrong_blocker")):
            if trajectory and not score[field]: failures.append(label)
    return {"row_id": key, "cohort": cohort, "structured_accuracy": structured,
            "exact_tool_calls": tools, "failure_kinds": failures}


def _generation_groups(records):
    from runtime.world_model.s2_validation_alarm_v3 import FAILURE_KINDS
    grouped = {"overall": records}
    for cohort in ("protected", "editable"):
        rows = [row for row in records if row["cohort"] == cohort]
        if rows:
            grouped["cohort/" + cohort] = rows
    result = {}
    for name, rows in grouped.items():
        count = len(rows)
        structured = sum(row["structured_accuracy"] for row in rows)
        exact_calls = sum(row["exact_tool_calls"] for row in rows)
        failures = Counter(kind for row in rows for kind in row["failure_kinds"])
        rate = structured / count
        result[name] = {"row_count": count, "structured_accuracy_count": structured,
            "structured_accuracy_rate": rate, "structured_accuracy_se": math.sqrt(rate * (1 - rate) / count),
            "exact_tool_calls_count": exact_calls, "exact_tool_calls_rate": exact_calls / count,
            "failure_counts": {kind: failures[kind] for kind in FAILURE_KINDS}}
    return result


def _generation_alerts(records, groups, previous_reports, panel_id):
    """S2 v3 paired/cohort warnings, with absent cohorts omitted explicitly."""
    alerts = []
    ids = {row["row_id"] for row in records}
    for previous in previous_reports:
        if (previous.get("panel_identity", {}).get("panel_id") != panel_id
                or {row["row_id"] for row in previous.get("generation_records", [])} != ids):
            raise ValueError("Generation alert comparison panel differs")
    for group in ("overall", "cohort/protected", "cohort/editable"):
        if not previous_reports or group not in groups:
            continue
        best = max(previous_reports, key=lambda report: report["generation_groups"][group]["structured_accuracy_rate"])
        old = {row["row_id"]: row for row in best["generation_records"]}
        rows = [row for row in records if group == "overall" or group == "cohort/" + str(row["cohort"])]
        differences = [int(old[row["row_id"]]["structured_accuracy"]) - int(row["structured_accuracy"]) for row in rows]
        count = len(differences)
        drop = sum(differences) / count
        se = math.sqrt(sum((difference - drop) ** 2 for difference in differences) / (count * (count - 1))) if count > 1 else 1.0
        if drop >= .05 and drop > 2 * se:
            alerts.append({"kind": "structured_accuracy_regression", "group": group,
                           "reference_step": best.get("step"), "drop": drop, "paired_se": se})
    failures = groups["overall"]["failure_counts"]
    for kind in ("tool_call_length_limit", "generation_or_context_limit"):
        if failures[kind]: alerts.append({"kind": kind, "rows": failures[kind]})
    kind = "invalid_assistant_json_or_format"
    if failures[kind] >= max(3, math.ceil(len(records) * .01)):
        alerts.append({"kind": kind, "rows": failures[kind]})
    return alerts


def generation_metric_projection(groups, alerts):
    """The ten legacy published generation values, without invented cohorts."""
    overall = groups["overall"]
    failures = overall["failure_counts"]
    return dict(zip(GENERATION_METRIC_NAMES, (
        overall["structured_accuracy_rate"], overall["structured_accuracy_se"],
        groups.get("cohort/protected", {}).get("structured_accuracy_rate"),
        groups.get("cohort/editable", {}).get("structured_accuracy_rate"),
        overall["exact_tool_calls_rate"], failures["missing_call"], failures["wrong_result"],
        failures["invalid_assistant_json_or_format"],
        failures["tool_call_length_limit"] + failures["generation_or_context_limit"], len(alerts)), strict=True))


def _generation_measurements(stage, prediction, settings, tokenizer):
    if stage == "s0":
        turns = [{"raw": prediction.get("raw_generation"), "tokens": prediction.get("generated_tokens"),
                  "prompt_tokens": prediction.get("prompt_tokens"), "failure": prediction.get("trajectory_parse_error"),
                  "cap": settings["max_tool_call_tokens"]},
                 {"raw": prediction.get("raw_final_generation"), "tokens": prediction.get("final_generated_tokens"),
                  "prompt_tokens": prediction.get("final_prompt_tokens"), "failure": prediction.get("final_generation_error"),
                  "cap": settings["max_new_tokens"]}]
        errors = [prediction.get("trajectory_parse_error"), prediction.get("final_generation_error")]
    else:
        turns = [{"raw": generation.get("native_raw_generation", generation.get("raw_generation")),
                  "tokens": generation.get("generated_tokens"), "prompt_tokens": generation.get("prompt_tokens"),
                  "failure": generation.get("parse_error", generation.get("error")), "cap": settings["max_new_tokens"]}
                 for generation in prediction.get("generations", [])]
        errors = [prediction.get("trajectory_error")] + [generation.get("error") for generation in prediction.get("generations", [])]
    budget = prediction.get("stop_reason") in _BUDGET_STOPS or any(error in _BUDGET_ERRORS for error in errors if isinstance(error, str))
    total = 0
    for turn in turns:
        raw, count = turn["raw"], turn["tokens"]
        if count is None:
            if raw is None:
                # A rejected continuation prompt or unused S0 final turn did
                # not invoke generation and therefore emitted zero tokens.
                continue
            if tokenizer is None or not isinstance(raw, str):
                raise ValueError("Generated tokens were not measured; provide the native tokenizer for legacy prediction text")
            count = token_count(tokenizer, raw)
        if type(count) is not int or count < 0:
            raise ValueError("Generated-token counts must be nonnegative integers")
        total += count
        prompt_tokens = turn["prompt_tokens"]
        if count and (type(prompt_tokens) is not int or prompt_tokens < 0):
            raise ValueError("Generation lacks its measured native prompt-token count")
        if count and turn["failure"] and isinstance(raw, str) and not raw.rstrip().endswith(_TERMINALS):
            allowance = min(turn["cap"], settings["max_total_tokens"] - prompt_tokens)
            budget = budget or count >= allowance
    return total, bool(budget)


def _canonical_scores(panel, predictions):
    if panel.stage == "s0":
        from scripts.evaluate_world_model_v2_s0 import score_tool_trajectory_record
        return {key: score_tool_trajectory_record(question, panel.answers[key], predictions[key], runtime=panel.runtime)
                for key, question in panel.questions.items()}
    if panel.stage == "s1":
        from scripts.evaluate_world_model_s1 import score_s1_record, validate_generated_evidence_policy
        source = panel.source_questions
        filled = {key: predictions.get(key, {"generated_messages": []}) for key in source}
        validate_generated_evidence_policy(source, filled, panel.contract)
        return {key: score_s1_record(question, panel.answers[key], predictions[key], contract=panel.contract)
                for key, question in panel.questions.items()}
    if panel.stage in {"s2", "s3", "s4"}:
        from scripts.evaluate_world_model_s2 import score_s2_record
        return {key: score_s2_record({"question_family": family_name(question)}, panel.answers[key], predictions[key])
                for key, question in panel.questions.items()}
    raise ValueError("Unsupported generation alarm stage")


def _flags(stage, score):
    keys = {
        "s0": ("final_answer_exact", "valid_tool_trajectory", ("exact_tool_argument", "payload_exact")),
        "s1": ("structured_answer_accuracy", "valid_trajectory", ("exact_tool_selection", "exact_tool_arguments", "tool_payload_consistency")),
        "s2": ("structured_accuracy", "valid_trajectory", ("exact_tool_calls",)),
        "s3": ("structured_accuracy", "valid_trajectory", ("exact_tool_calls",)),
        "s4": ("structured_accuracy", "valid_trajectory", ("exact_tool_calls",)),
    }[stage]
    required = (keys[0], keys[1], *keys[2])
    if any(type(score.get(key)) is not bool for key in required):
        raise ValueError("A canonical scorer did not define a required alarm metric")
    return score[keys[0]], score[keys[1]], all(score[key] for key in keys[2])


def summarize_alarm_predictions(panel, predictions, *, tokenizer=None, previous_report=None, previous_reports=None):
    """Keep seven local diagnostics and publish ten S2 v3 generation metrics.

    The caller publishes report['generation_metrics']; ``metrics`` remains
    compatible with local checkpoint/regression selection. Missing rows or
    measurement metadata fail rather than inventing metric values.
    """
    if panel.split != "validation" or not panel.selection.get("diagnostic_only"):
        raise ValueError("Expected a fixed validation alarm panel")
    if not predictions or set(predictions) != set(panel.questions):
        raise ValueError("A generation alarm requires complete selected-panel coverage")
    id_key = "row_id" if panel.stage in {"s2", "s3", "s4"} else "record_id"
    for key, prediction in predictions.items():
        if prediction.get(id_key) != key:
            raise ValueError("Alarm prediction ID differs from its selected question")
        if prediction.get("network_used_false") is not True:
            raise ValueError("Generation alarm requires verified offline tool execution")
    scores = _canonical_scores(panel, predictions)
    records, families, generation_records = [], defaultdict(list), []
    cohorts, cohort_identity = s2_cohort_mapping() if panel.stage == "s2" else ({}, None)
    for key, question in panel.questions.items():
        score, prediction = scores[key], predictions[key]
        structured, trajectory, tools = _flags(panel.stage, score)
        count, budget = _generation_measurements(panel.stage, prediction, panel.settings, tokenizer)
        record = {"record_id": key, "native_type": native_type(panel.stage, question, panel.answers[key]),
            "question_family": family_name(question), "structured_correct": structured,
            "valid_trajectory": trajectory, "tool_correct": tools, "generated_tokens": count,
            "budget_failure": budget, "stop_reason": prediction.get("stop_reason"),
            "errors": {field: score[field] for field in ("parse_error", "final_parse_error", "trajectory_error",
                       "structural_error", "evidence_error", "structured_answer_error", "tool_error") if score.get(field)}}
        records.append(record)
        families[record["question_family"]].append(record)
        cohort = cohorts.get(record["native_type"])
        if panel.stage == "s2" and cohort is None:
            raise ValueError("An S2 alarm case lacks its frozen original cohort")
        generation_records.append(_generation_record(panel.stage, key, panel.answers[key], prediction,
                                                      score, structured, trajectory, tools, cohort))
    family_summaries = {family: {"row_count": len(rows),
        "structured_accuracy": sum(row["structured_correct"] for row in rows) / len(rows)}
        for family, rows in sorted(families.items())}
    count = len(records)
    family_rates = [value["structured_accuracy"] for value in family_summaries.values()]
    values = (sum(row["structured_correct"] for row in records) / count, min(family_rates),
              sum(row["valid_trajectory"] for row in records) / count,
              sum(row["tool_correct"] for row in records) / count,
              sum(row["generated_tokens"] for row in records) / count,
              sum(row["budget_failure"] for row in records) / count, 0)
    metrics = dict(zip(ALARM_METRIC_NAMES, values, strict=True))
    flags = []
    if metrics["alarm/budget_failure_rate"] >= .05:
        flags.append("budget_failure_rate_at_least_5_percent")
    if 1.0 - metrics["alarm/valid_trajectory_rate"] >= .05:
        flags.append("invalid_trajectory_rate_at_least_5_percent")
    regression = {"compared": previous_report is not None, "warning": False,
                  "absolute_drop_threshold": .05, "paired_standard_error_multiplier": 2.0,
                  "budget_failure_threshold": .05, "invalid_trajectory_threshold": .05}
    if previous_report is not None:
        if previous_report.get("panel_identity", {}).get("panel_id") != panel.panel_id:
            raise ValueError("Regression comparisons require the same fixed alarm panel")
        prior = {row["record_id"]: row for row in previous_report["records"]}
        if set(prior) != set(predictions) or len(prior) != len(previous_report["records"]):
            raise ValueError("Regression comparison lost or duplicated paired alarm rows")
        if any(type(row.get("structured_correct")) is not bool for row in prior.values()):
            raise ValueError("Regression comparison lacks measured per-row correctness")
        differences = [int(prior[row["record_id"]]["structured_correct"]) - int(row["structured_correct"]) for row in records]
        drop = sum(differences) / count
        paired_se = (math.sqrt(sum((difference - drop) ** 2 for difference in differences) / (count - 1) / count)
                     if count > 1 else None)
        if paired_se is not None and drop >= .05 and drop > 2 * paired_se:
            flags.append("structured_accuracy_paired_regression")
        regression.update(paired_rows=count, structured_accuracy_drop=drop, paired_standard_error=paired_se,
            correct_to_incorrect=sum(value == 1 for value in differences),
            incorrect_to_correct=sum(value == -1 for value in differences),
            previous_report_sha256=stable_sha256(previous_report))
    regression.update(warning=bool(flags), flags=flags)
    metrics["alarm/regression_warning"] = int(bool(flags))
    generation_groups = _generation_groups(generation_records)
    history = list(previous_reports) if previous_reports is not None else ([previous_report] if previous_report is not None else [])
    generation_alerts = _generation_alerts(generation_records, generation_groups, history, panel.panel_id)
    report = {"schema_version": "mentor-rl-comparison-generation-alarm-report-v1", "stage": panel.stage,
        "split": "validation", "diagnostic": True, "panel_identity": panel.identity,
        "selection": panel.selection, "overall": {"row_count": count,
            "macro_family_accuracy": sum(family_rates) / len(family_rates)}, "metrics": metrics,
        "families": family_summaries, "records": records, "regression": regression,
        "generation_metrics": generation_metric_projection(generation_groups, generation_alerts),
        "generation_groups": generation_groups, "generation_records": generation_records,
        "generation_alerts": generation_alerts, "cohort_identity": cohort_identity,
        "generation_metric_contract": "mentor-rl-s2-v3-ten-generation-metrics-v1",
        "metric_definitions": METRIC_DEFINITIONS,
        "implementation_sha256": file_sha256(Path(__file__)),
        "gate": {"passed": False, "checks": {"promotion_eligible": False}}}
    report["report_sha256"] = stable_sha256(report)
    return report
