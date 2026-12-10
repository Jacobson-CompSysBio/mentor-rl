"""Read gate reports and decide whether two runs compare directly.

Gate reports are small files, so render.py reads them on every build: a
version's gate run can be re-pinned in the registry without rescanning its
corpus with diff.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ACCURACY = "structured_answer_accuracy"
# S2 reports name the same headline structured_accuracy and count rows as row_count.
S2_ACCURACY = "structured_accuracy"
# Rates shown in a stage's changelog when a report has them. The free-text
# summary is never scored, so whole-answer exactness is not listed.
HEADLINE = (ACCURACY, "status_exact", "result_exact", "continuation_decision_exact",
            "exact_tool_argument", "structured_json_valid",
            S2_ACCURACY, "status_accuracy", "result_accuracy", "continuation_decision_accuracy",
            "provenance_accuracy", "blocked_reason_presence_accuracy", "exact_tool_calls",
            "valid_trajectory")


def gate_info(path: str | None, test_config: str | None = None) -> dict | None:
    """Read a gate report's accuracy and what decides comparability.

    Two runs compare directly only with the same test panel, gate profile,
    history policy, and answer keys. The policy and the answer-key hash come
    from the run's copies of its test config and evaluator manifest; the
    answer keys themselves are never opened. A run whose config records no
    history policy used the default.

    A model-comparison report (scripts/run_world_model_comparison_eval.py) has
    no run_contract folder. It records its answer-key hash and its generation
    config's hash in panel_identity, so test_config pins that config in the
    registry and is read only when its hash matches.
    """
    if not path or not Path(path).is_file():
        return None
    report = json.loads(Path(path).read_text())
    contract = Path(path).parent.parent / "run_contract"
    config = contract / "test_config.json"
    evaluator = contract / "evaluator_manifest.json"
    panel = report.get("panel_identity") or {}
    if not config.is_file() and test_config:
        config = Path(test_config)
        if panel.get("generation_config_sha256") not in (None, hashlib.sha256(config.read_bytes()).hexdigest()):
            raise ValueError(f"{test_config} is not the generation config {path} was scored with")
    history = (json.loads(config.read_text()).get("generation", {}).get("history_policy")
               if config.is_file() else report.get("history_policy"))
    answer_key = (json.loads(evaluator.read_text()).get("test", {}).get("answer_key_sha256")
                  if evaluator.is_file() else panel.get("answer_key_sha256"))

    def pair(metrics):
        if f"{ACCURACY}_count" in metrics:
            return [metrics[f"{ACCURACY}_count"], metrics[f"{ACCURACY}_total"]]
        if f"{S2_ACCURACY}_count" in metrics:
            return [metrics[f"{S2_ACCURACY}_count"], metrics["row_count"]]
        return None

    gate = report.get("gate", {})
    overall = report["overall"]
    # Rates per question type (S1 source traces, S2 catalog cases) or per
    # question family (S0 reports).
    types = report.get("source_traces") or report.get("cases") or {}
    by_type = bool(types)
    groups = types or report.get("families") or {}
    return {
        "report": path,
        # eval_runs/<run>/<method>/<job>/report/test_metrics.json; a comparison report names its training run.
        "run": report["train_run_id"] if panel and report.get("train_run_id") else Path(path).parts[-5],
        "split": report.get("split", "test"),
        "panel": report["test_panel_id"],
        "profile": gate.get("profile"),
        "passed": gate.get("passed"),
        "history_policy": history or "default",
        "answer_key": answer_key,
        "overall": pair(overall),
        "metrics": rates(overall),
        # The rows each overall rate is over, for its standard error.
        "rows": total(overall),
        "thresholds": thresholds(gate),
        "types": {trace: pair(metrics) for trace, metrics in types.items()},
        "groups": {"by": "question type" if by_type else "question family",
                   "rows": {name: {"rates": rates(metrics), "total": total(metrics)}
                            for name, metrics in groups.items()}},
        # Structured accuracy overall and per type (per family in S0), for the
        # Models tab, which also scores S0 (see structured()).
        "structured": structured(overall),
        "structured_groups": {name: structured(metrics) for name, metrics in groups.items()},
    }


def structured(metrics: dict) -> list[int] | None:
    """[correct, total] structured accuracy of one report section, S0 included.

    S1 and S2 sections name it directly. S0's final_answer_exact compares only
    the parsed structured answer (status, result, continuation decision); the
    free-text explanation is scored separately as final_explanation_exact and
    left out, as the summary is in later stages.
    """
    for name in (ACCURACY, S2_ACCURACY):
        if f"{name}_count" in metrics:
            return [metrics[f"{name}_count"], metrics.get(f"{name}_total") or metrics["row_count"]]
    if "final_answer_exact_count" in metrics and metrics.get("record_count"):
        return [metrics["final_answer_exact_count"], metrics["record_count"]]
    return None


def rates(metrics: dict) -> dict[str, float]:
    """The headline rates a report section has, by metric name."""
    return {name: metrics[f"{name}_rate"] for name in HEADLINE if f"{name}_rate" in metrics}


def total(metrics: dict) -> int | None:
    """How many rows a report section scores."""
    return metrics.get(f"{ACCURACY}_total") or metrics.get("record_count") or metrics.get("row_count")


def thresholds(gate: dict) -> dict[str, float]:
    """The gate's pass mark for each headline rate it sets one for.

    structured_95_v1 states its target per metric under details; the S0 gate
    states minimum_<metric>. Tiered S1 gates set no single structured target,
    and a report-only gate (S2 v1) records its target as null.
    """
    found = {}
    for name in HEADLINE:
        detail = gate.get("details", {}).get(name, {})
        if detail.get("target") is not None:
            found[name] = detail["target"]
        elif gate.get(f"minimum_{name}") is not None:
            found[name] = gate[f"minimum_{name}"]
    return found


def comparability(old: dict | None, new: dict | None) -> list[str]:
    """List why two gate results do not compare directly; empty when they do."""
    if not (old and new):
        return ["a gate report is missing"]
    reasons = []
    if old.get("split", "test") != new.get("split", "test"):
        reasons.append(f"one is scored on the {new.get('split', 'test')} split, not {old.get('split', 'test')}")
    if old["panel"] != new["panel"]:
        reasons.append("the test panels differ")
    if old["profile"] != new["profile"]:
        reasons.append(f"the gate profiles differ ({old['profile']}, {new['profile']})")
    if old["history_policy"] != new["history_policy"]:
        reasons.append(f"the history policies differ ({old['history_policy']}, {new['history_policy']})")
    if old["answer_key"] != new["answer_key"]:
        reasons.append("the answer keys differ")
    if (old["overall"] is None) != (new["overall"] is None):
        reasons.append("only one report has structured accuracy")
    return reasons
