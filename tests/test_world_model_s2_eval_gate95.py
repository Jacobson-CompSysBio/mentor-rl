"""Exercise the user-requested S2 gate without accessing evaluator answers."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from scripts import evaluate_world_model_s2 as scorer
from scripts import validate_world_model_s2_eval_contract_v2_nl_retry1_gate95 as contract


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/world_model_s2_120b_test_v2_nl_retry1_gate95_512n.json"
SLURM = ROOT / "world_model_s2_v2_nl_retry1_gate95_eval.slurm"
PROFILE = "structured_95_v1"
GATE = {"profile": PROFILE, "minimum_structured_accuracy": .95,
        "require_complete_coverage": True, "require_network_used_false": True}


@pytest.mark.parametrize("correct,total,expected", [
    (9499, 10000, False), (9500, 10000, True), (9501, 10000, True),
    (23955, 25216, False), (23956, 25216, True),
])
def test_unchanged_scorer_applies_inclusive_95_percent_boundary(monkeypatch, correct, total, expected):
    """Run real counting/report/gate code with synthetic per-record outcomes."""
    questions = {}
    for index in range(total):
        score = dict.fromkeys(scorer.SCORE_FIELDS, index < correct)
        score.update(row_id=str(index), question_family="S2.1", catalog_case_id="S2.1.1")
        questions[str(index)] = score
    monkeypatch.setattr(scorer, "score_s2_record", lambda question, answer, prediction: question)
    generation = dict.fromkeys(scorer.PUBLICATION_IDENTITY_KEYS, "a" * 64)
    generation.update(train_run_id="synthetic-run", method_id="synthetic-method",
        test_panel_id="b" * 64, manifest_sha256="c" * 64,
        generation_config_sha256="d" * 64, predictions_sha256="e" * 64,
        tool_fixtures_sha256="f" * 64)
    report, metrics = scorer.build_s2_report(evaluator_manifest_sha256="0" * 64,
        generation=generation, questions=questions, answers=questions,
        predictions=questions, gate_profile=PROFILE, minimum_structured_accuracy=.95)
    assert len(report["records"]) == total
    assert metrics["overall"]["structured_accuracy_count"] == correct
    assert metrics["overall"]["structured_accuracy_rate"] == correct / total
    assert metrics["gate"] == {"profile": PROFILE, "mode": "gate",
                               "minimum_structured_accuracy": .95, "passed": expected}
    # A measured failure is an honest complete result, not a malformed report.
    assert contract.validate_completed_metrics(metrics, total) == (correct / total, expected)


def test_gate_configuration_is_explicit_and_retains_coverage_requirements():
    config = json.loads(CONFIG.read_text())
    assert config["gate"] == GATE
    assert contract._validate_gate(config["gate"]) is None
    frozen = contract._validate_frozen_comparison(ROOT, config)
    assert frozen["gate"]["profile"] == "report_only_v1"
    for section in ("test_panel", "generation", "tracking", "model", "evaluation_contract"):
        assert config[section] == frozen[section]
    previous = json.loads((ROOT / "config/world_model_s2_120b_test_v2_nl_retry1_512n.json").read_text())
    assert config["training"] == previous["training"]


@pytest.mark.parametrize("field,value", [
    ("profile", "report_only_v1"),
    ("minimum_structured_accuracy", None),
    ("minimum_structured_accuracy", .93),
    ("minimum_structured_accuracy", .9499),
    ("minimum_structured_accuracy", .9501),
    ("require_complete_coverage", False),
    ("require_network_used_false", False),
])
def test_gate_contract_rejects_changed_or_weakened_policy(field, value):
    gate = deepcopy(GATE)
    gate[field] = value
    with pytest.raises(contract.S2EvaluationContractError):
        contract._validate_gate(gate)


@pytest.mark.parametrize("section,key,value", [
    ("test_panel", "answer_key_sha256", "0" * 64),
    ("corpus", "test_panel_id", "0" * 64),
    ("generation", "seed", 123),
    ("generation", "max_new_tokens", 1),
    ("tracking", "publish_after_complete_scoring", False),
    ("gate", "minimum_structured_accuracy", .93),
])
def test_threshold_change_does_not_allow_other_frozen_settings_to_change(section, key, value):
    config = json.loads(CONFIG.read_text())
    config[section][key] = value
    with pytest.raises(contract.S2EvaluationContractError):
        contract._validate_frozen_comparison(ROOT, config)


def complete_metrics(rate=.95):
    return {"complete_coverage": True,
            "overall": {"row_count": 10000, "structured_accuracy_rate": rate,
                        "structured_accuracy_count": round(rate * 10000)},
            "gate": {"profile": PROFILE, "mode": "gate",
                     "minimum_structured_accuracy": .95, "passed": rate >= .95}}


def test_complete_report_at_threshold_is_valid():
    assert contract.validate_completed_metrics(complete_metrics(), 10000) == (.95, True)


@pytest.mark.parametrize("fault", ["coverage", "rows", "profile", "mode", "threshold",
    "missing_threshold", "diagnostic_result", "wrong_pass", "wrong_count", "nan", "rate_over_one"])
def test_completed_report_rejects_missing_or_inconsistent_gate_evidence(fault):
    metrics = complete_metrics()
    if fault == "coverage":
        metrics["complete_coverage"] = False
    elif fault == "rows":
        metrics["overall"]["row_count"] -= 1
    elif fault == "profile":
        metrics["gate"]["profile"] = "report_only_v1"
    elif fault == "mode":
        metrics["gate"]["mode"] = "diagnostic"
    elif fault == "threshold":
        metrics["gate"]["minimum_structured_accuracy"] = .93
    elif fault == "missing_threshold":
        metrics["gate"].pop("minimum_structured_accuracy")
    elif fault == "diagnostic_result":
        metrics["gate"]["passed"] = None
    elif fault == "wrong_pass":
        metrics["gate"]["passed"] = False
    elif fault == "wrong_count":
        metrics["overall"]["structured_accuracy_count"] -= 1
    elif fault == "nan":
        metrics["overall"]["structured_accuracy_rate"] = float("nan")
    else:
        metrics["overall"]["structured_accuracy_rate"] = 1.01
    with pytest.raises(contract.S2EvaluationContractError):
        contract.validate_completed_metrics(metrics, 10000)


@pytest.mark.parametrize("rate,status", [(.9499, 1), (.95, 0), (.9501, 0)])
def test_real_launcher_scores_and_publishes_before_propagating_gate_result(tmp_path, rate, status):
    """Run the real shell function with synthetic completed generation outputs.

    GPU generation and publication are stubbed; CLI routing, completion
    validation, report retention and the shell exit result execute for real.
    """
    source = SLURM.read_text()
    function = "run_full_evaluation() {" + source.split("run_full_evaluation() {", 1)[1].split("\n}\n", 1)[0] + "\n}\n"
    env = dict(os.environ)
    env.update({key: "synthetic" for key in re.findall(r"\$\{([A-Z_0-9]+)", function)})
    for variable, directory in (("GENERATION_BUNDLE_DIR", "bundle"),
                                ("GENERATION_SHARDS_DIR", "shards"),
                                ("GENERATION_OUTPUT_DIR", "generation"),
                                ("REPORT_OUTPUT_DIR", "report")):
        path = tmp_path / directory
        path.mkdir()
        env[variable] = str(path)
    for variable, filenames in (("GENERATION_BUNDLE_DIR", ["manifest.json", "questions.jsonl", "tool_fixtures.jsonl"]),
                                ("GENERATION_OUTPUT_DIR", ["generation_plan.json", "predictions.jsonl", "generation_manifest.json"]),
                                ("REPORT_OUTPUT_DIR", ["report.json"])):
        for filename in filenames:
            (Path(env[variable]) / filename).write_text("synthetic completed output\n")
    metrics_path = Path(env["REPORT_OUTPUT_DIR"]) / "metrics.json"
    metrics_path.write_text(json.dumps(complete_metrics(rate)))
    binaries = tmp_path / "bin"
    binaries.mkdir()
    python = binaries / "python"
    python.write_text(f"#!{sys.executable}\n" +
        "import json,os,pathlib,sys\n"
        "if sys.argv[1]=='-':os.execv(sys.executable,[sys.executable,*sys.argv[1:]])\n"
        "if sys.argv[1].endswith('evaluate_world_model_s2.py'):\n"
        " args=sys.argv[2:]\n"
        " assert args[args.index('--gate-profile')+1]=='structured_95_v1'\n"
        " assert args[args.index('--minimum-structured-accuracy')+1]=='0.95'\n"
        " assert '--publish-wandb' in args\n"
        " (pathlib.Path(os.environ['REPORT_OUTPUT_DIR'])/'wandb_receipt.json').write_text('synthetic publication')\n")
    python.chmod(0o755)
    env.update(PATH=f"{binaries}:{os.environ['PATH']}", PYTHONPATH=str(ROOT),
        S2_GATE_PROFILE=PROFILE, S2_MINIMUM_STRUCTURED_ACCURACY="0.95",
        S2_TEST_ROWS="10000", PUBLISH_WANDB="1", OUTPUT_DIR=str(tmp_path))
    script = "set -euo pipefail\nsrun() { return 0; }\nrepair_failed_shards() { return 0; }\ndie() { exit 2; }\n" + function + "\nrun_full_evaluation\n"
    result = subprocess.run(["bash", "-c", script], cwd=ROOT, env=env, text=True, capture_output=True)
    assert result.returncode == status, result.stderr
    assert f"S2 95% gate: {'passed' if status == 0 else 'failed'}" in result.stdout
    assert json.loads(metrics_path.read_text())["gate"]["passed"] is (status == 0)
    assert (Path(env["REPORT_OUTPUT_DIR"]) / "wandb_receipt.json").is_file()


def test_queued_evaluation_rejects_config_change_before_opening_contract(tmp_path):
    config = tmp_path / "eval.json"
    original = b'{"minimum_structured_accuracy":0.95}\n'
    config.write_bytes(b'{"minimum_structured_accuracy":0.93}\n')
    env = dict(os.environ, RUN_CONFIG=str(config),
        EXPECTED_EVAL_CONFIG_SHA256=hashlib.sha256(original).hexdigest(),
        EXPECTED_RUN_CONFIG_SHA256="1" * 64,
        S2_TRAIN_JOB_ID="123", S2_PYTHON="/nonexistent-python")
    result = subprocess.run(["bash", str(SLURM)], cwd=ROOT, env=env,
                            text=True, capture_output=True)
    assert result.returncode == 2
    assert "evaluation config changed after submission" in result.stderr
