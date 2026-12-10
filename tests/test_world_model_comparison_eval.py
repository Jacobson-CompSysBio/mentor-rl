"""Native adapters retain the canonical tools, target separation, and gates."""

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import world_model_comparison_eval as comparison
from runtime.world_model.contract import load_contract


ROOT = Path(__file__).resolve().parents[1]
SETTINGS = {"max_new_tokens": 4096, "max_total_tokens": 8192,
            "max_tool_call_tokens": 1024, "max_final_prompt_tokens": 8191}


def native(message):
    prefix = "<|content_thinking|>" + message["thinking"] + "<|end_message|><|message_model|>"
    if "tool_call" in message:
        call = message["tool_call"]
        action = call["name"] + "<|content_invoke_tool_json|>" + json.dumps(
            {"name": call["name"], "args": call["arguments"]}, separators=(",", ":"))
    else:
        action = "<|content_text|>" + json.dumps(message["content"], separators=(",", ":"))
    return prefix + action + "<|end_message|><|content_model_end_sampling|>"


class Backend:
    def __init__(self, tokenizer, turns):
        self.tokenizer, self.turns, self.prompts = tokenizer, list(turns), []

    def generate(self, prompt, max_new_tokens):
        self.prompts.append(prompt)
        raw = self.turns.pop(0)
        self.last_generation = {"generated_tokens": comparison.token_count(self.tokenizer, raw)}
        assert self.last_generation["generated_tokens"] <= max_new_tokens
        return raw


@pytest.fixture(scope="module")
def tokenizers():
    from transformers import AutoTokenizer
    return {name: AutoTokenizer.from_pretrained(ROOT / path, local_files_only=True)
            for name, path in (("inkling", "../models/Inkling-BF16"),
                               ("gpt_oss_120b", "../models/gpt-oss-120b-bf16"))}


def _turns(messages, model):
    values = [native(message) for message in messages if message["role"] == "assistant"]
    return values if model == "inkling" else [comparison.canonicalize_native_turn(value, "inkling") for value in values]


def test_native_parser_keeps_argument_order_and_requires_one_reasoned_action():
    from scripts.world_model_s1_eval_common import parse_assistant_turn
    message = {"thinking": "Inspect the visible fields.", "tool_call": {
        "name": "inspect_fixture", "arguments": {"z_field": ["B", "A"], "a_field": 3}}}
    raw = native(message)
    canonical = comparison.canonicalize_native_turn(raw, "inkling")
    parsed, error = parse_assistant_turn(canonical, load_contract())
    assert error is None and parsed["arguments"] == message["tool_call"]["arguments"]
    assert canonical.index("z_field") < canonical.index("a_field")
    malformed = [raw + raw, raw.replace("<|content_model_end_sampling|>", ""),
        raw.replace("Inspect the visible fields.", ""),
        raw.replace("Inspect the visible fields.", "<|channel|>analysis"),
        raw.replace('"name":"inspect_fixture"', '"name":"different"'),
        raw.replace('"a_field":3', '"a_field":3,"a_field":4'),
        raw.replace('"a_field":3', '"a_field":NaN')]
    for value in malformed:
        with pytest.raises(comparison.NativeTurnError):
            comparison.canonicalize_native_turn(value, "inkling")
    assert comparison.canonicalize_native_turn(canonical, "gpt_oss_120b") == canonical


@pytest.mark.parametrize("model", ["inkling", "gpt_oss_120b"])
def test_native_s0_reuses_actual_registry_and_canonical_scorer(tokenizers, model, tmp_path):
    from runtime.world_model.tools import WorldModelToolRuntime
    from scripts.evaluate_world_model_v2_s0 import score_tool_trajectory_record
    manifest = json.loads((ROOT / "data/world_model_v4/eval/s0_validation/manifest.json").read_text())
    details = manifest["behavioral_validation"]
    with (ROOT / details["questions_path"]).open() as stream:
        question = json.loads(next(stream))
    with (ROOT / details["answer_key_path"]).open() as stream:
        answer = json.loads(next(stream))
    assert question["record_id"] == answer["record_id"]
    runtime = WorldModelToolRuntime.from_source_index(ROOT / manifest["identifier_registry"]["path"], contract=load_contract())
    turns = [{"role": "assistant", "thinking": answer["expected_assistant_thinking"],
              "tool_call": answer["expected_tool_call"]},
             {"role": "assistant", "thinking": answer["expected_final_explanation"],
              "content": json.loads(answer["expected_final_answer"])}]
    backend = Backend(tokenizers[model], _turns(turns, model))
    result = comparison.generate_trajectory("s0", question, backend=backend, model_name=model,
        settings=SETTINGS, runtime=runtime)
    score = score_tool_trajectory_record(question, answer, result, runtime=runtime)
    assert score["valid_tool_trajectory"] and score["final_answer_exact"]
    assert result["network_used_false"] is False
    compact = json.dumps(result["tool_payload"], separators=(",", ":"))
    default = json.dumps(result["tool_payload"])
    assert compact in backend.prompts[1] or default in backend.prompts[1]
    assert result["assistant_thinking"] not in backend.prompts[0]
    config = json.loads((ROOT / comparison.EVAL_CONFIGS["s0"]).read_text())
    identity = {"panel_id": details["validation_panel_id"], "evaluation_contract": manifest["evaluation_contract"],
        "evaluator_manifest_sha256": "a" * 64, "source_index_sha256": manifest["identifier_registry"]["sha256"],
        "generation_config_sha256": "b" * 64}
    panel = comparison.EvaluationPanel("s0", "validation", {question["record_id"]: question},
        {question["record_id"]: answer}, identity, SETTINGS, config["gate"], load_contract(), runtime=runtime)
    export = {"stage": "s0", "method_id": f"{model}-s0-full", "run_id": "diagnostic-run",
        "tokenizer_hashes": {"tokenizer.json": "c" * 64}, "model_identity": {"index_sha256": "d" * 64},
        "tiny_model": False, "completed_training": True}
    (tmp_path / "comparison_export.json").write_text(json.dumps(export))
    _, metrics = comparison.score_panel(panel, {question["record_id"]: result}, export_dir=tmp_path, diagnostic=True)
    assert metrics["overall"]["row_count"] == 1
    assert not metrics["gate"]["passed"] and not metrics["gate"]["checks"]["complete_family_coverage"]


@pytest.mark.parametrize("model", ["inkling", "gpt_oss_120b"])
def test_native_s1_reuses_current_turn_state_machine(tokenizers, model):
    from scripts.evaluate_world_model_s1 import score_s1_record
    from scripts.world_model_s1_eval_common import validate_answer_row
    with (ROOT / "data/world_model_v4/eval/s1_v10/validation_questions.jsonl").open() as stream:
        question = next(json.loads(line) for line in stream if '"S1.1.1"' in line)
    with (ROOT / "data/world_model_v4/eval/s1_v10/validation_answer_key.jsonl").open() as stream:
        answer = next(row for row in map(json.loads, stream) if row["record_id"] == question["record_id"])
    answer = validate_answer_row(answer, question, load_contract(), expected_split="validation")
    messages = answer["expected_messages"]
    outputs = [deepcopy(message["content"]) for message in messages if message["role"] == "tool"]
    class Runtime:
        def execute(self, name, arguments, **kwargs):
            return SimpleNamespace(output=outputs.pop(0))
    backend = Backend(tokenizers[model], _turns(messages, model))
    result = comparison.generate_trajectory("s1", question, backend=backend, model_name=model,
        settings=SETTINGS, runtime=Runtime())
    assert result["stop_reason"] == "final", result["trajectory_error"]
    assert result["generated_messages"] == messages
    score = score_s1_record(question, answer, result, contract=load_contract())
    assert score["structured_answer_accuracy"]
    payload = next(message["content"] for message in messages if message["role"] == "tool")
    assert json.dumps(payload, separators=(",", ":")) in backend.prompts[1] or json.dumps(payload) in backend.prompts[1]


@pytest.fixture(scope="module")
def s2_example():
    from scripts.world_model_s0_zero3 import load_matrix
    from scripts.world_model_comparison_data import corpus_context
    from scripts.build_world_model_s2_generation_bundle import _tool_fixture
    matrix, baseline = load_matrix(ROOT / "config/world_model_s2_model_comparison.json")
    with Path(baseline["corpus"]["validation_file"]).open() as stream:
        row = json.loads(next(stream))
    question, answer = comparison.project_s2_validation_row(row, corpus_context(matrix, baseline)["contract_routes"])
    return row, question, answer, _tool_fixture(answer, question)


@pytest.mark.parametrize("model", ["inkling", "gpt_oss_120b"])
def test_native_s2_golden_trajectory_uses_isolated_exact_call_fixtures(tokenizers, model, s2_example):
    from scripts.evaluate_world_model_s2 import score_s2_record
    from runtime.world_model.s2_3_tokens import _model_messages as training_model_messages
    from runtime.world_model_training import V3_HARNESS_HEADER, V3_USER_HEADER
    row, question, answer, fixture = s2_example
    backend = Backend(tokenizers[model], _turns(row["messages"], model))
    result = comparison.generate_trajectory("s2", question, backend=backend, model_name=model,
        settings=SETTINGS, fixture=fixture)
    expected_prompt = comparison.render_native_prompt(training_model_messages(row)[:2], row["tools"],
        tokenizer=tokenizers[model], model_name=model, stage="s2")
    assert backend.prompts[0] == expected_prompt
    harness_user = (f"{V3_HARNESS_HEADER}\n{question['messages'][1]['content']}\n\n"
                    f"{V3_USER_HEADER}\n{question['messages'][2]['content']}")
    assert harness_user in backend.prompts[0]
    for tool in row["tools"]:
        assert tool["function"]["name"] in backend.prompts[0]
        for property_name in tool["function"].get("parameters", {}).get("properties", {}):
            assert property_name in backend.prompts[0]
    assert result["stop_reason"] == "final"
    assert result["generated_messages"] == row["messages"][3:]
    score = score_s2_record({"question_family": question["metadata"]["question_family"]}, answer, result)
    assert score["structured_accuracy"]
    assert row["messages"][-1]["thinking"] not in backend.prompts[0]
    if fixture["steps"]:
        wrong = deepcopy(row["messages"])
        call = next(message["tool_call"] for message in wrong if "tool_call" in message)
        call["arguments"]["unexpected"] = "wrong"
        bad = Backend(tokenizers[model], _turns(wrong, model))
        failed = comparison.generate_trajectory("s2", question, backend=bad, model_name=model,
            settings=SETTINGS, fixture=fixture)
        assert failed["executed_tool_call_count"] == 0
        assert failed["stop_reason"] != "final" and len(bad.prompts) == 1


def test_oversized_native_prompt_is_never_silently_truncated(tokenizers, s2_example):
    _, question, _, fixture = s2_example
    backend = Backend(tokenizers["inkling"], [])
    with pytest.raises(ValueError, match="context budget"):
        comparison.generate_trajectory("s2", question, backend=backend, model_name="inkling",
            settings=dict(SETTINGS, max_total_tokens=1), fixture=fixture)
    assert not backend.prompts


def test_sealed_test_access_requires_gate_before_reading_any_panel(monkeypatch):
    monkeypatch.setattr(comparison, "_read_pinned_json", lambda *args: pytest.fail("Opened panel before gate"))
    with pytest.raises(ValueError, match="Sealed test access"):
        comparison.load_panel({"stage": "s2"}, "s0", "test")


def test_s2_score_wrapper_binds_export_and_blocks_diagnostic_promotion(tmp_path, s2_example):
    row, question, answer, fixture = s2_example
    row_id = question["row_id"]
    identity = {"stage": "s2", "split": "validation", "panel_id": "a" * 64,
        "evaluation_contract": "held_out_s2_structured_rollout_v1", "evaluator_manifest_sha256": "b" * 64,
        "generation_config_sha256": "c" * 64}
    panel = comparison.EvaluationPanel("s2", "validation", {row_id: question}, {row_id: answer}, identity,
        SETTINGS, {"profile": "structured_95_v1", "minimum_structured_accuracy": .95}, load_contract(), {row_id: fixture})
    prediction = {"row_id": row_id, "generated_messages": row["messages"][3:], "generations": [],
        "stop_reason": "final", "trajectory_error": None,
        "tool_call_count": len(fixture["steps"]), "executed_tool_call_count": len(fixture["steps"]),
        "network_used_false": True}
    export = {"stage": "s2", "method_id": "inkling-s2-full", "run_id": "test-run",
        "tokenizer_hashes": {"tokenizer.json": "d" * 64}, "model_identity": {"index_sha256": "e" * 64},
        "tiny_model": False, "completed_training": True}
    (tmp_path / "comparison_export.json").write_text(json.dumps(export))
    report, metrics = comparison.score_panel(panel, {row_id: prediction}, export_dir=tmp_path)
    assert metrics["gate"]["passed"] and metrics["split"] == "validation"
    assert metrics["checkpoint_identity_sha256"] == comparison.file_sha256(tmp_path / "comparison_export.json")
    assert report["metrics"] == metrics
    _, diagnostic = comparison.score_panel(panel, {row_id: prediction}, export_dir=tmp_path, diagnostic=True)
    assert diagnostic["diagnostic"] and not diagnostic["gate"]["passed"]
    assert diagnostic["gate"]["checks"]["promotion_eligible"] is False
    prediction["network_used_false"] = False
    _, offline = comparison.score_panel(panel, {row_id: prediction}, export_dir=tmp_path)
    assert not offline["gate"]["passed"]


def sample_panel():
    """Synthetic family x status strata, including one rare branch."""
    questions, answers = {}, {}
    for family, status, count in (("symbol", "resolved", 600), ("symbol", "not_found", 30),
                                  ("ensembl", "resolved", 360), ("ambiguous", "ambiguous", 9), ("ambiguous", "rare", 1)):
        for index in range(count):
            key = f"{family}-{status}-{index:04d}"
            questions[key] = {"record_id": key, "metadata": {"question_family": family}}
            answers[key] = {"record_id": key, "expected_status": status}
    return questions, answers


def test_stratified_test_sample_is_proportional_reproducible_and_covers_every_stratum():
    questions, answers = sample_panel()
    chosen, chosen_answers, identity = comparison.stratified_sample(questions, answers, rows=100, seed=7)
    assert len(chosen) == 100 and set(chosen) == set(chosen_answers)
    counts = {(row["family"], row["expected_status"]): row["sample"] for row in identity["strata"]}
    assert counts == {("ambiguous", "ambiguous"): 1, ("ambiguous", "rare"): 1, ("ensembl", "resolved"): 36,
                      ("symbol", "not_found"): 3, ("symbol", "resolved"): 59}
    assert list(chosen) == [key for key in questions if key in chosen]  # panel order is kept
    again = comparison.stratified_sample(questions, answers, rows=100, seed=7)
    assert again[2] == identity and list(again[0]) == list(chosen)
    assert comparison.stratified_sample(questions, answers, rows=100, seed=8)[2]["selected_ids_sha256"] != identity["selected_ids_sha256"]
    with pytest.raises(ValueError, match="one row per stratum"):
        comparison.stratified_sample(questions, answers, rows=4, seed=7)


def test_validation_panels_cannot_be_sampled():
    with pytest.raises(ValueError, match="Only sealed test panels"):
        comparison.load_panel({"stage": "s0"}, "s0", "validation", sample={"rows": 10, "seed": 0})
