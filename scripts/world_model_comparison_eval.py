"""Native GPT-OSS/Inkling generation with the existing S0/S1/S2 scorers.

Only the coordinator calls these functions. Its backend broadcasts generation
requests to distributed model workers; private targets never enter a prompt.
Canonical trajectories, local tool execution, and gate thresholds are reused.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping

from scripts.world_model_s0_comparison import ReasoningTokenizer, file_sha256

ROOT = Path(__file__).resolve().parent.parent
EVAL_CONFIGS = {
    "s0": "config/world_model_s0_120b_test_v4_final_512n.json",
    "s1": "config/world_model_s1_120b_32n_test_v10_structured95_512n.json",
    "s2": "config/world_model_s2_120b_test_v3_512n.json",
}
_SPECIAL = re.compile(r"<\|[^>]+?\|>")
_INKLING_TURN = re.compile(
    r"\s*(?:<\|message_model\|>)?<\|content_thinking\|>(.*?)<\|end_message\|>"
    r"<\|message_model\|>(.*?)<\|end_message\|><\|content_model_end_sampling\|>\s*", re.DOTALL,
)


class NativeTurnError(ValueError):
    """A model emitted an invalid native assistant turn; score it as a failure."""


def stable_sha256(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise NativeTurnError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise NativeTurnError(f"nonfinite JSON constant: {value}")


def canonicalize_native_turn(raw: str, model_name: str) -> str:
    """Translate native syntax, preserving reasoning and exact answer values.

    This accepts exactly one thought and one tool/final action. It never repairs
    missing reasoning, multiple calls, conflicting tool names, or invalid JSON.
    GPT-OSS already uses the canonical evaluator syntax and passes unchanged.
    """
    if not isinstance(raw, str):
        raise NativeTurnError("generation is not text")
    if model_name == "gpt_oss_120b":
        return raw
    if model_name != "inkling":
        raise ValueError(f"Unknown comparison model: {model_name}")
    match = _INKLING_TURN.fullmatch(raw)
    if match is None:
        raise NativeTurnError("inkling_assistant_turn_format")
    thought, action = match.groups()
    if not thought.strip() or _SPECIAL.search(thought):
        raise NativeTurnError("inkling_reasoning_is_empty_or_contains_control_tokens")
    prefix = f"<|channel|>analysis<|message|>{thought}<|end|><|start|>assistant"
    if action.startswith("<|content_text|>"):
        answer = action[len("<|content_text|>"):]
        if not answer.strip() or _SPECIAL.search(answer):
            raise NativeTurnError("inkling_final_is_empty_or_contains_control_tokens")
        # Preserve final JSON text; the unchanged canonical scorer validates it.
        return prefix + "<|channel|>final<|message|>" + answer + "<|return|>"
    call = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)<\|content_invoke_tool_json\|>(.*)", action, re.DOTALL)
    if call is None or _SPECIAL.search(call.group(2)):
        raise NativeTurnError("inkling_tool_call_format")
    try:
        payload = json.loads(call.group(2), object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (json.JSONDecodeError, NativeTurnError) as error:
        raise NativeTurnError(f"inkling_tool_json:{error}") from error
    if (not isinstance(payload, dict) or set(payload) != {"name", "args"}
            or payload["name"] != call.group(1) or not isinstance(payload["args"], dict)):
        raise NativeTurnError("inkling_tool_name_or_arguments_mismatch")
    arguments = json.dumps(payload["args"], ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return prefix + f" to=functions.{payload['name']}<|channel|>commentary json<|message|>" + arguments + "<|call|>"


def render_native_prompt(messages, tools, *, tokenizer, model_name, stage, reasoning_effort="low"):
    from runtime.world_model_training import renderable_v3_tools
    from runtime.world_model.s2_3_tokens import verification_clock
    field = "thinking" if model_name == "gpt_oss_120b" else "reasoning_content"
    adapted = ReasoningTokenizer(tokenizer, field)
    prompt = adapted.apply_chat_template(
        messages, tools=tools if stage in {"s2", "s3", "s4"} else renderable_v3_tools(tools),
        tokenize=False, add_generation_prompt=True, enable_thinking=True,
        reasoning_effort=reasoning_effort, strftime_now=verification_clock,
    )
    boundary = "<|start|>assistant" if model_name == "gpt_oss_120b" else "<|message_model|>"
    if not isinstance(prompt, str) or not prompt.endswith(boundary):
        raise ValueError("Native evaluation prompt lacks its assistant boundary")
    return prompt


def token_count(tokenizer, text):
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if not isinstance(ids, list) or (ids and isinstance(ids[0], list)):
        raise ValueError("Expected a single unpadded native prompt")
    return len(ids)


def _generate_turn(messages, tools, *, backend, model_name, stage, settings, continuation, tool_only=False):
    from scripts.run_world_model_s1_exact_generation import clean_decoded_generation
    prompt = render_native_prompt(messages, tools, tokenizer=backend.tokenizer,
        model_name=model_name, stage=stage, reasoning_effort=settings.get("reasoning_effort", "low"))
    prompt_tokens = token_count(backend.tokenizer, prompt)
    if continuation and prompt_tokens > settings["max_final_prompt_tokens"]:
        return {"error": "max_final_prompt_tokens_exceeded", "prompt_tokens": prompt_tokens}
    remaining = settings["max_total_tokens"] - prompt_tokens
    if remaining <= 0:
        if not continuation:
            raise ValueError("Initial native prompt leaves no generation context budget")
        return {"error": "max_total_tokens_exceeded", "prompt_tokens": prompt_tokens}
    limit = min(settings["max_tool_call_tokens"] if tool_only else settings["max_new_tokens"], remaining)
    raw = backend.generate(prompt, limit)
    native = dict(getattr(backend, "last_generation", {}) or {})
    generated = native.get("generated_tokens", token_count(backend.tokenizer, raw))
    if model_name == "inkling":
        action = raw.removesuffix("<|content_model_end_sampling|>").removesuffix("<|end_message|>")
    else:
        action, _ = clean_decoded_generation(raw, eos_token=getattr(backend.tokenizer, "eos_token", None),
                                             pad_token=getattr(backend.tokenizer, "pad_token", None))
    result = {"native_raw_generation": raw, "prompt_tokens": prompt_tokens,
              "generated_tokens": generated, "action_tokens": token_count(backend.tokenizer, action)}
    try:
        result["raw_generation"] = canonicalize_native_turn(raw, model_name)
    except NativeTurnError as error:
        result.update(error=str(error), raw_generation="")
    return result


def generate_trajectory(stage, question, *, backend, model_name, settings,
                        contract=None, runtime=None, fixture=None,
                        expected_split="validation", network_guarded=False):
    """Generate one answer-free trajectory on the coordinator using an RPC backend."""
    from runtime.world_model.contract import load_contract
    from scripts import run_world_model_s1_exact_generation as s1
    from scripts import run_world_model_s2_exact_generation as s2
    if network_guarded and not s1._NETWORK_GUARD_INSTALLED:
        raise ValueError("Install the existing offline network guard before claiming offline evaluation")
    contract = contract or load_contract()
    if stage == "s0":
        return _generate_s0(question, backend=backend, model_name=model_name, settings=settings,
                            runtime=runtime, network_guarded=network_guarded)
    if stage == "s1":
        from scripts.world_model_s1_eval_common import validate_question
        state = s1._new_state(validate_question(question, contract, expected_split=expected_split),
                              history_policy=settings.get("history_policy", "retain_current_turn"))
        turns = s1.maximum_tool_calls(question["record_id"]) + 1
        advance, finish = s1.advance_trajectory, s1.prediction_from_state
    elif stage in {"s2", "s3", "s4"}:
        if fixture is None or fixture.get("row_id") != question["row_id"]:
            raise ValueError("Structured generation requires this question's isolated tool fixture")
        state = s2._new_state(question, s2._validate_fixture(fixture))
        turns = len(fixture["steps"]) + 1
        advance, finish = s2.advance_trajectory, s2.prediction_from_state
    else:
        raise ValueError(f"Unknown evaluation stage: {stage}")
    for _ in range(turns):
        result = _generate_turn(state.prompt_messages, question["tools"], backend=backend,
            model_name=model_name, stage=stage, settings=settings, continuation=state.executed_tool_calls > 0)
        if "error" in result:
            state.stop_reason = "prompt_limit" if "prompt_tokens" in result and "native_raw_generation" not in result else "parse_error"
            state.trajectory_error = result["error"]
            state.generations.append(dict(result, turn_index=len(state.generations)))
            break
        kwargs = {"contract": contract, "max_tool_call_tokens": settings["max_tool_call_tokens"]}
        if stage == "s1":
            kwargs["runtime"] = runtime
        advance(state, result, **kwargs)
        state.generations[-1]["native_raw_generation"] = result["native_raw_generation"]
        if not state.active:
            break
    if state.active:
        state.stop_reason, state.trajectory_error = "generation_limit", "terminal_answer_not_generated"
    return finish(state, network_guarded=network_guarded)


def _generate_s0(question, *, backend, model_name, settings, runtime, network_guarded):
    from runtime.world_model.tools import ToolCallError
    from scripts.evaluate_world_model_v2_s0 import parse_shared_final_action, parse_tool_trajectory_call
    from scripts.run_world_model_s1_exact_generation import clean_decoded_generation
    messages = [{"role": "system", "content": question["system"]},
                {"role": "user", "content": question["question"]}]
    result = _generate_turn(messages, question["tools"], backend=backend, model_name=model_name,
                            stage="s0", settings=settings, continuation=False, tool_only=True)
    encoded, disallowed = clean_decoded_generation(result.get("raw_generation", ""))
    call, thought, error, direct = parse_tool_trajectory_call(encoded)
    prediction = {
        "record_id": question["record_id"], "encoded_prediction": encoded,
        "raw_generation": result.get("native_raw_generation", ""),
        "assistant_thinking": thought, "trajectory_parse_error": result.get("error", error),
        "prompt_tokens": result["prompt_tokens"], "generated_tokens": result.get("generated_tokens"),
        "disallowed_special_tokens": disallowed, "tool_payload": None, "tool_error": None,
        "network_used_false": network_guarded, "encoded_final_answer": None, "raw_final_generation": None,
        "assistant_final": None, "assistant_final_explanation": None, "final_generation_error": None,
        "final_prompt_tokens": None, "final_generated_tokens": None, "final_disallowed_special_tokens": [],
    }
    if result.get("error") or call is None or error or direct or disallowed:
        return prediction
    try:
        payload = dict(runtime.execute(call["name"], call["arguments"]).output)
    except ToolCallError as tool_error:
        prediction["tool_error"] = str(tool_error)
        return prediction
    prediction["tool_payload"] = payload
    messages.extend([{"role": "assistant", "thinking": thought,
        "tool_calls": [{"type": "function", "function": call}]},
        {"role": "tool", "name": call["name"], "content": payload}])
    final = _generate_turn(messages, question["tools"], backend=backend, model_name=model_name,
                           stage="s0", settings=settings, continuation=True)
    prediction.update(final_prompt_tokens=final["prompt_tokens"],
                      final_generated_tokens=final.get("generated_tokens"),
                      raw_final_generation=final.get("native_raw_generation"))
    if final.get("error"):
        prediction["final_generation_error"] = final["error"]
        return prediction
    encoded, disallowed = clean_decoded_generation(final["raw_generation"])
    explanation, answer, error = parse_shared_final_action(encoded)
    prediction.update(encoded_final_answer=encoded, assistant_final=answer,
                      assistant_final_explanation=explanation, final_generation_error=error,
                      final_disallowed_special_tokens=disallowed)
    return prediction


@dataclass
class EvaluationPanel:
    stage: str
    split: str
    questions: dict
    answers: dict
    identity: dict
    settings: dict
    gates: dict
    contract: dict
    fixtures: dict = field(default_factory=dict)
    runtime: Any = None

    @property
    def panel_id(self):
        return self.identity["panel_id"]

    @property
    def evaluator_manifest_sha256(self):
        return self.identity["evaluator_manifest_sha256"]


def _read_pinned_json(path, digest):
    if file_sha256(path) != digest:
        raise ValueError(f"Frozen evaluation file changed: {path}")
    return json.loads(Path(path).read_text())


def _read_pinned_rows(path, digest, id_key):
    # Hash and decode the same byte stream so a changed file cannot be accepted
    # between the identity check and parsing. Preserve the frozen panel order.
    result, observed = {}, hashlib.sha256()
    with Path(path).open("rb") as stream:
        for line in stream:
            observed.update(line)
            if not line.strip():
                continue
            row = json.loads(line)
            row_id = row.get(id_key)
            if not isinstance(row_id, str) or not row_id or row_id in result:
                raise ValueError(f"Missing or duplicated {id_key} in {path}")
            result[row_id] = row
    if observed.hexdigest() != digest:
        raise ValueError(f"Frozen evaluation rows changed: {path}")
    return result


def _paired_rows(panel, *, root=ROOT, id_key="record_id"):
    questions = _read_pinned_rows(root / panel["questions_path"], panel["questions_sha256"], id_key)
    answers = _read_pinned_rows(root / panel["answer_key_path"], panel["answer_key_sha256"], id_key)
    if set(questions) != set(answers) or len(questions) != panel["row_count"]:
        raise ValueError("Frozen evaluation question/answer coverage changed")
    return questions, answers


def project_s2_validation_row(row, contract_routes):
    """Use the canonical S2 adapter, separating the current prompt and target."""
    from runtime.world_model.s2_production_adapter import flatten_row, evaluation_target
    from scripts.build_world_model_s2_eval_bundle import PUBLIC_METADATA_KEYS, TARGET_KEYS
    flat = flatten_row(row, expected_split="validation", contract_routes=contract_routes)
    messages = row["messages"]
    if ([message["role"] for message in messages[:3]] != ["system", "harness", "user"]
            or sum(message["role"] == "user" for message in messages) != 1):
        raise ValueError("S2 validation requires a system/harness/user public prefix")
    target = evaluation_target(row)
    if tuple(target) != TARGET_KEYS:
        raise ValueError("The canonical S2 target contract changed")
    metadata = row["metadata"]
    return ({"row_id": flat["record_id"], "messages": deepcopy(messages[:3]),
             "tools": deepcopy(row["tools"]),
             "metadata": {key: deepcopy(metadata[key]) for key in PUBLIC_METADATA_KEYS}},
            {"row_id": flat["record_id"], "scoring_metadata": {
                "question_family": metadata["question_family"],
                "catalog_case_id": metadata["catalog_case_id"]}, "target": target})


def evaluation_implementation_hashes():
    """Pin prompt construction, tool execution, parsing, and canonical scoring."""
    paths = {Path(__file__), ROOT / "runtime/world_model_training.py"}
    paths.update((ROOT / "runtime/world_model").glob("*.py"))
    paths.update((ROOT / "runtime/world_model/s3").glob("*.py"))
    paths.update((ROOT / "runtime/world_model/s4").glob("*.py"))
    paths.update((ROOT / "runtime/world_model").glob("*.yaml"))
    paths.update(ROOT / "scripts" / name for name in (
        "world_model_s0_comparison.py", "world_model_comparison_data.py", "world_model_s0_zero3.py",
        "world_model_s1_eval_common.py", "run_world_model_s1_exact_generation.py",
        "run_world_model_s2_exact_generation.py", "evaluate_world_model_v2_s0.py",
        "evaluate_world_model_s1.py", "evaluate_world_model_s2.py",
        "build_world_model_s2_eval_bundle.py", "build_world_model_s2_generation_bundle.py"))
    return {str(path.relative_to(ROOT)): file_sha256(path) for path in sorted(paths)}


S1_LATTICE_OVERLAY_SCHEMA = "mentor-rl-world-model-s1-overlay-v11"


def _lattice_s1_contract(contract_pin):
    """Return the pinned overlaid S1 contract and its content-addressed v2 index."""
    from runtime.world_model.s1_overlay import apply_s1_overlay
    from runtime.world_model.source_index import SOURCE_INDEX_PREFIX
    from runtime.world_model.contract import load_contract
    overlay_pin = contract_pin["s1_overlay"]
    overlay_path = ROOT / overlay_pin["path"]
    if file_sha256(overlay_path) != overlay_pin["sha256"]:
        raise ValueError("Frozen S1 overlay changed")
    base_path = ROOT / contract_pin["path"]
    contract, _ = apply_s1_overlay(load_contract(base_path), overlay_path, base_contract_path=base_path)
    index = contract["source_index"]
    path = ROOT / index["output_directory"] / f"{SOURCE_INDEX_PREFIX}{index['content_sha256']}.json.gz"
    if not path.is_file():
        raise ValueError("The pinned S1 source index is missing")
    return contract, path


def generation_config(matrix, stage):
    """Bind a new checkpoint to unchanged generation settings and legacy rows."""
    reference = matrix.get("generation_evaluation_config") if stage == matrix.get("stage") else None
    if reference is None:
        path = ROOT / EVAL_CONFIGS[stage]
        return path, json.loads(path.read_text()), None
    if stage == "s4" and set(reference) == {"path", "sha256"}:
        path = ROOT / reference["path"]
        return path, _read_pinned_json(path, reference["sha256"]), None
    if stage == "s3" and set(reference) == {"path", "sha256"}:
        path = ROOT / reference["path"]
        inherited = _read_pinned_json(path, reference["sha256"])
        return path, inherited | {"evaluation_contract": "held_out_s3_structured_rollout_v1"}, None
    if stage != "s2" or set(reference) != {"path", "sha256"}:
        raise ValueError("Only an explicitly pinned S2 generation configuration is supported")
    path = ROOT / reference["path"]
    config = _read_pinned_json(path, reference["sha256"])
    previous = config["previous_evaluation_config"]
    frozen = _read_pinned_json(ROOT / previous["path"], previous["sha256"])
    if matrix.get("lattice_promotion") is not None:
        binding = matrix["lattice_promotion"]
        if config.get("lattice_promotion") != binding:
            raise ValueError("The generated S2 configuration names a different lattice promotion panel")
        panel_path = ROOT / binding["path"]
        panel = _read_pinned_json(panel_path, binding["sha256"])
        details = panel["test"]
        active = config["test_panel"]
        if (active["evaluator_manifest_sha256"] != binding["sha256"]
                or ROOT / active["evaluator_root"] / active["evaluator_manifest"] != panel_path
                or active["test_panel_id"] != details["test_panel_id"]
                or active["row_count"] != details["row_count"]
                or active["questions_sha256"] != details["questions_sha256"]
                or active["answer_key_sha256"] != details["answer_key_sha256"]
                or config["gate"]["minimum_structured_accuracy"] != panel["scoring"]["minimum_structured_accuracy"]):
            raise ValueError("The lattice promotion panel or threshold changed")
        for field in ("evaluation_contract", "model", "generation", "gate", "tracking"):
            if config.get(field) != frozen.get(field):
                raise ValueError("The lattice promotion recipe changed evaluation " + field)
        return path, config, None
    for field in ("evaluation_contract", "model", "test_panel", "generation", "gate", "tracking"):
        if config.get(field) != frozen.get(field):
            raise ValueError("Frozen generation configuration changed: " + field)
    if config.get("catalog_validation", {}).get("generation_scoring") is not False:
        raise ValueError("Source-catalog validation is restricted to teacher-forced checks")
    for name, digest in config["frozen_evaluator_files"].items():
        if file_sha256(ROOT / name) != digest:
            raise ValueError("Frozen evaluator changed: " + name)
    return path, config, frozen


def legacy_validation_source(config, frozen):
    """Check the exact historical split, without projecting new catalog rows."""
    declared = config["legacy_generation_validation"]
    manifest_pin, data_pin = declared["corpus_manifest"], declared["validation_file"]
    corpus = frozen["corpus"]
    if (manifest_pin["sha256"] != corpus["manifest_sha256"]
            or data_pin["sha256"] != corpus["validation_sha256"]
            or data_pin["row_count"] != corpus["validation_rows"]
            or declared.get("new_catalog_generation_scoring") is not False):
        raise ValueError("Generation validation differs from the frozen legacy population")
    manifest_path = ROOT / manifest_pin["path"]
    expected_root = (ROOT / corpus["root"]).resolve()
    data_path = ROOT / data_pin["path"]
    if manifest_path.resolve() != expected_root / "manifest.json" or data_path.resolve() != expected_root / "validation.jsonl":
        raise ValueError("Legacy generation validation source path changed")
    manifest = _read_pinned_json(manifest_path, manifest_pin["sha256"])
    details = manifest["files"]["validation.jsonl"]
    if details["sha256"] != data_pin["sha256"] or details["row_count"] != data_pin["row_count"]:
        raise ValueError("Legacy generation validation is detached from its manifest")
    return manifest_path, manifest_pin["sha256"], data_path, data_pin, manifest["contract_routes"]


def stratified_sample(questions, answers, *, rows, seed):
    """Choose a proportional stratified sample of a sealed test panel.

    Strata are question family x expected status (resolved, not found,
    ambiguous, ...), so every scored branch keeps its population share and
    the unweighted sample accuracy estimates the full panel's. Allocation is
    proportional by largest remainder with at least one row per stratum.
    Within a stratum, rows are ranked by SHA-256 of the seed and record ID, so
    the sample is reproducible and independent of file order.
    """
    import math
    strata = {}
    for key, question in questions.items():
        family = (question.get("metadata") or {}).get("question_family")
        stratum = (str(family), str(answers[key].get("expected_status")))
        strata.setdefault(stratum, []).append(key)
    total = len(questions)
    if type(rows) is not int or not len(strata) <= rows < total:
        raise ValueError("A test sample needs at least one row per stratum and fewer rows than the panel")
    exact = {stratum: rows * len(keys) / total for stratum, keys in strata.items()}
    allocation = {stratum: max(1, math.floor(value)) for stratum, value in exact.items()}
    by_remainder = sorted(strata, key=lambda stratum: (math.floor(exact[stratum]) - exact[stratum], stratum))
    while sum(allocation.values()) < rows:
        for stratum in by_remainder:
            if sum(allocation.values()) < rows and allocation[stratum] < len(strata[stratum]):
                allocation[stratum] += 1
    while sum(allocation.values()) > rows:
        largest = max(strata, key=lambda stratum: (allocation[stratum], stratum))
        allocation[largest] -= 1
    selected = set()
    for stratum, keys in strata.items():
        ranked = sorted(keys, key=lambda key: hashlib.sha256(f"{seed}:{key}".encode()).hexdigest())
        selected.update(ranked[:allocation[stratum]])
    identity = {"method": "proportional_stratified_family_status_v1", "seed": seed, "rows": rows,
        "population_rows": total, "strata_fields": ["metadata.question_family", "answer.expected_status"],
        "strata": [{"family": family, "expected_status": status, "population": len(strata[(family, status)]),
                    "sample": allocation[(family, status)]} for family, status in sorted(strata)],
        "selected_ids_sha256": stable_sha256(sorted(selected))}
    return ({key: row for key, row in questions.items() if key in selected},
            {key: row for key, row in answers.items() if key in selected}, identity)


def s3_panel_rows(corpus, split, stage="s3"):
    """Load validation traces or the separately published, sealed S3 test panel."""
    from runtime.world_model.s2_production_adapter import evaluation_target
    if stage == "s4":
        from runtime.world_model.s4.training import validate_row
    else:
        from runtime.world_model.s3.training import validate_row
    from scripts.build_world_model_s2_generation_bundle import _tool_fixture, _validate_question
    from scripts.evaluate_world_model_s2 import PUBLIC_METADATA_KEYS

    directory = ROOT / corpus["root"]
    manifest_path, manifest_sha = directory / "manifest.json", corpus["manifest_sha256"]
    manifest = _read_pinned_json(manifest_path, manifest_sha)
    routes = manifest["splits"]["test"]["evaluator"]["contract_routes"]
    if split == "test":
        evaluator = directory / "evaluation" / "evaluator.json"
        manifest_sha = corpus["evaluator_manifest_sha256"]
        details = _read_pinned_json(evaluator, manifest_sha)
        if (details != manifest["splits"]["test"]["evaluator"]
                or (evaluator.parent / "answer_key.jsonl").stat().st_mode & 0o077):
            raise ValueError("The S3 sealed evaluator differs from its release")
        questions = _read_pinned_rows(evaluator.parent / "questions.jsonl", details["questions_sha256"], "row_id")
        answers = _read_pinned_rows(evaluator.parent / "answer_key.jsonl", details["answer_key_sha256"], "row_id")
        if questions.keys() != answers.keys() or len(questions) != details["record_count"]:
            raise ValueError("The S3 sealed panel is incomplete")
        for question in questions.values():
            _validate_question(question, routes)
        if stage == "s4":
            # Scoring strata are private metadata of the already sealed traces.
            trace_pin = manifest["splits"]["test"]
            path = directory / trace_pin["path"]
            if file_sha256(path) != trace_pin["sha256"] or path.stat().st_mode & 0o077:
                raise ValueError("The sealed S4 scoring metadata changed")
            strata = {}
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    strata[row["row_id"]] = row["metadata"]["stratum"]
            if strata.keys() != answers.keys():
                raise ValueError("The sealed S4 stratum coverage changed")
            for key, answer in answers.items():
                answer["scoring_metadata"]["stratum"] = strata[key]
            details = details | {"scoring_strata_sha256": stable_sha256(strata)}
        return evaluator, manifest_sha, details, questions, answers, {
            key: _tool_fixture(answers[key], question) for key, question in questions.items()}

    traces = _read_pinned_rows(directory / corpus["validation_file"], corpus["validation_sha256"], "row_id")
    if len(traces) != corpus["validation_rows"]:
        raise ValueError("The S3 validation panel is incomplete")
    questions, answers = {}, {}
    for key, row in traces.items():
        meta = validate_row(row, expected_split="validation", contract_routes=routes)
        questions[key] = {"row_id": key, "messages": row["messages"][:3], "tools": row["tools"],
                          "metadata": {name: meta[name] for name in sorted(PUBLIC_METADATA_KEYS)}}
        answers[key] = {"row_id": key, "scoring_metadata": {name: meta[name] for name in
                        ("question_family", "catalog_case_id")}, "target": evaluation_target(row)}
        if stage == "s4":
            answers[key]["scoring_metadata"]["stratum"] = meta["stratum"]
    details = {"questions_sha256": stable_sha256(questions), "answer_key_sha256": stable_sha256(answers),
               "row_count": len(questions), "validation_source_sha256": corpus["validation_sha256"]}
    details["validation_panel_id"] = stable_sha256(details)
    return manifest_path, manifest_sha, details, questions, answers, {
        key: _tool_fixture(answers[key], question) for key, question in questions.items()}


def load_panel(matrix, evaluated_stage, split, *, validation_report=None, export_dir=None, sample=None):
    """Load a frozen panel; sealed tests require this export's validation gate.

    ``matrix`` is the checkpoint's current-stage comparison configuration. For
    retention, pass an earlier ``evaluated_stage`` and ``split='test'``. S0/S1
    use their frozen validation panels; S2 uses all corrected v3 validation
    rows, projected by the same adapter that defines the training contract.
    ``sample`` ({"rows", "seed"}) scores a stratified sample of a sealed test
    panel under its own panel ID; validation panels are always complete.
    """
    if sample is not None and split != "test":
        raise ValueError("Only sealed test panels can be sampled")
    from runtime.world_model.contract import load_contract
    from scripts.world_model_s0_zero3 import load_matrix
    from scripts.world_model_comparison_data import resolve_baseline, corpus_context
    stages = ("s0", "s1", "s2", "s3", "s4")
    checkpoint_stage = matrix.get("stage", "s0")
    if evaluated_stage not in stages or split not in {"validation", "test"}:
        raise ValueError("Expected a supported stage and validation/test split")
    if stages.index(evaluated_stage) > stages.index(checkpoint_stage):
        raise ValueError("Cannot evaluate a future curriculum stage")
    if split == "validation" and evaluated_stage != checkpoint_stage:
        raise ValueError("Promotion validation must evaluate the checkpoint's current stage")
    if split == "test":
        if export_dir is None or validation_report is None:
            raise ValueError("Sealed test access requires export-bound passing validation")
        from scripts.world_model_comparison_handoff import _validate_gate
        export_path = Path(export_dir) / "comparison_export.json"
        export = json.loads(export_path.read_text())
        if export.get("stage") != checkpoint_stage or export.get("tiny_model") is True:
            raise ValueError("Sealed tests require a real export of the current stage")
        _validate_gate(Path(validation_report), export, file_sha256(export_path))
    # All test file access is below the successful gate check above.
    evaluation_matrix = matrix
    if evaluated_stage == checkpoint_stage:
        baseline = resolve_baseline(matrix, _read_pinned_json(
            ROOT / matrix["baseline_config"], matrix["baseline_config_sha256"]))
        stage_matrix = matrix
    elif checkpoint_stage in {"s3", "s4"} and evaluated_stage in {"s2", "s3"}:
        stage_matrix = matrix
        while stage_matrix["stage"] != evaluated_stage:
            pin = stage_matrix["qualified_parent_recipe"]
            stage_matrix, baseline = load_matrix(ROOT / pin["path"], pin["sha256"])
        evaluation_matrix = stage_matrix
    else:
        stage_matrix, baseline = load_matrix(ROOT / f"config/world_model_{evaluated_stage}_model_comparison.json")
    config_path, config, frozen = generation_config(evaluation_matrix, evaluated_stage)
    contract, fixtures, runtime = load_contract(), {}, None
    source_index_sha256 = None
    if evaluated_stage in {"s3", "s4"}:
        manifest_path, manifest_sha, details, questions, answers, fixtures = s3_panel_rows(baseline["corpus"], split, evaluated_stage)
        manifest = {}
    elif evaluated_stage == "s0":
        if split == "test":
            from scripts.evaluate_world_model_v2_s0 import _load_tool_panel
            pin = config["test_panel"]
            manifest_path = ROOT / pin["evaluator_root"] / pin["evaluator_manifest"]
            manifest_sha = pin["evaluator_manifest_sha256"]
            manifest, questions, answers, runtime = _load_tool_panel(manifest_path, manifest_sha)
            details = manifest["test"]
        else:
            from runtime.world_model.tools import WorldModelToolRuntime
            pin = baseline["corpus"]
            manifest_path, manifest_sha = ROOT / pin["evaluator_manifest"], pin["evaluator_manifest_sha256"]
            manifest = _read_pinned_json(manifest_path, manifest_sha)
            if manifest.get("evaluation_contract") != "held_out_multiplex_sft_v4":
                raise ValueError("S0 validation evaluator contract changed")
            details = manifest["behavioral_validation"]
            questions, answers = _paired_rows(details)
            runtime = WorldModelToolRuntime.from_source_index(
                ROOT / manifest["identifier_registry"]["path"], contract=contract)
        source_index_sha256 = manifest["identifier_registry"]["sha256"]
    elif evaluated_stage == "s1":
        from scripts.world_model_s1_eval_common import validate_question, validate_answer_row
        from scripts.run_world_model_s1_exact_generation import DeterministicEvidenceRuntime, validate_evidence_namespace
        pin = baseline["corpus"]
        manifest_path, manifest_sha = ROOT / pin["evaluator_manifest"], pin["evaluator_manifest_sha256"]
        manifest = _read_pinned_json(manifest_path, manifest_sha)
        contract_pin = manifest["contract"]
        if file_sha256(ROOT / contract_pin["path"]) != contract_pin["sha256"]:
            raise ValueError("Frozen S1 runtime contract changed")
        contract = load_contract(ROOT / contract_pin["path"])
        source = config["source_index"]
        source_path, source_index_sha256, runtime_split = ROOT / source["path"], source["sha256"], None
        if (contract_pin.get("s1_overlay") or {}).get("schema_version") == S1_LATTICE_OVERLAY_SCHEMA:
            # S1 v11+ rows use the overlaid contract (context IDs, lattice
            # multiplex IDs) and the panel split's view of the v2 source index.
            contract, source_path = _lattice_s1_contract(contract_pin)
            source_index_sha256, runtime_split = file_sha256(source_path), split
        details = manifest[split]
        questions, raw_answers = _paired_rows(details)
        questions = {key: validate_question(row, contract, expected_split=split) for key, row in questions.items()}
        answers = {key: validate_answer_row(raw_answers[key], row, contract, expected_split=split)
                   for key, row in questions.items()}
        counts = Counter(row["metadata"]["question_family"] for row in questions.values())
        if dict(counts) != details["family_counts"]:
            raise ValueError("Frozen S1 family coverage changed")
        validate_evidence_namespace(list(questions.values()))
        runtime = DeterministicEvidenceRuntime.from_source_index(source_path, contract=contract,
            record_indexes={key: index for index, key in enumerate(questions)}, split=runtime_split)
    else:
        from scripts.build_world_model_s2_generation_bundle import _tool_fixture
        if split == "test":
            from scripts.evaluate_world_model_s2 import load_evaluator_panel
            from scripts.build_world_model_s2_generation_bundle import _validate_question
            pin = config["test_panel"]
            manifest_path = ROOT / pin["evaluator_root"] / pin["evaluator_manifest"]
            manifest_sha = pin["evaluator_manifest_sha256"]
            manifest, _, answers = load_evaluator_panel(manifest_path, manifest_sha)
            details = manifest["test"]
            questions = _read_pinned_rows(manifest_path.parent / details["questions_path"], details["questions_sha256"], "row_id")
            questions = {key: _validate_question(row, manifest["contract_routes"]) for key, row in questions.items()}
        else:
            if frozen is not None:
                manifest_path, manifest_sha, validation_path, data_pin, routes = legacy_validation_source(config, frozen)
                manifest = _read_pinned_json(manifest_path, manifest_sha)
                pin = {"validation_sha256": data_pin["sha256"], "validation_rows": data_pin["row_count"]}
            else:
                pin = baseline["corpus"]
                if stage_matrix.get("lattice_promotion") is not None:
                    manifest_path, manifest_sha = ROOT / pin["root"] / "manifest.json", pin["manifest_sha256"]
                    validation_path = manifest_path.parent / pin["validation_file"]
                else:
                    manifest_path, manifest_sha = ROOT / pin["validation_manifest"], pin["validation_manifest_sha256"]
                    validation_path = ROOT / pin["validation_file"]
                manifest = _read_pinned_json(manifest_path, manifest_sha)
                routes = corpus_context(stage_matrix, baseline)["contract_routes"]
            # Stream projection: do not retain all complete training-style traces.
            questions, answers, digest = {}, {}, hashlib.sha256()
            with validation_path.open("rb") as stream:
                for line in stream:
                    digest.update(line)
                    if not line.strip():
                        continue
                    question, answer = project_s2_validation_row(json.loads(line), routes)
                    key = question["row_id"]
                    if key in questions:
                        raise ValueError("Duplicate S2 validation row")
                    questions[key], answers[key] = question, answer
            if digest.hexdigest() != pin["validation_sha256"] or len(questions) != pin["validation_rows"]:
                raise ValueError("Corrected S2 validation identity or coverage changed")
            details = {"questions_sha256": stable_sha256(questions), "answer_key_sha256": stable_sha256(answers),
                       "row_count": len(questions), "validation_source_sha256": pin["validation_sha256"]}
            details["validation_panel_id"] = stable_sha256(details)
        fixtures = {key: _tool_fixture(answers[key], row) for key, row in questions.items()}
    panel_id = details.get(f"{split}_panel_id", details["questions_sha256"])
    sample_identity = None
    if sample is not None:
        if set(sample) != {"rows", "seed"}:
            raise ValueError("A test sample is declared by its row count and seed")
        questions, answers, sample_identity = stratified_sample(questions, answers, **sample)
        fixtures = {key: value for key, value in fixtures.items() if key in questions}
        sample_identity["full_panel_id"] = panel_id
        panel_id = stable_sha256({"full_panel_id": panel_id, "sample": sample_identity})
    identity = {"schema_version": "mentor-rl-comparison-evaluation-panel-v1",
        "stage": evaluated_stage, "split": split, "panel_id": panel_id,
        "row_count": len(questions), "evaluation_contract": manifest.get("evaluation_contract", config["evaluation_contract"]),
        "evaluator_manifest": str(manifest_path), "evaluator_manifest_sha256": manifest_sha,
        "questions_sha256": details["questions_sha256"], "answer_key_sha256": details["answer_key_sha256"],
        "source_index_sha256": source_index_sha256,
        "generation_config_sha256": file_sha256(config_path),
        "adapter_sha256": file_sha256(Path(__file__)),
        "implementation_sha256": evaluation_implementation_hashes()}
    if "scoring_strata_sha256" in details:
        identity["scoring_strata_sha256"] = details["scoring_strata_sha256"]
    if "validation_source_sha256" in details:
        identity["validation_source_sha256"] = details["validation_source_sha256"]
    if sample_identity is not None:
        identity["sample"] = sample_identity
    return EvaluationPanel(evaluated_stage, split, questions, answers, identity,
        dict(config["generation"]), dict(config["gate"]), contract, fixtures, runtime)


def _export_identity(export_dir):
    """Read the small receipt; inference/launch validates the large weight hashes."""
    path = Path(export_dir) / "comparison_export.json"
    export = json.loads(path.read_text())
    completed = export.get("completed_training") is True
    if export.get("training_run_completed") is True:
        from scripts.world_model_comparison_handoff import validate_completed_run_summary
        summary = Path(export_dir) / "completed_run_summary.json"
        if file_sha256(summary) != export.get("training_run_summary_sha256"):
            raise ValueError("Export's completed-run evidence changed")
        validate_completed_run_summary(export, json.loads(summary.read_text()))
        completed = True
    return export, file_sha256(path), completed


def score_panel(panel, predictions, *, export_dir, generation_manifest=None, diagnostic=False):
    """Return ``(private_report, public_metrics)`` with export-bound strict gates.

    ``predictions`` maps frozen record IDs to generate_trajectory results. The
    optional generation_manifest records CLI shard/provenance details; scorer
    identities are derived here and cannot be replaced by caller fields.
    """
    export, export_sha, completed = _export_identity(export_dir)
    if (panel.split == "validation" and panel.stage != export["stage"]
            or ("s0", "s1", "s2", "s3", "s4").index(panel.stage) > ("s0", "s1", "s2", "s3", "s4").index(export["stage"])):
        raise ValueError("Evaluation panel does not match the checkpoint's curriculum stage")
    if not predictions or not set(predictions).issubset(panel.questions):
        raise ValueError("Predictions must cover nonempty known panel rows")
    id_key = "row_id" if panel.stage in {"s2", "s3", "s4"} else "record_id"
    for key, prediction in predictions.items():
        if prediction.get(id_key) != key or type(prediction.get("network_used_false")) is not bool:
            raise ValueError("Prediction identity or offline execution flag is malformed")
        if panel.stage in {"s2", "s3", "s4"}:
            from scripts.run_world_model_s2_exact_generation import _validate_prediction
            _validate_prediction(prediction, require_network_guard=False)
        elif panel.stage == "s1":
            from scripts.evaluate_world_model_s1 import PREDICTION_KEYS
            if (set(prediction) != PREDICTION_KEYS
                    or not isinstance(prediction.get("generated_messages"), list)
                    or not isinstance(prediction.get("generations"), list)):
                raise ValueError("S1 prediction harness shape changed")
    complete = set(predictions) == set(panel.questions)
    if not complete and not diagnostic:
        raise ValueError("A promotion gate requires complete frozen panel coverage")
    diagnostic = bool(diagnostic or export.get("tiny_model") is True or not completed)
    questions = {key: row for key, row in panel.questions.items() if key in predictions}
    tokenizer_sha = stable_sha256(export["tokenizer_hashes"])
    generation = {"test_panel_id": panel.panel_id, "method_id": export["method_id"],
        "train_run_id": export["run_id"], "checkpoint_identity_sha256": export_sha,
        "base_model_identity_sha256": stable_sha256(export["model_identity"]),
        "base_model_artifact_sha256": export["model_identity"]["index_sha256"],
        "tokenizer_manifest_sha256": tokenizer_sha, "tokenizer_artifacts_sha256": tokenizer_sha,
        "source_index_sha256": panel.identity.get("source_index_sha256"),
        "generation_bundle_sha256": stable_sha256(panel.identity),
        "generation_config_sha256": panel.identity["generation_config_sha256"],
        "predictions_sha256": stable_sha256(predictions),
        "tool_fixtures_sha256": stable_sha256(panel.fixtures),
        "execution": dict(generation_manifest or {})}
    generation["manifest_sha256"] = stable_sha256(generation)
    if panel.stage == "s0":
        from scripts.evaluate_world_model_v2_s0 import (score_tool_trajectory_record,
            build_tool_trajectory_report, _tool_trajectory_summary, S0_FAMILIES)
        scores = [score_tool_trajectory_record(row, panel.answers[key], predictions[key], runtime=panel.runtime)
                  for key, row in questions.items()]
        thresholds = {key: value for key, value in panel.gates.items() if key != "require_network_used_false"}
        if diagnostic and {row["family"] for row in scores} != set(S0_FAMILIES):
            # The canonical gate intentionally requires every scoring family. Small
            # diagnostics can summarize observed rows without inventing any
            # missing scores or weakening that production gate.
            metrics = {"schema_version": "mentor-rl-comparison-s0-diagnostic-v1",
                "evaluation_contract": panel.identity["evaluation_contract"],
                "test_panel_id": panel.panel_id, "method_id": export["method_id"],
                "train_run_id": export["run_id"], "checkpoint_identity_sha256": export_sha,
                "evaluator_manifest_sha256": panel.evaluator_manifest_sha256,
                "overall": _tool_trajectory_summary(scores),
                "families": {family: _tool_trajectory_summary([row for row in scores if row["family"] == family])
                             for family in sorted({row["family"] for row in scores})},
                "gate": {"mode": "diagnostic", "checks": {"complete_family_coverage": False}, "passed": False}}
            report = {"schema_version": "mentor-rl-comparison-s0-diagnostic-report-v1", "records": scores}
        else:
            report, metrics = build_tool_trajectory_report(scores,
                evaluation_contract=panel.identity["evaluation_contract"], generation=generation,
                evaluator_manifest_sha256=panel.evaluator_manifest_sha256, tokenizer_manifest_sha256=tokenizer_sha,
                registry_sha256=panel.identity["source_index_sha256"], **thresholds)
    elif panel.stage == "s1":
        from scripts.evaluate_world_model_s1 import score_s1_record, build_s1_report, validate_generated_evidence_policy
        # Missing diagnostic rows do not change nonce coordinates of retained rows.
        evidence_predictions = {key: predictions.get(key, {"generated_messages": []}) for key in panel.questions}
        validate_generated_evidence_policy(panel.questions, evidence_predictions, panel.contract)
        scores = [score_s1_record(row, panel.answers[key], predictions[key], contract=panel.contract)
                  for key, row in questions.items()]
        report, metrics = build_s1_report(scores, generation=generation,
            evaluator_manifest_sha256=panel.evaluator_manifest_sha256, tokenizer_manifest_sha256=tokenizer_sha,
            minimum_valid_trajectory=1.0, minimum_reasoning_present=1.0,
            minimum_exact_tool_selection=1.0, minimum_exact_tool_arguments=1.0,
            minimum_tool_payload_consistency=1.0, minimum_final_answer_accuracy=1.0,
            minimum_family_accuracy=1.0, minimum_source_trace_envelope_accuracy=1.0,
            maximum_unexpected_direct_answer_rate=0.0, minimum_tool_followup_thinking_present=1.0,
            gate_profile=panel.gates["profile"])
    else:
        from scripts.evaluate_world_model_s2 import build_s2_report
        report, metrics = build_s2_report(evaluator_manifest_sha256=panel.evaluator_manifest_sha256,
            generation=generation,
            questions={key: {"question_family": row["metadata"]["question_family"]} for key, row in questions.items()},
            answers=panel.answers, predictions=predictions, gate_profile=panel.gates["profile"],
            minimum_structured_accuracy=panel.gates.get("minimum_structured_accuracy"),
            **({"evaluation_contract": panel.identity["evaluation_contract"]} if panel.stage in {"s3", "s4"} else {}))
        if panel.stage == "s4":
            from runtime.world_model.s4.evaluation import tiered_gate
            metrics["gate"] = tiered_gate(report["records"], panel.answers, panel.gates)
            metrics["gate"]["checks"]["network_used_false"] = all(
                row.get("network_used_false") is True for row in predictions.values())
        else:
            metrics["gate"]["checks"] = {"structured_answer_accuracy": metrics["gate"]["passed"] is True,
                "network_used_false": all(row.get("network_used_false") is True for row in predictions.values())}
    checks = metrics["gate"]["checks"]
    # The legacy S0 summary calls this record_count; curriculum handoffs share
    # the S1/S2 row_count field while retaining every original diagnostic.
    metrics["overall"]["row_count"] = len(questions)
    checks.update(complete_coverage=complete, promotion_eligible=not diagnostic)
    metrics["gate"]["passed"] = all(value is True for value in checks.values())
    metrics.update(stage=panel.stage, checkpoint_stage=export["stage"], split=panel.split,
        diagnostic=diagnostic, complete_coverage=complete, panel_identity=panel.identity,
        generation_manifest=generation)
    metrics.pop("metrics_sha256", None)
    metrics["metrics_sha256"] = stable_sha256(metrics)
    report.update(metrics=metrics, metrics_sha256=metrics["metrics_sha256"])
    report.pop("report_sha256", None)
    report["report_sha256"] = stable_sha256(report)
    return report, metrics
