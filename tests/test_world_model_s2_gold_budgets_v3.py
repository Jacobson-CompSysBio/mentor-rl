"""Budget regressions with the local tokenizer; no evaluator or corpus bodies."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model.s2_3_tokens import load_tokenizer
from scripts.audit_world_model_s2_gold_budgets_v3 import (
    BASELINE, ROOT, distribution, measure_row, training_path,
)


@pytest.fixture(scope="module")
def tokenizer():
    return load_tokenizer(json.loads((ROOT / BASELINE).read_text())["tokenizer"])


def row():
    # Deliberately artificial serialization fixture, not a biological gold row.
    answer = {"status": "resolved", "provenance": {"registry": [], "graph": []},
              "result": {"value": "UNIT"}, "continuation_decision": "stop",
              "blocked_reason": None, "summary": "Serialization fixture."}
    return {"row_id": "unit", "metadata": {"split": "train"},
            "tools": [{"type": "function", "function": {"name": "get_neighbors",
                       "description": "Unit test tool.", "parameters": {
                           "type": "object", "properties": {"gene_id": {"type": "string"}},
                           "required": ["gene_id"]}}}],
            "messages": [
                {"role": "system", "content": "Unit test."},
                {"role": "harness", "content": "{}"},
                {"role": "user", "content": "Unit request."},
                {"role": "assistant", "thinking": "Read the unit evidence.",
                 "tool_call": {"name": "get_neighbors", "arguments": {"gene_id": "UNIT"}}},
                {"role": "tool", "name": "get_neighbors", "content": {"unit": True}},
                {"role": "assistant", "thinking": "Use the returned value.", "content": answer},
            ]}


def test_small_row_passes_without_mutation(tokenizer):
    source = row()
    before = deepcopy(source)
    result = measure_row(source, tokenizer)
    assert not result["violations"]
    assert result["final_json_valid"]
    assert [t["kind"] for t in result["turns"]] == ["call", "final"]
    assert source == before


@pytest.mark.parametrize("location", ["thinking", "arguments"])
def test_reasoning_and_arguments_both_count_toward_call_budget(tokenizer, location):
    source = row()
    if location == "thinking":
        source["messages"][3]["thinking"] = "unit " * 1200
    else:
        source["messages"][3]["tool_call"]["arguments"]["gene_id"] = "unit " * 1200
    result = measure_row(source, tokenizer)
    assert result["training_tokens"] < 8192
    assert result["turns"][0]["action_tokens"] > 1024
    assert "tool_call_token_limit" in result["violations"]
    assert "training_context_limit" not in result["violations"]


def test_prior_reasoning_changes_prompt_but_not_next_action(tokenizer):
    source = row()
    baseline = measure_row(source, tokenizer)
    source["messages"][3]["thinking"] = "unit " * 100
    changed = measure_row(source, tokenizer)
    assert changed["turns"][1]["prompt_tokens"] > baseline["turns"][1]["prompt_tokens"]
    assert changed["turns"][1]["action_tokens"] == baseline["turns"][1]["action_tokens"]


def test_valid_json_can_still_exceed_final_generation_budget(tokenizer):
    source = row()
    source["messages"][-1]["thinking"] = "unit " * 4200
    result = measure_row(source, tokenizer)
    assert result["final_json_valid"]
    assert "new_token_limit" in result["violations"]


def test_prompt_space_is_checked_in_addition_to_action_space(tokenizer):
    source = row()
    source["messages"][2]["content"] = "unit " * 8100
    result = measure_row(source, tokenizer)
    assert result["turns"][0]["action_tokens"] < 1024
    assert "generation_context_limit" in result["violations"]


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_nonfinite_final_values_are_rejected(tokenizer, invalid):
    source = row()
    source["messages"][-1]["content"]["result"]["value"] = invalid
    with pytest.raises(ValueError):
        measure_row(source, tokenizer)


def test_encoded_string_is_not_an_answer_object(tokenizer):
    source = row()
    source["messages"][-1]["content"] = '{}'
    with pytest.raises(ValueError, match="JSON object"):
        measure_row(source, tokenizer)


@pytest.mark.parametrize("split", ["validation", "test", None])
def test_only_training_rows_are_accepted(tokenizer, split):
    source = row()
    source["metadata"]["split"] = split
    with pytest.raises(ValueError, match="training rows only"):
        measure_row(source, tokenizer)


def test_path_policy_rejects_evaluator_paths_and_aliases(tmp_path):
    corpus = tmp_path / "data/world_model_v4/corpora/unit"
    corpus.mkdir(parents=True)
    sealed = tmp_path / "data/world_model_v4/eval/unit"
    sealed.mkdir(parents=True)
    (sealed / "train.jsonl").write_text("must not read")
    with pytest.raises(ValueError):
        training_path(sealed, tmp_path)
    (corpus / "train.jsonl").symlink_to(sealed / "train.jsonl")
    with pytest.raises(ValueError):
        training_path(corpus, tmp_path)
    (corpus / "train.jsonl").unlink()
    (corpus / "test.jsonl").write_text("must not read")
    (corpus / "train.jsonl").symlink_to(corpus / "test.jsonl")
    with pytest.raises(ValueError):
        training_path(corpus, tmp_path)


def test_nearest_rank_p99_has_defined_empty_behavior():
    assert distribution([]) == {"count": 0, "max": 0, "p99": None}
    assert distribution(list(range(1, 101))) == {"count": 100, "max": 100, "p99": 99}
