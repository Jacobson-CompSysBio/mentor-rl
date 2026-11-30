"""Verify native loss categories against both pinned real tokenizers on CPU."""

from copy import deepcopy
import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from runtime.world_model_training import tokenize_v3_trace_for_sft, v3_assistant_loss_segments
from scripts.world_model_comparison_loss_segments import assistant_loss_segments
from scripts.world_model_s0_comparison import ReasoningTokenizer
from test_world_model_s0_v3_training import _row


ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module", params=["gpt_oss_120b", "inkling"])
def tokenizer(request):
    matrix = json.loads((ROOT / "config/world_model_s0_model_comparison.json").read_text())
    spec = matrix["models"][request.param]
    return ReasoningTokenizer(AutoTokenizer.from_pretrained(ROOT / spec["path"], local_files_only=True),
                              spec["reasoning_field"])


def annotate(row, tokenizer):
    before = deepcopy(row)
    encoded = tokenize_v3_trace_for_sft(row, tokenizer, 8192)
    original = deepcopy(encoded)
    labels = assistant_loss_segments(row, tokenizer, encoded["input_ids"], encoded["completion_mask"])
    assert encoded == original and row == before
    assert [int(bool(label)) for label in labels] == encoded["completion_mask"]
    if tokenizer.reasoning_field == "thinking":
        assert labels == v3_assistant_loss_segments(row, tokenizer, encoded["input_ids"], encoded["completion_mask"])
    return encoded, labels


def test_native_categories_include_function_names_and_all_control_markers(tokenizer):
    row = _row()
    # Exercise native sorted JSON, Unicode, and HTML characters; Transformers'
    # template tojson deliberately does not apply Jinja HTML escaping.
    row["messages"][2]["tool_call"]["arguments"] = {
        "z": '<>& café α "quoted" \\value', "a": {"z": 1, "a": 2},
    }
    encoded, labels = annotate(row, tokenizer)
    assert set(labels) == set(range(6))
    tool_tokens = [token for token, label in zip(encoded["input_ids"], labels) if label == 2]
    tool_text = tokenizer.decode(tool_tokens, skip_special_tokens=False)
    assert "lookup_human_gene_symbol" in tool_text
    assert "<>& café α" in tool_text
    if tokenizer.reasoning_field == "reasoning_content":
        assert '{"name":"lookup_human_gene_symbol","args":{"a":{"a":2,"z":1},"z":' in tool_text
        markers = ("<|message_model|>", "<|content_thinking|>", "<|content_text|>",
                   "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>")
    else:
        markers = ("<|start|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>", "<|channel|>")
    control_ids = {tokenizer.convert_tokens_to_ids(marker) for marker in markers}
    assert all(label == 5 for token, label in zip(encoded["input_ids"], labels) if token in control_ids and label)


def test_history_observations_and_repeated_nested_prose_keep_exact_categories(tokenizer):
    row = _row()
    old_turn = deepcopy(row["messages"][1:])
    current = deepcopy(row["messages"][1:])
    repeated = 'TP53 "null" \\ café α\nsame content'
    current[-1]["thinking"] = repeated
    current[-1]["content"].update(result={"summary": repeated, "blocked_reason": repeated},
                                    summary=repeated, blocked_reason=repeated)
    current[-1:-1] = deepcopy(current[1:3])
    row["messages"] = [row["messages"][0], *old_turn, *current]
    encoded, labels = annotate(row, tokenizer)
    prose = tokenizer.decode([token for token, label in zip(encoded["input_ids"], labels) if label == 4])
    assert prose.count("same content") == 2
    structured = tokenizer.decode([token for token, label in zip(encoded["input_ids"], labels) if label == 3])
    assert structured.count("same content") == 2
    tool = tokenizer.decode([token for token, label in zip(encoded["input_ids"], labels) if label == 2])
    # GPT emits the name once per call; Inkling emits it in both header and JSON.
    assert tool.count("lookup_human_gene_symbol") == (4 if tokenizer.reasoning_field == "reasoning_content" else 2)
    assert not any(label for label, active in zip(labels, encoded["completion_mask"]) if not active)


def test_absent_reasoning_tool_and_prose_segments_remain_absent(tokenizer):
    row = _row()
    row["messages"] = row["messages"][:2] + row["messages"][-1:]
    row["messages"][-1]["thinking"] = ""
    row["messages"][-1]["content"].update(summary="", blocked_reason=None)
    _, labels = annotate(row, tokenizer)
    assert set(labels) == {0, 3, 5}
    row["messages"][-1]["content"]["blocked_reason"] = ""
    _, labels = annotate(row, tokenizer)
    assert set(labels) == {0, 3, 5}


class BrokenTokenizer:
    def __init__(self, tokenizer, *, controls=False, offsets=False):
        self.wrapped, self.controls, self.offsets = tokenizer, controls, offsets

    def __getattr__(self, name):
        return getattr(self.wrapped, name)

    def convert_tokens_to_ids(self, token):
        return 0 if self.controls else self.wrapped.convert_tokens_to_ids(token)

    def __call__(self, text, **kwargs):
        result = self.wrapped(text, **kwargs)
        if self.offsets and kwargs.get("return_offsets_mapping"):
            result["offset_mapping"][0] = (0, len(text) + 1)
        return result


@pytest.mark.parametrize("failure", ["controls", "offsets", "body", "mask"])
def test_invalid_controls_offsets_bodies_and_masks_fail_closed(tokenizer, failure):
    row = _row()
    encoded = tokenize_v3_trace_for_sft(row, tokenizer, 8192)
    ids, mask = encoded["input_ids"], encoded["completion_mask"]
    selected = tokenizer
    if failure in {"controls", "offsets"}:
        selected = BrokenTokenizer(tokenizer, **{failure: True})
    elif failure == "body":
        # Terminators are part of the strict expected action, not ignored padding.
        ids[-1] = ids[0]
    else:
        mask[mask.index(1) + 1] = 0
    with pytest.raises((RuntimeError, ValueError)):
        assistant_loss_segments(row, selected, ids, mask)
