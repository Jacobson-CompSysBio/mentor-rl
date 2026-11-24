"""Annotate native assistant tokens without changing the training wire or loss.

Both models use the legacy five-category partition: reasoning bodies, tool
names/arguments, structured final JSON, final prose, and chat formatting.
Only top-level summary/blocked_reason string contents count as final prose.
These labels describe teacher-forced NLL, not generated answer accuracy.
"""

from __future__ import annotations

import itertools
import json

LOSS_SEGMENT_SCHEMA_VERSION = "mentor-rl-native-loss-segments-v1"


def _control_ids(tokenizer, names):
    from runtime.world_model_training import normalize_token_ids

    ids = {name: tokenizer.convert_tokens_to_ids(name) for name in names}
    if (any(type(value) is not int for value in ids.values())
            or len(set(ids.values())) != len(ids)
            or any(normalize_token_ids(tokenizer(name, add_special_tokens=False)) != [value]
                   for name, value in ids.items())):
        raise RuntimeError("Loss segmentation requires distinct native control tokens")
    return ids


def _final_segments(value, tokenizer):
    """Match legacy whole-token prose precedence, including escaped Unicode."""
    from runtime.world_model_training import _segment_token_offsets, normalize_token_ids, ordered_json

    text = ordered_json(value)
    ids = normalize_token_ids(tokenizer(text, add_special_tokens=False))
    offsets = _segment_token_offsets(tokenizer, text, ids)
    if any(left == right for left, right in offsets):
        raise RuntimeError("Loss segment offsets must cover final JSON characters")
    prose_spans, cursor = [], 1
    items = list(value.items())
    for index, (key, content) in enumerate(items):
        begin = cursor + len(ordered_json(str(key))) + 1
        end = begin + len(ordered_json(content))
        if key in {"summary", "blocked_reason"} and isinstance(content, str):
            prose_spans.append((begin + 1, end - 1))
        cursor = end + int(index + 1 < len(items))
    if cursor != len(text) - 1:
        raise RuntimeError("Loss segment field spans differ from final JSON")
    segments = [4 if any(begin < end and right > begin and left < end
                         for begin, end in prose_spans) else 3
                for left, right in offsets]
    return ids, segments


def _inkling_action(message, tokenizer, control):
    """Build expected native action tokens and their exact semantic partition.

    Comparing the entire action to the existing rendered tokens detects a
    changed template, control token, body, or function wrapper before caching.
    No alternate rendering is used as training input.
    """
    from runtime.world_model_training import normalize_token_ids, ordered_json

    ids, segments = [], []

    def marker(name):
        ids.append(control[name])
        segments.append(5)

    def body(text, segment):
        tokens = normalize_token_ids(tokenizer(text, add_special_tokens=False))
        ids.extend(tokens)
        segments.extend([segment] * len(tokens))

    thought = message.get("thinking", "")
    if thought:
        marker("<|message_model|>")
        marker("<|content_thinking|>")
        body(thought, 1)
        marker("<|end_message|>")
    marker("<|message_model|>")
    if "tool_call" in message:
        call = message["tool_call"]
        body(call["name"], 2)
        marker("<|content_invoke_tool_json|>")
        # Inkling's pinned template sorts argument keys, while its outer
        # name/args wrapper and the final JSON preserve their declared order.
        arguments = json.dumps(call["arguments"] or {}, ensure_ascii=False,
                               sort_keys=True, separators=(",", ":"), allow_nan=False)
        body('{"name":' + ordered_json(call["name"]) + ',"args":' + arguments + '}', 2)
    else:
        marker("<|content_text|>")
        final_ids, final_segments = _final_segments(message["content"], tokenizer)
        ids.extend(final_ids)
        segments.extend(final_segments)
    marker("<|end_message|>")
    marker("<|content_model_end_sampling|>")
    return ids, segments


def assistant_loss_segments(record, tokenizer, input_ids, completion_mask):
    """Return 0 for context and a complete five-way current-turn partition."""
    # Schema/cache planning uses system Python without the model runtime. Load
    # renderer dependencies only when actually annotating tokenized records.
    from runtime.world_model_training import LOSS_SEGMENT_NAMES, v3_assistant_loss_segments

    if (len(input_ids) != len(completion_mask) or set(completion_mask) != {0, 1}
            or any(type(flag) is not int for flag in completion_mask)):
        raise RuntimeError("Loss segmentation requires the complete supervision mask")
    native_field = getattr(tokenizer, "reasoning_field", None)
    if native_field == "thinking":
        _control_ids(tokenizer, ("<|start|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>"))
        segments = v3_assistant_loss_segments(record, tokenizer, input_ids, completion_mask)
    elif native_field == "reasoning_content":
        control = _control_ids(tokenizer, (
            "<|message_model|>", "<|content_thinking|>", "<|content_text|>",
            "<|content_invoke_tool_json|>", "<|end_message|>", "<|content_model_end_sampling|>",
        ))
        messages = record["messages"]
        last_user = max(index for index, message in enumerate(messages) if message["role"] == "user")
        expected = [message for message in messages[last_user + 1:] if message["role"] == "assistant"]
        spans = [list(positions) for active, positions in
                 itertools.groupby(range(len(input_ids)), key=lambda pos: completion_mask[pos]) if active]
        if len(spans) != len(expected):
            raise RuntimeError("Loss segment blocks differ from the source assistant actions")
        segments = [0] * len(input_ids)
        for positions, message in zip(spans, expected, strict=True):
            start, end = positions[0], positions[-1] + 1
            expected_ids, annotation = _inkling_action(message, tokenizer, control)
            if input_ids[start:end] != expected_ids:
                raise RuntimeError("Inkling loss segment action differs from rendered token IDs")
            segments[start:end] = annotation
    else:
        raise RuntimeError("Loss segmentation requires an explicit native reasoning field")
    if (len(segments) != len(input_ids)
            or any(segment not in {0, *LOSS_SEGMENT_NAMES} or bool(segment) != bool(active)
                   for segment, active in zip(segments, completion_mask, strict=True))):
        raise RuntimeError("Loss segments do not partition all supervised tokens")
    return segments
