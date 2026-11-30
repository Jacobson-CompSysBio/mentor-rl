"""Compare decoded English facts without counting cosmetic evidence aliases.

The wire hash still measures the actual published English. This additional
identity measures its independently decoded facts in the original six-slot
representation, together with every other model-visible field. Reconstructing
that representation lets the unchanged production normalizer replace full
evidence IDs even when the English uses explicit prefix/suffix abbreviations.
It is an audit representation only; it is never written into training rows.
"""
from __future__ import annotations

from copy import deepcopy
import json

from .s2_natural_language_validation_v2 import SLOTS, source_prefixes
from .s2_production_identity import model_trace_sha256


IDENTITY_CONTRACT = "s2-v2-independently-decoded-facts-and-wire-with-canonical-acquisitions-v1"


def canonical_natural_language_identity(row, parsed_turns):
    """Hash actual parser output, not the renderer's intended source payloads.

Callers must independently parse and validate the published English first.
``parsed_turns`` maps each current assistant message index to that parser's
actual six-slot payload. An empty mapping denotes an unchanged protected or
replay row, which retains the original production identity directly.
"""
    if not isinstance(parsed_turns, dict):
        raise ValueError("decoded reasoning turns must be an index-to-payload mapping")
    if not parsed_turns:
        return model_trace_sha256(row)
    messages = row["messages"]
    last_user = max(index for index, message in enumerate(messages) if message["role"] == "user")
    current = {index for index, message in enumerate(messages)
               if index > last_user and message["role"] == "assistant"}
    if (any(type(index) is not int for index in parsed_turns)
            or set(parsed_turns) != current):
        raise ValueError("decoded facts must cover exactly every current assistant turn")
    family = row["metadata"]["question_family"]
    prefixes = source_prefixes(family)
    canonical = deepcopy(row)
    for index, payload in parsed_turns.items():
        if not isinstance(payload, dict) or tuple(payload) != SLOTS:
            raise ValueError("decoded facts must preserve the six ordered source slots")
        canonical["messages"][index]["thinking"] = "\n".join(
            prefix + json.dumps(payload[slot], ensure_ascii=False, separators=(",", ":"),
                                allow_nan=False) + "."
            for slot, prefix in zip(SLOTS, prefixes))
    return model_trace_sha256(canonical)
