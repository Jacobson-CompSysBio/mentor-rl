"""Do not let abbreviated opaque evidence IDs create extra corpus examples."""
from copy import deepcopy
import json

import pytest

from runtime.world_model.s2_natural_language_identity_v2 import canonical_natural_language_identity
from runtime.world_model.s2_natural_language_validation_v2 import SLOTS, _PREFIXES
from runtime.world_model.s2_production_identity import model_trace_sha256


def example(evidence_id="ev_original_001"):
    facts = dict(zip(SLOTS, (
        {"operation": "exact_shared_neighbors"}, [],
        [{"evidence_ids": [evidence_id], "used": True}],
        {"next_call_in_requested_scope": None}, {"shared_neighbors": ["ENSG00000101337"]},
        {"kind": "stop", "reason": "The complete set answers the request."},
    )))
    row = {"row_id": "row", "messages": [
        {"role": "harness", "content": json.dumps({"evidence_id": evidence_id})},
        {"role": "user", "content": "Find the shared neighbors."},
        {"role": "assistant", "thinking": "English with an observation prefix and suffix.",
         "content": {"result": "unchanged"}},
    ], "tools": [], "metadata": {"question_family": "S2.7"}}
    return row, {2: facts}


def test_decoded_identity_matches_legacy_canonical_wire_and_does_not_mutate_output():
    row, decoded = example()
    before = deepcopy(row)
    legacy = deepcopy(row)
    legacy["messages"][2]["thinking"] = "\n".join(
        prefix + json.dumps(decoded[2][slot], ensure_ascii=False, separators=(",", ":")) + "."
        for slot, prefix in zip(SLOTS, _PREFIXES["S2.7"]))
    assert canonical_natural_language_identity(row, decoded) == model_trace_sha256(legacy)
    assert row == before
    assert canonical_natural_language_identity(row, decoded) != model_trace_sha256(row)


def test_cosmetic_full_ids_and_prefix_suffix_spellings_do_not_create_examples():
    first, facts_a = example("ev_arbitrary_hash_001")
    second, facts_b = example("ev_other_arbitrary_hash_79")
    first["messages"][2]["thinking"] = 'Observation A<n> has prefix "ev_arbitrary_hash_". Use A001.'
    second["messages"][2]["thinking"] = 'Observation A<n> has prefix "ev_other_arbitrary_hash_". Use A79.'
    assert model_trace_sha256(first) != model_trace_sha256(second)
    assert canonical_natural_language_identity(first, facts_a) == canonical_natural_language_identity(second, facts_b)


def test_changed_decoded_members_still_change_identity():
    row, decoded = example()
    changed = deepcopy(decoded)
    changed[2]["derivation"]["shared_neighbors"] = []
    assert canonical_natural_language_identity(row, changed) != canonical_natural_language_identity(row, decoded)


def test_unchanged_wire_fields_are_part_of_the_decoded_identity():
    row, decoded = example()
    changed = deepcopy(row)
    changed["messages"][2]["content"]["result"] = "different"
    assert canonical_natural_language_identity(changed, decoded) != canonical_natural_language_identity(row, decoded)


def test_unchanged_rows_keep_the_existing_identity():
    row, _ = example()
    row["metadata"]["question_family"] = "replay"
    assert canonical_natural_language_identity(row, {}) == model_trace_sha256(row)


def test_missing_current_turn_or_extra_historical_turn_is_rejected():
    row, decoded = example()
    row["messages"].append(deepcopy(row["messages"][-1]))
    with pytest.raises(ValueError, match="exactly every current"):
        canonical_natural_language_identity(row, decoded)
    row, decoded = example()
    decoded[0] = deepcopy(decoded[2])
    with pytest.raises(ValueError, match="exactly every current"):
        canonical_natural_language_identity(row, decoded)


def test_omitted_source_slot_is_rejected():
    row, decoded = example()
    decoded[2].pop("decision")
    with pytest.raises(ValueError, match="six ordered"):
        canonical_natural_language_identity(row, decoded)
