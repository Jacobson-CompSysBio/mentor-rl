"""Exercise overlay scope and provenance without evaluator bodies or a tokenizer."""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace

import pytest

from runtime.world_model import s2_natural_language_corpus_v2 as corpus


def example():
    return {"row_id": "training-row", "messages": [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "thinking": "historical", "content": "earlier answer"},
        {"role": "user", "content": "current"},
        {"role": "assistant", "thinking": "source facts", "content": "fixed target"},
    ], "tools": [], "metadata": {"split": "train", "catalog_case_id": "S2.1.1",
                                  "question_family": "S2.1", "split_unit": "training-source"}}


def test_projection_allows_only_current_turn_thinking():
    source = example()
    result = deepcopy(source)
    result["messages"][3]["thinking"] = "Natural-language facts."
    corpus.assert_thinking_only(source, result)
    assert corpus.nonthinking_projection(source)["messages"][1]["thinking"] == "historical"


@pytest.mark.parametrize("mutation", ["history", "target", "request", "metadata", "tools", "row_id", "key_order"])
def test_projection_rejects_nonreasoning_changes(mutation):
    source = example()
    result = deepcopy(source)
    if mutation == "history":
        result["messages"][1]["thinking"] = "changed"
    elif mutation == "target":
        result["messages"][3]["content"] = "changed"
    elif mutation == "request":
        result["messages"][2]["content"] = "changed"
    elif mutation == "metadata":
        result["metadata"]["split_unit"] = "different"
    elif mutation == "tools":
        result["tools"] = [{"name": "new-tool"}]
    elif mutation == "row_id":
        result["row_id"] = "new-id"
    else:
        result["metadata"] = dict(reversed(list(result["metadata"].items())))
    with pytest.raises(ValueError, match="nonthinking field or historical thinking"):
        corpus.assert_thinking_only(source, result)


@pytest.fixture
def fake_worker(monkeypatch):
    calls = []
    def render(family, text):
        calls.append((family, text))
        return "Natural-language facts."
    def validate(family, old, new):
        return {"source_text_sha256": corpus.sha256(old.encode()),
                "natural_language_text_sha256": corpus.sha256(new.encode()),
                "exact_fact_preservation": True, "strict_grammar_passed": True}
    def tokenize(*args, **kwargs):
        return {"input_ids": [1, 2, 3], "completion_mask": [0, 1, 1],
                "labels": [-100, 2, 3], "loss_segments": [0, 1, 3]}
    monkeypatch.setitem(sys.modules, "runtime.world_model.s2_natural_language_v2",
                        SimpleNamespace(parse_reasoning=lambda family, text: {"source": text}, render_reasoning=render))
    monkeypatch.setitem(sys.modules, "runtime.world_model.s2_natural_language_validation_v2",
                        SimpleNamespace(validate_natural_language=validate,
                                        parse_natural_language=lambda family, old, new: {"source": old}))
    monkeypatch.setitem(sys.modules, "runtime.world_model.s2_natural_language_identity_v2",
                        SimpleNamespace(canonical_natural_language_identity=lambda row, parsed: corpus.model_trace_sha256(example())))
    monkeypatch.setitem(sys.modules, "runtime.world_model.s2_training_v2",
                        SimpleNamespace(tokenize_training_row=tokenize))
    monkeypatch.setattr(corpus, "_TOKENIZER", object(), raising=False)
    monkeypatch.setattr(corpus, "_ROUTES", {}, raising=False)
    monkeypatch.setattr(corpus, "_CASES", {"S2.1.1": "editable"}, raising=False)
    return calls


def source_record(row, disposition="editable"):
    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    check = {"row_id": row["row_id"], "output_raw_sha256": corpus.sha256(raw),
             "model_trace_sha256": corpus.model_trace_sha256(row), "stage": "S2",
             "case_id": "S2.1.1", "disposition": disposition, "source_predicate_checked": True,
             "supervision_checked": True, "independent_validation": {"valid": True, "independent": True, "source_verified": True},
             "truncation_applied": False, "original_family_validator_passed": True, "tokens": 3, "assistant_tokens": 2}
    return 7, raw, corpus.encoded(check)


def test_editable_worker_binds_source_facts_and_actual_output(fake_worker):
    source = example()
    _, raw, check = source_record(source)
    output, proof, facts = corpus.transform_record((7, raw, check))
    result = json.loads(output)
    corpus.assert_thinking_only(source, result)
    assert result["messages"][3]["thinking"] == "Natural-language facts."
    assert proof["source_raw_sha256"] == corpus.sha256(raw)
    assert proof["source_validation"]["row_check_sha256"] == corpus.sha256(check)
    assert proof["output_raw_sha256"] == corpus.sha256(output)
    assert proof["natural_language_facts_sha256"] == corpus.sha256(corpus.encoded(facts))
    assert proof["thinking_turns_changed"] == 1
    assert "original_family_validator_passed" not in proof
    assert fake_worker == [("S2.1", "source facts")]


def test_protected_worker_preserves_exact_whitespace_and_skips_renderer(fake_worker, monkeypatch):
    monkeypatch.setattr(corpus, "_CASES", {"S2.1.1": "protected"})
    record = source_record(example(), "protected")
    output, proof, facts = corpus.transform_record(record)
    assert output == record[1]
    assert proof["raw_bytes_identical"] is True and proof["native_tokenizer_checked"] is True
    assert proof["thinking_turns_changed"] == 0 and facts is None and fake_worker == []


def test_worker_rejects_detached_source_receipt_before_rendering(fake_worker):
    number, raw, check = source_record(example())
    value = json.loads(check)
    value["output_raw_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="source row/check identity mismatch"):
        corpus.transform_record((number, raw, corpus.encoded(value)))
    assert fake_worker == []


@pytest.mark.parametrize("stage", ["S0", "S1"])
def test_legacy_replay_without_split_retains_raw_bytes_and_rejects_nontrain(fake_worker, stage):
    row = example()
    del row["metadata"]["split"]
    row["metadata"]["source_stage"] = stage
    number, raw, check = source_record(row)
    prior = json.loads(check)
    prior.update(stage=stage, disposition="original_replay")
    output, proof, facts = corpus.transform_record((number, raw, corpus.encoded(prior)))
    assert output == raw and proof["stage"] == stage and proof["disposition"] == "replay"
    assert proof["raw_bytes_identical"] and proof["native_tokenizer_checked"]
    assert facts is None and fake_worker == []
    row["metadata"]["split"] = "test"
    number, raw, check = source_record(row)
    prior = json.loads(check)
    prior.update(stage=stage, disposition="original_replay")
    with pytest.raises(ValueError, match="source stage/split mismatch"):
        corpus.transform_record((number, raw, corpus.encoded(prior)))
