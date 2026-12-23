"""The version diff classifies gold traces, counts edits, and checks comparability."""

import json
from pathlib import Path

from dashboard import diff
from dashboard.diff import compare, scan, type_names
from dashboard.gates import comparability


def row(row_id, thinking, status="resolved", decision="stop"):
    return {
        "row_id": row_id,
        "messages": [
            {"role": "system", "content": "prompt"},
            {"role": "user", "content": "Find the ID."},
            {"role": "assistant", "thinking": thinking,
             "content": {"status": status, "continuation_decision": decision}},
        ],
        "tools": [],
        "metadata": {"source_trace": "S1.1.1", "blocked_reason_code": None},
    }


def version(root: Path, rows, test_sha="same"):
    (root / "s1_1").mkdir(parents=True)
    (root / "s1_1" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    files = {"validation.jsonl": {"sha256": "same"}, "test.jsonl": {"sha256": test_sha}}
    (root / "manifest.json").write_text(json.dumps({"stage_order": ["s1_1"], "files": files}))
    return {"version": root.name, "corpus_root": str(root)}


def run(old, new):
    stage = {"stage": "S1", "versions": [old, new]}
    scans = {entry["version"]: scan(entry) for entry in stage["versions"]}
    return compare(stage, old, new, scans)


def test_compare_classifies_gold_traces_and_counts_edits(tmp_path):
    old = version(tmp_path / "v1", [
        row("a", "same"),
        row("b", "old words", decision="continue"),
        row("c", "replaced", status="not_found", decision="defer"),
    ])
    new = version(tmp_path / "v2", [
        row("a", "same"),
        row("b", "new words", decision="continue"),
        row("d", "regenerated", status="not_found", decision="defer"),
    ], test_sha="changed")
    record, needed = run(old, new)
    assert record["gold"] == {"identical": 1, "edited": 1, "regenerated": 1}
    assert record["rows"] == {"total": 3, "edited": 1, "regenerated": 1, "removed": 1}
    assert record["types"][0]["fields"] == {"final thinking": 1}
    assert sorted(t["state"] for t in record["traces"]) == ["edited", "identical", "regenerated"]
    assert record["held_out_frozen"] == {"validation.jsonl": True, "test.jsonl": False}
    assert needed == set()


def test_compare_asks_for_older_rows_that_are_not_gold_there(tmp_path):
    # In v1 the gold trace for this outcome is row x, so the edited row b
    # must be fetched from v1 for the page to show its old side.
    old = version(tmp_path / "v1", [row("x", "first"), row("b", "old words")])
    new = version(tmp_path / "v2", [row("b", "new words")])
    record, needed = run(old, new)
    assert [(t["state"], t["old"], t["new"]) for t in record["traces"]] == [("edited", "b", "b")]
    assert needed == {"b"}


def test_compare_pairs_a_shared_row_when_the_newer_gold_row_is_new(tmp_path):
    # v2's first row for this outcome (n) is new, but v2 also has the edited
    # row b, which v1 has too: the pair shows b, so its words can be marked.
    old = version(tmp_path / "v1", [row("b", "old words")])
    new = version(tmp_path / "v2", [row("n", "added"), row("b", "new words")])
    record, needed = run(old, new)
    assert [(t["state"], t["old"], t["new"]) for t in record["traces"]] == [("edited", "b", "b")]
    assert needed == set()
    # With no shared row of that outcome, the new row is still shown as regenerated.
    record, _ = run(version(tmp_path / "v3", [row("c", "old")]), version(tmp_path / "v4", [row("n", "added")]))
    assert [(t["state"], t["old"], t["new"]) for t in record["traces"]] == [("regenerated", "c", "n")]
    # An unchanged shared row is not used: it would hide that the outcome was regenerated.
    record, _ = run(version(tmp_path / "v5", [row("s", "same")]), version(tmp_path / "v6", [row("n", "added"), row("s", "same")]))
    assert [(t["state"], t["old"], t["new"]) for t in record["traces"]] == [("regenerated", "s", "n")]


def test_single_file_corpus_and_fact_kind_names(tmp_path):
    # S0 has no component folders, and names its types by fact kind and input variant.
    root = tmp_path / "s0"
    root.mkdir()
    s0_row = row("a", "lookup")
    s0_row["metadata"].update(source_trace="S0.3", fact_kind="resolved_symbol", input_variant="casefold")
    (root / "train.jsonl").write_text(json.dumps(s0_row) + "\n")
    (root / "manifest.json").write_text(json.dumps({"files": {}}))
    found = scan({"version": "v4", "corpus_root": str(root)})
    assert list(found["parts"]) == ["a"]
    assert type_names(list(found["gold"].values())) == {"S0.3": "resolved symbol, casefold input"}


def test_rows_without_a_source_trace_use_their_question_family(tmp_path):
    # S2 pilot rows name their type only by question_family.
    root = tmp_path / "s2"
    root.mkdir()
    s2_row = row("e", "edge")
    del s2_row["metadata"]["source_trace"]
    s2_row["metadata"]["question_family"] = "S2.1.single_edge"
    (root / "train.jsonl").write_text(json.dumps(s2_row) + "\n")
    (root / "manifest.json").write_text(json.dumps({"files": {}}))
    found = scan({"version": "v1", "corpus_root": str(root)})
    assert found["types"] == {"e": "S2.1.single_edge"}


def test_s2_skips_replay_rows_and_keeps_each_family_prompt(tmp_path, monkeypatch):
    # An S2 row names its catalog case, and each family has its own system prompt.
    # Replay rows copied from earlier stages name their source_stage and are skipped.
    root = tmp_path / "s2"
    root.mkdir()
    rows = []
    for row_id, case, prompt in (("e1", "S2.1.1", "edges"), ("e2", "S2.1.2", "edges"), ("p1", "S2.11.1", "paths")):
        s2_row = row(row_id, "check")
        s2_row["messages"][0]["content"] = prompt
        s2_row["metadata"] = {"question_family": case.rsplit(".", 1)[0], "catalog_case_id": case}
        rows.append(s2_row)
    replay = row("r", "lookup")
    replay["metadata"]["source_stage"] = "S1"
    # Rows are shuffled: the S2.11 row comes first, but prompts list in catalog order.
    (root / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in [rows[2], replay, *rows[:2]]))
    (root / "manifest.json").write_text(json.dumps({"files": {}}))
    found = scan({"version": "v1", "corpus_root": str(root)})
    assert found["types"] == {"p1": "S2.11.1", "e1": "S2.1.1", "e2": "S2.1.2"}
    assert [(p["system_prompt"], p["families"]) for p in found["prompts"]] == [("edges", ["S2.1"]), ("paths", ["S2.11"])]
    assert found["prompt_of"] == {"p1": 1, "e1": 0, "e2": 0}

    catalog = tmp_path / "S2-question-classes.md"
    catalog.write_text("### S2.1.1: Edge present (direct)\n\nText.\n\n### S2.11.1: No path (direct)\n")
    monkeypatch.setattr(diff, "S2_CATALOG", catalog)
    diff.s2_case_names.cache_clear()
    names = type_names(list(found["gold"].values()))
    diff.s2_case_names.cache_clear()
    assert names == {"S2.1.1": "Edge present (direct)", "S2.1.2": "S2.1", "S2.11.1": "No path (direct)"}


def gate(**changes):
    return {"panel": "p", "profile": "structured_95_v1", "history_policy": "retain_current_turn",
            "answer_key": "k", "overall": [1, 2]} | changes


def test_comparability_names_each_difference():
    assert comparability(gate(), gate()) == []
    assert comparability(gate(), gate(profile="tiered_v3", answer_key="other")) == [
        "the gate profiles differ (structured_95_v1, tiered_v3)", "the answer keys differ"]
    assert comparability(gate(), None) == ["a gate report is missing"]


def test_s4_gold_traces_keep_each_sampling_stratum(tmp_path):
    first = row('inside-row', 'Compare the rank with the cutoff.')
    second = row('outside-row', 'Compare the outside rank with its band.')
    for item, stratum in [(first, 'inside'), (second, 'just_beyond')]:
        item['metadata'] = {'catalog_case_id': 'S4.4.2', 'question_family': 'S4.4', 'stratum': stratum}
    entry = version(tmp_path / 's4_v1', [first, second])
    found = scan(entry)
    assert len(found['gold']) == 2
    assert {key[1][-1] for key in found['gold']} == {'stratum inside', 'stratum just_beyond'}
