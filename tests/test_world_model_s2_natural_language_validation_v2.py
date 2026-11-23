"""Mutations of actual English must fail independently of the renderer."""

from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_natural_language_v2 as author
from runtime.world_model.s2_natural_language_validation_v2 import (
    SLOTS, _PREFIXES, parse_source_reasoning, validate_natural_language,
)


def fixture_payload():
    genes = ["ENSG00000101337", "ENSG00000113048"]
    return {
        "request": {
            "operation": "distinct_neighbor_degree",
            "literal_request": {"gene_id": genes[0], "multiplex_id": "s2_dataset_review_training_v1",
                                "layer_id": "TFs:brain", "direction": "in", "cursor": None},
            "answer_fields": ["degree", "hub_like"], "framing": "direct",
        },
        "identities": [{"literal": genes[0], "gene_id": genes[0], "state": "canonical_literal",
                        "registry_evidence_ids": []}],
        "evidence_inventory": [{"evidence_ids": ["ev_training_fixture_1"], "operation": "get_neighbors",
                                "arguments": {"gene_id": genes[0], "direction": "in"},
                                "state": "complete", "version": "matching", "used": True,
                                "facts": {"members": genes, "collection": {"complete": True,
                                          "returned_count": 2, "total_count": 2, "next_cursor": None}}}],
        "missing_work": {"next_call": None, "coverage": None, "issue_code": None},
        "derivation": {"steps": [{"operation": "count_members", "members": genes,
                                   "count": 2, "result_field": "/degree"}],
                       "supported_result": None, "partial_only": False},
        "decision": {"kind": "stop", "status": "resolved", "reason_code": "STANDALONE_REQUEST_COMPLETE",
                     "detail": "The standalone request is complete.", "workflow_target": None},
    }


def source_text(payload, family="S2.8"):
    return "\n".join(prefix + json.dumps(payload[slot], ensure_ascii=False, separators=(",", ":")) + "."
                     for slot, prefix in zip(SLOTS, _PREFIXES[family]))


def test_fact_roundtrip_does_not_call_the_renderer(monkeypatch):
    old = source_text(fixture_payload())
    new = author.render_reasoning("S2.8", old)
    def forbidden(*args, **kwargs):
        raise AssertionError("validator must not call the renderer")
    monkeypatch.setattr(author, "render_reasoning", forbidden)
    monkeypatch.setattr(author, "render_slots", forbidden)
    proof = validate_natural_language("S2.8", old, new)
    assert proof["exact_fact_preservation"] is True
    assert proof["source_payload_sha256"] == proof["parsed_payload_sha256"]
    assert proof["slots"] == 6 and proof["scalar_facts"] > 30


@pytest.mark.parametrize("before,after", [
    ("Counting them gives 2", "Counting them gives 3"),
    ("Counting them gives 2", "Counting them gives 2.0"),
    ("ENSG00000113048", "ENSG00000113049"),
    ("The direction is incoming", "The direction is outgoing"),
    ("The collection is complete", "The collection is not complete"),
    ('"get_neighbors"', '"get_degree"'),
    ("Identities. ", "Assumptions. "),
    ("The standalone request is complete.", "The standalone request is incomplete."),
])
def test_fact_scope_type_negation_and_unreviewed_prose_mutations_fail(before, after):
    old = source_text(fixture_payload())
    new = author.render_reasoning("S2.8", old)
    assert before in new
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new.replace(before, after, 1))


@pytest.mark.parametrize("extra", [" This proves biological expression.", "\n", " ", " not"])
def test_no_unvalidated_suffix(extra):
    old = source_text(fixture_payload())
    new = author.render_reasoning("S2.8", old)
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new + extra)


def test_empty_unknown_and_false_are_distinct():
    original = fixture_payload()
    old = source_text(original)
    new = author.render_reasoning("S2.8", old)
    variants = []
    empty_to_unknown = deepcopy(original)
    empty_to_unknown["identities"][0]["registry_evidence_ids"] = None
    variants.append(empty_to_unknown)
    unknown_to_false = deepcopy(original)
    unknown_to_false["derivation"]["supported_result"] = False
    variants.append(unknown_to_false)
    false_to_unknown = deepcopy(original)
    false_to_unknown["derivation"]["partial_only"] = None
    variants.append(false_to_unknown)
    for mutated in variants:
        with pytest.raises(ValueError):
            validate_natural_language("S2.8", source_text(mutated), new)


def test_named_member_list_cannot_reorder_or_omit_members():
    old = source_text(fixture_payload())
    new = author.render_reasoning("S2.8", old)
    assert "list A" in new
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new.replace("list A", "list B", 1))
    changed = fixture_payload()
    changed["derivation"]["steps"][0]["members"] = list(reversed(changed["derivation"]["steps"][0]["members"]))
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", source_text(changed), new)


def evidence_prefix_fixture():
    payload = fixture_payload()
    first = payload["evidence_inventory"][0]
    first["evidence_ids"] = ["ev_training_fixture_01"]
    second = deepcopy(first)
    second["evidence_ids"] = ["ev_training_fixture_02"]
    payload["evidence_inventory"].append(second)
    return source_text(payload)


def test_observation_prefix_preserves_leading_zeroes_and_declares_before_use():
    old = evidence_prefix_fixture()
    new = author.render_reasoning("S2.8", old)
    assert 'Observation A<n> means the ID prefix "ev_training_fixture_"' in new
    assert "observation A01" in new and "observation A02" in new
    assert new.index("Observation A<n>") < new.index("observation A01")
    assert validate_natural_language("S2.8", old, new)["exact_fact_preservation"]


@pytest.mark.parametrize("before,after", [
    ("observation A01", "observation A1"),
    ("observation A01", "observation A03"),
    ("observation A01", "observation B01"),
    ('"ev_training_fixture_"', '"ev_different_fixture_"'),
])
def test_wrong_future_undeclared_or_changed_prefix_observation_is_rejected(before, after):
    old = evidence_prefix_fixture()
    new = author.render_reasoning("S2.8", old)
    assert before in new
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new.replace(before, after, 1))


def test_prefix_split_cannot_shift_even_if_concatenated_ids_would_match():
    old = evidence_prefix_fixture()
    new = author.render_reasoning("S2.8", old)
    shifted = new.replace('"ev_training_fixture_"', '"ev_training_fixture_0"')
    shifted = shifted.replace("observation A01", "observation A1").replace("observation A02", "observation A2")
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, shifted)


def test_named_scoped_findings_cannot_reference_another_definition():
    old = evidence_prefix_fixture()
    new = author.render_reasoning("S2.8", old)
    assert "finding A" in new
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new.replace("finding A", "finding B", 1))


def test_scalar_alias_cannot_change_its_gene_or_use_an_undeclared_name():
    old = source_text(fixture_payload())
    new = author.render_reasoning("S2.8", old)
    assert 'gene A ("ENSG00000101337")' in new
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new.replace('gene A ("ENSG00000101337")', 'gene A ("ENSG00000101338")', 1))
    with pytest.raises(ValueError):
        validate_natural_language("S2.8", old, new.replace("gene A", "gene Z", 1))


def test_s27_positional_evidence_preserves_unknown_graph_and_empty_paged_result():
    payload = fixture_payload()
    payload["evidence_inventory"] = [
        [["ev_positional_training_1"], {"role": 0, "direction": "in"}, "truncated", None, True,
         {"returned_count": 0, "next_page": True}],
    ]
    old = source_text(payload, "S2.7")
    new = author.render_reasoning("S2.7", old)
    assert validate_natural_language("S2.7", old, new)["exact_fact_preservation"]
    mutated = deepcopy(payload)
    mutated["evidence_inventory"][0][3] = False
    with pytest.raises(ValueError):
        validate_natural_language("S2.7", source_text(mutated, "S2.7"), new)
    mutated = deepcopy(payload)
    mutated["evidence_inventory"][0][5]["next_page"] = False
    with pytest.raises(ValueError):
        validate_natural_language("S2.7", source_text(mutated, "S2.7"), new)


def test_s27_generic_positional_scopes_do_not_create_field_aliases():
    payload = fixture_payload()
    record = [["ev_positional_training_1"], {"role": 0, "direction": "in", "layer_id": "TFs:brain"},
              "truncated", True, True, {"returned_count": 0, "next_page": True}]
    payload["evidence_inventory"] = [record, deepcopy(record)]
    old = source_text(payload, "S2.7")
    new = author.render_reasoning("S2.7", old)
    assert validate_natural_language("S2.7", old, new)["exact_fact_preservation"]


@pytest.mark.parametrize("mode", ["complete", "top_k"])
def test_native_selection_bound_flag_is_independent_of_coverage(mode):
    from runtime.world_model.s2_trace_derivations_v2 import compute
    predicates = [{"layer_id": "TFs:brain", "edge_exists": True},
                  {"layer_id": "TFs:cd4+t_cells", "edge_exists": True}]
    request = {"mode": mode, "top_k": 1 if mode == "top_k" else None}
    selected = compute("supporting_layer_ids", [predicates, request], {"all_checked": False})
    assert selected == [item["layer_id"] for item in predicates][:1 if mode == "top_k" else 2]
    payload = fixture_payload()
    payload["derivation"] = {"derivations": [{
        "operation": "select_qualifying_layers_in_manifest_order", "layer_predicates": predicates,
        **request, "all_checked": False, "supporting_layer_ids": selected,
    }]}
    old = source_text(payload, "S2.2")
    new = author.render_reasoning("S2.2", old)
    assert "Apply the requested selection mode to the qualifying checked layers" in new
    assert "remain unchecked" not in new
    assert validate_natural_language("S2.2", old, new)["exact_fact_preservation"]


def native_membership_view():
    from runtime.world_model.s2_sources import GraphView, LayerGraph
    first, second = "ENSG00000101337", "ENSG00000113048"
    return GraphView("s2_training_fixture", "version", {
        "HumanNetV3:coexpression": LayerGraph("HumanNetV3:coexpression", False, {}, frozenset([first])),
        "TFs:brain": LayerGraph("TFs:brain", True, {}, frozenset([second])),
    }), first, second


def test_native_global_presence_does_not_claim_membership_in_selected_layer():
    from runtime.world_model.s2_gene_layers import GeneLayersRuntime
    view, gene, _ = native_membership_view()
    runtime = GeneLayersRuntime(view)
    scope = {"kind": "layers", "layer_ids": ["TFs:brain"], "layer_family": None}
    observation = runtime.get_gene_layers(view.multiplex_id, gene, scope, "complete", None, None,
                                          evidence_id="ev_presence_fixture_1")
    result = observation["result"]
    assert result["present"] is True and result["layer_ids"] == []
    payload = fixture_payload()
    payload["evidence_inventory"] = [{"operation": "get_gene_layers", "observed": result}]
    old = source_text(payload, "S2.5")
    new = author.render_reasoning("S2.5", old)
    assert "The subject is present in the multiplex" in new
    assert "present in the checked scope" not in new
    assert validate_natural_language("S2.5", old, new)["exact_fact_preservation"]


def test_native_single_component_false_can_include_one_projected_component():
    from runtime.world_model.s2_components import component_result
    view, first, second = native_membership_view()
    arguments = {"multiplex_id": view.multiplex_id, "layer_id": "HumanNetV3:coexpression",
                 "gene_ids": [first, second], "connectivity_kind": "undirected"}
    graph = {"layer_gene_ids": [first], "not_in_layer_gene_ids": [second], "missing_gene_ids": [],
             "edges": [], "coverage": {"operation": "layer_membership", "requested_gene_ids": [first, second],
                                        "checked_gene_ids": [first, second], "unchecked_gene_ids": []}}
    result = component_result(view, arguments, graph)
    assert result["component_count"] == 1 and result["single_component"] is False
    payload = fixture_payload()
    payload["derivation"] = {"single_component": result["single_component"],
                             "single_component_rule": "one projected group and no excluded requested inputs"}
    old = source_text(payload, "S2.10")
    new = author.render_reasoning("S2.10", old)
    assert "The single-component requirement is not met" in new
    assert validate_natural_language("S2.10", old, new)["exact_fact_preservation"]


@pytest.mark.parametrize("family", [f"S2.{n}" for n in range(1, 14)])
def test_all_historical_family_prefixes_are_independently_decoded(family):
    payload = fixture_payload()
    payload["evidence_inventory"] = []
    old = source_text(payload, family)
    assert parse_source_reasoning(family, old) == payload
    proof = validate_natural_language(family, old, author.render_reasoning(family, old))
    assert proof["family"] == family


@pytest.mark.parametrize("kind", ["duplicate", "nonfinite", "suffix", "prefix"])
def test_source_parser_does_not_authenticate_ambiguous_json(kind):
    old = source_text(fixture_payload())
    if kind == "duplicate":
        old = old.replace('{"operation":', '{"operation":"other","operation":', 1)
    elif kind == "nonfinite":
        old = old.replace('"count":2', '"count":NaN')
    elif kind == "suffix":
        old += " More text."
    else:
        old = old.replace("Request and required statistic: ", "Request: ", 1)
    with pytest.raises(ValueError):
        parse_source_reasoning("S2.8", old)
