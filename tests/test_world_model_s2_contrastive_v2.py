"""Source replay and adversarial boundaries for contrastive S2 construction."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_13_trace_rollout_v2 as family
from runtime.world_model.s2_case_specs_v2 import load_case_specs, encoded
from runtime.world_model.s2_contrastive_v2 import (
    PairUnavailable, _literal_delta, applicability_report, candidate_links,
    fixture_state, iter_pairs, rebuild_partner, request_state, validate_pair, validate_source_row,
)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source_pair():
    bundle = load_case_specs()
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())
    rows = {}
    with (ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_13_rollout/rows.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            case = row['metadata']['catalog_case_id']
            if case in ('S2.13.7', 'S2.13.40'):
                rows.setdefault(case, row)
            if len(rows) == 2:
                break
    context = family.prepare_context(baseline, bundle)
    anchor = rows['S2.13.40']
    partner = rebuild_partner(anchor, rows['S2.13.7'], context, selector='framing')
    proposal = {'dimension': 'standalone_vs_workflow', 'selector': 'framing'}
    return bundle, context, anchor, partner, proposal


def test_partner_reexecutes_native_source_and_independent_reasoning(source_pair):
    bundle, context, anchor, partner, proposal = source_pair
    before = encoded(anchor)
    validate_source_row(anchor, context)
    validate_source_row(partner, context)
    adapted = family.adapt_row(partner, context, bundle)
    assert adapted['validation']['valid'] and adapted['validation']['independent']
    receipt = validate_pair(anchor, adapted['row'], proposal, bundle)
    assert receipt['changed_request_fields'] == ['framing']
    assert receipt['row_ids'][0] != receipt['row_ids'][1]
    assert fixture_state(anchor) == fixture_state(adapted['row'])
    assert before == encoded(anchor)
    assert anchor['messages'][2]['content'].split('\n', 1)[1] == partner['messages'][2]['content'].split('\n', 1)[1]


@pytest.mark.parametrize('field,value', [('split', 'test'), ('graph_version', 'different'), ('selection_seed', 7)])
def test_pair_rejects_source_boundary_changes(source_pair, field, value):
    bundle, _, anchor, partner, proposal = source_pair
    changed = deepcopy(partner)
    changed['metadata'][field] = value
    with pytest.raises(PairUnavailable):
        validate_pair(anchor, changed, proposal, bundle)


def test_pair_rejects_unrelated_request_prose(source_pair):
    bundle, _, anchor, partner, proposal = source_pair
    changed = deepcopy(partner)
    changed['messages'][2]['content'] += ' Also provide a guess about causality.'
    with pytest.raises(PairUnavailable, match='unrelated request wording'):
        validate_pair(anchor, changed, proposal, bundle)


def test_native_validator_rejects_fabricated_target(source_pair):
    _, context, _, partner, _ = source_pair
    changed = deepcopy(partner)
    changed['messages'][-1]['content']['result']['uncomputed_field'] = 1
    with pytest.raises(ValueError):
        validate_source_row(changed, context)


def test_generated_protected_partner_is_forbidden(source_pair):
    bundle, _, anchor, partner, proposal = source_pair
    altered = deepcopy(bundle)
    next(case for case in altered['cases'] if case['case_id'] == partner['metadata']['catalog_case_id'])['disposition'] = 'protected'
    with pytest.raises(PairUnavailable, match='editable'):
        validate_pair(anchor, partner, proposal, altered)


def test_source_fixture_retains_fault_policy(source_pair):
    _, _, anchor, partner, _ = source_pair
    changed = deepcopy(partner)
    changed['metadata']['variant'] = 'recovered'
    assert fixture_state(anchor) != fixture_state(changed)


def test_same_type_candidates_include_observed_modes_and_framings():
    bundle = load_case_specs()
    by_case = {case['case_id']: case for case in bundle['cases']}
    assert any(item['dimension'] == 'complete_vs_bounded' and item['counterpart_case_ids'] == ['S2.9.11']
               for item in candidate_links(by_case['S2.9.11']))
    assert any(item['dimension'] == 'standalone_vs_workflow' and item['counterpart_case_ids'] == ['S2.10.26']
               for item in candidate_links(by_case['S2.10.26']))
    assert any(item['dimension'] == 'complete_vs_bounded' and item['counterpart_case_ids'] == ['S2.3.22']
               for item in candidate_links(by_case['S2.3.22']))
    assert any(item['dimension'] == 'standalone_vs_workflow' and item['counterpart_case_ids'] == ['S2.4.2']
               for item in candidate_links(by_case['S2.4.1']))
    assert any(item['dimension'] == 'direction_and_representation' and item['counterpart_case_ids'] == ['S2.7.5']
               for item in candidate_links(by_case['S2.7.5']))


def test_failed_search_does_not_certify_inapplicability():
    bundle = load_case_specs()
    report = applicability_report(bundle, 'S2.5', {'counts': [], 'attempts': [{'family': 'S2.5', 'dimension': 'complete_vs_bounded', 'attempts': 10000}]})
    assert next(cell for cell in report if cell['dimension'] == 'complete_vs_bounded')['status'] == 'unresolved'


def test_self_candidates_prevent_cross_case_only_inapplicability_proof():
    bundle = load_case_specs()
    report = applicability_report(bundle, 'S2.10', {})
    assert next(cell for cell in report if cell['dimension'] == 'standalone_vs_workflow')['status'] == 'unresolved'


def test_selector_edit_rejects_unrelated_local_words():
    with pytest.raises(PairUnavailable, match='selector vocabulary'):
        _literal_delta('Return weak components.', 'Return strong causal components.', {}, 'direction_and_representation')


def test_literal_selector_change_preserves_scope_coordinates():
    delta = _literal_delta('Use TFs:brain; connectivity "weak".', 'Use TFs:brain; connectivity "strong".',
                           {'layer_id': 'TFs:brain'}, 'direction_and_representation')
    assert delta['before'] == 'weak' and delta['after'] == 'strong'


def test_native_direction_phrases_preserve_input_tokens():
    first = 'Using HumanNetV3:coexpression, return neighbors joined through undirected adjacency to ENSG00000002822 with source weights.'
    second = 'Using HumanNetV3:coexpression, return incoming neighbors whose arcs terminate at ENSG00000002822 with source weights.'
    delta = _literal_delta(first, second, {'layer_id': 'HumanNetV3:coexpression', 'gene_id': 'ENSG00000002822'},
                           'direction_and_representation')
    assert delta['selector_phrase_edits']


def test_canonical_pair_binds_both_literal_tasks(source_pair):
    from runtime.world_model.s2_pair_requests_v2 import apply_request
    bundle, _, anchor, partner, proposal = source_pair
    left, _ = apply_request(anchor, {**asdict(family.literal_task(anchor)[0]), 'family': 'S2.13'})
    right, _ = apply_request(partner, {**asdict(family.literal_task(partner)[0]), 'family': 'S2.13'})
    receipt = validate_pair(left, right, proposal, bundle)
    assert receipt['literal_request_delta']['changed_task_paths'] == [['framing'], ['workflow_target']]
    with pytest.raises(PairUnavailable, match='both endpoints'):
        validate_pair(left, partner, proposal, bundle)


def test_representation_diagnostic_keeps_native_literal_identity_fallback():
    path = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_2_rollout/rows.jsonl'
    with path.open() as stream:
        row = next(json.loads(line) for line in stream if '"catalog_case_id":"S2.2.19"' in line)
    assert 'input_genes' not in row['metadata']
    assert request_state(row)['input_genes'] == row['metadata']['gene_ids']


def test_explicit_deferral_never_becomes_non_applicability():
    bundle = load_case_specs()
    diagnostics = {}
    assert list(iter_pairs([], {}, bundle, templates_by_case={}, diagnostics=diagnostics,
                           deferred_cells=[('S2.4', 'complete_vs_bounded')])) == []
    report = applicability_report(bundle, 'S2.4', diagnostics)
    assert next(cell for cell in report if cell['dimension'] == 'complete_vs_bounded')['status'] == 'unresolved'


@pytest.mark.parametrize('cell', [('S2.99', 'complete_vs_bounded'), ('S2.4', 'arbitrary')])
def test_deferral_rejects_undeclared_cells(cell):
    with pytest.raises(PairUnavailable, match='deferred cell'):
        list(iter_pairs([], {}, load_case_specs(), templates_by_case={}, deferred_cells=[cell]))
