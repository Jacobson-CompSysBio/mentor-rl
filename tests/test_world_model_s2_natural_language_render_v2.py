"""Behavioral checks for readable, lossless reasoning rather than JSON dumps."""
from copy import deepcopy
import json

import pytest

from runtime.world_model.s2_natural_language_v2 import (
    NaturalLanguageRenderError, SOURCE_PREFIXES, parse_reasoning,
    quote_literal, render_reasoning, render_slots,
)
from runtime.world_model.s2_natural_language_grammar_v2 import SLOTS
from runtime.world_model.s2_natural_language_validation_v2 import validate_natural_language


def payloads(operation='exact_shared_neighbors'):
    return dict(zip(SLOTS, (
        {'operation': operation, 'framing': 'direct'},
        [], [], {'next_call': None, 'issue_code': None},
        {'steps': []},
        {'kind': 'stop', 'reason': 'The complete set answers the standalone request.'},
    )))


def old_text(family, slots):
    return '\n'.join(prefix + json.dumps(slots[slot], ensure_ascii=False, separators=(',', ':')) + '.'
                     for slot, prefix in zip(SLOTS, SOURCE_PREFIXES[family]))


def rendered(family, slots):
    old = old_text(family, slots)
    new = render_reasoning(family, old)
    receipt = validate_natural_language(family, old, new)
    assert receipt['exact_fact_preservation'] is True
    return new


@pytest.mark.parametrize('family,operation', [
    ('S2.1', 'edge'), ('S2.2', 'multiplex_edge_predicate'),
    ('S2.3', 'directional_neighbors'), ('S2.4', 'multiplex_neighbor_map'),
    ('S2.5', 'containing_layers'), ('S2.6', 'layer_membership_partition'),
    ('S2.7', 'exact_shared_neighbors'), ('S2.8', 'distinct_neighbor_degree'),
    ('S2.9', 'induced_subgraph'), ('S2.10', 'connected_components'),
    ('S2.11', 'path_support'), ('S2.12', 'membership_support'), ('S2.13', 'edge_support'),
])
def test_all_families_have_explicit_operation_and_source_contract(family, operation):
    slots = payloads(operation)
    result = rendered(family, slots)
    assert len(result.split('\n')) == 6
    assert '"operation"' not in result
    assert 'Stop here. The complete set answers the standalone request.' in result
    assert 'not selected at this prefix' in result
    assert 'none required' not in result
    assert parse_reasoning(family, old_text(family, slots)) == slots


def test_paging_preserves_empty_middle_page_truncation_and_exact_ids():
    slots = payloads()
    prefix = 'ev_s27_0123456789abcdef0123456789abcdef_'
    slots['evidence_inventory'] = [
        [[prefix + suffix], {'role': 0, 'direction': 'in'}, 'truncated', True, True,
         {'returned_count': count, 'next_page': has_cursor}]
        for suffix, count, has_cursor in [('01', 1, True), ('2', 0, True), ('3', 1, False)]
    ]
    result = rendered('S2.7', slots)
    assert f'ID prefix "{prefix}" followed by the exact suffix <n>' in result
    assert 'observation A01' in result
    assert 'observation A2' in result
    assert result.count('It is truncated') == 3
    assert result.count('with a continuation cursor') == 2
    assert result.count('without a continuation cursor') == 1
    assert 'is complete' not in result
    assert 'No next page remains' not in result
    assert 'returning 0 items' in result


def test_observed_acquisition_is_not_narrated_as_new_call():
    slots = payloads('membership_support')
    slots['evidence_inventory'] = [{
        'operation': 'get_nodes_by_layer', 'status': 'resolved',
        'graph_version_relation': 'different', 'used': False,
        'observed': {'layer_gene_ids': [], 'layer_gene_count': 0},
    }]
    result = rendered('S2.12', slots)
    evidence = result.split('\n')[2]
    assert 'This observation comes from "get_nodes_by_layer"' in evidence
    assert 'Acquire layer membership' not in evidence
    assert 'The graph version differs' in evidence
    assert 'not used by the current proof' in evidence


def test_claim_negation_and_unknown_are_distinct_from_empty_results():
    slots = payloads('edge_support')
    slots['derivation'] = {'supported_result': {
        'edge_exists': None, 'weight': None, 'missing_gene_ids': [],
        'claim_cards': [{'claim': 'causal_effect', 'claim_supported': False,
                         'supported_claims': [], 'unsupported_claims': ['causal_effect']}],
    }}
    result = rendered('S2.13', slots)
    assert 'unknown' in result
    assert 'This claim is not supported' in result
    assert 'No edge is recorded in this scope' not in result
    assert 'This scope supports none' in result


def test_sets_and_roles_preserve_order_and_do_not_invent_observation_members():
    slots = payloads()
    members = ['ENSG00000100811', 'ENSG00000141867']
    slots['derivation'] = {'steps': [
        {'operation': 'set_union', 'member_sets': [members], 'members': members},
        {'operation': 'set_intersection', 'member_sets': [members, members[::-1]], 'members': members},
    ], 'shared_neighbors': members}
    result = rendered('S2.7', slots)
    assert 'Form the union of the operand sets' in result
    assert 'Intersect the operand sets' in result
    assert 'list A' in result
    assert result.split('\n')[2] == 'Evidence. none.'
    assert '1) Form' in result and '2) Intersect' in result


def test_exact_percentile_precision_and_threshold_remain_visible():
    slots = payloads('distinct_neighbor_degree')
    slots['derivation'] = {'steps': [
        {'operation': 'exact_percentile', 'rank_support': {
            'lower_degree_count': 0, 'equal_degree_count': 780, 'population_count': 19033},
         'percentile': 2.046553},
        {'operation': 'compare_exact_percentile_inclusively', 'threshold_percentile': 95, 'hub_like': False},
    ], 'value': 1.0}
    result = rendered('S2.8', slots)
    assert '2.046553' in result and '19033' in result and '780' in result
    assert 'inclusive hub threshold is not met' in result
    assert 'This gives 1.0' in result


def test_unknown_scientific_continuation_stays_unspecified():
    slots = payloads('path_support')
    slots['decision'] = {'kind': 'continue', 'status': 'resolved',
                         'workflow_target': 'user-requested continuation (later operation unspecified)',
                         'continuation_scope': 'The user requests continuation; a later scientific operation is unspecified.'}
    result = rendered('S2.11', slots)
    assert 'a later scientific operation is unspecified.' in result
    assert 'shortest' not in result
    slots['decision'] = {'kind': 'defer', 'workflow_target': None, 'reason': 'UNRESOLVED_IDENTITY'}
    deferred = rendered('S2.11', slots)
    assert 'Continue toward' not in deferred
    assert 'The workflow target is not specified' in deferred


def test_literals_escape_only_strings_and_aliases_reset_every_turn():
    special = 'a "literal" with \\ slash\nnextline\tend'
    assert json.loads(quote_literal(special)) == special
    slots = payloads('edge')
    slots['request']['literal_request'] = {'multiplex_id': 's2_dataset_test_long_identifier', 'gene_id': special}
    slots['derivation']['supported_result'] = {'multiplex_id': 's2_dataset_test_long_identifier'}
    first = rendered('S2.1', slots)
    second = rendered('S2.1', deepcopy(slots))
    assert first == second
    assert first.count('multiplex A ("s2_dataset_test_long_identifier")') == 1
    assert '\\nnextline' in first


def test_new_unreviewed_fields_operations_and_bad_source_fail_closed():
    slots = payloads()
    slots['request']['unreviewed_new_field'] = 1
    with pytest.raises(NaturalLanguageRenderError, match='unrecognized source field'):
        render_slots('S2.7', slots)
    slots = payloads('invented_operation')
    with pytest.raises(NaturalLanguageRenderError, match='unrecognized operation'):
        render_slots('S2.7', slots)
    with pytest.raises(NaturalLanguageRenderError):
        parse_reasoning('S2.7', old_text('S2.7', payloads()) + '\nExtra conclusion.')
    with pytest.raises(NaturalLanguageRenderError):
        parse_reasoning('S2.7', old_text('S2.7', payloads()).replace('"operation":', '"operation":"edge","operation":', 1))


@pytest.mark.parametrize('mode', ['complete', 'top_k'])
def test_selection_bound_flag_does_not_fabricate_unchecked_coverage(mode):
    slots = payloads('multiplex_edge_predicate')
    slots['request']['literal_request'] = {'mode': mode, 'top_k': 1 if mode == 'top_k' else None}
    slots['derivation'] = {'derivations': [{
        'operation': 'select_qualifying_layers_in_manifest_order',
        'all_checked': False,
        'coverage': {'operation': 'layer_edge_checks',
                     'requested_layer_ids': ['TFs:brain'], 'checked_layer_ids': ['TFs:brain'], 'unchecked_layer_ids': []},
    }]}
    result = rendered('S2.2', slots)
    assert 'Apply the requested selection mode to the qualifying checked layers' in result
    assert 'remain unchecked' not in result
    assert 'This observation comes from "layer_edge_checks"' not in result
    assert 'The coverage operation is "layer_edge_checks"' in result


def test_aliases_do_not_merge_signed_zero_or_numeric_types():
    slots = payloads('edge_support')
    slots['evidence_inventory'] = [
        {'operation': 'get_edge', 'observed': {'weight': -0.0, 'gene_id': 'ENSG00000100811'}},
        {'operation': 'get_edge', 'observed': {'weight': 0.0, 'gene_id': 'ENSG00000100811'}},
    ]
    slots['derivation'] = {'computed_result': {'weight': -0.0, 'gene_id': 'ENSG00000100811'}}
    result = rendered('S2.13', slots)
    assert 'edge weight is -0.0' in result
    assert 'edge weight is 0.0' in result
