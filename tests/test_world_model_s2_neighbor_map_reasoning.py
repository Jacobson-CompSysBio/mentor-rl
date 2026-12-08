"""Guard decision semantics, split boundaries, and future-evidence independence."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_neighbor_map_reasoning as reasoning
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_3_corpus import gene_group
from runtime.world_model.s2_reasoning_checks_v4 import unseen_values
from scripts.build_world_model_s2_family_candidate import checked_path
from scripts.build_world_model_s2_reasoning_v3 import without_thinking

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def examples():
    bundle = load_case_specs()
    baseline = json.loads((ROOT / bundle['baseline']['path']).read_text())
    context = reasoning.prepare_context(baseline, bundle)
    cache, result = {}, {}
    source = ROOT / 'data/world_model_v4/diagnostics/s2_v4_s2_4_reasoning/rows.jsonl'
    for line in source.open():
        row = json.loads(line)
        case = row['metadata']['catalog_case_id']
        if case not in result:
            revised, plan = reasoning.adapt_row(row, context, bundle, cache)
            result[case] = row, revised, plan
        if len(result) == len(reasoning.CASE_IDS):
            break
    return result, context, bundle


def test_all_types_preserve_the_native_task_and_have_no_unseen_values(examples):
    cases, _, _ = examples
    assert set(cases) == set(reasoning.CASE_IDS)
    for old, revised, _ in cases.values():
        assert without_thinking(old) == without_thinking(revised)
        assert not unseen_values(revised)


def test_incident_remains_valid_on_mixed_representations(examples):
    _, row, plan = examples[0]['S2.4.9']
    text = row['messages'][3]['thinking']
    assert 'the requested direction is incident' in text
    assert 'Incident is valid throughout' in text
    assert 'store directed arcs' in text and 'store unordered edges' in text
    assert plan['turns'][0]['missing_work']['next_call']['arguments']['direction'] == 'incident'


def test_normalization_uses_manifest_order_and_removes_duplicates(examples):
    _, revised, plan = examples[0]['S2.4.1']
    selected = reasoning.request_scope(plan)
    original = plan['task']['request']['layer_scope']['layer_ids']
    assert len(original) > len(set(original))
    assert selected == plan['turns'][0]['missing_work']['next_call']['arguments']['layer_scope']['layer_ids']
    assert len(selected) == len(set(selected))
    assert reasoning.native.scope_text(plan['task']['request']) not in revised['messages'][-1]['thinking']


def test_real_direction_conflict_defers_and_empty_valid_map_still_acquires(examples):
    cases, _, _ = examples
    conflict = cases['S2.4.21'][1]
    valid = cases['S2.4.10'][1]
    assert conflict['messages'][-1]['content']['status'] == 'invalid_input'
    assert not any('tool_call' in m for m in conflict['messages'])
    assert 'direction out' in valid['messages'][3]['thinking']
    assert any('tool_call' in m for m in valid['messages'])
    assert valid['messages'][-1]['content']['status'] == 'resolved'


def test_complete_request_does_not_reuse_an_insufficient_saved_bound(examples):
    cases, _, _ = examples
    incomplete = cases['S2.4.12'][1]
    sufficient = cases['S2.4.13'][1]
    assert any('tool_call' in m for m in incomplete['messages'])
    assert not any('tool_call' in m for m in sufficient['messages'])
    assert 'does not cover every requested neighbor' in incomplete['messages'][3]['thinking']


def test_future_responses_cannot_change_initial_reasoning(examples):
    plan = deepcopy(examples[0]['S2.4.15'][2])
    before = reasoning.render_turn(plan, 0)
    for record in plan['records']:
        if record['available_at'] > 0:
            record['observation']['result'] = {'future_secret': 'never visible'}
    for event in plan['tool_events']:
        event['response'] = {'status': 'invented_future_failure'}
    assert reasoning.render_turn(plan, 0) == before


def test_validation_keeps_its_split_and_non_reasoning_fields(examples):
    _, context, bundle = examples
    source = ROOT / 'data/world_model_v4/diagnostics/s2_v4_validation_s2_4_reasoning/rows.jsonl'
    with source.open() as stream:
        row = json.loads(next(stream))
    revised, _ = reasoning.adapt_row(row, context, bundle, {})
    assert revised['metadata']['split'] == 'validation'
    assert without_thinking(row) == without_thinking(revised)


def test_authoring_rejects_test_rows_and_test_paths(examples):
    cases, context, bundle = examples
    row = deepcopy(cases['S2.4.1'][0])
    row['metadata']['split'] = 'test'
    with pytest.raises(ValueError, match='train and validation only'):
        reasoning.adapt_row(row, context, bundle, {})
    with pytest.raises(ValueError, match='test bodies are sealed'):
        checked_path('data/world_model_v4/corpora/anything/test.jsonl')


def test_semantic_identity_ignores_wording_and_repeated_scope_positions(examples):
    original = examples[0]['S2.4.1'][0]
    variant = deepcopy(original)
    variant['messages'][2]['content'] = 'A different wording.'
    variant['metadata']['layer_scope']['layer_ids'].reverse()
    assert reasoning.semantic_key(original) == reasoning.semantic_key(variant)
    variant['metadata']['direction'] = 'in'
    assert reasoning.semantic_key(original) != reasoning.semantic_key(variant)


def test_new_subject_is_rebuilt_and_stays_in_training(examples):
    cases, context, bundle = examples
    original = cases['S2.4.1'][0]
    options = {'seed': 20261124, 'source_attempts_per_type': 2048, 'maximum_displayed_neighbors': 8,
               'request_indices': [0, 1, 2, 3], 'wrapper_indices': [7]}
    candidate = next(reasoning.replacement_candidates('S2.4.1', context, options, [original]))
    assert candidate['metadata']['gene_id'] != original['metadata']['gene_id']
    assert reasoning.semantic_key(candidate) != reasoning.semantic_key(original)
    assert gene_group(candidate['metadata']['gene_id'], candidate['metadata']['selection_seed'])[1] == 'train'
    revised, _ = reasoning.adapt_row(candidate, context, bundle, {})
    assert without_thinking(candidate) == without_thinking(revised)
    assert not unseen_values(revised)


def test_bounded_map_sampling_caps_the_displayed_prefix_instead_of_the_full_population(examples):
    cases, context, bundle = examples
    original = cases['S2.4.11'][0]
    options = {'seed': 20261124, 'source_attempts_per_type': 2048, 'maximum_displayed_neighbors': 8,
               'request_indices': [0, 1, 2, 3], 'wrapper_indices': [7]}
    candidate = next(reasoning.replacement_candidates('S2.4.11', context, options, [original]))
    result = candidate['messages'][-1]['content']['result']
    assert candidate['metadata']['unique_neighbor_count'] > options['maximum_displayed_neighbors']
    assert 0 < len(result['neighbors']) <= options['maximum_displayed_neighbors']
    assert result['collection']['complete'] is False
    assert any(len(support['edges']) == 2 for row in result['neighbors'] for support in row['supporting_layers'])
    revised, _ = reasoning.adapt_row(candidate, context, bundle, {})
    assert not unseen_values(revised)
