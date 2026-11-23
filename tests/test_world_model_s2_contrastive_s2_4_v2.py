"""Source and literal invariants for the additive editable S2.4 fixtures."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from runtime.world_model import s2_4_trace_rollout_v2 as adapter
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_contrastive_s2_4_v2 import build_row, iter_shared_source_pairs
from runtime.world_model.s2_contrastive_v2 import fixture_state, validate_pair
from runtime.world_model.s2_pair_requests_v2 import apply_request
from runtime.world_model.s2_production_cases_4_6 import _reword, validate_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source_pairs():
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())
    bundle = load_case_specs()
    context = adapter.prepare_context(baseline, bundle)
    pairs = list(iter_shared_source_pairs(context,
        dimensions={'standalone_vs_workflow', 'direction_and_representation'}, minimum_sources=2))
    return context, bundle, pairs


def test_shared_map_pairs_bind_distinct_native_fixtures_and_only_one_request_dimension(source_pairs):
    context, bundle, pairs = source_pairs
    seen = {'standalone_vs_workflow': set(), 'direction_and_representation': set()}
    for dimension, anchor, partner in pairs:
        before = deepcopy((anchor, partner))
        results = [adapter.adapt_row(row, context, bundle) for row in (anchor, partner)]
        assert all(result['validation']['source_verified'] for result in results)
        actual = [apply_request(result['row'], result['plan'])[0] for result in results]
        selector = 'framing' if dimension == 'standalone_vs_workflow' else 'direction'
        receipt = validate_pair(*actual, {'dimension': dimension, 'selector': selector}, bundle)
        assert receipt['changed_request_fields'] == [selector]
        assert fixture_state(actual[0]) == fixture_state(actual[1])
        assert (anchor, partner) == before
        seen[dimension].add(json.dumps(fixture_state(actual[0]), sort_keys=True))
        if selector == 'framing':
            scope = actual[0]['metadata']['layer_scope']['layer_ids']
            assert scope == actual[1]['metadata']['layer_scope']['layer_ids']
            assert len(scope) > len(set(scope))
    assert {key: len(value) for key, value in seen.items()} == {
        'standalone_vs_workflow': 2, 'direction_and_representation': 2}


def test_shared_source_constructor_forbids_protected_and_held_out_rows():
    with pytest.raises(ValueError, match='unsupported shared map case'):
        build_row({}, SimpleNamespace(split='train'), 'S2.4.9')
    with pytest.raises(ValueError, match='original training assignment'):
        build_row({}, SimpleNamespace(split='validation'), 'S2.4.1')


def test_original_case_predicate_still_rejects_wrong_framing(source_pairs):
    context, _, pairs = source_pairs
    row = deepcopy(pairs[0][1])
    row['metadata']['framing'] = 'step'
    with pytest.raises(ValueError):
        validate_row(row, context)


def test_original_diagnostic_contract_rejects_an_unapproved_bounded_request(source_pairs):
    context, _, pairs = source_pairs
    row = deepcopy(next(partner for dimension, _, partner in pairs
                        if dimension == 'direction_and_representation'))
    row['metadata'].update(mode='top_k', top_k=1)
    row['messages'][-1]['content']['result']['request'].update(mode='top_k', top_k=1)
    row = _reword(row, context, row['metadata']['wrapper_index'], row['metadata']['request_template_index'])
    with pytest.raises(ValueError, match='diagnostic does not preserve the unresolved request'):
        validate_row(row, context)
