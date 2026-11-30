"""Source-bound request edits beside an immutable protected training row."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_2_trace_rollout_v2 as family
from runtime.world_model.s2_case_specs_v2 import encoded, load_case_specs
from runtime.world_model.s2_contrastive_v2 import rebuild_partner, validate_pair
from runtime.world_model.s2_pair_requests_minimal_v2 import apply_request, validate_request


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source_pair():
    bundle = load_case_specs()
    baseline = json.loads((ROOT / bundle['baseline']['path']).read_bytes())
    rows = {}
    with (ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_2_rollout/rows.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            meta = row['metadata']
            if meta['catalog_case_id'] in ('S2.2.1', 'S2.2.9') and meta['request_template_index'] == 2:
                rows.setdefault(meta['catalog_case_id'], row)
            if len(rows) == 2:
                break
    context = family.prepare_context(baseline, bundle)
    anchor = rows['S2.2.1']
    ordinary = rebuild_partner(anchor, rows['S2.2.9'], context, selector='mode')
    adapted = family.adapt_row(ordinary, context, bundle)
    assert adapted['validation']['valid'] and adapted['validation']['independent']
    return bundle, anchor, adapted['row'], adapted['plan']


def test_minimal_partner_preserves_protected_anchor_and_all_non_request_bytes(source_pair):
    bundle, anchor, source, plan = source_pair
    anchor_before, source_before = encoded(anchor), encoded(source)
    actual, receipt = apply_request(source, plan, anchor)
    assert receipt == validate_request(actual, source, plan, anchor)
    assert receipt['protected_anchor_verified'] and receipt['non_request_fields_unchanged']
    assert 'bounded set (top_k=1)' in actual['messages'][2]['content']
    assert 'exactly (bounded selection)' in actual['messages'][2]['content']
    assert encoded(anchor) == anchor_before and encoded(source) == source_before
    restored = deepcopy(actual)
    restored['row_id'] = source['row_id']
    restored['messages'][2]['content'] = source['messages'][2]['content']
    del restored['metadata']['minimal_pair_request']
    assert encoded(restored) == source_before
    pair = validate_pair(anchor, actual, {'dimension': 'complete_vs_bounded', 'selector': 'mode'}, bundle)
    assert pair['protected_anchor'] and pair['changed_request_fields'] == ['mode', 'top_k']


@pytest.mark.parametrize('target', ['request', 'answer', 'marker'])
def test_rejects_unbound_changes_to_actual_partner(source_pair, target):
    _, anchor, source, plan = source_pair
    actual, _ = apply_request(source, plan, anchor)
    if target == 'request':
        actual['messages'][2]['content'] += ' Also guess causality.'
    elif target == 'answer':
        actual['messages'][-1]['content']['result']['uncomputed'] = 1
    else:
        actual['metadata']['minimal_pair_request']['anchor_row_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='beyond its exact selector edits'):
        validate_request(actual, source, plan, anchor)


def test_rejects_changed_protected_anchor_even_with_same_identity(source_pair):
    _, anchor, source, plan = source_pair
    changed = deepcopy(anchor)
    changed['messages'][2]['content'] += ' Please.'
    with pytest.raises(ValueError, match='exact frozen training bytes'):
        apply_request(source, plan, changed)


@pytest.mark.parametrize('field,value', [('top_k', 2), ('edge_query', 'source_to_target')])
def test_rejects_task_detached_from_validated_source(source_pair, field, value):
    _, anchor, source, plan = source_pair
    changed = deepcopy(plan)
    changed['task']['request'][field] = value
    with pytest.raises(ValueError, match='literal task differs'):
        apply_request(source, changed, anchor)


def test_rejects_stacked_minimal_request_overlays(source_pair):
    _, anchor, source, plan = source_pair
    actual, _ = apply_request(source, plan, anchor)
    with pytest.raises(ValueError, match='cannot be stacked'):
        apply_request(actual, plan, anchor)
