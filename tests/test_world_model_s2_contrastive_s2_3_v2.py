"""Native mode contrasts retain the reviewed compound failure and its source."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_3_trace_rollout_v2 as adapter
from runtime.world_model.s2_case_specs_v2 import encoded, load_case_specs
from runtime.world_model.s2_contrastive_s2_3_v2 import construct_bounded_partner, iter_mode_pairs
from runtime.world_model.s2_contrastive_v2 import fixture_state, request_state


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def source_pair():
    bundle = load_case_specs()
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())
    context = adapter.prepare_context(baseline, bundle)
    anchor, partner = next(iter_mode_pairs([], context, minimum_sources=1))
    return bundle, context, anchor, partner


def test_native_mode_change_keeps_source_and_second_terminal_failure(source_pair):
    bundle, context, anchor, partner = source_pair
    frozen = encoded(anchor)
    left = adapter.adapt_row(anchor, context, bundle)
    right = adapter.adapt_row(partner, context, bundle)
    assert left['validation']['independent'] and right['validation']['independent']
    assert fixture_state(left['row']) == fixture_state(right['row'])
    before, after = request_state(left['row']), request_state(right['row'])
    assert sorted(key for key in before if before[key] != after[key]) == ['mode', 'top_k']
    for item in (left, right):
        events = item['plan']['tool_events']
        assert [event['call']['arguments']['direction'] for event in events] == ['in', 'out']
        assert [event['response']['status'] for event in events] == ['resolved', 'error']
        assert item['plan']['terminal']['result']['coverage']['unchecked_directions'] == ['out']
    assert encoded(anchor) == frozen


@pytest.mark.parametrize('field,value', [('split', 'test'), ('catalog_case_id', 'S2.3.1'),
                                       ('framing', 'direct'), ('variant', 'fresh')])
def test_constructor_rejects_unreviewed_envelopes_before_source_access(source_pair, field, value):
    _, _, anchor, _ = source_pair
    changed = deepcopy(anchor)
    changed['metadata'][field] = value
    with pytest.raises(ValueError, match='reviewed complete compound-failure training anchor'):
        construct_bounded_partner(changed, {})


@pytest.mark.parametrize('limit', [0, -1, True, 1.5])
def test_constructor_rejects_invalid_bounds_before_source_access(source_pair, limit):
    _, _, anchor, _ = source_pair
    with pytest.raises(ValueError, match='positive integer limit'):
        construct_bounded_partner(anchor, {}, top_k=limit)
