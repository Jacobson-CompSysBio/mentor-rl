"""The 64-row pagination exception cannot change answers or other examples."""
from copy import deepcopy
import json

import pytest

from runtime.world_model import s2_7_pagination_repair_v3 as repair
from runtime.world_model.s2_case_specs_v2 import load_case_specs
from scripts.build_world_model_s2_reasoning_v3 import BASELINE, ROOT, read_training_row, select_inventory
from scripts.freeze_world_model_s2_baseline import Inputs


@pytest.fixture(scope='module')
def repaired():
    baseline, bundle = json.loads(BASELINE.read_text()), load_case_specs()
    context = repair.reasoning.prepare_context(baseline, bundle)
    selected = select_inventory(Inputs(ROOT), baseline, 'S2.7')
    rows, cache = [], {}
    with (ROOT / baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
        for record in selected:
            if record['row_id'] in repair.authorized_row_ids():
                old = read_training_row(source, record, 'S2.7')
                new, plan = repair.repair_row(old, context, bundle, cache)
                rows.append((old, new, plan))
    return rows, context, bundle


def test_all_64_replay_natively_with_four_calls_and_exact_semantics(repaired):
    rows, _, _ = repaired
    assert len(rows) == 64
    assert {old['row_id'] for old, _, _ in rows} == repair.authorized_row_ids()
    for old, new, plan in rows:
        assert len(plan['tool_events']) == 4
        assert old['messages'][:3] == new['messages'][:3]
        assert old['messages'][-1]['content']['result'] == new['messages'][-1]['content']['result']
        assert 'Count one per distinct member of [' in new['messages'][-1]['thinking']
        assert [m['content']['result']['collection']['returned_count']
                for m in new['messages'] if m['role'] == 'tool'] == [1, 1, 1, 1]
        provenance = new['messages'][-1]['content']['provenance']['graph']
        old_provenance = old['messages'][-1]['content']['provenance']['graph']
        assert provenance == [old_provenance[i] for i in (0, 2, 3, 5)]


@pytest.mark.parametrize('mutation', ['question', 'harness', 'metadata', 'result', 'summary', 'cursor', 'weight', 'provenance'])
def test_delta_rejects_changes_outside_authorized_projection(repaired, mutation):
    old, new, _ = repaired[0][0]
    altered = deepcopy(new)
    if mutation == 'question':
        altered['messages'][2]['content'] += ' changed'
    elif mutation == 'harness':
        altered['messages'][1]['content'] += ' '
    elif mutation == 'metadata':
        altered['metadata']['shared_count'] += 1
    elif mutation == 'result':
        altered['messages'][-1]['content']['result']['shared_neighbor_count'] += 1
    elif mutation == 'summary':
        altered['messages'][-1]['content']['summary'] += ' changed'
    elif mutation == 'cursor':
        altered['messages'][4]['content']['result']['collection']['next_cursor'] = 'wrong-cursor'
    elif mutation == 'weight':
        altered['messages'][4]['content']['result']['neighbors'][0]['weight'] += 1
    else:
        altered['messages'][-1]['content']['provenance']['graph'].pop()
    with pytest.raises(ValueError, match='authorized.*delta'):
        repair.validate_repair_delta(old, altered)


def test_delta_rejects_unauthorized_row_id(repaired):
    old, new, _ = deepcopy(repaired[0][0])
    old['row_id'] = new['row_id'] = 'not-an-authorized-row'
    with pytest.raises(ValueError, match='not authorized'):
        repair.validate_repair_delta(old, new)


def test_independent_validator_rejects_corrupt_regenerated_evidence(repaired):
    rows, context, bundle = repaired
    _, new, plan = deepcopy(rows[0])
    plan['tool_events'][0]['response']['result']['neighbors'][0]['weight'] += 1
    with pytest.raises(ValueError):
        repair.reasoning.validate_execution(plan, new, context, bundle)
