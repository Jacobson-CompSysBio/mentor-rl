"""Frozen S2.4 source groups, factual rendering, and adversarial proof checks."""

from copy import deepcopy
from dataclasses import asdict
import ast
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_4_trace_rollout_v2 as adapter
from runtime.world_model import s2_4_trace_validation_v2 as validator
from runtime.world_model import s2_4_trace_render_v2 as renderer
from runtime.world_model.s2_case_specs_v2 import load_case_specs, fingerprint, encoded
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import tokenize_row
from scripts.freeze_world_model_s2_baseline import Inputs
from scripts.build_world_model_s2_family_rollout import select_inventory, read_training_row

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def state():
    baseline = json.loads((ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json').read_bytes())
    bundle = load_case_specs()
    inventory = select_inventory(Inputs(ROOT), baseline, 'S2.4')
    rows = {}
    train = (ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with train.open('rb') as stream:
        for record in inventory:
            row = read_training_row(stream, record, 'S2.4')
            task, observations = adapter.literal_task(row)
            key = fingerprint([asdict(task), observations, adapter.acquisition_labels(row)])
            rows.setdefault(key, row)
    context = adapter.prepare_context(baseline, bundle)
    return baseline, bundle, inventory, rows, context


@pytest.fixture(scope='module')
def adapted(state):
    _, bundle, _, rows, context = state
    return {key: adapter.adapt_row(row, context, bundle) for key, row in rows.items()}


def example(adapted, case):
    return next(item for item in adapted.values() if item['plan']['case_id'] == case)


def reseal(plan):
    plan['plan_id'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_id'})
    return plan


def without_thinking(row):
    row = deepcopy(row)
    for message in row['messages'][3:]:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return row


def test_frozen_editability_and_quota(state):
    baseline, bundle, records, rows, _ = state
    assert len(records) == 17 * 512
    assert {record['case_id'] for record in records} == set(adapter.CASE_IDS)
    assert sum(c['family'] == 'S2.4' and c['disposition'] == 'protected' for c in baseline['cases']) == 7
    assert len(rows) == 260
    for case in adapter.CASE_IDS:
        chosen = [r for r in records if r['case_id'] == case]
        expected = next(c for c in baseline['cases'] if c['case_id'] == case)
        assert len(chosen) == expected['training_rows'] == 512
        assert hashlib.sha256(b''.join(bytes.fromhex(r['raw_row_sha256']) for r in chosen)).hexdigest() == expected['raw_rows_sha256']


@pytest.mark.parametrize('case', adapter.CASE_IDS)
def test_every_literal_evidence_acquisition_group_preserves_trajectory(case, state, adapted):
    _, _, _, rows, context = state
    for key, old in rows.items():
        if old['metadata']['catalog_case_id'] != case:
            continue
        result = adapted[key]
        assert without_thinking(result['row']) == without_thinking(old)
        assert result['row']['messages'][-1]['content'] == old['messages'][-1]['content']
        assert result['validation']['valid'] and result['validation']['independent'] and result['validation']['source_verified']
        assert all(m['thinking'] for m in result['row']['messages'][3:] if m['role'] == 'assistant')
        assert any(a.get('thinking') != b.get('thinking') for a, b in zip(old['messages'], result['row']['messages']) if a['role'] == 'assistant')
    assert context['rollout_stats']['row_validations'] >= 2


def test_all_distinct_groups_fit_full_wire_without_truncation(state, adapted):
    baseline, _, _, _, _ = state
    tokenizer = load_tokenizer(baseline['tokenizer'])
    for result in adapted.values():
        tokens = tokenize_row(result['row'], tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
        assert 0 < len(tokens['input_ids']) <= 8192
        assert 0 < sum(tokens['completion_mask']) < len(tokens['input_ids'])


@pytest.mark.parametrize('case', ('S2.4.14', 'S2.4.16', 'S2.4.20'))
def test_failed_native_inputs_keep_explicit_checked_and_unchecked_coverage(case, adapted):
    plan = example(adapted, case)['plan']
    coverage = plan['terminal']['result']['coverage']
    assert coverage['operation'] == 'neighbor_collections'
    assert coverage['checked_inputs'] and coverage['unchecked_inputs']
    assert coverage['requested_inputs'] == coverage['checked_inputs'] + coverage['unchecked_inputs']
    assert plan['terminal']['continuation_decision'] == 'defer'


def test_bounded_unknown_total_is_not_counted_as_exhaustive(adapted):
    plan = example(adapted, 'S2.4.17')['plan']
    result = plan['terminal']['result']
    assert result['unique_neighbor_count'] is None
    assert result['collection']['total_count'] is None
    assert result['collection']['complete'] is False


def test_undefined_native_direction_defers_without_call(adapted):
    plan = example(adapted, 'S2.4.21')['plan']
    assert not plan['tool_events']
    assert plan['terminal']['status'] == 'invalid_input'
    assert plan['terminal']['result']['issue_code'] == 'DIRECTION_UNAVAILABLE'


def test_stale_evidence_remains_visible_and_inapplicable(adapted):
    plan = example(adapted, 'S2.4.24')['plan']
    item = plan['turns'][0]['evidence_inventory'][0]
    assert item['graph_version_relation'] == 'different'
    assert item['used_by_policy'] is False
    assert plan['tool_events']


def test_raw_duplicate_scope_is_preserved_and_source_call_is_canonical(adapted):
    plan = example(adapted, 'S2.4.1')['plan']
    raw = plan['task']['request']['layer_scope']
    call_scope = plan['tool_events'][0]['call']['arguments']['layer_scope']
    assert len(raw['layer_ids']) == 3 and len(call_scope['layer_ids']) == 2
    assert set(raw['layer_ids']) == set(call_scope['layer_ids'])
    assert plan['scope_normalization']['raw_scope'] == raw
    assert plan['scope_normalization']['canonical_scope'] == call_scope


def test_forged_scope_equivalence_is_rejected(state, adapted):
    _, bundle, _, _, context = state
    plan = deepcopy(example(adapted, 'S2.4.1')['plan'])
    plan['scope_normalization']['canonical_scope']['layer_ids'].pop()
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(plan), context, bundle)


@pytest.mark.parametrize('mutation', ('future', 'result', 'call', 'identity', 'retry', 'transport', 'terminal', 'derivation'))
def test_independent_checker_rejects_forged_resealed_plans(mutation, state, adapted):
    _, bundle, _, _, context = state
    case = 'S2.4.15' if mutation == 'retry' else 'S2.4.18'
    plan = deepcopy(example(adapted, case)['plan'])
    if mutation == 'future':
        plan['turns'][0]['visible_record_ids'].append(plan['records'][-1]['record_id'])
    elif mutation == 'result':
        plan['turns'][-1]['result']['unique_neighbor_count'] += 1
    elif mutation == 'call':
        plan['tool_events'][0]['call']['arguments']['gene_id'] = 'ENSG00000000000'
    elif mutation == 'identity':
        plan['acquisition_labels'][-1] = 'ev_forged'
    elif mutation == 'retry':
        plan['turns'][1]['decision']['kind'] = 'call'
    elif mutation == 'transport':
        plan['transport']['page_size'] = 2
    elif mutation == 'terminal':
        plan['terminal']['result']['neighbors'] = []
    elif mutation == 'derivation':
        node = next(n for n in plan['turns'][-1]['derivations'] if n['operation'] == 'list_length')
        node['output'] += 1
        node['derivation_id'] = fingerprint({k: v for k, v in node.items() if k != 'derivation_id'})
    with pytest.raises(ValueError):
        validator.validate_rollout_plan(reseal(plan), context, bundle)


@pytest.mark.parametrize('mutation', ('append', 'replace', 'future'))
def test_renderer_rejects_extra_prose_changed_members_and_future_prefix(mutation, adapted):
    item = example(adapted, 'S2.4.18')
    slots = deepcopy(item['slots'])
    if mutation == 'append':
        slots[0]['decision'] += ' The source proves an additional connection.'
    elif mutation == 'replace':
        slots[-1]['derivation'] = slots[-1]['derivation'].replace('"value":2', '"value":3', 1)
    else:
        slots[0]['evidence_inventory'] = slots[-1]['evidence_inventory']
    with pytest.raises(ValueError):
        renderer.validate_render_plan(item['plan'], slots)


def test_checker_does_not_import_producer_compiler_or_renderer():
    tree = ast.parse(Path(validator.__file__).read_text())
    imports = [node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    assert not any(name and any(word in name for word in ('trace_rollout', 'trace_policy', 'trace_derivations', 'trace_render')) for name in imports)


def test_protected_and_heldout_authoring_is_rejected(state):
    _, _, _, rows, _ = state
    row = deepcopy(next(iter(rows.values())))
    row['metadata']['catalog_case_id'] = 'S2.4.5'
    with pytest.raises(ValueError):
        adapter.literal_task(row)
    row = deepcopy(next(iter(rows.values())))
    row['metadata']['split'] = 'test'
    with pytest.raises(ValueError):
        adapter.literal_task(row)
