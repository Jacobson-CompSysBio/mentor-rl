"""Canonical contrast requests preserve validated trajectories and honest routing."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_pair_requests_v2 as requests
from runtime.world_model import s2_release_assembly_v2 as release

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('number', range(1, 14))
def test_every_original_family_task_interface_roundtrips(number):
    directory = ROOT / f'data/world_model_v4/diagnostics/s2_v2_s2_{number}_rollout'
    with (directory / 'rows.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            check = json.loads(line)
            if check['disposition'] == 'editable':
                row = json.loads(raw)
                break
    with (directory / 'plans.jsonl').open() as stream:
        plan = next(item['plan'] for line in stream if (item := json.loads(line))['plan']['plan_id'] == check['plan_id'])
    actual, receipt = requests.apply_request(row, plan)
    assert requests.validate_request(actual, row, plan) == receipt
    assert requests.parse_request(actual) == requests.literal_task(plan)


@pytest.fixture(scope='module')
def source():
    directory = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_8_rollout'
    with (directory / 'rows.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            check = json.loads(line)
            if check['disposition'] == 'editable':
                row = json.loads(raw)
                break
    with (directory / 'plans.jsonl').open() as stream:
        plan = next(item['plan'] for line in stream if (item := json.loads(line))['plan']['plan_id'] == check['plan_id'])
    baseline = json.loads((ROOT / release.BASELINE).read_text())
    return row, plan, check, baseline['contract_routes']


def test_overlay_is_deterministic_literal_only_and_does_not_mutate_source(source):
    row, plan, _, _ = source
    before_row, before_plan = requests.row_wire(row), json.dumps(plan)
    actual, receipt = requests.apply_request(row, plan)
    assert requests.apply_request(row, plan) == (actual, receipt)
    assert requests.row_wire(row) == before_row and json.dumps(plan) == before_plan
    assert actual['row_id'] != row['row_id']
    literal = requests.parse_request(actual)
    assert set(literal) == {'request', 'options', 'framing', 'workflow_target'}
    assert literal == {key: plan['task'][key] for key in literal}
    assert 'case_id' not in literal and 'answer_fields' not in literal and 'family' not in literal
    assert actual['messages'][:2] == row['messages'][:2] and actual['messages'][3:] == row['messages'][3:]
    assert actual['tools'] == row['tools']
    assert {key: value for key, value in actual['metadata'].items() if key != 'contrastive_request'} == row['metadata']
    assert receipt['valid'] and receipt['non_request_fields_unchanged'] and receipt['literal_task_verified']


def test_source_wire_survives_sorted_receipt_serialization(source):
    row, plan, _, _ = source
    actual, receipt = requests.apply_request(row, plan)
    serialized = json.loads(release.encoded(receipt))
    restored = json.loads(serialized['source_row_json'])
    assert requests.row_wire(restored) == requests.row_wire(row)
    assert release.encoded(requests.validate_request(actual, restored, serialized['plan_task'])) == release.encoded(receipt)


@pytest.mark.parametrize('mutation', ['request_prose', 'answer', 'reasoning', 'observation', 'metadata',
                                      'row_id', 'source_hash', 'task_hash', 'tool_order'])
def test_overlay_rejects_every_unapproved_change(source, mutation):
    row, plan, _, _ = source
    actual, _ = requests.apply_request(row, plan)
    if mutation == 'request_prose':
        actual['messages'][2]['content'] += ' Please elaborate.'
    elif mutation == 'answer':
        actual['messages'][-1]['content']['summary'] += ' Added assertion.'
    elif mutation == 'reasoning':
        actual['messages'][-1]['thinking'] += ' Added reasoning.'
    elif mutation == 'observation':
        actual['messages'][1]['content'] += ' '
    elif mutation == 'metadata':
        actual['metadata']['split_unit'] = 'changed'
    elif mutation == 'row_id':
        actual['row_id'] += 'changed'
    elif mutation in ('source_hash', 'task_hash'):
        field = 'source_row_sha256' if mutation == 'source_hash' else 'task_sha256'
        actual['metadata']['contrastive_request'][field] = '0' * 64
    else:
        tool = actual['tools'][0]['function']
        actual['tools'][0]['function'] = dict(reversed(list(tool.items())))
    with pytest.raises(ValueError):
        requests.validate_request(actual, row, plan)


def test_forged_plan_cannot_add_or_change_literal_facts(source):
    row, plan, _, _ = source
    changed = deepcopy(plan)
    changed['task']['request']['gene_id'] = 'ENSG99999999999'
    with pytest.raises(ValueError, match='original row interpretation'):
        requests.apply_request(row, changed)
    changed = deepcopy(plan)
    changed['task']['options']['new_fact'] = 42
    with pytest.raises(ValueError, match='original row interpretation'):
        requests.apply_request(row, changed)


def test_protected_rows_and_stacked_overlays_are_forbidden(source):
    row, plan, _, _ = source
    protected = deepcopy(row)
    protected['metadata']['catalog_case_id'] = 'S2.8.8'
    with pytest.raises(ValueError, match='editable S2 training'):
        requests.apply_request(protected, plan)
    actual, _ = requests.apply_request(row, plan)
    with pytest.raises(ValueError, match='cannot be stacked'):
        requests.apply_request(actual, plan)


def test_assembly_requires_additive_overlay_proof_and_honest_source_flags(source):
    row, plan, original_check, routes = source
    actual, receipt = requests.apply_request(row, plan)
    raw = requests.row_wire(actual)
    check = original_check | {'row_id': actual['row_id'], 'model_trace_sha256': requests.model_trace_sha256(actual),
        'output_raw_sha256': hashlib.sha256(raw).hexdigest(), 'request_overlay_validation': receipt,
        'source_row_original_family_validator_passed': True, 'original_family_validator_passed': False}
    verified, _ = release.checked_training_row(raw, check, routes)
    assert verified == actual
    for change in ({'original_family_validator_passed': True}, {'source_row_original_family_validator_passed': False},
                   {'request_overlay_validation': None}):
        with pytest.raises(ValueError, match='additive-contract routing'):
            release.checked_training_row(raw, check | change, routes)
    corrupt = deepcopy(check)
    corrupt['request_overlay_validation']['source_row']['row_id'] = 'changed'
    with pytest.raises(ValueError, match='receipt is detached'):
        release.checked_training_row(raw, corrupt, routes)
