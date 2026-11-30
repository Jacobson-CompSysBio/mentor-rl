"""Publication independently binds a minimal partner to its frozen anchor."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_release_assembly_v2 as release

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def qualified_minimal():
    from runtime.world_model.s2_pair_requests_minimal_v2 import apply_request
    from runtime.world_model.s2_3_tokens import load_tokenizer
    from runtime.world_model.s2_production_adapter import tokenize_row
    directory = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_2_rollout'
    anchors, partners = {}, {}
    with (directory / 'rows.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            row, check = json.loads(raw), json.loads(line)
            meta = row['metadata']
            if meta['catalog_case_id'] not in ('S2.2.1', 'S2.2.9') or meta['request_template_index'] != 2:
                continue
            key = (meta['split_unit'], tuple(meta['gene_ids']), meta['wrapper_index'])
            (anchors if meta['catalog_case_id'] == 'S2.2.1' else partners)[key] = (row, check, raw)
    key = sorted(set(anchors) & set(partners))[0]
    anchor, _, anchor_raw = anchors[key]
    source, check, _ = partners[key]
    with (directory / 'plans.jsonl').open() as stream:
        plan = next(item['plan'] for line in stream if (item := json.loads(line))['plan']['plan_id'] == check['plan_id'])
    baseline = json.loads((ROOT / release.BASELINE).read_bytes())
    with (ROOT / release.BASELINE).with_name('train_inventory.jsonl').open() as stream:
        frozen = next(item for line in stream if (item := json.loads(line))['row_id'] == anchor['row_id'])
    actual, receipt = apply_request(source, plan, anchor)
    assert receipt['anchor_json'].encode() == anchor_raw
    tokenized = tokenize_row(actual, load_tokenizer(baseline['tokenizer']),
                             expected_split='train', contract_routes=baseline['contract_routes'])
    raw = release.row_bytes(actual)
    check = dict(check, row_id=actual['row_id'], output_raw_sha256=hashlib.sha256(raw).hexdigest(),
        model_trace_sha256=release.model_trace_sha256(actual), minimal_request_overlay_validation=receipt,
        original_family_validator_passed=False, source_row_original_family_validator_passed=True,
        revised_tokens=len(tokenized['input_ids']), assistant_tokens=sum(tokenized['completion_mask']))
    return raw, check, baseline['contract_routes'], {anchor['row_id']: frozen}


def test_minimal_request_publishes_only_against_exact_frozen_anchor(qualified_minimal):
    raw, check, routes, inventory = qualified_minimal
    row, tokens = release.checked_training_row(raw, check, routes, anchor_inventory=inventory)
    assert row['row_id'] == check['row_id'] and tokens <= 8192
    serialized = json.loads(release.encoded(check))
    assert release.checked_training_row(raw, serialized, routes, anchor_inventory=inventory) == (row, tokens)


@pytest.mark.parametrize('mutation', ['missing_inventory', 'editable_anchor', 'held_out_anchor',
    'wrong_anchor_bytes', 'wrong_anchor_identity', 'wrong_anchor_group', 'anchor_json_whitespace',
    'source_validator_false', 'actual_validator_true', 'missing_receipt', 'dual_receipts',
    'dual_markers', 'changed_source', 'changed_plan', 'changed_actual_answer'])
def test_minimal_request_cannot_bypass_source_or_protected_anchor_checks(qualified_minimal, mutation):
    raw, check, routes, inventory = deepcopy(qualified_minimal)
    frozen = next(iter(inventory.values()))
    receipt = check['minimal_request_overlay_validation']
    if mutation == 'missing_inventory':
        inventory = None
    elif mutation == 'editable_anchor':
        frozen['disposition'] = 'editable'
    elif mutation == 'held_out_anchor':
        frozen['split'] = 'test'
    elif mutation == 'wrong_anchor_bytes':
        frozen['raw_row_sha256'] = '0' * 64
    elif mutation == 'wrong_anchor_identity':
        frozen['model_trace_sha256'] = '0' * 64
    elif mutation == 'wrong_anchor_group':
        frozen['split_unit'] = 'changed'
    elif mutation == 'anchor_json_whitespace':
        receipt['anchor_json'] = ' ' + receipt['anchor_json']
    elif mutation == 'source_validator_false':
        check['source_row_original_family_validator_passed'] = False
    elif mutation == 'actual_validator_true':
        check['original_family_validator_passed'] = True
    elif mutation == 'missing_receipt':
        del check['minimal_request_overlay_validation']
    elif mutation == 'dual_receipts':
        check['request_overlay_validation'] = {}
    elif mutation == 'changed_source':
        source = json.loads(receipt['source_row_json'])
        source['messages'][-1]['thinking'] += ' Added reasoning.'
        receipt['source_row_json'] = release.row_bytes(source).decode()
    elif mutation == 'changed_plan':
        receipt['plan_task']['request']['top_k'] += 1
    else:
        row = json.loads(raw)
        if mutation == 'dual_markers':
            row['metadata']['contrastive_request'] = {'schema_version': 'invalid'}
        else:
            row['messages'][-1]['content']['summary'] += ' Added answer.'
        raw = release.row_bytes(row)
        check.update(output_raw_sha256=hashlib.sha256(raw).hexdigest(),
                     model_trace_sha256=release.model_trace_sha256(row))
    with pytest.raises(ValueError):
        release.checked_training_row(raw, check, routes, anchor_inventory=inventory)
