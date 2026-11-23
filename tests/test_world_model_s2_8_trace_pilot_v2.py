"""Actual frozen training inputs, source-backed union proofs, and preservation."""

from copy import deepcopy
import importlib
import io
import json
from pathlib import Path

import pytest

from runtime.world_model.s2_case_specs_v2 import load_case_specs
from runtime.world_model.s2_production_adapter import evaluation_target, flatten_row, tokenize_row
from runtime.world_model.s2_3_tokens import load_tokenizer
from scripts.freeze_world_model_s2_baseline import Inputs


ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
CASE_ID = 'S2.8.16'


@pytest.fixture(scope='module')
def adapter():
    return importlib.import_module('runtime.world_model.s2_8_trace_pilot_v2')


@pytest.fixture(scope='module')
def builder():
    return importlib.import_module('scripts.build_world_model_s2_8_trace_pilot')


@pytest.fixture(scope='module')
def baseline():
    return json.loads(BASELINE.read_bytes())


@pytest.fixture(scope='module')
def bundle():
    return load_case_specs()


@pytest.fixture(scope='module')
def inventory(builder, baseline):
    return builder.select_inventory(Inputs(ROOT), baseline, case_id=CASE_ID)


@pytest.fixture(scope='module')
def original(builder, baseline, inventory):
    path = (ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with path.open('rb') as stream:
        return builder.read_training_row(stream, inventory[0])


@pytest.fixture(scope='module')
def context(adapter, baseline, bundle):
    return adapter.prepare_context(baseline, bundle)


@pytest.fixture(scope='module')
def adapted(adapter, original, context, bundle):
    return adapter.adapt_row(deepcopy(original), context, bundle)


@pytest.fixture(scope='module')
def tokenizer(baseline):
    return load_tokenizer(baseline['tokenizer'])


def bytes_without_thinking(row):
    retained = deepcopy(row)
    for message in retained['messages']:
        if message['role'] == 'assistant':
            message['thinking'] = None
    return json.dumps(retained, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()


def test_inventory_selects_only_the_512_frozen_editable_training_rows(inventory, original, bundle):
    assert len(inventory) == 512
    assert len({record['row_id'] for record in inventory}) == len(inventory)
    assert original['metadata']['catalog_case_id'] == CASE_ID
    assert original['metadata']['split'] == 'train'
    spec = next(case for case in bundle['cases'] if case['case_id'] == CASE_ID)
    assert spec['disposition'] == 'editable'
    assert spec['baseline']['training_rows'] == len(inventory)


def test_adaptation_changes_only_current_assistant_reasoning(original, adapted):
    revised = adapted['row']
    assert list(revised) == list(original)
    assert bytes_without_thinking(revised) == bytes_without_thinking(original)
    assert evaluation_target(revised) == evaluation_target(original)
    assert revised['row_id'] == original['row_id']
    assert revised['messages'][-1]['thinking'] != original['messages'][-1]['thinking']
    assert adapted['validation']['valid'] is True
    assert adapted['validation']['independent'] is True
    assert adapted['validation']['source_verified'] is True


def test_literal_task_excludes_sampling_labels_and_targets(adapter, original):
    task, observations = adapter.literal_task(original)
    literal = original['metadata']['request']
    assert task.case_id == CASE_ID and task.split == 'train'
    assert task.request == {'gene_id': literal['gene'], **{key: value for key, value in literal.items() if key != 'gene'}}
    assert not ({'degree', 'membership', 'rank_support', 'result', 'answer'} & set(task.request))
    assert task.options == {}
    assert task.framing == 'direct' and task.workflow_target is None
    assert observations == json.loads(original['messages'][1]['content'])['observations']


def test_complete_native_lists_show_the_exact_deduplicated_union(original, adapted):
    observations = json.loads(original['messages'][1]['content'])['observations']
    native = [item for item in observations if item['operation'] == 'get_neighbors']
    assert len(native) > 1
    assert all(item['result']['collection']['complete'] is True for item in native)
    sets = [{item['gene_id'] for item in observation['result']['neighbors']} for observation in native]
    union = set().union(*sets)
    assert len(union) < sum(len(values) for values in sets)
    plan = adapted['plan']
    assert len(plan['turns']) == 1 and plan['tool_events'] == []
    turn = plan['turns'][0]
    assert turn['decision']['kind'] == 'stop'
    assert turn['result']['degree'] == len(union)
    assert turn['result'] == original['messages'][-1]['content']['result']
    assert all(turn['result'][key] is None for key in ('rank_support', 'degree_percentile', 'hub_like', 'hub_policy'))
    unions = [node for node in turn['derivations'] if node['operation'] == 'set_union']
    assert unions and any(node['output'] == sorted(union) for node in unions)
    count = next(node for node in turn['derivations'] if node['output_path'] == '/degree')
    assert count['operation'] == 'list_length'
    assert count['inputs'][0]['value'] == sorted(union)


def test_factual_slots_are_embedded_in_required_order(adapted):
    slots, = adapted['slots']
    thought = adapted['row']['messages'][-1]['thinking']
    positions = [thought.index(slots[key]) for key in
                 ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision') if slots[key]]
    assert positions == sorted(positions)
    assert 'The supplied observations are sufficient; no call is needed' not in thought
    assert 'The requested mode is complete' not in thought


def test_unchanged_original_family_validator_and_predicate_accept_the_revision(adapted, context):
    from runtime.world_model.s2_audit_cases_7_10 import matches
    from runtime.world_model.s2_production_context_7_10 import validate_row
    assert matches(CASE_ID, adapted['row']) is True
    validate_row(adapted['row'], context)


def test_seven_column_wire_and_complete_pinned_tokenization_survive(original, adapted, baseline, tokenizer):
    columns = flatten_row(adapted['row'], expected_split='train', contract_routes=baseline['contract_routes'])
    assert set(columns) == {'trace_json', 'metadata_json', 'question_family', 'record_id', 'fact_id', 'prompt_form_id', 'split'}
    assert all(isinstance(value, str) for value in columns.values())
    previous = flatten_row(original, expected_split='train', contract_routes=baseline['contract_routes'])
    assert {key: value for key, value in columns.items() if key != 'trace_json'} == {
        key: value for key, value in previous.items() if key != 'trace_json'}
    encoded = tokenize_row(adapted['row'], tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
    assert 0 < len(encoded['input_ids']) <= 8192
    assert len(encoded['input_ids']) == len(encoded['completion_mask']) == len(encoded['labels'])
    assert any(encoded['completion_mask']) and not all(encoded['completion_mask'])
    assert all(label == token if flag else label == -100 for token, label, flag in
               zip(encoded['input_ids'], encoded['labels'], encoded['completion_mask']))


@pytest.mark.parametrize('mutation', ['case', 'split', 'degree', 'weight', 'call'])
def test_scope_or_source_tampering_cannot_become_a_revised_pilot_row(adapter, original, context, bundle, mutation):
    changed = deepcopy(original)
    if mutation == 'case':
        changed['metadata']['catalog_case_id'] = 'S2.8.1'
    elif mutation == 'split':
        changed['metadata']['split'] = 'test'
    elif mutation == 'degree':
        changed['messages'][-1]['content']['result']['degree'] += 1
    elif mutation == 'weight':
        harness = json.loads(changed['messages'][1]['content'])
        neighbor = next(item for observation in harness['observations'] for item in observation['result'].get('neighbors', []))
        neighbor['weight'] += 1
        changed['messages'][1]['content'] = json.dumps(harness)
    else:
        changed['messages'][-1]['tool_call'] = {'name': 'get_degree', 'arguments': {}}
    with pytest.raises(ValueError):
        adapter.adapt_row(changed, context, bundle)


def test_caller_supplied_plan_cannot_change_the_literal_request(adapter, original, adapted, context, bundle):
    changed = deepcopy(adapted['plan'])
    changed['task']['request']['request_kind'] = 'degree_and_hub'
    with pytest.raises(ValueError):
        adapter.adapt_row(deepcopy(original), context, bundle, plan=changed)


def test_returned_objects_do_not_poison_the_reusable_plan_cache(adapter, original, adapted, context, bundle):
    first = adapter.adapt_row(deepcopy(original), context, bundle)
    first['row']['messages'][-1]['content']['result']['degree'] += 1
    first['plan']['turns'][-1]['result']['degree'] += 1
    first['slots'][0]['decision'] = 'Invented completion'
    second = adapter.adapt_row(deepcopy(original), context, bundle)
    assert second['row'] == adapted['row']
    assert second['plan'] == adapted['plan']
    assert second['slots'] == adapted['slots']


def test_offset_reader_rejects_wrong_hash_before_exposing_training_content(builder, baseline, inventory):
    changed = deepcopy(inventory[0])
    hash_field = next(key for key in ('raw_row_sha256', 'raw_sha256', 'sha256') if key in changed)
    changed[hash_field] = '0' * 64
    path = (ROOT / baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    with path.open('rb') as stream, pytest.raises(ValueError):
        builder.read_training_row(stream, changed)


def test_protected_case_selection_fails_before_reading_inventory(builder, baseline, monkeypatch):
    inputs = Inputs(ROOT)

    def forbidden(*args, **kwargs):
        raise AssertionError('protected case selection attempted an input read')

    monkeypatch.setattr(inputs, 'verify', forbidden)
    with pytest.raises(ValueError):
        builder.select_inventory(inputs, baseline, case_id='S2.8.1')


@pytest.mark.parametrize('change', ['split', 'case_id', 'byte_offset', 'byte_length'])
def test_invalid_inventory_scope_or_range_is_rejected_before_body_read(builder, inventory, change):
    record = deepcopy(inventory[0])
    record[change] = {'split': 'test', 'case_id': 'S2.8.1', 'byte_offset': -1, 'byte_length': 0}[change]
    with pytest.raises(ValueError):
        builder.read_training_row(io.BytesIO(), record)


@pytest.mark.parametrize('name', ['data/world_model_v4/eval', 'data/world_model_v4/eval_runs',
                                 'data/world_model_v4/corpora', 'site_data',
                                 'data/world_model_v4/diagnostics/s2_v2_baseline',
                                 'data/world_model_v4/diagnostics/s2_v2_trace_validation'])
def test_output_alias_cannot_overlap_protected_or_immutable_artifacts(builder, tmp_path, name):
    alias = tmp_path / 'unsafe-output'
    alias.symlink_to(ROOT / name, target_is_directory=True)
    with pytest.raises(ValueError):
        builder.output_path(Inputs(ROOT), alias / 'child')
