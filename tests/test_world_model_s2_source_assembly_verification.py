"""Exercise independent saved-assembly checks with deliberate evidence tampering."""

from copy import deepcopy

import pytest

from scripts import verify_world_model_s2_source_assembly as verification


def record(uid, *, cohort='fresh', split='train', case='S2.1.1', **changes):
    row = {'uid': uid, 'row_id': 'row-' + uid, 'trace': 'trace-' + uid,
           'split_unit': 'split-' + uid, 'source_unit': 'source-' + uid,
           'cohort': cohort, 'split': split, 'stage': 'S2', 'case': case,
           'balance_group': 'g', 'ordering': uid}
    row.update(changes)
    return row


def test_scoped_source_units_use_exact_population_and_compact_key_order():
    namespace = {'stored': {'multiplex_id': 'brain', 'graph_version': 'v', 'representation': 'csr'}}
    metadata = {'source_unit': 'gene-a', 'source_domain': 'stored', 'graph_version': 'v', 'source_representation': 'csr'}
    expected = '{"source_domain":"stored","multiplex_id":"brain","graph_version":"v","representation":"csr","source_unit":"gene-a"}'
    assert verification.scoped_source(metadata, namespace) == expected
    other = deepcopy(namespace);other['stored']['graph_version'] = 'another'
    with pytest.raises(ValueError, match='source population'):
        verification.scoped_source(metadata, other)
    other['stored']['graph_version'] = 'v';other['stored']['multiplex_id'] = 'another'
    assert verification.scoped_source(metadata, other) != expected


@pytest.mark.parametrize('identity', ['row_id', 'trace', 'split_unit', 'source_unit'])
def test_global_heldout_reservations_require_a_true_exclusion(identity):
    row = record('a')
    reserved = {key: set() for key in ('row_id', 'trace', 'split_unit', 'source_unit')}
    reserved[identity].add(row[identity])
    with pytest.raises(ValueError, match='lacks a true exclusion'):
        verification.verify_exclusions({'a': row}, reserved, {'identity_exclusions': []})
    exclusion = {'uid': 'a', 'row_id': row['row_id'], 'case_id': row['case'], 'reason': 'heldout_' + identity}
    assert not verification.verify_exclusions({'a': row}, reserved, {'identity_exclusions': [exclusion]})
    row['cohort'] = 'protected'
    with pytest.raises(ValueError, match='protected replay'):
        verification.verify_exclusions({'a': row}, reserved, {'identity_exclusions': [exclusion]})


def test_duplicate_exclusion_requires_a_surviving_identity_witness():
    first, second = record('a'), record('b', trace='trace-a')
    reserved = {key: set() for key in ('row_id', 'trace', 'split_unit', 'source_unit')}
    exclusion = {'uid': 'b', 'row_id': second['row_id'], 'case_id': second['case'], 'reason': 'duplicate_training_identity_or_trace'}
    report = {'identity_exclusions': [exclusion]}
    assert verification.verify_exclusions({'a': first, 'b': second}, reserved, report) == {'a': first}
    with pytest.raises(ValueError, match='surviving source witness'):
        verification.verify_exclusions({'b': second}, reserved, report)
    second['row_id'] = first['row_id'];second['trace'] = 'contradictory'
    with pytest.raises(ValueError, match='contradictory model traces'):
        verification.verify_exclusions({'a': first, 'b': second}, reserved, report)


def test_token_receipts_bind_source_bytes_identity_and_configured_limit():
    raw = b'{"row_id":"a"}\n'
    source = {'raw_sha256': verification.sha(raw), 'row_id': 'a', 'trace': 't', 'cohort': 'fresh'}
    receipt = {'raw_sha256': source['raw_sha256'], 'row_id': 'a', 'model_trace_sha256': 't',
               'cohort': 'fresh', 'training_tokens': 12, 'assistant_tokens': 3}
    verification.check_token_receipt(receipt, raw, source, 12)
    with pytest.raises(ValueError, match='counts'):
        verification.check_token_receipt(receipt, raw, source, 11)
    with pytest.raises(ValueError, match='bytes'):
        verification.check_token_receipt(receipt, raw + b' ', source, 12)
    receipt['assistant_tokens'] = True
    with pytest.raises(ValueError, match='counts'):
        verification.check_token_receipt(receipt, raw, source, 12)


def annotated():
    return {'input_ids': [10, 11, 12, 13, 14, 15], 'attention_mask': [1] * 6,
            'completion_mask': [0, 1, 1, 1, 1, 1], 'labels': [-100, 11, 12, 13, 14, 15],
            'loss_segments': [0, 5, 1, 2, 3, 4], 'loss_field_masks': [0, 0, 0, 0, 15, 0]}


@pytest.mark.parametrize('field,index,value,reason', [
    ('loss_segments', 0, 1, 'context'), ('loss_segments', 2, 0, 'omit supervision'),
    ('loss_field_masks', 2, 1, 'structured'), ('loss_field_masks', 4, 16, 'structured'),
    ('labels', 0, 10, 'objective'), ('attention_mask', 0, 0, 'padded'),
    ('completion_mask', 1, True, 'segmentation')])
def test_trainer_telemetry_rejects_objective_or_annotation_corruption(field, index, value, reason):
    encoded = annotated();receipt = {'training_tokens': 6, 'assistant_tokens': 5}
    verification.verify_training_annotations(encoded, receipt)
    encoded[field][index] = value
    with pytest.raises(ValueError, match=reason):
        verification.verify_training_annotations(encoded, receipt)


def test_representatives_call_existing_trainer_with_segment_telemetry(monkeypatch):
    called = []
    monkeypatch.setattr(verification, '_tokenizer', object())
    monkeypatch.setattr(verification, '_routes', {'pinned': 'route'})
    def trainer(row, tokenizer, **kwargs):
        called.append(kwargs)
        return annotated()
    monkeypatch.setattr(verification, 'tokenize_training_row', trainer)
    result = verification.token_sample((('legacy_validation', 'legacy', 'S2.1.1', 'r'),
        {'row_id': 'a', 'messages': [{'content': {'status': 'ok', 'result': {}, 'continuation_decision': 'stop', 'provenance': {}}}]},
        {'training_tokens': 6, 'assistant_tokens': 5}))
    assert called == [{'expected_split': 'validation', 'contract_routes': {'pinned': 'route'}, 'segment_loss_telemetry': True}]
    assert result['row_id'] == 'a'


def test_capped_water_level_preserves_rare_types_and_ordered_remainder():
    assert verification.equal_capped_quotas({'z': 100, 'a': 2, 'b': 100}, 9) == {'a': 2, 'b': 4, 'z': 3}
    assert verification.equal_capped_quotas({}, 0) == {}
    with pytest.raises(ValueError, match='type coverage'):
        verification.equal_capped_quotas({'a': 2, 'b': 2}, 1)


def test_fresh_quota_integrality_preserves_one_per_type_and_local_majority():
    config = {'seed': 123, 'training_mix': {'S2': .8, 'S1': .15, 'S0': .05}, 'balance_group_rule': 'actual_request_form',
              'case_exposure_policy': {'S2.1.1': {'class': 'ordinary', 'balance_group': 'g'},
                                       'S2.1.2': {'class': 'failure', 'balance_group': 'g'}}}
    rows = {f'{case}/{i}': record(f'{case}/{i}', case=case) for case in config['case_exposure_policy'] for i in range(16)}
    quotas, divisor, eligible = verification.expected_fresh_quotas(rows, config)
    assert quotas == {'S2.1.1': 15, 'S2.1.2': 1}
    assert divisor == 16 and eligible == {'g': 16}
    config['case_exposure_policy']['S2.1.1']['balance_group'] = 'different'
    with pytest.raises(ValueError, match='fresh request form'):
        verification.expected_fresh_quotas(rows, config)


def test_exact_stage_mixture_rejects_rounding_drift():
    mixture = {'S2': .8, 'S1': .15, 'S0': .05}
    verification.verify_mixture({'S2': 80, 'S1': 15, 'S0': 5}, mixture)
    with pytest.raises(ValueError, match='exact declared stage mixture'):
        verification.verify_mixture({'S2': 80, 'S1': 14, 'S0': 6}, mixture)
