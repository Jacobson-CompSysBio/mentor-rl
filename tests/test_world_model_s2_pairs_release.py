"""Reject ambiguous candidate identities and prevent held-out seed loading."""
import hashlib
import json

import pytest

from scripts import build_world_model_s2_pairs_release as builder


def candidate(row_id, identity, case_id='S2.7.1', payload='first'):
    raw = (json.dumps({'row_id': row_id, 'messages': [{'role': 'user', 'content': payload}],
                       'tools': [], 'metadata': {'catalog_case_id': case_id}}) + '\n').encode()
    check = {'row_id': row_id, 'model_trace_sha256': identity,
             'output_raw_sha256': hashlib.sha256(raw).hexdigest()}
    descriptor = {'row_id': row_id, 'case_id': case_id}
    return raw, check, descriptor


def test_pool_reuses_an_identical_candidate_without_increasing_quota(tmp_path):
    pool = builder.Pool(tmp_path / 'pool.sqlite')
    try:
        args = candidate('one', 'a' * 64)
        assert pool.add(*args, original=True) == ('one', True)
        assert pool.add(*args) == ('one', False)
        assert pool.count('S2.7.1') == 1
        assert list(pool.rows(original_only=True)) == [json.loads(args[0])]
    finally:
        pool.close()


def test_pool_rejects_reused_id_with_a_different_model_identity(tmp_path):
    pool = builder.Pool(tmp_path / 'pool.sqlite')
    try:
        pool.add(*candidate('one', 'a' * 64))
        with pytest.raises(ValueError):
            pool.add(*candidate('one', 'b' * 64, payload='different'))
    finally:
        pool.close()


def test_pool_rejects_reused_id_with_changed_raw_bytes(tmp_path):
    pool = builder.Pool(tmp_path / 'pool.sqlite')
    try:
        pool.add(*candidate('one', 'a' * 64))
        with pytest.raises(ValueError):
            pool.add(*candidate('one', 'a' * 64, payload='changed metadata'))
    finally:
        pool.close()


def test_pool_rejects_identical_model_trace_assigned_to_another_type(tmp_path):
    pool = builder.Pool(tmp_path / 'pool.sqlite')
    try:
        pool.add(*candidate('one', 'a' * 64))
        with pytest.raises(ValueError):
            pool.add(*candidate('two', 'a' * 64, case_id='S2.7.2'))
    finally:
        pool.close()


@pytest.mark.parametrize('family', ['S2.7', 'S2.8', 'S2.9', 'S2.10'])
def test_training_seed_cache_never_calls_historical_all_split_loader(monkeypatch, family):
    from runtime.world_model import s2_production_cases_7_10 as producer
    row = {'metadata': {'catalog_case_id': family + '.1', 'split': 'train'}}
    selected = []

    class OriginalPool:
        def rows(self, *, original_only):
            assert original_only is True
            yield row

    def prepare(context, selected_family):
        assert selected_family == family
        context['_production_seed_pools'] = {}

    def add(seeds, case_id, candidate_row, context):
        assert candidate_row is row and case_id == family + '.1'
        seeds[case_id, 'train']['fixture'] = candidate_row
        selected.append(case_id)

    def forbidden(*args, **kwargs):
        raise AssertionError('historical all-split seed loader was opened')

    monkeypatch.setattr(producer, 'prepare_context', prepare)
    monkeypatch.setattr(producer, '_add_seed', add)
    monkeypatch.setattr(producer, '_published_seeds', forbidden)
    context = {}
    builder.seed_training_only(context, family, OriginalPool())
    assert selected == [family + '.1']
    assert list(context['_production_seed_pools'][family]) == [(family + '.1', 'train')]


def test_training_seed_adapter_does_not_read_other_family_pool():
    class ForbiddenPool:
        def rows(self, **kwargs):
            raise AssertionError('unrelated family seed pool was read')
    context = {}
    builder.seed_training_only(context, 'S2.11', ForbiddenPool())
    assert context == {}


def test_source_split_recomputes_train_assignment_and_rejects_forged_metadata():
    from runtime.world_model.s2_3_corpus import gene_group
    seed = 20261028
    train_gene = next(f'ENSG{index:011d}' for index in range(100) if gene_group(f'ENSG{index:011d}', seed)[1] == 'train')
    other_gene = next(f'ENSG{index:011d}' for index in range(100) if gene_group(f'ENSG{index:011d}', seed)[1] != 'train')
    unit, _ = gene_group(train_gene, seed)
    meta = {'question_family': 'S2.3', 'selection_seed': seed, 'gene_id': train_gene,
            'split': 'train', 'split_unit': unit}
    assert builder.verify_source_split({'metadata': meta}) == {
        'source_split_verified': True, 'source_split': 'train', 'split_unit': unit}
    for change in ({'split_unit': 'forged'}, {'gene_id': other_gene}, {'split': 'test'},
                   {'selection_seed': seed + 1}):
        with pytest.raises(ValueError):
            builder.verify_source_split({'metadata': meta | change})


def test_set_source_split_rejects_mixed_subject_assignments():
    from runtime.world_model.s2_3_corpus import gene_group
    from runtime.world_model.s2_corpus import digest
    seed = 20261028
    train_gene = next(f'ENSG{index:011d}' for index in range(100) if gene_group(f'ENSG{index:011d}', seed)[1] == 'train')
    other_gene = next(f'ENSG{index:011d}' for index in range(100) if gene_group(f'ENSG{index:011d}', seed)[1] != 'train')
    genes = [train_gene, other_gene]
    meta = {'question_family': 'S2.11', 'selection_seed': seed, 'gene_ids': genes,
            'split': 'train', 'split_unit': digest({'seed': seed, 'gene_ids': sorted(genes)})}
    with pytest.raises(ValueError, match='source subjects'):
        builder.verify_source_split({'metadata': meta})


def test_candidate_output_rejects_protected_and_aliased_destinations(tmp_path, monkeypatch):
    monkeypatch.setattr(builder, 'ROOT', tmp_path)
    diagnostics = tmp_path / 'data/world_model_v4/diagnostics'
    diagnostics.mkdir(parents=True)
    allowed = diagnostics / 's2_v2_pairs_test'
    assert builder.candidate_output(allowed, 1) == allowed / 's2_1'
    for parent in (tmp_path / 'data/world_model_v4/eval/forbidden',
                   tmp_path / 'data/world_model_v4/corpora/s2_v2_pairs_test',
                   diagnostics / 's2_v2_baseline', diagnostics):
        with pytest.raises(ValueError):
            builder.candidate_output(parent, 1)
    protected = tmp_path / 'data/world_model_v4/eval'
    protected.mkdir(parents=True)
    allowed.symlink_to(protected, target_is_directory=True)
    with pytest.raises(ValueError):
        builder.candidate_output(allowed, 1)
