"""Exercise source-corpus selection and pinned routing without a corpus build."""

from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3

import pytest

from scripts import assemble_world_model_s2_source_corpus as assembly


ROOT = Path(__file__).resolve().parents[1]
MIXTURE = {'S2': 0.8, 'S1': 0.15, 'S0': 0.05}


@pytest.fixture
def database():
    connection = sqlite3.connect(':memory:')
    connection.execute('CREATE TABLE rows (uid TEXT PRIMARY KEY,split TEXT,stage TEXT,family TEXT,'
        'case_id TEXT,cohort TEXT,exposure TEXT,row_id TEXT,trace TEXT,split_unit TEXT,source_unit TEXT,'
        'ordering TEXT,raw BLOB,source_file TEXT,source_line INTEGER,tokens INTEGER,'
        'assistant_tokens INTEGER,selected INTEGER)')
    yield connection
    connection.close()


def add_row(connection, uid, *, split='train', stage='S2', family='S2.1', case='S2.1.1',
            cohort='fresh', exposure='ordinary', **identities):
    values = {'uid': uid, 'split': split, 'stage': stage, 'family': family, 'case_id': case,
        'cohort': cohort, 'exposure': exposure, 'row_id': 'row-' + uid, 'trace': 'trace-' + uid,
        'split_unit': 'split-' + uid, 'source_unit': 'source-' + uid,
        'ordering': assembly.rank(123, uid), 'raw': b'{}\n', 'source_file': 'fixture.jsonl',
        'source_line': 1, 'tokens': None, 'assistant_tokens': None, 'selected': 0}
    values.update(identities)
    connection.execute('INSERT INTO rows VALUES (' + ','.join('?' for _ in values) + ')', tuple(values.values()))


def install_exclusions(connection, exclusions):
    connection.execute('CREATE TABLE exclusions (uid TEXT PRIMARY KEY)')
    connection.executemany('INSERT INTO exclusions VALUES (?)', [(row['uid'],) for row in exclusions])


def test_capped_allocation_honors_population_minima_and_exact_total_independent_of_input_order():
    populations = {'scarce': 1, 'large': 40, 'medium': 7}
    minima = {'scarce': 1, 'large': 3, 'medium': 2}
    allocation = assembly.capped_allocation(populations, 20, minima)
    assert sum(allocation.values()) == 20
    assert all(minima[key] <= count <= populations[key] for key, count in allocation.items())
    assert allocation['scarce'] == 1
    assert assembly.capped_allocation(dict(reversed(list(populations.items()))), 20, minima) == allocation
    assert assembly.capped_allocation({}, 0) == {}


@pytest.mark.parametrize(('target', 'minima'), [(3, {'a': 3}), (2, {'a': 2, 'b': 1}),
    (3, {'missing': 1}), (-1, {}), (6, {})])
def test_allocation_rejects_impossible_or_unknown_minima(target, minima):
    with pytest.raises(ValueError):
        assembly.capped_allocation({'a': 2, 'b': 3}, target, minima)


@pytest.mark.parametrize('s2_count', [16, 160, 2240])
def test_replay_mixture_uses_exact_rational_arithmetic(s2_count):
    counts = assembly.exact_replay_counts(s2_count, MIXTURE)
    assert counts == {'S2': s2_count, 'S1': s2_count * 3 // 16, 'S0': s2_count // 16}
    assert assembly.mixture_divisor(MIXTURE) == 16
    assert counts['S2'] * 5 == sum(counts.values()) * 4


@pytest.mark.parametrize('mixture', [{'S2': .8, 'S1': .15, 'S0': .1},
    {'S2': 1, 'S1': 0, 'S0': 0}, {'S2': .8, 'S1': .2},
    {'S2': .8, 'S1': .3, 'S0': -.1}])
def test_replay_mixture_rejects_missing_nonpositive_or_nonunit_weights(mixture):
    with pytest.raises(ValueError):
        assembly.exact_replay_counts(160, mixture)


def test_replay_mixture_rejects_rounding_a_fractional_required_row():
    with pytest.raises(ValueError, match='integral S2 selection'):
        assembly.exact_replay_counts(17, MIXTURE)


@pytest.fixture
def source_row():
    path = ROOT / 'data/world_model_v4/diagnostics/s2_thirteen_case_repairs_v2/s2_10/train.jsonl'
    with path.open() as stream:
        return next(row for line in stream if (row := json.loads(line))['metadata']['catalog_case_id'] == 'S2.10.28')


def test_ingest_retains_exact_multiple_contract_routes_and_original_row_bytes(
        database, source_row, tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, 'ROOT', tmp_path)
    entries, original = [], {}
    for index, (cohort, split) in enumerate([('fresh', 'train'), ('protected', 'train'),
                                            ('legacy', 'legacy_validation')]):
        row = deepcopy(source_row)
        row['row_id'] += '-' + str(index)
        row['metadata']['split'] = 'validation' if split == 'legacy_validation' else split
        if cohort == 'protected':
            row['messages'][0]['content'] += ' A separately pinned source contract.'
            row['metadata']['tool_contract_version'] += '_historical'
            row['metadata']['system_prompt_sha256'] = hashlib.sha256(row['messages'][0]['content'].encode()).hexdigest()
            row['tools'][0]['function']['description'] += ' Historical route.'
        raw = (json.dumps(row, ensure_ascii=False) + '\n').encode()
        path = tmp_path / f'{index}.jsonl'
        path.write_bytes(raw)
        entries.append({'family': 'S2.10', 'cohort': cohort, 'split': split, 'path': path})
        original[row['row_id']] = raw
    config = {'seed': 123, 'case_exposure_policy': {'S2.10.28': {'class': 'failure'}}}
    routes, files = assembly.ingest(database, entries, config)
    assert len(routes['S2.10']) == 2
    assert len(files) == 3
    for row_id, split, raw in database.execute('SELECT row_id,split,raw FROM rows'):
        assert raw == original[row_id]
        assembly.flatten_row(json.loads(raw), expected_split='validation' if split == 'legacy_validation' else split,
                             contract_routes=routes)


@pytest.mark.parametrize('mutation', ['family', 'split', 'untruthful_prompt_pin'])
def test_ingest_rejects_source_family_split_or_self_reported_prompt_drift(
        database, source_row, tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(assembly, 'ROOT', tmp_path)
    row = deepcopy(source_row)
    if mutation == 'family':
        row['metadata']['question_family'] = 'S2.9'
    elif mutation == 'split':
        row['metadata']['split'] = 'validation'
    else:
        row['metadata']['system_prompt_sha256'] = '0' * 64
    path = tmp_path / 'rows.jsonl'
    path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError):
        assembly.ingest(database, [{'family': 'S2.10', 'cohort': 'fresh', 'split': 'train', 'path': path}],
            {'seed': 123, 'case_exposure_policy': {'S2.10.28': {'class': 'failure'}}})


def test_checked_source_reference_rejects_changed_bytes_and_paths_outside_repository(tmp_path, monkeypatch):
    root = tmp_path / 'root'
    root.mkdir()
    source = root / 'source.jsonl'
    source.write_bytes(b'original\n')
    monkeypatch.setattr(assembly, 'ROOT', root)
    pin = assembly.reference(source)
    assert assembly.checked(pin) == source
    source.write_bytes(b'changed\n')
    with pytest.raises(ValueError, match='hash changed'):
        assembly.checked(pin)
    outside = tmp_path / 'outside.jsonl'
    outside.write_bytes(b'outside\n')
    with pytest.raises(ValueError, match='outside repository'):
        assembly.checked({'path': '../outside.jsonl', **assembly.artifact(outside)})


def test_source_units_bind_native_population_and_graph_version_without_losing_the_unit():
    source = {'multiplex_id': 'original-native', 'graph_version': 'a' * 64,
              'representation': 'complete_original_native_files'}
    meta = {'source_domain': 'native', 'source_unit': 'pair-coordinate'}
    original = assembly.scoped_source_unit(meta, {'native': source})
    assert json.loads(original)['source_unit'] == 'pair-coordinate'
    changed_version = assembly.scoped_source_unit(meta, {'native': dict(source, graph_version='b' * 64)})
    changed_population = assembly.scoped_source_unit(meta, {'native': dict(source, multiplex_id='pen-native')})
    assert len({original, changed_version, changed_population}) == 3
    assert assembly.scoped_source_unit({}, {}) is None
    with pytest.raises(ValueError, match='pinned source identity'):
        assembly.scoped_source_unit(meta, {})


@pytest.mark.parametrize('stage', ['S2', 'S1', 'S0'])
@pytest.mark.parametrize('identity', ['split_unit', 'source_unit', 'trace'])
def test_heldout_reservations_exclude_conflicting_training_rows_in_every_stage(database, stage, identity):
    add_row(database, 'heldout', split='validation', **{identity: 'reserved'})
    cohort = 'fresh' if stage == 'S2' else 'stage_replay'
    add_row(database, 'conflict', stage=stage, cohort=cohort, **{identity: 'reserved'})
    add_row(database, 'safe', stage=stage, cohort=cohort)
    exclusions, _ = assembly.reserve_and_deduplicate(database, {'seed': 123})
    assert {entry['uid'] for entry in exclusions} == {'conflict'}
    assert database.execute("SELECT selected FROM rows WHERE uid='conflict'").fetchone()[0] == 0
    assert database.execute("SELECT selected FROM rows WHERE uid='safe'").fetchone()[0] == (stage == 'S2')


def test_external_reservations_are_applied_before_training_selection(database, tmp_path, monkeypatch):
    monkeypatch.setattr(assembly, 'ROOT', tmp_path)
    path = tmp_path / 'heldout.json'
    path.write_text(json.dumps({'test_bodies_read': False, 'input_pins': [],
        'reserved_values': {'row_id': ['row-conflict'], 'trace': [], 'split_unit': [], 'source_unit': []}}))
    add_row(database, 'conflict')
    add_row(database, 'safe')
    exclusions, reserved = assembly.reserve_and_deduplicate(database, {
        'seed': 123, 'heldout_identity_reservations': [{'file': assembly.reference(path)}]})
    assert [entry['uid'] for entry in exclusions] == ['conflict']
    assert reserved['row_id'] == 1


def test_protected_replay_conflicts_fail_instead_of_silently_dropping_rows(database):
    add_row(database, 'heldout', split='validation', split_unit='reserved')
    add_row(database, 'protected', cohort='protected', split_unit='reserved')
    with pytest.raises(ValueError, match='protected replay conflicts'):
        assembly.reserve_and_deduplicate(database, {'seed': 123})


def test_row_id_cannot_name_different_traces(database):
    add_row(database, 'first', row_id='same-id')
    add_row(database, 'second', row_id='same-id')
    with pytest.raises(ValueError, match='row ID|row.id|row identity'):
        assembly.reserve_and_deduplicate(database, {'seed': 123})


def test_selection_preserves_cases_protected_rows_local_majorities_and_exact_mixture(database):
    policies = {
        'S2.1.1': {'class': 'ordinary', 'balance_group': 'lookup'},
        'S2.1.2': {'class': 'contrast', 'balance_group': 'lookup'},
        'S2.1.3': {'class': 'ordinary', 'balance_group': 'sets'},
        'S2.1.4': {'class': 'failure', 'balance_group': 'sets'}}
    for case, size in [('S2.1.1', 40), ('S2.1.2', 100), ('S2.1.3', 10), ('S2.1.4', 100)]:
        for index in range(size):
            add_row(database, f'{case}-{index}', case=case, exposure=policies[case]['class'])
    add_row(database, 'protected', cohort='protected', case='S2.1.2', exposure='contrast')
    add_row(database, 'heldout', split='validation', split_unit='reserved')
    for stage in ['S1', 'S0']:
        for family in ['legacy-a', 'legacy-b']:
            for index in range(40):
                add_row(database, f'{stage}-{family}-{index}', stage=stage, family=family, case=family,
                        cohort='stage_replay', exposure='stage_replay')
        add_row(database, f'{stage}-reserved', stage=stage, family='legacy-a', case='legacy-a',
                cohort='stage_replay', exposure='stage_replay', split_unit='reserved', ordering='0')
    config = {'seed': 123, 'training_mix': MIXTURE, 'case_exposure_policy': policies}
    exclusions, _ = assembly.reserve_and_deduplicate(database, config)
    install_exclusions(database, exclusions)
    report = assembly.select_training(database, config)
    selected = database.execute("SELECT uid,stage,case_id,exposure FROM rows WHERE split='train' AND selected=1").fetchall()
    counts = Counter(stage for _, stage, _, _ in selected)
    assert dict(counts) == report['stage_rows'] == assembly.exact_replay_counts(counts['S2'], MIXTURE)
    assert 'protected' in {uid for uid, *_ in selected}
    assert not {uid for uid, *_ in selected} & {'S1-reserved', 'S0-reserved'}
    assert {case for _, stage, case, _ in selected if stage == 'S2'} == set(policies)
    for group in ['lookup', 'sets']:
        classes = Counter(exposure for _, stage, case, exposure in selected
                          if stage == 'S2' and policies[case]['balance_group'] == group)
        assert classes['ordinary'] > classes['contrast'] + classes['failure']
    assert {family for family, in database.execute(
        "SELECT DISTINCT family FROM rows WHERE stage='S1' AND selected=1")} == {'legacy-a', 'legacy-b'}


def test_integrality_trimming_uses_other_groups_when_protected_auxiliary_fixes_a_local_floor(database):
    tight, loose = sorted(['S2.1.1', 'S2.1.3'], key=lambda case: assembly.rank(123, case))
    policies = {tight: {'class': 'ordinary', 'balance_group': 'tight'},
        loose: {'class': 'ordinary', 'balance_group': 'loose'},
        'S2.1.2': {'class': 'contrast', 'balance_group': 'tight'}}
    for case in [tight, loose]:
        for index in range(100):
            add_row(database, f'{case}-{index}', case=case)
    for index in range(99):
        add_row(database, f'protected-{index}', case='S2.1.2', cohort='protected', exposure='contrast')
    for stage in ['S1', 'S0']:
        for index in range(100):
            add_row(database, f'{stage}-{index}', stage=stage, family='legacy', case='legacy',
                    cohort='stage_replay', exposure='stage_replay')
    config = {'seed': 123, 'training_mix': MIXTURE, 'case_exposure_policy': policies}
    exclusions, _ = assembly.reserve_and_deduplicate(database, config)
    install_exclusions(database, exclusions)
    report = assembly.select_training(database, config)
    assert report['stage_rows'] == {'S2': 288, 'S1': 54, 'S0': 18}
    assert report['case_selection'][tight]['selected_fresh'] == 100
    assert report['case_selection'][loose]['selected_fresh'] == 89
    assert report['case_selection']['S2.1.2']['protected_replay'] == 99


def test_protected_balance_groups_follow_actual_request_metadata_instead_of_fresh_case_default(database):
    meta = {'question_family': 'S2.1', 'question_kind': 'lookup', 'framing': 'direct'}
    first = assembly.request_balance_group(dict(meta, mode='first'))
    second = assembly.request_balance_group(dict(meta, request={'mode': 'second'}))
    policies = {'S2.1.1': {'class': 'ordinary', 'balance_group': first},
        'S2.1.2': {'class': 'contrast', 'balance_group': first},
        'S2.1.3': {'class': 'ordinary', 'balance_group': second}}
    for case, size in [('S2.1.1', 40), ('S2.1.2', 100), ('S2.1.3', 20)]:
        for index in range(size):
            add_row(database, f'{case}-{index}', case=case, exposure=policies[case]['class'])
    for index in range(2):
        add_row(database, f'protected-{index}', case='S2.1.2', cohort='protected', exposure='contrast',
                raw=json.dumps({'metadata': dict(meta, request={'mode': 'second'})}).encode())
    for stage in ['S1', 'S0']:
        for index in range(100):
            add_row(database, f'{stage}-{index}', stage=stage, family='legacy', case='legacy',
                    cohort='stage_replay', exposure='stage_replay')
    config = {'seed': 123, 'training_mix': MIXTURE, 'case_exposure_policy': policies,
              'balance_group_rule': 'actual_request_form'}
    exclusions, _ = assembly.reserve_and_deduplicate(database, config)
    install_exclusions(database, exclusions)
    report = assembly.select_training(database, config)
    assert report['stage_rows'] == {'S2': 96, 'S1': 18, 'S0': 6}
    assert report['balance_groups'][first]['contrast_and_failure'] == 34
    assert report['balance_groups'][second]['contrast_and_failure'] == 2
