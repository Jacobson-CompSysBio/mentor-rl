"""Preservation, qualification, and exact replay budgets for the revised release."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_release_assembly_v2 as release

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def qualified():
    directory = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_8_rollout'
    baseline = json.loads((ROOT / release.BASELINE).read_text())
    selected = {}
    with (directory / 'rows.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            check = json.loads(line)
            if check['disposition'] not in selected:
                selected[check['disposition']] = (raw, check)
            if len(selected) == 2:
                break
    frozen = {}
    wanted = {value[1]['row_id'] for value in selected.values()}
    with (ROOT / release.BASELINE).with_name('train_inventory.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            if row['row_id'] in wanted:
                frozen[row['row_id']] = row
            if len(frozen) == 2:
                break
    return selected, frozen, baseline['contract_routes']


def test_protected_rows_keep_whitespace_and_metadata_bytes(qualified):
    selected, frozen, routes = qualified
    raw, check = selected['protected']
    row, tokens = release.checked_training_row(raw, check, routes, frozen=frozen[check['row_id']], protected=True)
    assert row['row_id'] == check['row_id'] and tokens is None
    altered = b' ' + raw
    receipt = dict(check, output_raw_sha256=hashlib.sha256(altered).hexdigest())
    with pytest.raises(ValueError, match='protected row bytes'):
        release.checked_training_row(altered, receipt, routes, frozen=frozen[check['row_id']], protected=True)


def test_revised_row_accepts_verified_complete_wire(qualified):
    selected, frozen, routes = qualified
    raw, check = selected['editable']
    row, tokens = release.checked_training_row(raw, check, routes, frozen=frozen[check['row_id']])
    assert row['row_id'] == check['row_id'] and tokens == check['revised_tokens']


@pytest.mark.parametrize('mutation', ['bytes', 'identity', 'independence', 'source', 'predicate', 'family',
                                      'supervision', 'truncation', 'length', 'mask', 'group'])
def test_revised_receipt_rejects_missing_or_detached_proofs(qualified, mutation):
    selected, frozen, routes = qualified
    raw, original = selected['editable']
    check = deepcopy(original)
    old = deepcopy(frozen[check['row_id']])
    if mutation == 'bytes':
        raw = b' ' + raw
    elif mutation == 'identity':
        check['model_trace_sha256'] = '0' * 64
    elif mutation == 'independence':
        check['independent_validation']['independent'] = False
    elif mutation == 'source':
        check['independent_validation']['source_verified'] = False
    elif mutation in ('predicate', 'family', 'supervision'):
        check[{'predicate': 'source_predicate_checked', 'family': 'original_family_validator_passed',
               'supervision': 'supervision_checked'}[mutation]] = False
    elif mutation == 'truncation':
        check['truncation_applied'] = True
    elif mutation == 'length':
        check['revised_tokens'] = 8193
    elif mutation == 'mask':
        check['assistant_tokens'] = 0
    else:
        old['split_unit'] = 'different-group'
    with pytest.raises(ValueError):
        release.checked_training_row(raw, check, routes, frozen=old)


def test_quota_budget_preserves_exact_integer_mix():
    cases = {'S2.1.1': {'disposition': 'protected'}, 'S2.1.2': {'disposition': 'editable'}}
    budget = release.stage_budget({'S2.1.1': 512, 'S2.1.2': 1008}, cases, {'S1': 55000, 'S0': 16384})
    assert budget['s2']['train'] == 1520
    assert budget['replay'] == {'S1': 285, 'S0': 95}
    assert budget['train'] == 1900


@pytest.mark.parametrize('quotas,capacity', [({'S2.1.1': 528}, 10000), ({'S2.1.1': 511}, 10000),
    ({'S2.1.1': 512, 'S2.1.2': 512}, 10000), ({'S2.1.1': 512}, 31)])
def test_invalid_quota_or_replay_capacity_blocks_release(quotas, capacity):
    with pytest.raises(ValueError):
        release.stage_budget(quotas, {'S2.1.1': {'disposition': 'protected'}}, {'S1': 10000, 'S0': capacity})


def test_distinct_new_source_training_groups_are_allowed():
    row = {'metadata': {'split': 'train', 'split_unit': 'additional-source-group'}}
    check = {'source_split_verified': True, 'source_split': 'train', 'split_unit': 'additional-source-group'}
    release.validate_added_split(row, check)
    for broken in ({}, check | {'source_split': 'test'}, check | {'source_split_verified': False},
                   check | {'split_unit': 'detached-group'}):
        with pytest.raises(ValueError, match='training split verification'):
            release.validate_added_split(row, broken)
    with pytest.raises(ValueError):
        release.validate_added_split(row, check, protected=True)


def test_sidecars_preserve_raw_bytes_and_reject_reserved_paths(tmp_path):
    inputs = release.Inputs(tmp_path)
    source = tmp_path / 'source.jsonl'
    source.write_bytes(b'{ "spaces": true }\n')
    staging = tmp_path / 'stage'
    staging.mkdir()
    files = release._write_sidecars(inputs, staging, {'pairs.jsonl': source, 'quota.json': {'total': 512}})
    assert (staging / 'pairs.jsonl').read_bytes() == source.read_bytes()
    assert files['pairs.jsonl'] == release.artifact(source)
    assert inputs.verified[source] == files['pairs.jsonl']['sha256']
    for name in ('train.jsonl', 'manifest.json', '../escaped.json'):
        with pytest.raises(ValueError, match='sidecar name'):
            release._write_sidecars(inputs, staging, {name: {}})


def test_small_real_row_release_roundtrip_preserves_replay_and_opaque_panels(tmp_path, qualified):
    """Exercise publication/rebuild with one real protected type and original replay.

    The small baseline is test-only. Its held-out files deliberately contain
    non-JSON bytes so decoding their bodies would fail this test.
    """
    selected, _, routes = qualified
    case = selected['protected'][1]['case_id']
    directory = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_8_rollout'
    chosen = []
    with (directory / 'rows.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            check = json.loads(line)
            if check['case_id'] == case:
                chosen.append((raw, check))
    assert len(chosen) == 512
    real_baseline = json.loads((ROOT / release.BASELINE).read_text())
    real_manifest = json.loads((ROOT / real_baseline['baseline_manifest']['path']).read_text())
    replay = {'S1': [], 'S0': []}
    with (ROOT / release.BASELINE).with_name('replay_inventory.jsonl').open() as stream:
        for line in stream:
            item = json.loads(line)
            stage = item['stage']
            if len(replay[stage]) < {'S1': 96, 'S0': 32}[stage]:
                replay[stage].append(item)
            if len(replay['S1']) == 96 and len(replay['S0']) == 32:
                break
    corpus = tmp_path / 'data/world_model_v4/corpora/s2_production_v1_8k'
    corpus.mkdir(parents=True)
    inventory, raw_by_id, offset = [], {}, 0

    def add(raw, item):
        nonlocal offset
        row = json.loads(raw)
        item = dict(item, row_id=row['row_id'], byte_offset=offset, byte_length=len(raw),
            raw_row_sha256=hashlib.sha256(raw).hexdigest(), model_trace_sha256=release.model_trace_sha256(row),
            split_unit=row['metadata']['split_unit'], split='train')
        inventory.append(item)
        raw_by_id[item['row_id']] = raw
        output.write(raw)
        offset += len(raw)

    with (corpus / 'train.jsonl').open('wb') as output:
        for raw, check in chosen:
            add(raw, {'stage': 'S2', 'case_id': case, 'disposition': 'protected'})
        with (ROOT / real_baseline['baseline_manifest']['path']).with_name('train.jsonl').open('rb') as source:
            for stage in ('S1', 'S0'):
                for item in replay[stage]:
                    source.seek(item['byte_offset'])
                    add(source.read(item['byte_length']), item)
    for split in ('validation', 'test'):
        (corpus / (split + '.jsonl')).write_bytes((split.encode() + b' opaque non-JSON\n') * 64)
    files = {name: release.artifact(corpus / name) for name in ('train.jsonl', 'validation.jsonl', 'test.jsonl')}
    case_entry = next(item for item in real_manifest['case_entries'] if item['case_id'] == case)
    manifest = real_manifest | {'files': files, 'case_entries': [case_entry]}
    (corpus / 'manifest.json').write_bytes(release.encoded(manifest))
    length_report = json.loads((ROOT / release.REPLAY_LENGTHS).read_text())
    length_report['input_pins'] = []
    for stage in ('S1', 'S0'):
        wanted = {item['row_id'] for item in replay[stage]}
        length_report['stages'][stage]['rows'] = [item for item in length_report['stages'][stage]['rows']
                                                 if item['row_id'] in wanted]
    lengths_path = tmp_path / release.REPLAY_LENGTHS
    lengths_path.parent.mkdir(parents=True)
    lengths_path.write_bytes(release.encoded(length_report))
    recipe_path = tmp_path / 'recipe.json'
    recipe_path.write_bytes(release.encoded({'seed': 20261028}))
    baseline_path = tmp_path / release.BASELINE
    baseline_path.parent.mkdir(parents=True)
    inventory_path = baseline_path.with_name('train_inventory.jsonl')
    inventory_path.write_bytes(b''.join(release.encoded(item) for item in inventory))
    pin = lambda path: {'path': path.relative_to(tmp_path).as_posix(), 'sha256': release.artifact(path)['sha256']}
    heldout_pins = []
    for split in ('validation', 'test'):
        reference = next(item for item in real_baseline['historical_dependency_pins']
                         if item['path'].endswith('/' + case + '/' + split + '/report.json'))
        destination = tmp_path / reference['path']
        destination.parent.mkdir(parents=True)
        destination.write_bytes((ROOT / reference['path']).read_bytes())
        heldout_pins.append(pin(destination))
    baseline = real_baseline | {'baseline_manifest': pin(corpus / 'manifest.json'),
        'cases': [{'case_id': case, 'disposition': 'protected'}], 'corpus_files': files,
        'files': {'train_inventory.jsonl': release.artifact(inventory_path)},
        'counts': {'S2': 512, 'S1': 96, 'S0': 32}, 'historical_dependency_pins': [pin(lengths_path), *heldout_pins],
        'recipe': pin(recipe_path)}
    baseline_path.write_bytes(release.encoded(baseline))
    policy_path = tmp_path / release.POLICY
    policy_path.parent.mkdir(parents=True)
    policy_path.write_bytes((ROOT / 'config/world_model_s2_release_v2.json').read_bytes())
    output_path = tmp_path / 'data/world_model_v4/corpora/s2_production_v2_8k'
    first = release.assemble_release(tmp_path, selected_rows=iter(chosen), quotas={case: 512}, output_dir=output_path)
    second = release.assemble_release(tmp_path, selected_rows=iter(chosen), quotas={case: 512}, output_dir=output_path)
    assert first == second
    assert first['budget']['train'] == 640 and first['original_replay_rows_preserved'] == 128
    with (output_path / 'train.jsonl').open('rb') as stream:
        for raw in stream:
            assert raw == raw_by_id[json.loads(raw)['row_id']]
    for split in ('validation', 'test'):
        assert (output_path / (split + '.jsonl')).read_bytes() == (corpus / (split + '.jsonl')).read_bytes()
    assert release.verify_release(tmp_path, output_path)['valid'] is True
    with (output_path / 'train.jsonl').open('ab') as stream:
        stream.write(b'\n')
    with pytest.raises(ValueError, match='release artifact changed'):
        release.verify_release(tmp_path, output_path)


def test_replay_expansion_excludes_originals_and_uses_row_bound_length_cache(tmp_path, monkeypatch):
    baseline = json.loads((ROOT / release.BASELINE).read_text())
    pools, lengths, original, entries = {}, {'stages': {}}, {}, []
    config = tmp_path / 'source-config.json'
    config.write_text('{}\n')
    for stage in ('S1', 'S0'):
        source = next(item for item in baseline['replay'] if item['stage'] == stage)['source_pool']['sources'][0]
        with (ROOT / source['path']).open() as stream:
            pools[stage] = [json.loads(next(stream)) for _ in range(3)]
        adapted = [release.adapt_replay_row(row, stage) for row in pools[stage]]
        original[stage] = [{'source_record_id': pools[stage][0]['row_id'],
                            'model_trace_sha256': release.model_trace_sha256(adapted[0])}]
        source_pin = {'source_config': 'source-config.json', 'source_config_sha256': release.artifact(config)['sha256'],
                      'sources': []}
        entries.append({'stage': stage, 'source_pool': source_pin})
        # Some real v1 length entries omit source_record_id; row ID + full
        # source trace hash, rather than that optional field, bind eligibility.
        lengths['stages'][stage] = {'source_pool': source_pin, 'rows': [
            {'row_id': row['row_id'], 'model_trace_sha256': release.source_trace_sha256(row),
             'tokens': 1000, 'assistant_tokens': 100} for row in adapted]}
    monkeypatch.setattr(release, 'load_replay_pool', lambda root, stage:
        (pools[stage], next(item for item in entries if item['stage'] == stage)['source_pool']))
    outputs = list(release._extend_replay(release.Inputs(tmp_path), {'replay': entries}, lengths,
                                         original, {'replay': {'S1': 2, 'S0': 2}}, 20261028))
    assert [item[0] for item in outputs] == ['S1', 'S0', None]
    for stage, row, _, _ in outputs[:-1]:
        assert row['metadata']['source_record_id'] != original[stage][0]['source_record_id']
    assert all(report['added_rows'] == 1 and report['original_rows_preserved'] == 1
               and report['selection']['replacement'] is False for report in outputs[-1][-1])
    lengths['stages']['S1']['rows'][1]['model_trace_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='hash-bound complete-wire'):
        list(release._extend_replay(release.Inputs(tmp_path), {'replay': entries}, lengths,
                                    original, {'replay': {'S1': 2, 'S0': 2}}, 20261028))


def test_heldout_identity_comparison_uses_only_pinned_metadata(tmp_path):
    case = 'S2.1.1'
    baseline = {'cases': [{'case_id': case}], 'historical_dependency_pins': []}
    reports = []
    for split in ('validation', 'test'):
        path = tmp_path / 'shards' / case / split / 'report.json'
        path.parent.mkdir(parents=True)
        report = {'case_id': case, 'split': split, 'quota': 64,
            'artifact': 'data/world_model_v4/eval/MUST_NEVER_OPEN.jsonl',
            'rows': [{'row_id': f'{split}-{index}', 'tokens': 100, 'assistant_tokens': 20,
                      'model_trace_sha256': hashlib.sha256(f'{split}:{index}'.encode()).hexdigest(),
                      'split_unit': str(index)} for index in range(64)]}
        path.write_bytes(release.encoded(report))
        baseline['historical_dependency_pins'].append({'path': str(path), 'sha256': release.artifact(path)['sha256']})
        reports.append((path, report))
    identities, proof = release.held_out_model_identities(release.Inputs(tmp_path), baseline)
    assert len(identities) == 128 and proof['splits'] == {'test': 64, 'validation': 64}
    assert proof['held_out_bodies_parsed'] is False
    with pytest.raises(ValueError, match='coverage is incomplete'):
        release.held_out_model_identities(release.Inputs(tmp_path), baseline | {
            'historical_dependency_pins': baseline['historical_dependency_pins'][:1]})
    path, report = reports[-1]
    report['rows'][0]['model_trace_sha256'] = reports[0][1]['rows'][0]['model_trace_sha256']
    path.write_bytes(release.encoded(report))
    baseline['historical_dependency_pins'][-1]['sha256'] = release.artifact(path)['sha256']
    with pytest.raises(ValueError, match='invalid or duplicated'):
        release.held_out_model_identities(release.Inputs(tmp_path), baseline)
