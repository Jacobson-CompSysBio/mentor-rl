"""Freeze real byte identities without reading held-out examples or changing v1."""

from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

from scripts import freeze_world_model_s2_baseline as freeze


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(freeze.encoded(value))


def pin(root, path):
    return {'path': str(path.relative_to(root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def build_fixture(root, correct=60, s1_capacity=400):
    """Use full 512-row case quotas, two replay stages, and opaque held-out bytes."""
    policy = json.loads(freeze.POLICY.read_text())
    corpus = root / 'corpus'
    corpus.mkdir(parents=True)
    catalog = root / 'catalog.md'
    catalog.write_bytes(b'fixture approved catalog\n')
    source = root / 'native.tsv'
    source.write_bytes(b'fixture source bytes\n')
    dependency = root / 'dependency.dat'
    dependency.write_bytes(b'pinned historical input\n')
    view_path = root / 'source_view.json'
    write_json(view_path, {'graph_version': 'f' * 64, 'descriptor': {
        'multiplex_id': 'fixture', 'layers': [{'source_path': str(source),
                                               'source_sha256': pin(root, source)['sha256']}]}})
    scope_path = root / 'scope.json'
    write_json(scope_path, {'retained_cases': 2, 'exclusions': []})
    rows = []
    for case in ('S2.1.1', 'S2.1.2'):
        for number in range(512):
            rows.append({'row_id': f'{case}_{number}', 'messages': [
                {'role': 'system', 'content': 'Fixture instructions'},
                {'role': 'user', 'content': f'Fixture request {case} {number}'},
                {'role': 'assistant', 'thinking': 'A fixture derivation.', 'content': {'status': 'resolved'}}],
                'tools': [], 'metadata': {'catalog_case_id': case, 'question_family': 'S2.1',
                                         'split_unit': f'group_{number % 4}', 'split': 'train'}})
    for stage, total in (('S1', 192), ('S0', 64)):
        case = 'S1.1.1' if stage == 'S1' else 'S0.1'
        for number in range(total):
            source_id = f'{stage}_source_{number}'
            rows.append({'row_id': f'{stage}_{number}', 'messages': [
                {'role': 'system', 'content': 'Historical fixture instructions'},
                {'role': 'user', 'content': f'Historical request {source_id}'},
                {'role': 'assistant', 'thinking': 'A historical derivation.', 'content': {'status': 'resolved'}}],
                'tools': [], 'metadata': {'source_stage': stage, 'source_trace': case,
                    'source_record_id': source_id, 'split_unit': f'historical_{number}',
                    'production_replay': {'source_trace': case, 'source_row_sha256': freeze.digest(source_id.encode())}}})
    (corpus / 'train.jsonl').write_bytes(b''.join(freeze.encoded(row) for row in rows))
    # These deliberately cannot be parsed as JSON. Freezing may only hash them.
    for split in ('validation', 'test'):
        (corpus / (split + '.jsonl')).write_bytes(b'opaque held-out bytes, not JSON\n' * 128)
    recipe_path = root / 'recipe.json'
    tokenizer = root / 'tokenizer'
    tokenizer.mkdir()
    artifacts = {}
    for name in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json', 'chat_template.jinja'):
        path = tokenizer / name
        path.write_bytes(name.encode())
        artifacts[name] = pin(root, path)['sha256']
    recipe = {'production_id': 'fixture', 'per_retained_case': {'train': 512, 'validation': 64, 'test': 64},
              'tokenizer': {'path': 'tokenizer', 'artifacts': artifacts}}
    write_json(recipe_path, recipe)
    budget = {'retained_cases': 2, 's2': {'train': 1024, 'validation': 128, 'test': 128},
              'replay': {'S1': 192, 'S0': 64}, 'train': 1280, 'validation': 128, 'test': 128}
    manifest = {'production_id': 'fixture', 'panel_id': 'fixture_panel', 'budget': budget,
        'per_case_quotas': recipe['per_retained_case'], 'files': {
            name: freeze.artifact(corpus / name) for name in ('train.jsonl', 'validation.jsonl', 'test.jsonl')},
        'case_entries': [{'case_id': case, 'counts': recipe['per_retained_case'], 'source_groups': {'train': 4}}
                         for case in ('S2.1.1', 'S2.1.2')],
        'excluded_case_ids': [], 'contract_routes': {}, 'scope': pin(root, scope_path),
        'catalog': {'path': 'catalog.md', 'approved_prefix_bytes': catalog.stat().st_size,
                    'approved_prefix_sha256': pin(root, catalog)['sha256']},
        'input_pins': [pin(root, dependency)],
        'replay': [{'stage': stage, 'selection': {'selected_by_type': {case: count}, 'available_rows': available}}
                   for stage, case, count, available in (('S1', 'S1.1.1', 192, s1_capacity), ('S0', 'S0.1', 64, 200))]}
    write_json(corpus / 'manifest.json', manifest)
    config_path = root / 'training.json'
    config = {'corpus': {'root': 'corpus', 'manifest_sha256': pin(root, corpus / 'manifest.json')['sha256'],
        'test_panel_id': 'fixture_panel'}, 'initialization': {'checkpoint_path': 'fixture_parent'},
        'model': {'model_id': 'gpt-oss-120b-bf16'}, 'run_settings': {'global_batch_size': 184}}
    for split in ('train', 'validation'):
        config['corpus'].update({split + '_file': split + '.jsonl',
            split + '_sha256': manifest['files'][split + '.jsonl']['sha256'],
            split + '_rows': manifest['files'][split + '.jsonl']['row_count']})
    write_json(config_path, config)
    result_path = root / 'types.csv'
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=['case_id', 'family', 'correct', 'rows', 'failing', 'below_proposed_gate'])
    writer.writeheader()
    for case, value in (('S2.1.1', 64), ('S2.1.2', correct)):
        writer.writerow({'case_id': case, 'family': 'S2.1', 'correct': value, 'rows': 64,
                         'failing': str(value * 100 < 64 * 95).lower(),
                         'below_proposed_gate': str(value * 100 < 64 * 93).lower()})
    result_path.write_text(stream.getvalue())
    metrics_path = root / 'metrics.json'
    write_json(metrics_path, {'cases': {case: {'structured_accuracy_count': value, 'row_count': 64}
                                      for case, value in (('S2.1.1', 64), ('S2.1.2', correct))}})
    dispositions = {'protected': 1, 'editable': 1} if correct <= 60 else {'protected': 2}
    policy['baseline'] = {'production_id': 'fixture', 'manifest': pin(root, corpus / 'manifest.json'),
        'training_config': pin(root, config_path), 'recipe': pin(root, recipe_path),
        'type_results': pin(root, result_path), 'aggregate_metrics': pin(root, metrics_path),
        'source_views': [pin(root, view_path)], 'catalog_sha256': pin(root, catalog)['sha256'],
        'expected_budget': budget, 'expected_types': {'retained_types': 2,
                'types_by_disposition': dispositions, 'excluded_case_ids': []}}
    policy_path = root / 'policy.json'
    write_json(policy_path, policy)
    return policy_path


def freeze_fixture(root, policy, output='receipt'):
    return freeze.freeze_baseline(policy, root / output, repo_root=root)


def repin_training(root, policy_path):
    """Authorize a new fixture input version to test structural rejection too."""
    manifest_path = root / 'corpus/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    manifest['files']['train.jsonl'] = freeze.artifact(root / 'corpus/train.jsonl')
    write_json(manifest_path, manifest)
    config_path = root / 'training.json'
    config = json.loads(config_path.read_text())
    config['corpus']['manifest_sha256'] = pin(root, manifest_path)['sha256']
    config['corpus']['train_sha256'] = manifest['files']['train.jsonl']['sha256']
    write_json(config_path, config)
    policy = json.loads(policy_path.read_text())
    policy['baseline']['manifest'] = pin(root, manifest_path)
    policy['baseline']['training_config'] = pin(root, config_path)
    write_json(policy_path, policy)


def test_two_builds_and_idempotent_rerun_are_identical(tmp_path):
    policy = build_fixture(tmp_path)
    first = freeze_fixture(tmp_path, policy)
    second = freeze_fixture(tmp_path, policy, 'second')
    assert first == second == freeze_fixture(tmp_path, policy)
    for path in (tmp_path / 'receipt').iterdir():
        assert path.read_bytes() == (tmp_path / 'second' / path.name).read_bytes()
    assert first['counts'] == {'S2': 1024, 'S1': 192, 'S0': 64,
                               'protected_rows': 512, 'editable_rows': 512, 'replay_rows': 256}
    assert first['verification']['held_out_bodies_parsed'] is False
    assert first['verification']['jobs_submitted'] is False


def test_protected_and_replay_inventory_allow_exact_byte_copy(tmp_path):
    policy = build_fixture(tmp_path)
    receipt = freeze_fixture(tmp_path, policy)
    assert receipt['editable_case_ids'] == ['S2.1.2']
    assert receipt['protected_case_ids'] == ['S2.1.1']
    for name, count, disposition in (('protected_inventory.jsonl', 512, 'protected'),
                                      ('replay_inventory.jsonl', 256, 'replay')):
        items = [json.loads(line) for line in (tmp_path / 'receipt' / name).read_bytes().splitlines()]
        assert len(items) == count
        with (tmp_path / 'corpus/train.jsonl').open('rb') as source:
            for item in items:
                assert item['disposition'] == disposition
                source.seek(item['byte_offset'])
                raw = source.read(item['byte_length'])
                assert freeze.digest(raw) == item['raw_row_sha256']
                assert freeze.model_trace_sha256(json.loads(raw)) == item['model_trace_sha256']
                if disposition == 'replay':
                    assert item['source_record_id'] and len(item['source_row_sha256']) == 64


@pytest.mark.parametrize('correct,editable', [(59, True), (60, True), (61, False), (64, False)])
def test_revision_bar_uses_integer_counts_not_proposed_gate(tmp_path, correct, editable):
    policy = build_fixture(tmp_path, correct=correct)
    receipt = freeze_fixture(tmp_path, policy)
    assert ('S2.1.2' in receipt['editable_case_ids']) is editable


@pytest.mark.parametrize('name', ['dependency.dat', 'native.tsv', 'tokenizer/tokenizer.json',
                                  'corpus/train.jsonl', 'corpus/validation.jsonl', 'corpus/test.jsonl',
                                  'types.csv', 'training.json', 'catalog.md'])
def test_changed_inputs_fail_without_publishing(tmp_path, name):
    policy = build_fixture(tmp_path)
    with (tmp_path / name).open('ab') as stream:
        stream.write(b'changed\n')
    with pytest.raises((ValueError, KeyError), match='changed|differs|JSON|Expecting'):
        freeze_fixture(tmp_path, policy)
    assert not (tmp_path / 'receipt').exists()


def test_tampered_receipt_is_not_overwritten(tmp_path):
    policy = build_fixture(tmp_path)
    freeze_fixture(tmp_path, policy)
    target = tmp_path / 'receipt/protected_inventory.jsonl'
    target.write_bytes(b'tampered\n')
    with pytest.raises(freeze.BaselineError, match='immutable baseline differs'):
        freeze_fixture(tmp_path, policy)
    assert target.read_bytes() == b'tampered\n'


@pytest.mark.parametrize('duplicate_model', [False, True])
def test_duplicate_row_or_model_identity_is_rejected(tmp_path, duplicate_model):
    policy = build_fixture(tmp_path)
    path = tmp_path / 'corpus/train.jsonl'
    lines = path.read_bytes().splitlines(keepends=True)
    first = json.loads(lines[0])
    if duplicate_model:
        first['row_id'] = 'different_id'
    lines[1] = freeze.encoded(first)
    path.write_bytes(b''.join(lines))
    repin_training(tmp_path, policy)
    with pytest.raises(freeze.BaselineError, match='duplicate'):
        freeze_fixture(tmp_path, policy)


def test_forged_type_flag_cannot_override_counts(tmp_path):
    policy_path = build_fixture(tmp_path)
    result = tmp_path / 'types.csv'
    result.write_text(result.read_text().replace('60,64,true,false', '60,64,false,false'))
    policy = json.loads(policy_path.read_text())
    policy['baseline']['type_results'] = pin(tmp_path, result)
    write_json(policy_path, policy)
    with pytest.raises(freeze.BaselineError, match='revision flag differs'):
        freeze_fixture(tmp_path, policy_path)


def test_replay_capacity_limits_nominal_expansion(tmp_path):
    policy = build_fixture(tmp_path, s1_capacity=200)
    receipt = freeze_fixture(tmp_path, policy)
    assert receipt['nominal_maximum_s2_rows'] == 1536
    assert receipt['replay_limited_maximum_s2_rows'] == 1056
    assert receipt['replay_limited_maximum_total_rows'] == 1320


def test_corpus_cannot_be_used_as_receipt_output(tmp_path):
    policy = build_fixture(tmp_path)
    with pytest.raises(freeze.BaselineError, match='separate from the frozen corpus'):
        freeze_fixture(tmp_path, policy, 'corpus/baseline')
    assert not (tmp_path / 'corpus/baseline').exists()


def test_evaluator_paths_and_symlink_aliases_are_rejected_before_open(tmp_path, monkeypatch):
    evaluator = tmp_path / 'data/world_model_v4/eval'
    evaluator.mkdir(parents=True)
    alias = tmp_path / 'alias'
    alias.symlink_to(evaluator, target_is_directory=True)
    def forbidden_open(*args, **kwargs):
        raise AssertionError('an evaluator file was opened')
    monkeypatch.setattr(Path, 'open', forbidden_open)
    for name in ('data/world_model_v4/eval/answers.jsonl', 'alias/answers.jsonl'):
        with pytest.raises(freeze.BaselineError, match='protected evaluator'):
            freeze.Inputs(tmp_path).verify({'path': name, 'sha256': 'a' * 64})


def test_release_policy_rejects_unagreed_caps(tmp_path):
    policy = json.loads(build_fixture(tmp_path).read_text())
    bad = deepcopy(policy)
    bad['training']['rows_per_type']['editable_max'] = 2048
    with pytest.raises(freeze.BaselineError, match='quota policy'):
        freeze.validate_policy(bad)


def test_input_changed_after_verification_cannot_be_published(tmp_path):
    policy = build_fixture(tmp_path)
    def mutate_after_checks(message):
        if message == 'Streaming training row identities':
            (tmp_path / 'dependency.dat').write_bytes(b'changed after verification\n')
    with pytest.raises(freeze.BaselineError, match='input changed during freeze'):
        freeze.freeze_baseline(policy, tmp_path / 'receipt', repo_root=tmp_path,
                               progress=mutate_after_checks)
    assert not (tmp_path / 'receipt').exists()


@pytest.mark.parametrize('training', [False, True])
def test_corpus_readers_resolve_evaluator_symlinks_before_open(tmp_path, monkeypatch, training):
    evaluator = tmp_path / 'data/world_model_v4/eval'
    evaluator.mkdir(parents=True)
    target = evaluator / 'answers.jsonl'
    target.write_bytes(b'opaque fixture\n')
    alias = tmp_path / 'corpus.jsonl'
    alias.symlink_to(target)
    def forbidden_open(*args, **kwargs):
        raise AssertionError('an evaluator alias was opened')
    monkeypatch.setattr(Path, 'open', forbidden_open)
    with pytest.raises(freeze.BaselineError, match='protected evaluator'):
        if training:
            freeze.stream_training(alias, {}, freeze.Inputs(tmp_path), {}, {}, tmp_path, lambda message: None)
        else:
            freeze.opaque_corpus_file(alias, {}, freeze.Inputs(tmp_path))


def test_existing_receipt_symlinks_are_rejected_without_reading_targets(tmp_path):
    staging, output = tmp_path / 'staging', tmp_path / 'existing'
    staging.mkdir()
    output.mkdir()
    (staging / 'manifest.json').write_bytes(b'fixture\n')
    # A dangling target proves rejection happens before any target read/stat.
    (output / 'manifest.json').symlink_to(tmp_path / 'missing')
    with pytest.raises(freeze.BaselineError, match='immutable baseline differs'):
        freeze.publish(staging, output)
