"""Check config-selected LoRA data, inherited recipes, and frozen alarm bindings."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from runtime.world_model import s2_training_v4 as training
from runtime.world_model.s2_3_tokens import load_tokenizer
from scripts import prepare_world_model_s2_v4_training as prepare
from scripts import validate_world_model_s2_v4_train_contract as contract


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return json.loads((ROOT / 'config/world_model_s2_120b_training_v5_184n.json').read_text())


@pytest.mark.parametrize('version', [4, 5])
def test_config_pinned_manifest_and_inherited_recipe_support_existing_and_new_corpora(version):
    config = json.loads((ROOT / f'config/world_model_s2_120b_training_v{version}_184n.json').read_text())
    manifest = training.load_corpus_manifest(ROOT / config['corpus']['root'] / 'manifest.json',
                                            corpus=config['corpus'])
    assert manifest['files']['train.jsonl']['row_count'] == config['corpus']['train_rows']
    contract.validate_recipe(config, ROOT)
    contract.validate_training_handoff(ROOT, config)


def test_schedule_is_derived_from_new_logical_rows_and_inherited_batch(config):
    assert contract.derived_schedule(config) == {'optimizer_updates': 1243, 'warmup_steps': 37,
        'replica_padding_rows': 112, 'sampler_seed': 900913, 'physical_row_exposures': 228712}
    assert config['run_settings']['diagnostic_snapshot_steps'] == [200, 400, 600, 800, 1000, 1200, 1243]


@pytest.mark.parametrize('split', ['train', 'validation'])
def test_new_source_rows_keep_current_turn_masks_and_segment_telemetry(config, split):
    manifest = training.load_corpus_manifest(ROOT / config['corpus']['root'] / 'manifest.json', corpus=config['corpus'])
    with (ROOT / config['corpus']['root'] / (split + '.jsonl')).open() as stream:
        row = json.loads(next(stream))
    original = deepcopy(row)
    encoded = training.tokenize_training_row(row, load_tokenizer(manifest['tokenizer']), expected_split=split,
        contract_routes=manifest['contract_routes'], segment_loss_telemetry=True)
    assert row == original
    assert 0 < sum(encoded['completion_mask']) < len(encoded['input_ids']) <= config['corpus']['max_length']
    assert len(encoded['loss_segments']) == len(encoded['input_ids'])
    assert all(bool(segment) == bool(active) for segment, active in
               zip(encoded['loss_segments'], encoded['completion_mask']))
    assert encoded['labels'] == [token if active else -100 for token, active in
                                zip(encoded['input_ids'], encoded['completion_mask'])]


@pytest.mark.parametrize(('section', 'field', 'value'), [
    ('run_settings', 'learning_rate', .0002), ('run_settings', 'global_batch_size', 32),
    ('run_settings', 'num_train_epochs', 2), ('run_settings', 'max_optimizer_updates', 1371),
    ('trainer', 'segment_loss_telemetry', False), ('initialization', 'restore_parent_optimizer', True),
    ('resource_plan', 'training_nodes', 32)])
def test_previous_recipe_drift_is_rejected(config, section, field, value):
    config[section][field] = value
    with pytest.raises(SystemExit):
        contract.validate_recipe(config, ROOT)


@pytest.mark.parametrize(('field', 'value'), [('manifest_sha256', '0' * 64),
    ('train_rows', 252160), ('train_sha256', '0' * 64), ('validation_file', 'test.jsonl'),
    ('production_id', 'another_dataset'), ('max_tokens', {'train': 8191, 'validation': 8188})])
def test_manifest_identity_counts_split_names_and_token_maxima_fail_closed(config, field, value):
    config['corpus'][field] = value
    with pytest.raises(ValueError):
        training.load_corpus_manifest(ROOT / config['corpus']['root'] / 'manifest.json', corpus=config['corpus'])


def test_alarm_binding_changes_only_training_identity_and_explicit_provenance(config):
    frozen = json.loads((ROOT / config['validation_alarm']['frozen_panel']['path']).read_text())
    bound = contract.alarm_binding_manifest(config, frozen)
    expected = deepcopy(frozen)
    expected['expected_identity'].update(corpus_manifest_sha256=config['corpus']['manifest_sha256'],
        train_sha256=config['corpus']['train_sha256'], validation_sha256=config['corpus']['validation_sha256'])
    assert {k: v for k, v in bound.items() if k not in ('source_frozen_panel', 'binding_provenance', 'panel_id')} == {
        k: v for k, v in expected.items() if k != 'panel_id'}
    assert bound['source_frozen_panel'] == config['validation_alarm']['frozen_panel']
    assert bound['binding_provenance']['questions_fixtures_answers_changed'] is False
    manifest = training.load_corpus_manifest(ROOT / config['corpus']['root'] / 'manifest.json', corpus=config['corpus'])
    assert contract.validate_alarm(ROOT, config, manifest) == ROOT / config['validation_alarm']['binding_root']


def test_changed_alarm_generation_setting_is_rejected_even_with_a_recomputed_binding_id(config, monkeypatch):
    frozen = json.loads((ROOT / config['validation_alarm']['frozen_panel']['path']).read_text())
    previous = json.loads((ROOT / config['previous_training_recipe']['path']).read_text())
    changed = contract.alarm_binding_manifest(config, frozen)
    changed['generation_settings']['temperature'] = .2
    changed['panel_id'] = contract.stable_sha256({k: v for k, v in changed.items() if k != 'panel_id'})
    def reference(root, pin, name):
        value = changed if name == 'validation alarm panel' else previous if name == 'alarm source training recipe' else frozen
        return ROOT / pin['path'], value
    monkeypatch.setattr(contract, 'checked_reference', reference)
    with pytest.raises(SystemExit, match='scored content or semantic settings'):
        contract.validate_alarm(ROOT, config, {})


def test_alarm_data_binding_preserves_source_bytes_is_idempotent_and_rejects_changed_existing_data(tmp_path, monkeypatch):
    source = tmp_path / 'frozen'
    source.mkdir()
    files = {}
    for name in ['questions.jsonl', 'tool_fixtures.jsonl', 'answers.jsonl']:
        raw = (json.dumps({'artifact': name}) + '\n').encode()
        (source / name).write_bytes(raw)
        files[name] = {'sha256': hashlib.sha256(raw).hexdigest()}
    frozen = {'expected_identity': {'model_identity_sha256': 'm' * 64}, 'files': files,
              'panel_id': 'old-panel'}
    raw = json.dumps(frozen).encode()
    (source / 'manifest.json').write_bytes(raw)
    config = {'corpus': {'manifest_sha256': 'a' * 64, 'train_sha256': 'b' * 64, 'validation_sha256': 'c' * 64},
        'validation_alarm': {'frozen_panel': {'path': 'frozen/manifest.json', 'sha256': hashlib.sha256(raw).hexdigest()},
                             'binding_root': 'bound'}}
    path = tmp_path / 'training.json'
    path.write_text(json.dumps(config))
    monkeypatch.setattr(prepare, 'ROOT', tmp_path)
    prepare.prepare_alarm_binding(path)
    first_config = path.read_bytes()
    prepare.prepare_alarm_binding(path)
    assert path.read_bytes() == first_config
    assert (source / 'manifest.json').read_bytes() == raw
    for name in files:
        assert (tmp_path / 'bound' / name).read_bytes() == (source / name).read_bytes()
    (tmp_path / 'bound/questions.jsonl').write_text('changed')
    with pytest.raises(SystemExit, match='identity changed'):
        prepare.prepare_alarm_binding(path)


def test_comparison_prepare_does_not_read_or_rewrite_the_frozen_native_eval_config(tmp_path, monkeypatch):
    path = tmp_path / 'training.json'
    path.write_text(json.dumps({'evaluation_backend': 'comparison'}))
    monkeypatch.setattr(prepare, 'ROOT', tmp_path)
    monkeypatch.setattr(prepare, 'prepare_alarm_binding', lambda path: None)
    monkeypatch.setattr(prepare.contract, 'refresh_code_pins', lambda *args: None)
    prepare.prepare(path)
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize('exclude', ['', 'frontier[001-003],frontier007'])
def test_native_submit_forwards_explicit_exclusion_cli_without_contacting_slurm(tmp_path, exclude):
    source = (ROOT / 'scripts/submit_world_model_s2_v4.sh').read_text()
    function = source[source.index('queue_job() {'):source.index('\nrecord_job() {')]
    capture = tmp_path / 'arguments.txt'
    script = ('set -euo pipefail\n'
        'die() { exit 2; }\n'
        'sbatch() { printf "%s\\n" "$@" > "$CAPTURE"; printf "12345\\n"; }\n'
        + function + '\nqueue_job world_model_s2_v4.slurm\n')
    result = subprocess.run(['bash', '-c', script], env=dict(os.environ,
        S2_EXCLUDE_NODES=exclude, CAPTURE=str(capture)), check=True, capture_output=True, text=True)
    assert result.stdout.strip() == '12345'
    arguments = capture.read_text().splitlines()
    assert [value for value in arguments if value.startswith('--exclude=')] == (
        ['--exclude=' + exclude] if exclude else [])


def test_native_submit_rejects_invalid_exclusion_before_any_contract_or_scheduler_work():
    result = subprocess.run(['bash', str(ROOT / 'scripts/submit_world_model_s2_v4.sh'), '--check'],
        env=dict(os.environ, S2_EXCLUDE_NODES='frontier001;unexpected'), capture_output=True, text=True)
    assert result.returncode == 2 and 'invalid host-list characters' in result.stderr
