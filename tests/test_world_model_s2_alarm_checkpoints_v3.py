"""Exercise real snapshot publication and reject incomplete or foreign weights."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

from runtime.world_model import s2_alarm_checkpoints_v3 as checkpoints
from runtime.world_model import s2_training_v2_nl as publisher


def _write(path, value):
    if path.exists():
        path.chmod(0o644)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _publish(root, step=2, run_id='alarm-run'):
    args = dict(run_id=run_id, method_id='oss120b-plain-base-tokenizer-lora-r32',
                **{key: str(index + 1) * 64 for index, key in enumerate(checkpoints.EXPOSURE_PINS)},
                record_ids=[f'row-{i}' for i in range(4)], fact_ids=[f'fact-{i}' for i in range(4)],
                question_families=['S2.1'] * 4, prompt_form_ids=['train'] * 4, source_stages=['S2'] * 4,
                consumed_indices=list(range(4)), distributed_padding_indices=[], seed=900913,
                total_steps=4, num_train_epochs=1, per_device_train_batch_size=1,
                gradient_accumulation_steps=1, data_parallel_size=1, preserve_order=True,
                padding_policy='test-no-padding', exposure_scope='all_eligible_train_rows',
                dataset_id=publisher.S2_DATASET_ID, family_contract_routes_sha256='6' * 64)
    identity = {key: args[key] for key in (*checkpoints.EXPOSURE_PINS, 'run_id', 'method_id')}
    identity.update(model_identity_sha256='7' * 64, tokenizer_artifacts_sha256='8' * 64)
    source = root / f'checkpoint-{step}'
    source.mkdir(parents=True)
    config = dict(peft_type='LORA', task_type='CAUSAL_LM', r=32, lora_alpha=64, lora_dropout=0.0,
                  inference_mode=True, bias='none', lora_bias=False, use_dora=False, use_rslora=False,
                  rank_pattern={}, alpha_pattern={}, modules_to_save=None,
                  target_modules=['k_proj', 'o_proj', 'q_proj', 'v_proj'], base_model_name_or_path='/models/gpt-oss')
    manifest = dict(format='mentor-rl-s0-tp-lora-v1', consolidated_peft_adapter='adapter_model.safetensors',
                    base_model='/models/gpt-oss', lora={'r': 32, 'alpha': 64, 'dropout': 0.0}, identity=identity)
    _write(source / 'adapter_config.json', config)
    _write(source / 'tp_adapter_manifest.json', manifest)
    _write(source / 'training_state.json', {'global_step': step, 'epoch': 0, 'batches_consumed_in_epoch': step})
    tensors = {}
    for target in config['target_modules']:
        prefix = f'base_model.model.model.layers.0.self_attn.{target}'
        tensors[prefix + '.lora_A.weight'] = np.full((32, 4), step / 10, dtype=np.float32)
        tensors[prefix + '.lora_B.weight'] = np.full((4, 32), step / 20, dtype=np.float32)
    save_file(tensors, source / 'adapter_model.safetensors')
    if step < 4:
        (source / 'CHECKPOINT_COMPLETE').write_text(f'global_step={step}\n')
    return publisher.capture_validation_snapshot(source, root, step, args), identity


def _reseal(path):
    """Keep hashes coherent so semantic tests cannot pass by hash checks alone."""
    metadata = json.loads((path / 'snapshot_metadata.json').read_text())
    exposure = json.loads((path / 'training_exposure.json').read_text())
    exposure['manifest_sha256'] = publisher.stable_hash({k: v for k, v in exposure.items() if k != 'manifest_sha256'})
    _write(path / 'training_exposure.json', exposure)
    metadata['exposure_sha256'] = publisher.stable_hash(exposure)
    metadata['files'] = {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                         for name in checkpoints.SNAPSHOT_FILES}
    _write(path / 'snapshot_metadata.json', metadata)
    (path / 'SNAPSHOT_COMPLETE').chmod(0o644)
    (path / 'SNAPSHOT_COMPLETE').write_text(publisher.stable_hash(metadata) + '\n')
    for item in path.iterdir():
        item.chmod(0o444)


def test_real_interim_and_final_publication_with_partial_directories(tmp_path):
    final, identity = _publish(tmp_path, step=4)
    interim, _ = _publish(tmp_path, step=2)
    partial = tmp_path / 'diagnostic_snapshots' / 'step-000001'
    partial.mkdir()
    (partial / 'adapter_config.json').write_text('{}')
    temporary = partial.with_name('step-000003.tmp-123')
    temporary.mkdir()
    (temporary / 'SNAPSHOT_COMPLETE').write_text('unfinished')
    found = checkpoints.discover_snapshots(tmp_path, identity)
    assert [info['step'] for info in found] == [2, 4]
    assert [info['is_final'] for info in found] == [False, True]
    assert [info['path'] for info in found] == [str(interim), str(final)]
    assert found[0]['exposure']['logical_exposure']['unique_record_count'] == 2
    assert found[1]['exposure']['logical_exposure']['unique_record_count'] == 4
    assert found[0]['run_id'] == identity['run_id']
    assert set(found[0]['files']) == set(checkpoints.SNAPSHOT_FILES)
    assert checkpoints.discover_snapshots(tmp_path / 'not-started') == []


@pytest.mark.parametrize('name', checkpoints.SNAPSHOT_FILES)
def test_corrupt_completed_payload_is_rejected_not_skipped(tmp_path, name):
    path, identity = _publish(tmp_path)
    item = path / name
    item.chmod(0o644)
    with item.open('ab') as stream:
        stream.write(b'corruption')
    item.chmod(0o444)
    with pytest.raises(ValueError, match='payload hash differs'):
        checkpoints.discover_snapshots(tmp_path, identity)


@pytest.mark.parametrize('mutation', ['config', 'exposure_identity', 'step', 'final_coverage'])
def test_resealed_semantic_inconsistency_is_rejected(tmp_path, mutation):
    path, identity = _publish(tmp_path, step=4 if mutation == 'final_coverage' else 2)
    name = 'adapter_config.json' if mutation == 'config' else 'training_exposure.json'
    value = json.loads((path / name).read_text())
    if mutation == 'config':
        value['lora_alpha'] = 32
    elif mutation == 'exposure_identity':
        value['identity']['train_sha256'] = 'f' * 64
    elif mutation == 'step':
        value['schedule']['completed_global_step'] = 1
    else:
        value['logical_exposure']['all_eligible_train_rows_exposed'] = False
        value['exposure_contract']['satisfied'] = False
    _write(path / name, value)
    _reseal(path)
    with pytest.raises(ValueError):
        checkpoints.validated_snapshot(path, identity)


def test_marker_and_immutability_are_required(tmp_path):
    path, identity = _publish(tmp_path)
    marker = path / 'SNAPSHOT_COMPLETE'
    marker.chmod(0o644)
    with pytest.raises(ValueError, match='not immutable'):
        checkpoints.validated_snapshot(path, identity)
    marker.write_text('0' * 64 + '\n')
    marker.chmod(0o444)
    with pytest.raises(ValueError, match='completion marker differs'):
        checkpoints.discover_snapshots(tmp_path, identity)


def test_foreign_run_and_mixed_directory_are_rejected(tmp_path):
    path, identity = _publish(tmp_path)
    wrong = deepcopy(identity)
    wrong['run_id'] = 'different-run'
    with pytest.raises(ValueError, match='expected training run'):
        checkpoints.validated_snapshot(path, wrong)
    _publish(tmp_path, step=3, run_id='different-run')
    with pytest.raises(ValueError, match='mixes training identities'):
        checkpoints.discover_snapshots(tmp_path)


def test_completed_snapshot_cannot_use_symlinked_payload(tmp_path):
    path, _ = _publish(tmp_path)
    item = path / 'adapter_model.safetensors'
    replacement = tmp_path / 'replacement.safetensors'
    replacement.write_bytes(item.read_bytes())
    replacement.chmod(0o444)
    path.chmod(0o755)
    item.unlink()
    item.symlink_to(replacement)
    path.chmod(0o555)
    try:
        with pytest.raises(ValueError, match='not immutable'):
            checkpoints.validated_snapshot(path)
    finally:
        # Pytest cannot repair a read-only parent through a dangling symlink.
        path.chmod(0o755)
        item.unlink()
