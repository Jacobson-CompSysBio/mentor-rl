"""Reject detached canonical receipts and unqualified S2 native pilot evidence."""

from copy import deepcopy
import json

import pytest

from scripts import qualify_world_model_comparison_native as native
from scripts import train_sft_s0_zero3 as trainer
from scripts import world_model_comparison_handoff as handoff
from scripts import world_model_s0_zero3 as zero3
from scripts.world_model_comparison_tracking import TRAIN_METRICS


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def pinned_source(tmp_path, monkeypatch):
    monkeypatch.setattr(native, 'ROOT', tmp_path)
    config = tmp_path / 'config/matrix.json';save(config, {'matrix': True})
    code = tmp_path / 'scripts/trainer.py';code.parent.mkdir();code.write_text('qualified source\n')
    cache = tmp_path / 'cache/cache-key';save(cache / 'manifest.json', {'cache': True})
    source = {'snapshot_path': str(tmp_path), 'file_sha256': {
        'config/matrix.json': native.file_sha256(config), 'scripts/trainer.py': native.file_sha256(code)},
        'trainer_code_sha256': {'scripts/trainer.py': native.file_sha256(code)},
        'cache_contracts': {'s2': {'gpt_oss_120b': {'key': cache.name, 'path': str(cache), 'identity': {'cache': 'contract'}}}}}
    receipt = tmp_path / 'launch_reports/source.json';save(receipt, source)
    return config, code, cache, receipt, source


def test_canonical_source_receipt_and_historical_default_bind_identical_files(pinned_source):
    config, _, _, receipt, source = pinned_source
    digest = native.file_sha256(receipt);matrix = native.file_sha256(config)
    assert native.checked_source_receipt(config, digest, matrix, receipt) == (receipt, source)
    default = native.ROOT / 'snapshot_identity.json';default.write_bytes(receipt.read_bytes())
    assert native.checked_source_receipt(config, digest, matrix) == (default, source)


@pytest.mark.parametrize('change,reason', [('file', 'Frozen source changed'), ('root', 'source path'),
    ('matrix', 'absent'), ('receipt', 'identity changed')])
def test_source_receipt_rejects_changed_inputs_or_detached_inventory(pinned_source, change, reason):
    config, code, _, receipt, source = pinned_source
    digest = native.file_sha256(receipt)
    if change == 'file':
        code.write_text('changed')
    elif change == 'root':
        source['snapshot_path'] = '/another/source';save(receipt, source);digest = native.file_sha256(receipt)
    elif change == 'matrix':
        source['file_sha256'].pop('config/matrix.json');save(receipt, source);digest = native.file_sha256(receipt)
    else:
        receipt.write_text(receipt.read_text() + '\n')
    with pytest.raises(ValueError, match=reason):
        native.checked_source_receipt(config, digest, native.file_sha256(config), receipt)


@pytest.fixture
def s2_preflight(pinned_source, monkeypatch):
    config, _, cache, receipt, source = pinned_source
    matrix = {'stage': 's2', 'shared_settings': {'global_batch_size': 184, 'num_train_epochs': 1, 'max_length': 8192},
              'arms': [{'method_id': 'oss120b-s2-full', 'model': 'gpt_oss_120b', 'mode': 'full', 'lora': None,
                        'proposed_topology': {'tp': 8, 'dp': 184, 'pp': 1, 'micro_batch_size': 1,
                                              'gradient_accumulation_steps': 1, 'zero_stage': 3}}]}
    baseline = {'corpus': {'train_rows': 228600, 'validation_rows': 22540, 'max_length': 8192}}
    monkeypatch.setenv('SLURM_JOB_ID', '123');monkeypatch.setenv('SLURM_JOB_NUM_NODES', '184');monkeypatch.setenv('SLURM_NTASKS', '1472')
    monkeypatch.setattr(zero3, 'load_matrix', lambda *_: (matrix, baseline))
    monkeypatch.setattr(zero3, 'cache_location', lambda *_: (cache, {'cache': 'contract'}))
    monkeypatch.setattr(zero3, 'read_cache', lambda *_, **kwargs: ({'train': range(228600), 'validation': range(22540)}, cache.name))
    current_code = deepcopy(source['trainer_code_sha256'])
    monkeypatch.setattr(trainer, 'code_identity', lambda: current_code)
    monkeypatch.setattr(handoff, 'validate_parent_export', lambda *_, **kwargs: {'parent': 'validated S1 full export'})
    args = (config, 'oss120b-s2-full', native.file_sha256(receipt), native.file_sha256(config))
    return args, receipt, source, matrix


def test_s2_preflight_derives_1243_updates_and_8192_context_from_pinned_inputs(s2_preflight):
    args, receipt, _, _ = s2_preflight
    report = native.preflight(*args, parent_export='parent', parent_report='gate', source_receipt=receipt)
    assert report['expected_full_updates'] == 1243 and report['max_length'] == 8192
    assert report['stage'] == 's2' and report['epochs'] == 1
    assert report['parent'] == {'parent': 'validated S1 full export'}
    assert report['source_receipt'] == str(receipt)
    with pytest.raises(ValueError, match='previous-stage parent'):
        native.preflight(*args, source_receipt=receipt)


def test_canonical_router_preflight_requires_twenty_updates_and_gpu_parity(s2_preflight, monkeypatch):
    args, receipt, _, matrix = s2_preflight
    matrix['shared_settings']['activation_checkpointing_overrides'] = {'gpt_oss_120b': 'reentrant_with_consistent_routing_v3'}
    monkeypatch.setenv('NATIVE_PILOT_UPDATES', '20')
    monkeypatch.setenv('NATIVE_ROUTER_PARITY', '1')
    report = native.preflight(*args, parent_export='parent', parent_report='gate', source_receipt=receipt)
    assert report['pilot_updates'] == 20
    monkeypatch.setenv('NATIVE_PILOT_UPDATES', '3')
    with pytest.raises(ValueError, match='twenty native updates'):
        native.preflight(*args, parent_export='parent', parent_report='gate', source_receipt=receipt)


@pytest.mark.parametrize('change,reason', [('context', 'context differs'), ('cache', 'cache differs'), ('code', 'Trainer source identity')])
def test_s2_preflight_rejects_context_cache_or_code_mismatches(s2_preflight, change, reason):
    args, receipt, source, matrix = s2_preflight
    if change == 'context':
        matrix['shared_settings']['max_length'] = 4096
    else:
        if change == 'cache':
            source['cache_contracts']['s2']['gpt_oss_120b']['key'] = 'wrong'
        else:
            source['trainer_code_sha256'] = {'scripts/trainer.py': 'wrong'}
        save(receipt, source);args = (*args[:2], native.file_sha256(receipt), args[3])
    with pytest.raises(ValueError, match=reason):
        native.preflight(*args, parent_export='parent', parent_report='gate', source_receipt=receipt)


@pytest.fixture
def resumed_s2(tmp_path, monkeypatch):
    monkeypatch.setattr(native, 'ROOT', tmp_path)
    training = tmp_path / 'data/world_model_v4/checkpoints/diagnostic_runs/native/training'
    preflight = {'stage': 's2', 'parent': {'previous': 'S1'}, 'expected_full_updates': 1243, 'method_id': 'oss120b-s2-full',
                 'global_batch_size': 184, 'dp_size': 184, 'world_size': 1472, 'updates_per_epoch': 1243,
                 'model': 'gpt_oss_120b', 'mode': 'full', 'matrix_sha256': 'matrix', 'cache_key': 'cache',
                 'code_sha256': {'trainer': 'code'}, 'job_id': '123', 'snapshot_identity_sha256': 'source', 'cache_manifest_sha256': 'cache-manifest'}
    summary = {'step': 4, 'invocation_updates': 1, 'world_size': 1472, 'global_batch_size': 184,
               'logical_rows_seen': 736, 'row_exposures': 736, 'physical_row_exposures': 736, 'padding_rows_seen': 0,
               'total_training_steps': 1243, 'updates_per_epoch': 1243, 'completed_training': False,
               'stopped_for_walltime': False, 'tiny_model': False, 'execution_device': 'rocm',
               'curriculum_promotion_eligible': False, 'sealed_test_opened': False, 'initialization': preflight['parent'],
               'activation_checkpointing': 'reentrant_with_routing_replay_v2', 'run_id': 'pilot-123',
               'parallelism': {'tp_size': 8, 'dp_size': 184}, 'tracking': {'mode': 'disabled'},
               'diagnostic_longest_batch': list(range(184)), 'routing_replay': {'forwards': 36, 'replays': 36},
               'resume_verification': {'global_steps': 3, 'optimizer_steps': [3]}, 'final_checkpoint': 'checkpoint-step-000004'}
    summary.update({k: preflight[k] for k in ('method_id', 'model', 'mode', 'stage', 'matrix_sha256', 'cache_key', 'code_sha256')})
    save(training / 'training_summary.json', summary);save(training / 'run_identity.json', summary)
    save(training / 'deepspeed_config.json', {'train_batch_size': 184, 'train_micro_batch_size_per_gpu': 1,
        'gradient_accumulation_steps': 1, 'zero_optimization': {'stage': 3}})
    save(training.parent / 'resume_source.json', {'step': 3, 'run_id': 'pilot-123'})
    metrics = [{**{key: 1.0 for key in TRAIN_METRICS}, 'step': step, 'train/update_seconds': 10.0} for step in range(1, 5)]
    (training / 'metrics.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in metrics))
    checkpoint = training / summary['final_checkpoint'];save(checkpoint / 'comparison_state.json', summary)
    (checkpoint / 'CHECKPOINT_COMPLETE').write_text('complete\n')
    export = deepcopy(summary);export.update(files={'weights': 'sha'}, weight_layout='native_model_state_dict')
    monkeypatch.setattr(trainer, 'code_identity', lambda: preflight['code_sha256'])
    monkeypatch.setattr(handoff, '_read_export', lambda *_, **kwargs: (export, 'export-receipt'))
    return training, preflight, summary, export


def test_s2_native_resume_requires_four_updates_actual_adam_and_routing_replay(resumed_s2):
    training, preflight, _, _ = resumed_s2
    result = native.verify_native(training, preflight)
    assert result['passed'] and result['optimizer_updates'] == 4 and result['logical_rows_seen'] == 736
    assert result['promotion_eligible'] is False and result['s0_walltime_estimate'] is None


@pytest.mark.parametrize('change,reason', [('adam', 'actual Adam'), ('longest', 'longest-sequence'),
    ('replay', 'checkpointed layer'), ('schedule', 'total_training_steps'), ('promotion', 'complete training run')])
def test_s2_native_resume_rejects_invalid_qualification_evidence(resumed_s2, change, reason):
    training, preflight, summary, export = resumed_s2
    if change == 'adam': summary['resume_verification']['optimizer_steps'] = [2]
    elif change == 'longest':
        identity = native.read(training / 'run_identity.json');identity['diagnostic_longest_batch'].pop();save(training / 'run_identity.json', identity)
    elif change == 'replay': summary['routing_replay']['replays'] = 35
    elif change == 'schedule': summary['total_training_steps'] = 301
    else: export['completed_training'] = True
    save(training / 'training_summary.json', summary)
    with pytest.raises(ValueError, match=reason):
        native.verify_native(training, preflight)
