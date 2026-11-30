"""Discover immutable, hash-bound S2 inference snapshots for validation alarms.

The final evaluator's exposure guard remains separate and unchanged. Training
publishes these snapshots before pruning resumable checkpoint directories.
"""
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
import re

SNAPSHOT_FILES = ('adapter_config.json', 'adapter_model.safetensors',
                  'tp_adapter_manifest.json', 'training_exposure.json')
PUBLICATION_FILES = (*SNAPSHOT_FILES, 'snapshot_metadata.json', 'SNAPSHOT_COMPLETE')
EXPOSURE_PINS = ('run_config_sha256', 'corpus_manifest_sha256', 'train_sha256',
                 'tokenizer_arm_manifest_sha256', 'tokenizer_manifest_sha256')
STEP_NAME = re.compile(r'step-([0-9]{6,})\Z')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path):
    value = json.loads(path.read_text())
    _require(isinstance(value, dict), f'Expected a JSON object: {path.name}')
    return value


def _signature(path):
    value = path.stat()
    return value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns, value.st_mode


def _valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def _validate_config(config, manifest):
    lora = manifest.get('lora', {})
    _require(isinstance(lora, dict) and type(lora.get('r')) is int and lora['r'] > 0
             and type(lora.get('alpha')) is int and lora['alpha'] > 0 and lora.get('dropout') == 0,
             'Invalid snapshot LoRA specification')
    _require(config.get('peft_type') == 'LORA' and config.get('task_type') == 'CAUSAL_LM'
             and config.get('r') == lora['r'] and config.get('lora_alpha') == lora['alpha']
             and config.get('lora_dropout') == 0 and config.get('inference_mode') is True
             and config.get('bias') == 'none' and config.get('lora_bias') is False
             and config.get('use_dora') is False and config.get('use_rslora') is False
             and config.get('rank_pattern') == {} and config.get('alpha_pattern') == {}
             and config.get('modules_to_save') is None,
             'Snapshot adapter configuration differs from its manifest')
    _require(isinstance(config.get('target_modules'), list)
             and sorted(config['target_modules']) == ['k_proj', 'o_proj', 'q_proj', 'v_proj'],
             'Snapshot does not target the four attention projections')
    _require(isinstance(manifest.get('base_model'), str) and bool(manifest['base_model'])
             and config.get('base_model_name_or_path') == manifest['base_model'],
             'Snapshot base-model binding differs')


def validated_snapshot(path, expected_identity=None):
    """Validate one published snapshot; return JSON-serializable checkpoint info.

    ``expected_identity`` is an optional subset of the adapter manifest identity,
    usually the pinned run, corpus, model and tokenizer identities. Callers stage
    all six PUBLICATION_FILES, preserving diagnostic_snapshots/step-NNNNNN names
    and read-only permissions, then validate the staged copy again before load.
    """
    path = Path(path).absolute()
    match = STEP_NAME.fullmatch(path.name)
    _require(match is not None and path.parent.name == 'diagnostic_snapshots', 'Not an S2 snapshot path')
    step = int(match[1])
    _require(step > 0 and path.name == f'step-{step:06d}', 'Noncanonical snapshot step')
    _require(not path.is_symlink() and path.is_dir() and not path.stat().st_mode & 0o222,
             'Snapshot directory is not immutable')
    _require({p.name for p in path.iterdir()} == set(PUBLICATION_FILES), 'Snapshot file set is incomplete or unexpected')
    for name in PUBLICATION_FILES:
        item = path / name
        _require(not item.is_symlink() and item.is_file() and not item.stat().st_mode & 0o222,
                 f'Snapshot file is not immutable: {name}')
    signatures = {name: _signature(path / name) for name in PUBLICATION_FILES}
    metadata = _json(path / 'snapshot_metadata.json')
    marker = (path / 'SNAPSHOT_COMPLETE').read_text().strip()
    _require(_valid_sha(marker) and marker == _digest(metadata), 'Snapshot completion marker differs')
    _require(metadata.get('schema_version') == 'mentor-rl-s2-inference-snapshot-v1'
             and type(metadata.get('global_step')) is int and metadata['global_step'] == step,
             'Snapshot schema or published step differs')
    files = metadata.get('files')
    _require(isinstance(files, dict) and set(files) == set(SNAPSHOT_FILES), 'Snapshot payload inventory differs')
    for name, sha in files.items():
        _require(_valid_sha(sha) and _sha256(path / name) == sha, f'Snapshot payload hash differs: {name}')
    manifest, config = _json(path / 'tp_adapter_manifest.json'), _json(path / 'adapter_config.json')
    _require(manifest.get('format') == 'mentor-rl-s0-tp-lora-v1'
             and manifest.get('consolidated_peft_adapter') == 'adapter_model.safetensors',
             'Unsupported S2 adapter format')
    _validate_config(config, manifest)
    identity = manifest.get('identity')
    _require(isinstance(identity, dict)
             and all(isinstance(identity.get(k), str) and identity[k] for k in ('run_id', 'method_id'))
             and all(_valid_sha(identity.get(k)) for k in (*EXPOSURE_PINS, 'model_identity_sha256', 'tokenizer_artifacts_sha256')),
             'Snapshot adapter lacks its pinned training identity')
    if expected_identity is not None:
        _require(isinstance(expected_identity, Mapping)
                 and all(key in identity and identity[key] == value for key, value in expected_identity.items()),
                 'Snapshot does not belong to the expected training run')
    exposure = _json(path / 'training_exposure.json')
    _require(exposure.get('schema_version') == 'mentor-rl-s2-training-exposure-v1'
             and exposure.get('manifest_sha256') == _digest({k: v for k, v in exposure.items() if k != 'manifest_sha256'})
             and metadata.get('exposure_sha256') == _digest(exposure), 'Snapshot exposure receipt hash differs')
    _require(exposure.get('run_id') == identity['run_id'] and exposure.get('method_id') == identity['method_id']
             and exposure.get('identity') == {key: identity[key] for key in EXPOSURE_PINS},
             'Snapshot exposure and adapter identities differ')
    schedule = exposure.get('schedule', {})
    _require(isinstance(schedule, dict) and type(schedule.get('total_steps')) is int
             and schedule['total_steps'] >= step and schedule.get('completed_global_step') == step
             and schedule.get('num_train_epochs') == 1, 'Snapshot exposure step or schedule differs')
    is_final = step == schedule['total_steps']
    _require(exposure.get('status') == ('complete' if is_final else 'snapshot')
             and metadata.get('diagnostic_only') is (not is_final)
             and metadata.get('promotion_eligible') is is_final, 'Snapshot final/interim status differs')
    logical, contract = exposure.get('logical_exposure', {}), exposure.get('exposure_contract', {})
    _require(isinstance(logical, dict) and isinstance(contract, dict)
             and contract.get('scope') == 'all_eligible_train_rows'
             and contract.get('all_eligible_train_rows_required') is True
             and type(logical.get('all_eligible_train_rows_exposed')) is bool
             and contract.get('satisfied') is logical['all_eligible_train_rows_exposed']
             and (not is_final or contract['satisfied'] is True), 'Snapshot exposure completeness is inconsistent')
    _require(all(_signature(path / name) == signature for name, signature in signatures.items()),
             'Snapshot changed during validation')
    return {'path': str(path.resolve()), 'step': step, 'is_final': is_final, 'run_id': identity['run_id'],
            'identity': identity, 'files': files, 'snapshot_sha256': marker,
            'adapter_config': config, 'exposure': exposure}


def discover_snapshots(run_root, expected_identity=None):
    """List ready snapshots in step order, ignoring unfinished/temp directories.

    A completed but invalid snapshot is an error, never silently skipped.
    """
    root = Path(run_root) / 'diagnostic_snapshots'
    if not root.exists():
        return []
    _require(root.is_dir() and not root.is_symlink(), 'Invalid diagnostic snapshot directory')
    found = []
    for path in root.iterdir():
        if STEP_NAME.fullmatch(path.name) is None:
            continue
        marker = path / 'SNAPSHOT_COMPLETE'
        if marker.exists() or marker.is_symlink():
            found.append(validated_snapshot(path, expected_identity))
    found.sort(key=lambda item: item['step'])
    _require(not found or all(item['identity'] == found[0]['identity'] for item in found),
             'Snapshot directory mixes training identities')
    return found
