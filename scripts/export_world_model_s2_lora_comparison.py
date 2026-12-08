#!/usr/bin/env python3
"""Expose a completed native S2 LoRA checkpoint to the common evaluator.

The native trainer already saves a consolidated standard PEFT adapter. This
handoff copies those exact model bytes and flat completion evidence, validates
the final immutable snapshot and complete single-epoch exposure, and records an
explicit native/evaluation method mapping. It neither converts tensors nor
copies repository sources/configs. No corpus rows or sealed evaluator bodies
are opened. The common inference loader still validates all export file hashes
and model tensor keys/shapes before generation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import struct
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.validate_world_model_s2_eval_contract import (
    _internal_manifest_identity, _model_metadata_identity, _validate_tokenizer,
    sha256_file, stable_sha256,
)
from scripts.validate_world_model_s2_v4_train_contract import validate_source_pins


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path(value):
    return (ROOT / value).resolve()


def read_json(location):
    value = json.loads(Path(location).read_text())
    require(isinstance(value, dict), 'Expected one JSON object: ' + str(location))
    return value


def reference(location):
    location = Path(location).resolve()
    return {'path': str(location.relative_to(ROOT)) if location.is_relative_to(ROOT) else str(location),
            'sha256': sha256_file(location)}


def check_pin(pin):
    location = path(pin['path'])
    require(location.is_file() and not location.is_symlink(), 'Missing or linked pinned input')
    require(sha256_file(location) == pin['sha256'], 'Pinned input changed: ' + str(location))
    return location


def adapter_inventory(location, rank, targets, layer_count):
    """Check a standard PEFT tensor header without loading torch or tensors."""
    size = location.stat().st_size
    with location.open('rb') as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, 'Truncated adapter tensor header')
        length = struct.unpack('<Q', prefix)[0]
        require(1 <= length <= min(16 * 1024 * 1024, size - 8), 'Invalid adapter tensor header size')
        header = json.loads(stream.read(length))
    require(isinstance(header, dict), 'Invalid adapter tensor header')
    pairs, intervals, elements = {}, [], 0
    for name, tensor in header.items():
        if name == '__metadata__':
            continue
        match = re.fullmatch(r'base_model\.model\..*layers\.([0-9]+)\..*\.([^.]+)\.lora_([AB])\.weight', name)
        require(match is not None and match[2] in targets, 'Unexpected adapter tensor: ' + name)
        shape, offsets = tensor.get('shape'), tensor.get('data_offsets')
        require(isinstance(shape, list) and len(shape) == 2
                and all(type(n) is int and n > 0 for n in shape), 'Invalid adapter tensor shape')
        require(shape[0 if match[3] == 'A' else 1] == rank, 'Adapter rank differs from its config')
        require(isinstance(offsets, list) and len(offsets) == 2
                and all(type(n) is int for n in offsets), 'Invalid adapter data offsets')
        width = {'BF16': 2, 'F16': 2, 'F32': 4}.get(tensor.get('dtype'))
        require(width is not None and offsets[1] - offsets[0] == math.prod(shape) * width,
                'Adapter tensor dtype/shape/byte count differs')
        key = (int(match[1]), match[2])
        require(match[3] not in pairs.setdefault(key, set()), 'Duplicate adapter tensor role')
        pairs[key].add(match[3])
        intervals.append(offsets)
        elements += math.prod(shape)
    require(set(pairs) == {(layer, target) for layer in range(layer_count) for target in targets}
            and all(value == {'A', 'B'} for value in pairs.values()), 'Adapter lacks complete attention layer coverage')
    cursor = 0
    for first, last in sorted(intervals):
        require(first == cursor and last > first, 'Adapter tensor data overlaps or has gaps')
        cursor = last
    require(cursor == size - 8 - length, 'Adapter tensor payload is incomplete or has trailing bytes')
    return {'tensor_count': len(intervals), 'parameter_count': elements}


def export_checkpoint(training_dir, output_dir, training_config, evaluation_config):
    training_dir, output_dir = path(training_dir), path(output_dir)
    training_config, evaluation_config = path(training_config), path(evaluation_config)
    config, evaluation = read_json(training_config), read_json(evaluation_config)
    config_pin, evaluation_pin = reference(training_config), reference(evaluation_config)
    require(path(evaluation['training']['config']) == training_config
            and evaluation['training']['config_sha256'] == config_pin['sha256']
            and evaluation['training']['training_id'] == config['training_id'], 'Evaluation names another native training config')
    require(config.get('run_scope') == 'production' and config.get('submission_ready') is True,
            'Only a production training configuration can be exported')
    execution, method, settings = evaluation['execution'], config['method'], config['run_settings']
    require(check_pin(execution['export_bridge']) == Path(__file__).resolve(), 'Evaluation names another export bridge')
    native_method = execution['native_method_id']
    require(native_method == method['method_id']
            and path(evaluation['training']['checkpoint_root']) == path(method['output_root'])
            and training_dir.parent == path(method['output_root'])
            and re.fullmatch(r'slurm-[1-9][0-9]*', training_dir.name), 'Input is not the bound final native training directory')
    require(config['model'] == evaluation['model'], 'Native/evaluation model identities differ')
    corpus = config['corpus']
    for key in ('root', 'manifest_sha256', 'train_sha256', 'train_rows', 'validation_sha256', 'validation_rows', 'test_panel_id'):
        require(corpus[key] == evaluation['corpus'][key], 'Native/evaluation corpus differs: ' + key)
    corpus_path = path(corpus['root']) / 'manifest.json'
    require(sha256_file(corpus_path) == corpus['manifest_sha256'], 'Native corpus manifest changed')
    manifest = read_json(corpus_path)
    require(manifest.get('production_id') == corpus['production_id']
            and manifest.get('build_id') == corpus['build_id']
            and manifest.get('schema_version') == corpus['manifest_schema_version']
            and manifest.get('corpus_data_ready') is True
            and manifest.get('truncation_applied') is False
            and manifest.get('test_bodies_decoded') is False, 'Native corpus is not the declared ready release')
    for split in ('train', 'validation'):
        file_pin = manifest['files'][corpus[split + '_file']]
        require(file_pin['sha256'] == corpus[split + '_sha256']
                and file_pin['row_count'] == corpus[split + '_rows'], 'Native corpus split declaration changed')
    matrix_path = check_pin(execution['evaluation_matrix'])
    matrix = read_json(matrix_path)
    arms = [arm for arm in matrix['arms'] if arm['method_id'] == execution['evaluation_method_id']]
    require(len(arms) == 1 and arms[0]['mode'] == 'lora' and matrix['stage'] == 's2', 'Evaluation method is not one S2 LoRA arm')
    arm, trainer = arms[0], config['trainer']
    lora = arm['lora']
    require((trainer['lora_rank'], trainer['lora_alpha'], trainer['lora_dropout'], set(trainer['lora_targets']))
            == (lora['rank'], lora['alpha'], lora['dropout'], set(lora['targets'])), 'Native/evaluation LoRA configurations differ')
    require(trainer['loss_contract'] == 'multiplex_sft_v3'
            and trainer['completion_loss_weight'] == trainer['uniform_assistant_token_loss_weight'] == 1,
            'Native objective is not uniform assistant token loss')
    model_path = path(config['model']['path'])
    spec = matrix['models'][arm['model']]
    require(model_path == path(spec['path']) and _model_metadata_identity(model_path) == config['model']['model_identity_sha256'],
            'Native base-model metadata identity changed')
    model_identity = {key: spec[key] for key in ('config_sha256', 'index_sha256')}
    require(sha256_file(model_path / 'config.json') == model_identity['config_sha256']
            and sha256_file(model_path / 'model.safetensors.index.json') == model_identity['index_sha256'], 'Evaluation base-model metadata changed')
    index = read_json(model_path / 'model.safetensors.index.json')
    shards = set(index['weight_map'].values())
    require(shards and len(shards) == config['model']['weight_shard_count']
            and all(Path(name).name == name and (model_path / name).is_file() for name in shards), 'Base-model shard metadata/inventory is incomplete')
    native_tokenizer, _, _, _, _ = _validate_tokenizer(
        repo_root=ROOT, method=method, training_method=method)
    tokenizer_hashes = {item.name: sha256_file(item) for item in model_path.iterdir()
                        if item.is_file() and (item.name.startswith('tokenizer')
                            or item.name in {'chat_template.jinja', 'special_tokens_map.json'})}
    require(tokenizer_hashes and all((native_tokenizer / name).is_file()
            and sha256_file(native_tokenizer / name) == digest for name, digest in tokenizer_hashes.items()),
            'Native and evaluation tokenizer bytes differ')
    run_id = native_method + '-' + training_dir.name
    files = {name: training_dir / name for name in ('adapter_config.json', 'adapter_model.safetensors', 'tp_adapter_manifest.json', 'training_state.json')}
    files['training_exposure.json'] = training_dir / 'run_contract/training_exposure.json'
    for location in files.values():
        require(location.is_file() and not location.is_symlink(), 'Native completion evidence is missing or linked')
    require(sha256_file(training_dir / 'run_contract/run_config.json') == config_pin['sha256'], 'Saved native run config differs from its expected pin')
    adapter, adapter_config = read_json(files['tp_adapter_manifest.json']), read_json(files['adapter_config.json'])
    initialization = config['initialization']
    expected_parent = {key: initialization[key] for key in ('parent', 'run_id', 'adapter_sha256')}
    expected_parent['checkpoint_path'] = str(path(initialization['checkpoint_path']))
    observed_parent = dict(adapter.get('initialization', {}))
    if isinstance(observed_parent.get('checkpoint_path'), str):
        observed_parent['checkpoint_path'] = str(path(observed_parent['checkpoint_path']))
    require(observed_parent == expected_parent and initialization['parent'] == 's1_checkpoint'
            and initialization['continue_existing_adapter'] is True
            and initialization['restore_parent_optimizer'] is False
            and initialization['restore_parent_scheduler'] is False and initialization['start_step'] == 0,
            'Native adapter initialization differs from the configured S1 parent')
    parent_gate_path = check_pin(initialization['parent_gate'])
    parent_gate = read_json(parent_gate_path)
    parent_path = path(initialization['checkpoint_path'])
    require(parent_gate.get('gate_passed') is True
            and path(parent_gate['checkpoint_path']) == parent_path
            and parent_gate['adapter_sha256'] == initialization['adapter_sha256']
            and parent_gate['checkpoint_identity_sha256'] == initialization['checkpoint_identity_sha256'],
            'Configured S1 parent gate differs from its native initialization')
    for name in ('adapter_config.json', 'adapter_model.safetensors', 'tp_adapter_manifest.json'):
        require(sha256_file(parent_path / name) == parent_gate['files'][name]['sha256'], 'Configured S1 parent artifact changed')
    require(sha256_file(parent_path / 'adapter_model.safetensors') == initialization['adapter_sha256'], 'Configured S1 parent adapter hash changed')
    source_gate = read_json(check_pin(parent_gate['gate_receipt']))
    require(source_gate.get('gate', {}).get('passed') is True
            and source_gate.get('checkpoint_identity_sha256') == initialization['checkpoint_identity_sha256'],
            'Configured S1 parent source gate does not qualify these weights')
    identity = adapter['identity']
    expected_identity = {'run_id': run_id, 'method_id': native_method,
        'run_config_sha256': config_pin['sha256'], 'corpus_manifest_sha256': corpus['manifest_sha256'],
        'train_sha256': corpus['train_sha256'], 'validation_sha256': corpus['validation_sha256'],
        'validation_answer_key_sha256': corpus['validation_sha256'],
        'model_identity_sha256': config['model']['model_identity_sha256'],
        'tokenizer_arm_manifest_sha256': method['arm_manifest_sha256'],
        'tokenizer_manifest_sha256': method['tokenizer_manifest_sha256'],
        'tokenizer_artifacts_sha256': method['tokenizer_artifacts_sha256']}
    require(all(identity.get(key) == value for key, value in expected_identity.items()), 'Native adapter identity differs from its completed run')
    code_identity = validate_source_pins(ROOT, config['implementation_files'])
    require(identity['training_code_sha256'] == code_identity, 'Native adapter training implementation identity changed')
    expected_objective = {'loss_contract': 'multiplex_sft_v3', 'completion_loss_weight': 1.0,
        'target_format': 'multiplex_sft_v3', 'supervised_messages': ['assistant_thinking', 'assistant_tool_call', 'assistant_final_thinking', 'assistant_final'],
        'masked_messages': ['system', 'harness', 'user', 'tool', 'earlier_assistant_final'], 'enable_thinking': True, 'reasoning_effort': 'low'}
    require(adapter['format'] == 'mentor-rl-s0-tp-lora-v1'
            and adapter['consolidated_peft_adapter'] == 'adapter_model.safetensors'
            and adapter['objective'] == expected_objective
            and adapter['lora'] == {'r': lora['rank'], 'alpha': lora['alpha'], 'dropout': lora['dropout']}, 'Native adapter format/objective changed')
    require(adapter_config.get('peft_type') == 'LORA' and adapter_config.get('bias') == 'none'
            and adapter_config.get('r') == lora['rank'] and adapter_config.get('lora_alpha') == lora['alpha']
            and adapter_config.get('lora_dropout') == lora['dropout']
            and set(adapter_config.get('target_modules', [])) == set(lora['targets'])
            and not any(adapter_config.get(key) for key in ('modules_to_save', 'use_dora', 'use_rslora', 'rank_pattern', 'alpha_pattern')),
            'Native PEFT adapter configuration changed')
    topology = adapter['topology']
    for key, expected in {'node_count': settings['num_nodes'], 'world_size': settings['num_nodes'] * settings['gpus_per_node'],
                          'tp_size': settings['tp_size'], 'ep_size': settings['ep_size']}.items():
        require(topology[key] == expected, 'Native adapter topology changed')
    steps = config['derived_schedule']['optimizer_updates']
    rows, batch = corpus['train_rows'], settings['global_batch_size']
    require(settings['num_train_epochs'] == 1 and steps == math.ceil(rows / batch)
            and batch == settings['data_parallel_size'] * settings['per_device_train_batch_size'] * settings['gradient_accumulation_steps'], 'Native single-epoch schedule changed')
    state, exposure = read_json(files['training_state.json']), read_json(files['training_exposure.json'])
    require(state == {'global_step': steps, 'batches_consumed_in_epoch': steps, 'epoch': 1}, 'Native final training state is incomplete')
    _internal_manifest_identity(exposure, 'native complete exposure')
    require(exposure['schema_version'] == 'mentor-rl-s2-training-exposure-v1'
            and exposure['status'] == 'complete' and exposure['run_id'] == run_id
            and exposure['method_id'] == native_method
            and all(exposure['identity'].get(key) == expected_identity[key] for key in exposure['identity'])
            and set(exposure['identity']) == {'run_config_sha256', 'corpus_manifest_sha256', 'train_sha256', 'tokenizer_arm_manifest_sha256', 'tokenizer_manifest_sha256'},
            'Native exposure identity/status changed')
    require(exposure['corpus']['dataset_id'] == manifest['production_id']
            and exposure['corpus']['eligible_train_rows'] == rows
            and exposure['corpus']['family_contract_routes_sha256'] == stable_sha256(manifest['contract_routes'])
            and exposure['corpus']['source_stage_counts'] == manifest['splits']['train']['stage_rows'], 'Native exposure corpus declaration changed')
    expected_schedule = {'seed': settings['seed'], 'total_steps': steps, 'num_train_epochs': 1,
        'per_device_train_batch_size': settings['per_device_train_batch_size'], 'gradient_accumulation_steps': settings['gradient_accumulation_steps'],
        'data_parallel_size': settings['data_parallel_size'], 'preserve_order': settings['preserve_dataset_order'],
        'completed_global_step': steps, 'global_batch_size': batch}
    require(exposure['schedule'] == expected_schedule
            and exposure['exposure_contract'] == {'scope': 'all_eligible_train_rows', 'all_eligible_train_rows_required': True, 'satisfied': True}, 'Native complete exposure schedule changed')
    logical, physical = exposure['logical_exposure'], exposure['physical_exposure']
    padding = steps * batch - rows
    require(logical['all_eligible_train_rows_exposed'] is True
            and logical['record_occurrences'] == logical['unique_record_count'] == rows
            and logical['source_stage_counts'] == exposure['corpus']['source_stage_counts']
            and logical['question_family_counts'] == manifest['splits']['train']['family_rows']
            and physical['record_occurrences'] == steps * batch
            and physical['distributed_padding']['record_occurrences'] == padding
            and physical['distributed_padding']['included_in_logical_exposure'] is False
            and config['derived_schedule']['replica_padding_rows'] == padding,
            'Native logical exposure or synchronization padding is incomplete')
    snapshot = training_dir / 'diagnostic_snapshots' / f'step-{steps:06d}'
    metadata = read_json(snapshot / 'snapshot_metadata.json')
    require((snapshot / 'SNAPSHOT_COMPLETE').read_text().strip() == stable_sha256(metadata)
            and metadata['schema_version'] == 'mentor-rl-s2-inference-snapshot-v1'
            and metadata['global_step'] == steps and metadata['diagnostic_only'] is False
            and metadata['promotion_eligible'] is True and metadata['exposure_sha256'] == stable_sha256(exposure), 'Final immutable snapshot completion identity changed')
    require(set(metadata['files']) == {'adapter_config.json', 'adapter_model.safetensors', 'tp_adapter_manifest.json', 'training_exposure.json'}, 'Final immutable snapshot inventory changed')
    for name, expected in metadata['files'].items():
        require(sha256_file(snapshot / name) == expected == sha256_file(files[name]), 'Native final adapter/completion bytes differ from immutable snapshot')
    text_config = read_json(model_path / 'config.json')
    text_config = text_config.get('text_config', text_config)
    tensors = adapter_inventory(files['adapter_model.safetensors'], lora['rank'], lora['targets'], text_config['num_hidden_layers'])
    require(tensors['parameter_count'] == adapter['logical_trainable_parameters'], 'Native adapter parameter inventory changed')
    files.update(snapshot_metadata_json=snapshot / 'snapshot_metadata.json', SNAPSHOT_COMPLETE=snapshot / 'SNAPSHOT_COMPLETE')
    # Flat filenames are required by the shared export verifier.
    files['snapshot_metadata.json'] = files.pop('snapshot_metadata_json')
    file_hashes = {name: sha256_file(location) for name, location in files.items()}
    artifact = {'schema_version': 'mentor-rl-native-lora-comparison-export-v1',
        'stage': 's2', 'model': arm['model'], 'mode': 'lora', 'method_id': arm['method_id'],
        'run_id': run_id, 'lora': lora, 'tiny_model': False, 'completed_training': True,
        'step': steps, 'format': 'peft', 'weight_layout': 'peft_adapter',
        'peft_load_kwargs': {'autocast_adapter_dtype': False}, 'model_identity': model_identity,
        'tokenizer_hashes': tokenizer_hashes, 'files': file_hashes,
        'native_handoff': {'training_directory': str(training_dir), 'native_method_id': native_method,
            'training_config': config_pin, 'evaluation_config': evaluation_pin,
            'native_adapter_identity': identity, 'adapter_tensor_inventory': tensors,
            'qualified_parent_gate': reference(parent_gate_path),
            'completed_exposure_sha256': file_hashes['training_exposure.json'],
            'source_file_pins': {name: reference(location) for name, location in files.items()},
            'bridge': reference(Path(__file__)), 'weights_transformed': False,
            'repository_sources_or_configs_copied': False, 'sealed_test_bodies_read': False}}
    if output_dir.exists():
        require(read_json(output_dir / 'comparison_export.json') == artifact
                and {item.name for item in output_dir.iterdir()} == set(file_hashes) | {'comparison_export.json'}
                and all(sha256_file(output_dir / name) == digest for name, digest in file_hashes.items()), 'Existing comparison export has a different identity or file inventory')
        return artifact
    staging = output_dir.with_name(output_dir.name + '.incomplete')
    require(not staging.exists(), 'An incomplete export already exists; inspect it before retrying')
    staging.mkdir(parents=True)
    try:
        for name, source in files.items():
            shutil.copyfile(source, staging / name)
            require(sha256_file(staging / name) == file_hashes[name] == sha256_file(source), 'Native artifact changed during export')
        require(reference(training_config) == config_pin and reference(evaluation_config) == evaluation_pin, 'Handoff configuration changed during export')
        (staging / 'comparison_export.json').write_text(json.dumps(artifact, indent=2) + '\n')
        staging.rename(output_dir)
    except BaseException:
        shutil.rmtree(staging)
        raise
    return artifact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('training-dir', 'output-dir', 'training-config', 'evaluation-config'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    artifact = export_checkpoint(args.training_dir, args.output_dir, args.training_config, args.evaluation_config)
    print(json.dumps({'output_dir': str(path(args.output_dir)), 'method_id': artifact['method_id'],
                      'run_id': artifact['run_id'], 'step': artifact['step']}))


if __name__ == '__main__':
    main()
