"""Completed native LoRA handoff preserves tensors and rejects false completion."""
import copy
import json
from pathlib import Path
import shutil
import struct
import tempfile
import unittest
from unittest.mock import patch

from scripts import export_world_model_s2_lora_comparison as bridge
from scripts.validate_world_model_s2_v4_train_contract import CORE_SOURCE_PATHS


class NativeLoraExportTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.addCleanup(patch.stopall)
        patch.object(bridge, 'ROOT', self.root).start()
        self.training = self.root / 'native/slurm-7'
        self.output = self.root / 'export'
        self.training.mkdir(parents=True)
        self.cfg_path, self.eval_path = self.root / 'training.json', self.root / 'evaluation.json'
        self.model = self.root / 'model'
        self.write(self.model / 'config.json', {'num_hidden_layers': 1})
        self.write(self.model / 'model.safetensors.index.json', {'weight_map': {'weight': 'model.safetensors'}})
        (self.model / 'model.safetensors').write_bytes(b'fixture base model')
        self.write(self.model / 'tokenizer.json', {'tokenizer': 'unchanged'})
        tokenizer_hashes = {'tokenizer.json': bridge.sha256_file(self.model / 'tokenizer.json')}
        arm_root = self.root / 'arm'
        (arm_root / 'tokenizer').mkdir(parents=True)
        shutil.copyfile(self.model / 'tokenizer.json', arm_root / 'tokenizer/tokenizer.json')
        tokenizer_manifest = {'method': 'plain_base_tokenizer'}
        tokenizer_manifest['manifest_sha256'] = bridge.stable_sha256(tokenizer_manifest)
        self.write(arm_root / 'tokenizer_manifest.json', tokenizer_manifest)
        arm = {'schema_version': 'mentor-rl-world-model-s0-tokenizer-arm-v4', 'method': 'plain_base_tokenizer',
               'tokenizer_manifest_sha256': tokenizer_manifest['manifest_sha256'],
               'tokenizer_artifact_hashes': {'tokenizer/tokenizer.json': tokenizer_hashes['tokenizer.json']},
               'file_hashes': {'tokenizer/tokenizer.json': tokenizer_hashes['tokenizer.json'],
                              'tokenizer_manifest.json': bridge.sha256_file(arm_root / 'tokenizer_manifest.json')}}
        self.write(arm_root / 'manifest.json', arm)
        self.manifest = {'production_id': 'fixture_production', 'build_id': 'fixture_build',
            'schema_version': 'fixture_corpus_schema', 'corpus_data_ready': True,
            'truncation_applied': False, 'test_bodies_decoded': False,
            'files': {'train.jsonl': {'sha256': 'a' * 64, 'row_count': 3},
                      'validation.jsonl': {'sha256': 'b' * 64, 'row_count': 2}},
            'contract_routes': {'S2.1': ['fixture']},
            'splits': {'train': {'stage_rows': {'S2': 3}, 'family_rows': {'S2.1': 3}}}}
        self.write(self.root / 'corpus/manifest.json', self.manifest)
        corpus = {'root': 'corpus', 'manifest_sha256': bridge.sha256_file(self.root / 'corpus/manifest.json'),
            'production_id': 'fixture_production', 'build_id': 'fixture_build',
            'manifest_schema_version': 'fixture_corpus_schema', 'train_file': 'train.jsonl',
            'validation_file': 'validation.jsonl', 'train_sha256': 'a' * 64,
            'validation_sha256': 'b' * 64, 'train_rows': 3, 'validation_rows': 2, 'test_panel_id': 'c' * 64}
        settings = {'num_nodes': 2, 'gpus_per_node': 1, 'tp_size': 1, 'ep_size': 1,
            'data_parallel_size': 2, 'num_train_epochs': 1, 'global_batch_size': 2,
            'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 1,
            'seed': 7, 'preserve_dataset_order': False}
        method = {'method_id': 'native-lora', 'output_root': 'native', 'tokenizer_method': 'plain_base_tokenizer',
            'arm_root': 'arm', 'arm_manifest_sha256': bridge.sha256_file(arm_root / 'manifest.json'),
            'tokenizer_path': 'arm/tokenizer', 'tokenizer_manifest': 'arm/tokenizer_manifest.json',
            'tokenizer_manifest_sha256': tokenizer_manifest['manifest_sha256'],
            'tokenizer_artifacts_sha256': bridge.stable_sha256(tokenizer_hashes)}
        model = {'path': 'model', 'model_identity_sha256': bridge._model_metadata_identity(self.model), 'weight_shard_count': 1}
        trainer = {'path': 'fixture_trainer.py', 'lora_rank': 2, 'lora_alpha': 4,
            'lora_dropout': 0, 'lora_targets': ['q_proj'], 'loss_contract': 'multiplex_sft_v3',
            'completion_loss_weight': 1, 'uniform_assistant_token_loss_weight': 1}
        self.cfg = {'training_id': 'fixture_training', 'run_scope': 'production', 'submission_ready': True,
            'method': method, 'model': model, 'corpus': corpus, 'trainer': trainer,
            'run_settings': settings, 'derived_schedule': {'optimizer_updates': 2, 'replica_padding_rows': 1},
            'implementation_files': [{'path': 'fixture_trainer.py', 'sha256': 'd' * 64}]}
        for name in CORE_SOURCE_PATHS | {'fixture_trainer.py'}:
            location = self.root / name
            location.parent.mkdir(parents=True, exist_ok=True)
            location.write_text('# source identity fixture: ' + name + '\n')
        self.cfg['implementation_files'] = [{'path': name, 'sha256': bridge.sha256_file(self.root / name)}
            for name in sorted(CORE_SOURCE_PATHS | {'fixture_trainer.py'})]
        parent = self.root / 'parent'
        for name in ('adapter_config.json', 'adapter_model.safetensors', 'tp_adapter_manifest.json'):
            self.write(parent / name, {'fixture': name})
        self.write(self.root / 'source_gate.json', {'gate': {'passed': True}, 'checkpoint_identity_sha256': 'e' * 64})
        parent_gate = {'gate_passed': True, 'checkpoint_path': 'parent',
            'adapter_sha256': bridge.sha256_file(parent / 'adapter_model.safetensors'),
            'checkpoint_identity_sha256': 'e' * 64,
            'files': {item.name: {'sha256': bridge.sha256_file(item)} for item in parent.iterdir()},
            'gate_receipt': bridge.reference(self.root / 'source_gate.json')}
        self.write(self.root / 'parent_gate.json', parent_gate)
        self.cfg['initialization'] = {'parent': 's1_checkpoint', 'checkpoint_path': 'parent',
            'run_id': 'qualified-s1-run', 'adapter_sha256': parent_gate['adapter_sha256'],
            'checkpoint_identity_sha256': 'e' * 64, 'parent_gate': bridge.reference(self.root / 'parent_gate.json'),
            'continue_existing_adapter': True, 'restore_parent_optimizer': False,
            'restore_parent_scheduler': False, 'start_step': 0}
        self.write(self.cfg_path, self.cfg)
        matrix = {'stage': 's2', 'models': {'fixture_model': {'path': 'model',
            'config_sha256': bridge.sha256_file(self.model / 'config.json'),
            'index_sha256': bridge.sha256_file(self.model / 'model.safetensors.index.json')}},
            'arms': [{'method_id': 'comparison-lora', 'mode': 'lora', 'model': 'fixture_model',
                      'lora': {'rank': 2, 'alpha': 4, 'dropout': 0, 'targets': ['q_proj']}}]}
        self.write(self.root / 'matrix.json', matrix)
        self.evaluation = {'training': {'config': 'training.json', 'config_sha256': bridge.sha256_file(self.cfg_path),
            'training_id': 'fixture_training', 'checkpoint_root': 'native'}, 'corpus': corpus, 'model': model,
            'execution': {'native_method_id': 'native-lora', 'evaluation_method_id': 'comparison-lora',
                          'evaluation_matrix': bridge.reference(self.root / 'matrix.json'),
                          'export_bridge': bridge.reference(Path(bridge.__file__))}}
        self.write(self.eval_path, self.evaluation)
        identity = {'run_id': 'native-lora-slurm-7', 'method_id': 'native-lora',
            'run_config_sha256': bridge.sha256_file(self.cfg_path), 'corpus_manifest_sha256': corpus['manifest_sha256'],
            'train_sha256': corpus['train_sha256'], 'validation_sha256': corpus['validation_sha256'],
            'validation_answer_key_sha256': corpus['validation_sha256'], 'model_identity_sha256': model['model_identity_sha256'],
            'tokenizer_arm_manifest_sha256': method['arm_manifest_sha256'],
            'tokenizer_manifest_sha256': method['tokenizer_manifest_sha256'],
            'tokenizer_artifacts_sha256': method['tokenizer_artifacts_sha256'],
            'training_code_sha256': bridge.validate_source_pins(self.root, self.cfg['implementation_files'])}
        objective = {'loss_contract': 'multiplex_sft_v3', 'completion_loss_weight': 1.0,
            'target_format': 'multiplex_sft_v3', 'supervised_messages': ['assistant_thinking', 'assistant_tool_call', 'assistant_final_thinking', 'assistant_final'],
            'masked_messages': ['system', 'harness', 'user', 'tool', 'earlier_assistant_final'], 'enable_thinking': True, 'reasoning_effort': 'low'}
        self.adapter = {'identity': identity, 'format': 'mentor-rl-s0-tp-lora-v1',
            'consolidated_peft_adapter': 'adapter_model.safetensors', 'objective': objective,
            'lora': {'r': 2, 'alpha': 4, 'dropout': 0}, 'logical_trainable_parameters': 16,
            'topology': {'node_count': 2, 'world_size': 2, 'tp_size': 1, 'ep_size': 1}}
        self.adapter['initialization'] = {key: self.cfg['initialization'][key]
            for key in ('parent', 'checkpoint_path', 'run_id', 'adapter_sha256')}
        self.write(self.training / 'tp_adapter_manifest.json', self.adapter)
        self.write(self.training / 'adapter_config.json', {'peft_type': 'LORA', 'bias': 'none',
            'r': 2, 'lora_alpha': 4, 'lora_dropout': 0, 'target_modules': ['q_proj']})
        header = {f'base_model.model.model.layers.0.self_attn.q_proj.lora_{role}.weight':
                  {'dtype': 'F32', 'shape': shape, 'data_offsets': offset}
                  for role, shape, offset in [('A', [2, 4], [0, 32]), ('B', [4, 2], [32, 64])]}
        raw = json.dumps(header).encode();raw += b' ' * (-len(raw) % 8)
        (self.training / 'adapter_model.safetensors').write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(range(64)))
        self.write(self.training / 'training_state.json', {'global_step': 2, 'batches_consumed_in_epoch': 2, 'epoch': 1})
        exposure = {'schema_version': 'mentor-rl-s2-training-exposure-v1', 'status': 'complete',
            'run_id': identity['run_id'], 'method_id': identity['method_id'],
            'identity': {key: identity[key] for key in ['run_config_sha256', 'corpus_manifest_sha256', 'train_sha256', 'tokenizer_arm_manifest_sha256', 'tokenizer_manifest_sha256']},
            'corpus': {'dataset_id': 'fixture_production', 'eligible_train_rows': 3,
                       'family_contract_routes_sha256': bridge.stable_sha256(self.manifest['contract_routes']), 'source_stage_counts': {'S2': 3}},
            'schedule': {'seed': 7, 'total_steps': 2, 'num_train_epochs': 1,
                'per_device_train_batch_size': 1, 'gradient_accumulation_steps': 1,
                'data_parallel_size': 2, 'preserve_order': False, 'completed_global_step': 2, 'global_batch_size': 2},
            'exposure_contract': {'scope': 'all_eligible_train_rows', 'all_eligible_train_rows_required': True, 'satisfied': True},
            'logical_exposure': {'all_eligible_train_rows_exposed': True, 'record_occurrences': 3,
                'unique_record_count': 3, 'source_stage_counts': {'S2': 3}, 'question_family_counts': {'S2.1': 3}},
            'physical_exposure': {'record_occurrences': 4, 'distributed_padding': {'record_occurrences': 1, 'included_in_logical_exposure': False}}}
        exposure['manifest_sha256'] = bridge.stable_sha256(exposure)
        self.write(self.training / 'run_contract/training_exposure.json', exposure)
        shutil.copyfile(self.cfg_path, self.training / 'run_contract/run_config.json')
        self.snapshot = self.training / 'diagnostic_snapshots/step-000002'
        self.snapshot.mkdir(parents=True)
        self.refresh_snapshot()

    @staticmethod
    def write(location, data):
        location.parent.mkdir(parents=True, exist_ok=True)
        location.write_text(json.dumps(data, indent=2) + '\n')

    def refresh_snapshot(self):
        paths = {name: self.training / name for name in ['adapter_config.json', 'adapter_model.safetensors', 'tp_adapter_manifest.json']}
        paths['training_exposure.json'] = self.training / 'run_contract/training_exposure.json'
        for name, source in paths.items():
            shutil.copyfile(source, self.snapshot / name)
        exposure = bridge.read_json(paths['training_exposure.json'])
        metadata = {'schema_version': 'mentor-rl-s2-inference-snapshot-v1', 'global_step': 2,
            'diagnostic_only': False, 'promotion_eligible': True, 'exposure_sha256': bridge.stable_sha256(exposure),
            'files': {name: bridge.sha256_file(source) for name, source in paths.items()}}
        self.write(self.snapshot / 'snapshot_metadata.json', metadata)
        (self.snapshot / 'SNAPSHOT_COMPLETE').write_text(bridge.stable_sha256(metadata) + '\n')

    def export(self):
        return bridge.export_checkpoint(self.training, self.output, self.cfg_path, self.eval_path)

    def test_exact_peft_bytes_completion_mapping_and_idempotence(self):
        result = self.export()
        self.assertEqual(result['method_id'], 'comparison-lora')
        self.assertEqual(result['native_handoff']['native_method_id'], 'native-lora')
        self.assertTrue(result['completed_training'])
        self.assertFalse(result['native_handoff']['weights_transformed'])
        self.assertEqual((self.output / 'adapter_model.safetensors').read_bytes(), (self.training / 'adapter_model.safetensors').read_bytes())
        self.assertTrue(all(item.is_file() for item in self.output.iterdir()))
        self.assertEqual(self.export(), result)
        from scripts.world_model_comparison_handoff import _read_export
        self.assertEqual(_read_export(self.output)[0], result)

    def test_rejects_incomplete_state_and_snapshot(self):
        for name in ['training_state.json', 'diagnostic_snapshots/step-000002/SNAPSHOT_COMPLETE']:
            with self.subTest(name=name):
                location = self.training / name;raw = location.read_bytes();location.unlink()
                with self.assertRaises((ValueError, FileNotFoundError)):
                    self.export()
                location.write_bytes(raw)

    def test_rejects_changed_final_adapter_bytes(self):
        location = self.training / 'adapter_model.safetensors'
        location.write_bytes(location.read_bytes()[:-1] + b'!')
        with self.assertRaisesRegex(ValueError, 'immutable snapshot'):
            self.export()

    def test_rejects_changed_native_config(self):
        self.cfg_path.write_text(self.cfg_path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'another native training config'):
            self.export()

    def test_requires_native_aggregate_code_identity_not_one_trainer_hash(self):
        location = self.training / 'tp_adapter_manifest.json'
        adapter = copy.deepcopy(self.adapter)
        adapter['identity']['training_code_sha256'] = bridge.sha256_file(self.root / 'fixture_trainer.py')
        self.write(location, adapter);self.refresh_snapshot()
        with self.assertRaisesRegex(ValueError, 'training implementation identity'):
            self.export()

    def test_rejects_another_parent_and_changed_parent_gate(self):
        location = self.training / 'tp_adapter_manifest.json'
        adapter = copy.deepcopy(self.adapter);adapter['initialization']['run_id'] = 'another-parent'
        self.write(location, adapter);self.refresh_snapshot()
        with self.assertRaisesRegex(ValueError, 'initialization'):
            self.export()
        self.write(location, self.adapter);self.refresh_snapshot()
        (self.root / 'parent_gate.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'Pinned input changed'):
            self.export()

    def test_rejects_identity_objective_topology_and_tensor_forgery(self):
        changes = [('identity', 'train_sha256', 'f' * 64), ('objective', 'completion_loss_weight', 2),
                   ('topology', 'tp_size', 9), (None, 'logical_trainable_parameters', 15)]
        location = self.training / 'tp_adapter_manifest.json'
        for section, key, value in changes:
            with self.subTest(section=section, key=key):
                data = copy.deepcopy(self.adapter)
                (data[section] if section else data)[key] = value
                self.write(location, data);self.refresh_snapshot()
                with self.assertRaises(ValueError):self.export()
        self.write(location, self.adapter)

    def test_rejects_self_consistent_false_exposure(self):
        location = self.training / 'run_contract/training_exposure.json'
        original = bridge.read_json(location)
        for section, key, value in [('logical_exposure', 'unique_record_count', 2),
                                    ('physical_exposure', 'record_occurrences', 3),
                                    ('schedule', 'completed_global_step', 1)]:
            with self.subTest(section=section, key=key):
                exposure = copy.deepcopy(original);exposure[section][key] = value
                exposure.pop('manifest_sha256');exposure['manifest_sha256'] = bridge.stable_sha256(exposure)
                self.write(location, exposure);self.refresh_snapshot()
                with self.assertRaises(ValueError):self.export()

    def test_rejects_base_model_and_tokenizer_drift(self):
        for location in [self.model / 'config.json', self.root / 'arm/tokenizer/tokenizer.json']:
            with self.subTest(location=location):
                raw = location.read_bytes();location.write_bytes(raw + b' ')
                with self.assertRaises((ValueError, RuntimeError)):self.export()
                location.write_bytes(raw)

    def test_refuses_to_replace_changed_export(self):
        self.export()
        (self.output / 'adapter_model.safetensors').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'Existing comparison export'):
            self.export()

    def test_rejects_tensor_shapes_even_when_snapshot_hashes_are_resealed(self):
        location = self.training / 'adapter_model.safetensors';raw = location.read_bytes()
        length = struct.unpack('<Q', raw[:8])[0];header = json.loads(raw[8:8 + length])
        next(iter(header.values()))['shape'] = [1, 8]
        updated = json.dumps(header).encode();updated += b' ' * (-len(updated) % 8)
        location.write_bytes(struct.pack('<Q', len(updated)) + updated + raw[8 + length:])
        self.refresh_snapshot()
        with self.assertRaisesRegex(ValueError, 'Adapter rank'):
            self.export()


if __name__ == '__main__':
    unittest.main()
