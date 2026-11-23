"""Resident, offline S2 validation inference using the existing gate contract.

The caller verifies immutable snapshot identities before construction/reload.
This worker never opens targets or final-gate bundles. Its network guard is
process-wide, so network metric publication belongs in a separate coordinator.
"""
from collections.abc import Mapping
import json
from pathlib import Path
from types import MappingProxyType

from scripts import run_world_model_s2_exact_generation as generation


DEFAULT_SETTINGS = {
    'max_new_tokens': 4096, 'max_total_tokens': 8192,
    'max_tool_call_tokens': 1024, 'max_final_prompt_tokens': 8191,
    'maximum_tool_calls': 4, 'do_sample': False, 'enable_thinking': True,
    'reasoning_effort': 'low', 'history_policy': 'retain_current_turn',
    'seed': 900913, 'local_files_only': True,
}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _adapter_dependencies():
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    return torch, get_peft_model_state_dict, set_peft_model_state_dict, load_file


class ResidentGenerator:
    """Load the base once, replace complete LoRA state, then generate a panel."""

    def __init__(self, base_model_path, tokenizer_path, snapshot_path, settings):
        _require(isinstance(settings, Mapping) and not (set(settings) - set(DEFAULT_SETTINGS)),
                 'unknown resident generation settings')
        configured = {**DEFAULT_SETTINGS, **settings}
        _require(_json(configured) == _json(DEFAULT_SETTINGS), 'the fixed S2 generation contract changed')
        self.settings = MappingProxyType(configured)
        self._ready = False
        self.snapshot_path = None
        _require(generation.install_network_guard() == generation.NETWORK_POLICY, 'offline network policy changed')
        self._torch, self._get_state, self._set_state, self._load_file = _adapter_dependencies()
        snapshot_path = Path(snapshot_path).resolve()
        config, incoming = self._read_adapter(snapshot_path)
        self._config = _json(config)
        self._torch.manual_seed(self.settings['seed'])
        self.model, self.tokenizer = generation.load_backend(
            base_model_path=Path(base_model_path).resolve(), checkpoint_path=snapshot_path,
            tokenizer_path=Path(tokenizer_path).resolve(), local_files_only=True)
        current = self._state()
        self._layout = {key: (tuple(value.shape), value.dtype, value.device) for key, value in current.items()}
        self._validate_incoming(incoming, current)
        self._verify_copied(incoming)
        self._enable_inference(snapshot_path)

    def _read_adapter(self, path):
        config = json.loads((path / 'adapter_config.json').read_text())
        _require(isinstance(config, dict) and config.get('peft_type') == 'LORA', 'snapshot is not a LoRA adapter')
        state = self._load_file(str(path / 'adapter_model.safetensors'), device='cpu')
        _require(isinstance(state, Mapping) and bool(state), 'snapshot has no adapter tensors')
        return config, state

    def _state(self):
        return self._get_state(self.model, adapter_name='default', save_embedding_layers=False)

    def _validate_incoming(self, incoming, current):
        _require(set(incoming) == set(current) == set(self._layout), 'adapter tensor keys changed or are incomplete')
        for key, expected in self._layout.items():
            value = current[key]
            _require((tuple(value.shape), value.dtype, value.device) == expected,
                     f'resident adapter layout changed: {key}')
            _require(tuple(incoming[key].shape) == expected[0], f'adapter tensor shape changed: {key}')

    def _verify_copied(self, incoming):
        current = self._state()
        self._validate_incoming(incoming, current)
        for key, value in current.items():
            # Fresh PEFT loading may promote saved BF16 adapters to FP32. A
            # refresh must preserve that resident dtype instead of hotswapping
            # parameters with tensors in the checkpoint's original dtype.
            expected = incoming[key].detach().to(device='cpu', dtype=value.dtype)
            actual = value.detach().to(device='cpu')
            _require(self._torch.equal(actual, expected), f'adapter tensor was not fully refreshed: {key}')

    def _enable_inference(self, snapshot_path):
        self.model.eval()
        self.model.config.use_cache = True
        generation.use_routed_experts(self.model)
        self.tokenizer.padding_side = 'left'
        self.device = next(self.model.parameters()).device
        self.snapshot_path = snapshot_path
        self._ready = True

    def reload(self, snapshot_path):
        """Reject incomplete/stale replacements; a failed reload blocks generate."""
        self._ready = False
        path = Path(snapshot_path).resolve()
        config, incoming = self._read_adapter(path)
        _require(_json(config) == self._config, 'adapter configuration changed')
        self._validate_incoming(incoming, self._state())
        result = self._set_state(self.model, dict(incoming), adapter_name='default',
                                 ignore_mismatched_sizes=False, low_cpu_mem_usage=False)
        _require(not result.unexpected_keys and not any('lora_' in key for key in result.missing_keys),
                 'PEFT did not load the complete adapter')
        self._verify_copied(incoming)
        self._enable_inference(path)

    def generate(self, questions, fixtures, *, batch_size=4, shard_index=0, progress=None):
        """Return ordered predictions, with optional progress(completed, total)."""
        _require(self._ready, 'resident adapter is not ready; a successful reload is required')
        _require(type(batch_size) is int and batch_size > 0 and type(shard_index) is int and shard_index >= 0,
                 'invalid validation generation batching')
        questions = list(questions)
        seen = set()
        for question in questions:
            _require(isinstance(question, Mapping)
                     and set(question) == {'row_id', 'messages', 'tools', 'metadata'}, 'unsafe validation question fields')
            row_id, messages = question['row_id'], question['messages']
            _require(isinstance(row_id, str) and row_id and row_id not in seen, 'duplicate or missing validation row ID')
            seen.add(row_id)
            _require(isinstance(messages, list) and len(messages) == 3
                     and all(isinstance(m, Mapping) for m in messages)
                     and [m.get('role') for m in messages] == ['system', 'harness', 'user']
                     and all(set(m) == {'role', 'content'} and isinstance(m['content'], str) for m in messages)
                     and isinstance(question['tools'], list) and bool(question['tools'])
                     and isinstance(question['metadata'], Mapping) and question['metadata'].get('split') == 'validation',
                     'inference requires only the public validation prefix and tools')
            fixture = generation._validate_fixture(fixtures[row_id])
            _require(fixture['row_id'] == row_id and len(fixture['steps']) <= self.settings['maximum_tool_calls'],
                     'validation fixture identity or call limit changed')
        self._torch.manual_seed(self.settings['seed'])
        predictions = []
        limits = {key: self.settings[key] for key in ('max_new_tokens', 'max_total_tokens',
                  'max_tool_call_tokens', 'max_final_prompt_tokens', 'reasoning_effort')}
        for start in range(0, len(questions), batch_size):
            batch = questions[start:start + batch_size]
            result = generation.generate_trajectory_batch(batch, fixtures=fixtures,
                model=self.model, tokenizer=self.tokenizer, device=self.device, torch_module=self._torch,
                shard_index=shard_index, network_guarded=True, **limits)
            _require([p['row_id'] for p in result] == [q['row_id'] for q in batch], 'generation reordered or omitted rows')
            predictions.extend(result)
            if progress is not None:
                progress(len(predictions), len(questions))
        return predictions
