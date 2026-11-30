"""CPU-only adapter lifecycle checks; no model, GPU, network or corpus reads."""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from runtime.world_model import s2_alarm_inference_v3 as alarm


KEYS = ('layer.lora_A.weight', 'layer.lora_B.weight')


class Tensor:
    def __init__(self, values, dtype='bfloat16', device='cpu'):
        self.values, self.dtype, self.device = tuple(values), dtype, device
        self.shape = (len(self.values),)

    def detach(self):
        return self

    def to(self, *, device=None, dtype=None):
        return Tensor(self.values, dtype or self.dtype, device or self.device)


class GptOssExperts:
    training = True


class Model:
    def __init__(self, state):
        self.state = {key: value.to(dtype='float32') for key, value in state.items()}
        self.experts = [GptOssExperts(), GptOssExperts()]
        self.dropout = SimpleNamespace(training=True)
        self.config = SimpleNamespace(num_hidden_layers=2, use_cache=False)

    def eval(self):
        for module in self.modules():
            module.training = False

    def modules(self):
        return [*self.experts, self.dropout]

    def parameters(self):
        return iter(self.state.values())


@pytest.fixture
def environment(tmp_path, monkeypatch):
    files, loads, copies, batches, seeds = {}, [], [], [], []
    config = {'peft_type': 'LORA', 'r': 32, 'lora_alpha': 64, 'inference_mode': True}

    def snapshot(name, values=(1, 2), changed_config=None):
        path = tmp_path / name
        path.mkdir()
        (path / 'adapter_config.json').write_text(json.dumps(changed_config or config))
        files[str(path / 'adapter_model.safetensors')] = {
            key: Tensor([value, value + 1]) for key, value in zip(KEYS, values)}
        return path

    first, second = snapshot('first'), snapshot('second', (10, 20))

    def load_file(path, *, device):
        assert device == 'cpu'
        return deepcopy(files[path])

    def get_state(model, **kwargs):
        assert kwargs == {'adapter_name': 'default', 'save_embedding_layers': False}
        return dict(model.state)

    def set_state(model, incoming, **kwargs):
        assert kwargs == {'adapter_name': 'default', 'ignore_mismatched_sizes': False, 'low_cpu_mem_usage': False}
        copies.append(deepcopy(incoming))
        for key, value in incoming.items():
            model.state[key] = value.to(dtype=model.state[key].dtype)
        return SimpleNamespace(missing_keys=['base_model.weight'], unexpected_keys=[])

    def load_backend(**kwargs):
        assert kwargs['local_files_only'] is True
        loads.append(kwargs)
        state = load_file(str(kwargs['checkpoint_path'] / 'adapter_model.safetensors'), device='cpu')
        return Model(state), SimpleNamespace(padding_side='right')

    def generate_batch(questions, **kwargs):
        batches.append((deepcopy(questions), kwargs))
        return [{'row_id': q['row_id'], 'network_used_false': kwargs['network_guarded']} for q in questions]

    torch = SimpleNamespace(manual_seed=seeds.append, equal=lambda a, b: a.values == b.values)
    monkeypatch.setattr(alarm, '_adapter_dependencies', lambda: (torch, get_state, set_state, load_file))
    monkeypatch.setattr(alarm.generation, 'load_backend', load_backend)
    monkeypatch.setattr(alarm.generation, 'install_network_guard', lambda: alarm.generation.NETWORK_POLICY)
    monkeypatch.setattr(alarm.generation, 'generate_trajectory_batch', generate_batch)
    runner = alarm.ResidentGenerator(tmp_path / 'base', tmp_path / 'tokenizer', first, alarm.DEFAULT_SETTINGS)
    return SimpleNamespace(runner=runner, files=files, loads=loads, copies=copies, batches=batches,
                           first=first, second=second, snapshot=snapshot, config=config, seeds=seeds)


def panel(count=1):
    questions = [{'row_id': f'validation-{i}',
                  'messages': [{'role': role, 'content': '{}'} for role in ('system', 'harness', 'user')],
                  'tools': [{'type': 'function', 'function': {'name': 'get_neighbors'}}],
                  'metadata': {'split': 'validation'}} for i in range(count)]
    fixtures = {q['row_id']: {'schema_version': alarm.generation.TOOL_FIXTURE_SCHEMA_VERSION,
                             'row_id': q['row_id'], 'steps': []} for q in questions}
    return questions, fixtures


def test_reload_keeps_base_resident_and_fresh_load_dtype(environment):
    e = environment
    model = e.runner.model
    e.runner.reload(e.second)
    assert e.runner.model is model and len(e.loads) == 1 and len(e.copies) == 1
    assert model.state[KEYS[0]].values == (10, 11)
    assert model.state[KEYS[1]].values == (20, 21)
    assert all(value.dtype == 'float32' for value in model.state.values())
    assert all(expert.training for expert in model.experts)
    assert model.dropout.training is False and model.config.use_cache is True
    assert e.runner.tokenizer.padding_side == 'left'
    assert e.runner.snapshot_path == e.second.resolve()


@pytest.mark.parametrize('mutation', ['missing', 'extra', 'shape', 'config'])
def test_incomplete_reload_blocks_stale_generation_before_copy(environment, mutation):
    e = environment
    state = e.files[str(e.second / 'adapter_model.safetensors')]
    if mutation == 'missing':
        state.pop(KEYS[1])
    elif mutation == 'extra':
        state['base_model.weight'] = Tensor([99])
    elif mutation == 'shape':
        state[KEYS[0]] = Tensor([1, 2, 3])
    else:
        (e.second / 'adapter_config.json').write_text(json.dumps({**e.config, 'lora_alpha': 65}))
    with pytest.raises(ValueError):
        e.runner.reload(e.second)
    assert e.copies == []
    assert e.runner.model.state[KEYS[0]].values == (1, 2)
    assert e.runner.snapshot_path == e.first.resolve()
    with pytest.raises(ValueError, match='not ready'):
        e.runner.generate(*panel())


@pytest.mark.parametrize('failure', ['silent_stale', 'missing_key', 'dtype_replaced'])
def test_failed_copy_never_generates_with_stale_or_changed_precision(environment, failure):
    e = environment

    def bad_copy(model, incoming, **kwargs):
        if failure == 'dtype_replaced':
            model.state = deepcopy(incoming)
        return SimpleNamespace(missing_keys=[KEYS[1]] if failure == 'missing_key' else [], unexpected_keys=[])

    e.runner._set_state = bad_copy
    with pytest.raises(ValueError):
        e.runner.reload(e.second)
    with pytest.raises(ValueError, match='not ready'):
        e.runner.generate(*panel())


def test_generation_reuses_fixed_contract_and_reports_ordered_progress(environment):
    e = environment
    questions, fixtures = panel(5)
    progress = []
    result = e.runner.generate(questions, fixtures, progress=lambda done, total: progress.append((done, total)))
    assert [p['row_id'] for p in result] == [q['row_id'] for q in questions]
    assert progress == [(4, 5), (5, 5)]
    for batch, settings in e.batches:
        assert all(len(q['messages']) == 3 and 'target' not in q for q in batch)
        assert settings['max_new_tokens'] == 4096 and settings['max_total_tokens'] == 8192
        assert settings['max_tool_call_tokens'] == 1024 and settings['max_final_prompt_tokens'] == 8191
        assert settings['reasoning_effort'] == 'low' and settings['network_guarded'] is True
    assert e.seeds == [900913, 900913]


@pytest.mark.parametrize('mutation', ['target', 'assistant_message', 'test_split', 'extra_fixture_call'])
def test_generation_rejects_private_targets_and_out_of_scope_inputs(environment, mutation):
    questions, fixtures = panel()
    if mutation == 'target':
        questions[0]['target'] = {'answer': 42}
    elif mutation == 'assistant_message':
        questions[0]['messages'].append({'role': 'assistant', 'content': 'gold answer'})
    elif mutation == 'test_split':
        questions[0]['metadata']['split'] = 'test'
    else:
        fixtures[questions[0]['row_id']]['steps'] = [{'tool_call': {'name': 'get_neighbors', 'arguments': {}},
            'tool_response': {'name': 'get_neighbors', 'content': {}}}] * 5
    with pytest.raises(ValueError):
        environment.runner.generate(questions, fixtures)
    assert environment.batches == []


def test_alarm_cannot_lower_generation_caps(environment):
    with pytest.raises(ValueError, match='fixed S2 generation contract'):
        alarm.ResidentGenerator('base', 'tokenizer', environment.first,
                                {**alarm.DEFAULT_SETTINGS, 'max_new_tokens': 1024})
