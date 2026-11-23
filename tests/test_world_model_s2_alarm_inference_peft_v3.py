"""Real CPU PEFT reload parity, using tiny local models and saved BF16 adapters."""
from types import SimpleNamespace

import torch
from peft import LoraConfig, PeftModel, get_peft_model, get_peft_model_state_dict
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

from runtime.world_model import s2_alarm_inference_v3 as alarm


def test_bf16_snapshot_refresh_matches_fresh_peft_load(tmp_path, monkeypatch):
    def base_model():
        # Every independently constructed base has identical weights.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7301)
            config = LlamaConfig(vocab_size=32, hidden_size=32, intermediate_size=64,
                                 num_hidden_layers=1, num_attention_heads=4,
                                 num_key_value_heads=2, max_position_embeddings=32,
                                 attention_dropout=0.0)
            config._attn_implementation = 'eager'
            return LlamaForCausalLM(config).to(dtype=torch.bfloat16)

    snapshots = []
    for name, seed in [('first', 11), ('second', 29)]:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = get_peft_model(base_model(), LoraConfig(
                task_type='CAUSAL_LM', r=2, lora_alpha=4, lora_dropout=0.0,
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
            with torch.no_grad():
                for parameter_name, parameter in model.named_parameters():
                    if 'lora_' in parameter_name:
                        # Include nonzero B weights so the adapter affects logits.
                        parameter.normal_(mean=0.0, std=0.2)
            path = tmp_path / name
            model.to(dtype=torch.bfloat16).save_pretrained(
                path, safe_serialization=True, save_embedding_layers=False)
        saved = load_file(str(path / 'adapter_model.safetensors'), device='cpu')
        assert len(saved) == 8 and all(value.dtype == torch.bfloat16 for value in saved.values())
        snapshots.append(path)

    loads = []

    def load_backend(**kwargs):
        assert kwargs['local_files_only'] is True
        loads.append(kwargs['checkpoint_path'])
        model = PeftModel.from_pretrained(base_model(), kwargs['checkpoint_path'], local_files_only=True)
        return model, SimpleNamespace(padding_side='right')

    monkeypatch.setattr(alarm.generation, 'load_backend', load_backend)
    monkeypatch.setattr(alarm.generation, 'use_routed_experts', lambda model: None)
    monkeypatch.setattr(alarm.generation, 'install_network_guard', lambda: alarm.generation.NETWORK_POLICY)
    resident = alarm.ResidentGenerator(tmp_path / 'base', tmp_path / 'tokenizer',
                                       snapshots[0], alarm.DEFAULT_SETTINGS)
    original_model = resident.model
    layout = {name: (id(value), value.dtype, value.device)
              for name, value in resident.model.named_parameters()}
    initial_state = {key: value.detach().clone() for key, value in
                     get_peft_model_state_dict(resident.model, save_embedding_layers=False).items()}
    assert all(value.dtype == torch.float32 for value in initial_state.values())
    input_ids = torch.tensor([[1, 4, 7, 10, 13]], dtype=torch.long)
    with torch.inference_mode():
        initial_logits = resident.model(input_ids=input_ids, use_cache=False).logits.clone()

    resident.reload(snapshots[1])
    independent = PeftModel.from_pretrained(base_model(), snapshots[1], local_files_only=True).eval()
    actual = get_peft_model_state_dict(resident.model, save_embedding_layers=False)
    expected = get_peft_model_state_dict(independent, save_embedding_layers=False)
    saved_second = load_file(str(snapshots[1] / 'adapter_model.safetensors'), device='cpu')
    assert set(actual) == set(expected) == set(saved_second)
    assert any(not torch.equal(initial_state[key], actual[key]) for key in actual)
    for key in actual:
        assert actual[key].dtype == expected[key].dtype == torch.float32
        assert actual[key].device == expected[key].device == torch.device('cpu')
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
        torch.testing.assert_close(actual[key], saved_second[key].float(), rtol=0, atol=0)
    with torch.inference_mode():
        refreshed_logits = resident.model(input_ids=input_ids, use_cache=False).logits
        independent_logits = independent(input_ids=input_ids, use_cache=False).logits
    assert not torch.equal(initial_logits, refreshed_logits)
    torch.testing.assert_close(refreshed_logits, independent_logits, rtol=0, atol=0)
    assert resident.model is original_model and loads == [snapshots[0].resolve()]
    assert layout == {name: (id(value), value.dtype, value.device)
                      for name, value in resident.model.named_parameters()}
    assert resident.snapshot_path == snapshots[1].resolve()
    assert resident.tokenizer.padding_side == 'left' and resident.model.config.use_cache is True
    assert all(not module.training for module in resident.model.modules())
