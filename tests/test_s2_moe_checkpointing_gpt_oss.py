"""Check routing replay through real Hugging Face GPT-OSS decoder layers on CPU."""
from __future__ import annotations

from copy import deepcopy

import torch
import pytest
from transformers import GptOssConfig, GptOssForCausalLM

from scripts.s2_moe_checkpointing import gradient_checkpointing_kwargs
from scripts.world_model_s0_zero3 import enable_activation_checkpointing


TINY_CONFIG = {
    "num_hidden_layers": 2,
    "num_local_experts": 4,
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 24,
    "head_dim": 8,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "num_experts_per_tok": 2,
    "max_position_embeddings": 64,
    "sliding_window": 16,
    "rope_scaling": None,
    "use_cache": False,
    "attention_dropout": 0.0,
}
SEQUENCE_LENGTHS = (13, 19)


@pytest.mark.parametrize("policy", ["selective", "reentrant_with_routing_replay_v2"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_full_decoder_replay_matches_logits_loss_and_every_parameter_gradient(policy, dtype):
    """Exercise native router/expert code and HF's checkpoint context hookup.

    This is a CPU autograd integration check. It does not validate native
    distributed tensor/expert parallelism or ROCm GPU behavior.
    """
    old_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(5129)
            config = GptOssConfig(**TINY_CONFIG)
            config._attn_implementation = "eager"
            reference = GptOssForCausalLM(config).to(device="cpu", dtype=dtype).train()
            repaired = deepcopy(reference)
            if policy == "selective":
                repaired.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs=gradient_checkpointing_kwargs()
                )
            else:
                enable_activation_checkpointing(repaired, policy=policy)
            assert repaired.is_gradient_checkpointing
            for sequence_length in SEQUENCE_LENGTHS:
                reference.zero_grad(set_to_none=True)
                repaired.zero_grad(set_to_none=True)
                token_ids = torch.randint(0, config.vocab_size, (2, sequence_length), device="cpu")
                inputs = {
                    "input_ids": token_ids,
                    "attention_mask": torch.ones_like(token_ids),
                    "labels": token_ids,
                    "use_cache": False,
                }
                plain_output = reference(**inputs)
                checked_output = repaired(**inputs)
                torch.testing.assert_close(checked_output.logits, plain_output.logits, rtol=0, atol=0)
                torch.testing.assert_close(checked_output.loss, plain_output.loss, rtol=0, atol=0)
                assert torch.isfinite(checked_output.loss)
                plain_output.loss.backward()
                checked_output.loss.backward()

                plain_parameters = dict(reference.named_parameters())
                checked_parameters = dict(repaired.named_parameters())
                assert checked_parameters.keys() == plain_parameters.keys()
                router_gradients = []
                for name, plain_parameter in plain_parameters.items():
                    checked_parameter = checked_parameters[name]
                    assert plain_parameter.grad is not None, name
                    assert checked_parameter.grad is not None, name
                    torch.testing.assert_close(
                        checked_parameter.grad, plain_parameter.grad,
                        rtol=0 if dtype == torch.float32 else .03,
                        atol=0 if dtype == torch.float32 else .001, msg=name
                    )
                    if ".mlp.router." in name:
                        router_gradients.append(name)
                        assert torch.count_nonzero(checked_parameter.grad), name
                # Both router weights and biases in both decoder layers.
                assert len(router_gradients) == 2 * config.num_hidden_layers
    finally:
        torch.set_num_threads(old_threads)
