"""Route drift, native router gradients, and per-invocation checkpoint caches."""
import copy
from functools import partial
from types import SimpleNamespace
import unittest

import torch
from torch.utils.checkpoint import checkpoint

from scripts.moe_reentrant_checkpointing import checkpoint_with_router_replay


class RouterReplayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.checkpoint = partial(checkpoint, use_reentrant=True)

    def test_changed_ranking_replays_forward_routes_and_preserves_score_gradients(self):
        original = torch.tensor([[0.004, 0.003, 0.002, 0.001]], requires_grad=True)
        candidate = original.detach().clone().requires_grad_()
        raw_choices = []

        def routed(hidden, *, drift=False):
            choice_scores = hidden.sigmoid()
            if drift and torch.is_grad_enabled():
                choice_scores = choice_scores + hidden.new_tensor([[0., 0., 0.01, 0.01]])
            raw_choices.append(choice_scores.argsort(dim=-1, descending=True)[..., :2].detach())
            indices = torch.topk(choice_scores, 2, dim=-1, sorted=False).indices
            weights = hidden.gather(-1, indices).softmax(-1)
            expert_values = hidden.new_tensor([1., 2., 4., 8.])[indices]
            return (weights * expert_values).sum()

        expected = routed(original)
        expected.backward()
        actual = checkpoint_with_router_replay(self.checkpoint, partial(routed, drift=True), candidate)
        actual.backward()
        self.assertFalse(torch.equal(raw_choices[-1], raw_choices[-2]))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(candidate.grad, original.grad, rtol=0, atol=0)
        self.assertGreater(candidate.grad.abs().sum().item(), 0)

    def test_both_native_router_outputs_and_gradients_match_without_checkpointing(self):
        from transformers.models.gpt_oss.modeling_gpt_oss import GptOssTopKRouter
        from transformers.models.inkling.modeling_inkling import InklingTopkRouter
        config = SimpleNamespace(hidden_size=8, num_experts_per_tok=2, num_local_experts=4,
                                 n_routed_experts=4, n_shared_experts=1, route_scale=1.7)
        for router_type in (GptOssTopKRouter, InklingTopkRouter):
            with self.subTest(router=router_type.__name__):
                torch.manual_seed(73)
                reference = router_type(config)
                with torch.no_grad():
                    for parameter in reference.parameters():
                        parameter.normal_(0, 0.2)
                candidate = copy.deepcopy(reference)
                inputs = torch.randn(7, 8, requires_grad=True)
                replay_inputs = inputs.detach().clone().requires_grad_()

                def loss(router, hidden):
                    outputs = router(hidden)
                    # Inkling's shared-expert weights and GPT's selected top-k
                    # values must both retain their native differentiable paths.
                    return sum(value.square().sum() for value in outputs if value.is_floating_point())

                expected = loss(reference, inputs)
                actual = checkpoint_with_router_replay(self.checkpoint, partial(loss, candidate), replay_inputs)
                expected.backward()
                actual.backward()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(replay_inputs.grad, inputs.grad)
                for (name, source), (_, replayed) in zip(reference.named_parameters(), candidate.named_parameters()):
                    if source.grad is None:
                        self.assertIsNone(replayed.grad, name)
                    else:
                        torch.testing.assert_close(replayed.grad, source.grad, msg=name)

    def test_separate_outstanding_forwards_do_not_share_route_caches(self):
        def routed(hidden):
            result = hidden.topk(2, dim=-1)
            return result.values.square().sum()

        inputs = [torch.tensor([[3., 2., 1.]], requires_grad=True),
                  torch.tensor([[1., 2., 3.]], requires_grad=True)]
        losses = [checkpoint_with_router_replay(self.checkpoint, routed, value) for value in inputs]
        sum(losses).backward()
        torch.testing.assert_close(inputs[0].grad, torch.tensor([[6., 4., 0.]]))
        torch.testing.assert_close(inputs[1].grad, torch.tensor([[0., 4., 6.]]))

    def test_recomputation_cannot_change_topk_metadata_or_skip_an_operation(self):
        for change in ("shape", "skip"):
            with self.subTest(change=change):
                def routed(hidden):
                    if torch.is_grad_enabled():
                        if change == "skip":
                            return hidden.square().sum()
                        hidden = torch.cat([hidden, hidden], dim=-1)
                    return torch.topk(hidden, 2, dim=-1).values.sum()

                loss = checkpoint_with_router_replay(self.checkpoint, routed, torch.randn(1, 4, requires_grad=True))
                with self.assertRaisesRegex(RuntimeError, "metadata changed|skipped a cached"):
                    loss.backward()


if __name__ == "__main__":
    unittest.main()
