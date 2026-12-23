"""Meaningful CPU checks for the four-arm ZeRO-3 trainer's shared contracts."""

import copy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoTokenizer

from scripts.world_model_s0_zero3 import (
    ROOT, assistant_loss, check_checkpoint_layout, collate,
    configure_fine_tuning, deepspeed_config, enable_activation_checkpointing, ensure_padding_token,
    epoch_order, evaluation_indices,
    initialize_derived_buffers,
    export_weights, load_matrix, load_streamed_weights, local_update_indices,
    model_loader, tiny_config,
)


class ValidationReductionTests(unittest.TestCase):
    @staticmethod
    def engine(logits):
        class Engine(torch.nn.Module):
            device = torch.device('cpu')

            def forward(self, **kwargs):
                return SimpleNamespace(logits=logits)

        return Engine()

    @staticmethod
    def row():
        return {'input_ids': [1, 1, 1], 'completion_mask': [0, 1, 1], 'loss_segments': [0, 1, 1]}

    def test_large_finite_validation_loss_remains_valid(self):
        from scripts.train_sft_s0_zero3 import evaluate
        from scripts.gpt_oss_memory_bounded import bounded_assistant_loss
        logits = torch.tensor([[[1000., -1000.]] * 3], dtype=torch.bfloat16)
        engine = self.engine(logits)
        with patch('torch.distributed.all_reduce'), patch('torch.distributed.broadcast'):
            loss, metrics = evaluate(engine, [self.row()], 0, 0, 1,
                                     return_segments=True, loss_function=bounded_assistant_loss)
        self.assertEqual(loss, 2000.)
        self.assertEqual(metrics['eval/nll/reasoning'], 2000.)
        self.assertTrue(engine.training)

    def test_nonfinite_real_row_reports_its_identity_and_still_fails(self):
        from scripts.train_sft_s0_zero3 import evaluate
        from scripts.gpt_oss_memory_bounded import bounded_assistant_loss
        for value in (float('nan'), float('inf')):
            with self.subTest(value=value):
                logits = torch.tensor([[[value, 0.]] * 3], dtype=torch.bfloat16)
                log = io.StringIO()
                with patch('torch.distributed.all_reduce'), patch('torch.distributed.broadcast'), \
                        patch('torch.distributed.get_rank', return_value=7), redirect_stderr(log):
                    with self.assertRaisesRegex(FloatingPointError, 'loss_sum=.*rows=1.0, expected=1'):
                        evaluate(self.engine(logits), [self.row()], 0, 0, 1,
                                 return_segments=True, loss_function=bounded_assistant_loss)
                detail = json.loads(log.getvalue())
                self.assertEqual(detail['global_rank'], 7)
                self.assertEqual(detail['row_index'], 0)
                self.assertEqual(detail['supervised_targets'], 2)
                self.assertTrue(detail['real_row'])
                self.assertIn(detail['loss'], ('nan', 'inf'))

    def test_nonfinite_padding_cannot_poison_loss_or_segment_totals(self):
        from scripts.train_sft_s0_zero3 import evaluate
        from scripts.gpt_oss_memory_bounded import bounded_assistant_loss
        engine = self.engine(torch.full((1, 3, 2), float('nan'), dtype=torch.bfloat16))

        def reduce_other_real_rows(tensor, **kwargs):
            # This replica has only a dummy slot. Simulate two other replicas
            # contributing two real rows with four supervised tokens in total.
            self.assertTrue(torch.isfinite(tensor).all())
            self.assertEqual(tensor.abs().sum().item(), 0.)
            if tensor.shape == (2,):
                tensor.copy_(torch.tensor([2., 2.], dtype=tensor.dtype))
            else:
                tensor[0] = torch.tensor([4., 4., 2.], dtype=tensor.dtype)

        log = io.StringIO()
        with patch('torch.distributed.all_reduce', side_effect=reduce_other_real_rows), \
                patch('torch.distributed.broadcast'), \
                patch('torch.distributed.get_rank', return_value=2), redirect_stderr(log):
            loss, metrics = evaluate(engine, [self.row(), self.row()], 0, 2, 3,
                                     return_segments=True, loss_function=bounded_assistant_loss)
        self.assertEqual(loss, 1.)
        self.assertEqual(metrics['eval/nll/reasoning'], 1.)
        self.assertFalse(json.loads(log.getvalue())['real_row'])

    def test_coverage_failure_reports_actual_count_separately(self):
        from scripts.train_sft_s0_zero3 import evaluate

        def lose_count(tensor, **kwargs):
            tensor[1] = 0.

        with patch('torch.distributed.all_reduce', side_effect=lose_count), \
                patch('torch.distributed.broadcast'):
            with self.assertRaisesRegex(ValueError, 'row count mismatch: observed=0.0, expected=1'):
                evaluate(self.engine(torch.zeros((1, 3, 2))), [self.row()], 0, 0, 1)


class Zero3ComparisonTests(unittest.TestCase):
    def test_recovery_retention_keeps_latest_two_and_best_and_never_deletes_incomplete(self):
        from scripts.train_sft_s0_zero3 import prune_recovery_checkpoints, recovery_checkpoint_policy
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for step in range(1, 6):
                path = root / f"checkpoint-step-{step:06d}"
                path.mkdir()
                if step != 3:
                    (path / "CHECKPOINT_COMPLETE").write_text("complete\n")
            prune_recovery_checkpoints(root, {"best_tag": "checkpoint-step-000001"}, 2)
            self.assertEqual(sorted(path.name for path in root.iterdir()), [
                "checkpoint-step-000001", "checkpoint-step-000003",
                "checkpoint-step-000004", "checkpoint-step-000005"])
        self.assertIsNone(recovery_checkpoint_policy({}))
        with self.assertRaises(ValueError):
            recovery_checkpoint_policy({"recovery_checkpoint": {
                "interval_seconds": 0, "keep": 1, "save_first_update": True}})

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.matrix, cls.baseline = load_matrix(ROOT / "config/world_model_s0_model_comparison.json")

    def make_model(self, arm):
        config = AutoConfig.from_pretrained(
            ROOT / self.matrix["models"][arm["model"]]["path"], local_files_only=True,
        )
        config = tiny_config(config, vocab_size=64)
        return model_loader(config).from_config(
            config, attn_implementation="eager", experts_implementation="eager",
        )

    def test_all_arms_update_only_the_intended_parameters_with_recomputation(self):
        for arm in self.matrix["arms"]:
            with self.subTest(method=arm["method_id"]):
                torch.manual_seed(7)
                model = configure_fine_tuning(self.make_model(arm), arm)
                enable_activation_checkpointing(model)
                original = {name: value.detach().clone() for name, value in model.named_parameters()}
                ids = torch.tensor([[1, 2, 3, 4, 5]])
                loss = assistant_loss(model(input_ids=ids, use_cache=False).logits, ids).mean()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                optimizer = torch.optim.AdamW(
                    [p for p in model.parameters() if p.requires_grad], lr=0.01,
                )
                optimizer.step()
                changed = {name for name, value in model.named_parameters() if not torch.equal(value, original[name])}
                self.assertTrue(changed)
                if arm["mode"] == "lora":
                    self.assertTrue(all("lora_" in name for name in changed))
                    self.assertTrue(all(p.grad is None for name, p in model.named_parameters() if "lora_" not in name))
                else:
                    self.assertTrue(all(p.requires_grad for p in model.parameters()))
                    self.assertTrue(any("experts" in name for name in changed))
                    self.assertTrue(any("self_attn" in name for name in changed))

    def test_world_size_does_not_change_global_training_batches(self):
        order = epoch_order(64, 900913, 0)
        for update in range(4):
            expected = set(order[update * 16:(update + 1) * 16])
            for world in (2, 4, 8, 16):
                rows = [index for rank in range(world) for index in local_update_indices(order, update, 16, rank, world)]
                self.assertEqual(set(rows), expected)
                self.assertEqual(len(rows), len(set(rows)))
        self.assertNotEqual(order, epoch_order(64, 900913, 1))

    def test_inkling_lora_checkpoint_replay_matches_uncheckpointed_gradients(self):
        arm = next(arm for arm in self.matrix["arms"] if arm["method_id"] == "inkling-s0-lora-r32")
        torch.manual_seed(919)
        reference = configure_fine_tuning(self.make_model(arm), arm).train()
        with torch.no_grad():
            for name, parameter in reference.named_parameters():
                if "lora_B" in name:
                    parameter.normal_(0, 0.02)
        candidate = copy.deepcopy(reference)
        enable_activation_checkpointing(candidate)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        torch.manual_seed(831)
        expected = reference(input_ids=ids, use_cache=False).logits
        assistant_loss(expected, ids).mean().backward()
        torch.manual_seed(831)
        actual = candidate(input_ids=ids, use_cache=False).logits
        assistant_loss(actual, ids).mean().backward()
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        for (name, source), (_, replayed) in zip(reference.named_parameters(), candidate.named_parameters()):
            if source.grad is None:
                self.assertIsNone(replayed.grad, name)
            else:
                torch.testing.assert_close(replayed.grad, source.grad, rtol=2e-4, atol=2e-6, msg=name)

    def test_validation_padding_is_synchronized_and_counted_once(self):
        for world in (2, 4, 8):
            shards = [list(evaluation_indices(3, rank, world)) for rank in range(world)]
            self.assertEqual(len({len(shard) for shard in shards}), 1)
            self.assertEqual(sorted(index for shard in shards for index, real in shard if real), [0, 1, 2])

    def test_loss_masks_context_and_weights_examples_equally(self):
        torch.manual_seed(3)
        rows = [
            {"input_ids": [1, 2, 3, 4], "completion_mask": [0, 0, 1, 1]},
            {"input_ids": [2, 3, 4], "completion_mask": [0, 0, 1]},
        ]
        inputs, labels = collate(rows, 0, torch.device("cpu"))
        logits = torch.randn(2, 4, 7, requires_grad=True)
        losses = assistant_loss(logits, labels)
        expected = torch.stack([
            F.cross_entropy(logits[0, 1:3], torch.tensor([3, 4])),
            F.cross_entropy(logits[1, 1:2], torch.tensor([4])),
        ])
        torch.testing.assert_close(losses, expected)
        losses.mean().backward()
        self.assertEqual(logits.grad[0, 0].abs().sum().item(), 0)
        self.assertEqual(logits.grad[1, 2:].abs().sum().item(), 0)
        self.assertEqual(inputs["attention_mask"][1].tolist(), [1, 1, 1, 0])

    def test_all_configs_use_zero3_and_the_shared_batch(self):
        for arm in self.matrix["arms"]:
            config = deepspeed_config(self.matrix, arm, arm["proposed_topology"]["dp"])
            self.assertEqual(config["zero_optimization"]["stage"], 3)
            self.assertEqual(config["zero_optimization"]["offload_optimizer"]["device"], "cpu")
            self.assertEqual(config["train_batch_size"], self.matrix["shared_settings"]["global_batch_size"])
            self.assertEqual(config["gradient_accumulation_steps"], arm["proposed_topology"]["gradient_accumulation_steps"])

    def test_inkling_memory_policy_is_supported_for_both_modes_and_every_stage(self):
        from deepspeed.runtime.zero.config import DeepSpeedZeroConfig
        for stage in ("s0", "s1", "s2"):
            matrix, _ = load_matrix(ROOT / f"config/world_model_{stage}_model_comparison.json")
            for arm in matrix["arms"]:
                config = deepspeed_config(matrix, arm, arm["proposed_topology"]["dp"])
                zero = config["zero_optimization"]
                parsed = DeepSpeedZeroConfig(**zero)
                if arm["model"] == "inkling":
                    self.assertTrue(parsed.use_all_reduce_for_fetch_params)
                    self.assertEqual(parsed.offload_param.device, "cpu")
                    self.assertTrue(parsed.offload_param.pin_memory)
                else:
                    self.assertFalse(parsed.use_all_reduce_for_fetch_params)
                    self.assertIsNone(parsed.offload_param)
                self.assertEqual(config["train_batch_size"], matrix["shared_settings"]["global_batch_size"])
                self.assertEqual(config["optimizer"]["params"]["lr"], arm["learning_rate"])

    def test_native_tokenizers_have_model_compatible_padding_without_new_tokens(self):
        for spec in self.matrix["models"].values():
            path = ROOT / spec["path"]
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            config = AutoConfig.from_pretrained(path, local_files_only=True)
            size = len(tokenizer)
            pad = ensure_padding_token(tokenizer, config)
            self.assertIsInstance(pad, int)
            self.assertLess(pad, size)
            self.assertEqual(len(tokenizer), size)
            inputs, _ = collate([{"input_ids": [1, 2], "completion_mask": [0, 1]}], pad, "cpu")
            self.assertEqual(inputs["input_ids"].shape, (1, 2))

    def test_nonpersistent_rope_buffers_are_rebuilt_without_changing_weights(self):
        model = self.make_model(self.matrix["arms"][0])
        before = {name: value.detach().clone() for name, value in model.named_parameters()}
        rope = next(module for module in model.modules() if type(module).__name__ == "GptOssRotaryEmbedding")
        expected = type(rope)(rope.config)
        rope.inv_freq.zero_()
        initialize_derived_buffers(model)
        torch.testing.assert_close(rope.inv_freq, expected.inv_freq)
        self.assertEqual(rope.inv_freq.dtype, torch.float32)
        for name, value in model.named_parameters():
            self.assertTrue(torch.equal(value, before[name]))

    def test_bounded_expert_gradients_match_native_eager_math(self):
        from scripts.s0_zero3_experts import install_bounded_expert_gradients
        model = self.make_model(next(arm for arm in self.matrix["arms"] if arm["model"] == "inkling"))
        native = next(module for module in model.modules() if type(module).__name__ == "InklingExperts").double()
        bounded = copy.deepcopy(native)
        install_bounded_expert_gradients(bounded)
        hidden = torch.randn(5, native.hidden_dim, dtype=torch.float64, requires_grad=True)
        routing = torch.randn(5, 2, dtype=torch.float64, requires_grad=True)
        indices = torch.randn(5, native.num_experts).topk(2, dim=-1).indices
        reference = native(hidden, indices, routing)
        actual = bounded(hidden, indices, routing)
        torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
        derivative = torch.randn_like(reference)
        expected_gradients = torch.autograd.grad(reference, (hidden, routing, *native.parameters()), derivative)
        actual_gradients = torch.autograd.grad(actual, (hidden, routing, *bounded.parameters()), derivative)
        for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
            torch.testing.assert_close(actual_gradient, expected_gradient, atol=1e-12, rtol=1e-12)

    def test_full_exports_reload_and_stream_back_with_identical_predictions(self):
        for arm in self.matrix["arms"]:
            if arm["mode"] != "full":
                continue
            with self.subTest(model=arm["model"]), tempfile.TemporaryDirectory() as directory:
                torch.manual_seed(7)
                model = self.make_model(arm).eval()
                tokenizer = AutoTokenizer.from_pretrained(
                    ROOT / self.matrix["models"][arm["model"]]["path"], local_files_only=True,
                )
                path = Path(directory) / "full"
                export_weights(model, tokenizer, path, 0, {"smoke": True}, shard_bytes=32_000_000)
                check_checkpoint_layout(model, path)
                reloaded = model_loader(model.config).from_pretrained(
                    path, local_files_only=True, attn_implementation="eager", experts_implementation="eager",
                ).eval()
                streamed = self.make_model(arm).eval()
                load_streamed_weights(streamed, path, 0)
                ids = torch.tensor([[1, 2, 3, 4]])
                with torch.no_grad():
                    expected = model(input_ids=ids, use_cache=False).logits
                    torch.testing.assert_close(reloaded(input_ids=ids, use_cache=False).logits, expected)
                    torch.testing.assert_close(streamed(input_ids=ids, use_cache=False).logits, expected)
                index = json.loads((path / "model.safetensors.index.json").read_text())
                index["weight_map"].pop(next(iter(index["weight_map"])))
                (path / "model.safetensors.index.json").write_text(json.dumps(index))
                with self.assertRaisesRegex(ValueError, "lacks model tensors"):
                    check_checkpoint_layout(model, path)

    def test_peft_exports_reload_without_changing_the_base(self):
        from peft import PeftModel
        for arm in self.matrix["arms"]:
            if arm["mode"] != "lora":
                continue
            with self.subTest(model=arm["model"]), tempfile.TemporaryDirectory() as directory:
                torch.manual_seed(7)
                base = self.make_model(arm)
                fresh = copy.deepcopy(base)
                model = configure_fine_tuning(base, arm).eval()
                for name, value in model.named_parameters():
                    if "lora_B" in name:
                        torch.nn.init.normal_(value, std=0.02)
                tokenizer = AutoTokenizer.from_pretrained(
                    ROOT / self.matrix["models"][arm["model"]]["path"], local_files_only=True,
                )
                path = Path(directory) / "adapter"
                export_weights(model, tokenizer, path, 0, {"smoke": True})
                reloaded = PeftModel.from_pretrained(
                    fresh, path, local_files_only=True, autocast_adapter_dtype=False,
                ).eval()
                ids = torch.tensor([[1, 2, 3, 4]])
                with torch.no_grad():
                    torch.testing.assert_close(
                        reloaded(input_ids=ids, use_cache=False).logits,
                        model(input_ids=ids, use_cache=False).logits,
                    )


if __name__ == "__main__":
    unittest.main()
