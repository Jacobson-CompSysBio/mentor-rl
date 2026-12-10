"""Numerical checks for detached segment telemetry in the common trainer."""
from __future__ import annotations

import copy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from scripts.train_sft_s0_zero3 import (
    empty_segment_totals, evaluate, loss_telemetry_identity, reduce_loss_segment_metrics,
)
from scripts.world_model_s0_zero3 import assistant_loss, collate, local_update_samples


class ComparisonLossTelemetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def rows(self):
        return [
            {"input_ids": [1, 2, 3, 4, 5, 6], "completion_mask": [0, 1, 1, 1, 1, 1],
             "loss_segments": [0, 1, 2, 3, 4, 5]},
            {"input_ids": [2, 4, 3], "completion_mask": [0, 0, 1], "loss_segments": [0, 0, 3]},
            {"input_ids": [3, 5, 6, 1], "completion_mask": [0, 1, 1, 1], "loss_segments": [0, 1, 1, 3]},
        ]

    def test_single_cross_entropy_preserves_exact_objective_and_gradients(self):
        rows = self.rows()[:2]
        inputs, labels, segments = collate(rows, 0, "cpu", return_segments=True)
        old_inputs, old_labels = collate(rows, 0, "cpu")
        self.assertEqual(set(inputs), {"input_ids", "attention_mask"})
        for name in inputs:
            self.assertTrue(torch.equal(inputs[name], old_inputs[name]))
        self.assertTrue(torch.equal(labels, old_labels))
        self.assertEqual(segments[1].tolist(), [0, 0, 3, 0, 0, 0])
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                torch.manual_seed(177)
                logits = torch.randn(2, 6, 7, dtype=dtype, requires_grad=True)
                baseline = assistant_loss(logits, labels)
                baseline.mean().backward()
                expected_gradient = logits.grad.clone()
                logits.grad = None
                with patch("torch.nn.functional.cross_entropy", wraps=F.cross_entropy) as ce:
                    objective, totals = assistant_loss(logits, labels, segments=segments)
                self.assertEqual(ce.call_count, 1)
                self.assertTrue(torch.equal(objective, baseline))
                self.assertFalse(totals.requires_grad)
                objective.mean().backward()
                self.assertTrue(torch.equal(logits.grad, expected_gradient))
                expected_nll = F.cross_entropy(logits[:, :-1].float().reshape(-1, 7),
                    labels[:, 1:].reshape(-1), ignore_index=-100, reduction="none").reshape(2, 5)
                predicted = logits[:, :-1].argmax(-1)
                for segment in range(1, 6):
                    selected = segments[:, 1:] == segment
                    self.assertEqual(totals[segment - 1, 0].item(), expected_nll[selected].double().sum().item())
                    self.assertEqual(totals[segment - 1, 1].item(), selected.sum().item())
                    self.assertEqual(totals[segment - 1, 2].item(),
                                     ((predicted == labels[:, 1:]) & selected).sum().item())
                # Equal-example objective is deliberately distinct from the
                # token-pooled diagnostic when examples have unequal lengths.
                self.assertNotAlmostEqual(objective.mean().item(),
                                          (totals[:, 0].sum() / totals[:, 1].sum()).item(), places=5)

    def test_unannotated_invalid_or_misaligned_rows_fail_closed(self):
        for replacement in (None, [0, 1], [0, 1, 2, 3, 4, 6], [1, 1, 2, 3, 4, 5],
                            [0, 0, 2, 3, 4, 5], [0, True, 2, 3, 4, 5]):
            with self.subTest(replacement=replacement):
                row = copy.deepcopy(self.rows()[0])
                if replacement is None:
                    del row["loss_segments"]
                else:
                    row["loss_segments"] = replacement
                with self.assertRaisesRegex(ValueError, "valid loss segment"):
                    collate([row], 0, "cpu", return_segments=True)
        _, labels, segments = collate(self.rows()[:1], 0, "cpu", return_segments=True)
        with self.assertRaisesRegex(ValueError, "unshifted labels"):
            assistant_loss(torch.zeros(1, 6, 7), labels, segments=segments[:, :-1])

    def test_partial_training_batch_counts_true_tokens_once_across_world_sizes(self):
        rows = self.rows()
        expected_count = sum(sum(row["completion_mask"][1:]) for row in rows)
        for world in (1, 2, 4):
            total = empty_segment_totals("cpu")
            objective_sum = 0.0
            for rank in range(world):
                for index, weight in local_update_samples([0, 1, 2], 0, 4, rank, world):
                    _, labels, segments = collate([rows[index]], 0, "cpu", return_segments=True)
                    loss, sample = assistant_loss(torch.zeros(1, labels.shape[1], 7), labels, segments=segments)
                    objective_sum += loss.item() * weight
                    if weight > 0:
                        total += sample
            self.assertEqual(total[:, 1].sum().item(), expected_count)
            self.assertAlmostEqual(objective_sum / 4, torch.log(torch.tensor(7.0)).item(), places=6)
            self.assertEqual(total[:, 1].tolist(), [3, 1, 3, 1, 1])

    def test_reduction_pools_counts_before_division_and_omits_absent_metrics(self):
        local = empty_segment_totals("cpu")
        local[0] = torch.tensor([2, 1, 1])
        remote = empty_segment_totals("cpu")
        remote[0] = torch.tensor([9, 3, 1])
        dp_group = object()
        def combine(values, *, group=None):
            self.assertIs(group, dp_group)
            values.add_(remote)
        with patch("torch.distributed.all_reduce", side_effect=combine) as reduce:
            result = reduce_loss_segment_metrics(local, "train", group=dp_group)
        self.assertEqual(reduce.call_count, 1)
        self.assertEqual(result["train/nll/reasoning"], 11 / 4)
        self.assertNotIn("train/nll/tool_call", result)
        self.assertNotIn("train/nll/structured_final", result)
        self.assertIsNone(result["loss_segments"]["tool_call"]["nll"])
        self.assertEqual(len(result["loss_segments"]), 5)
        self.assertEqual(local[0].tolist(), [2, 1, 1])

    def test_evaluation_preserves_loss_and_excludes_dummy_rows(self):
        rows = self.rows()
        torch.manual_seed(9)
        by_first_token = torch.randn(7, 6, 7)
        class Engine:
            device = torch.device("cpu")
            training = True
            def eval(self): self.training = False
            def train(self): self.training = True
            def __call__(self, input_ids, attention_mask, use_cache):
                return SimpleNamespace(logits=by_first_token[input_ids[0, 0], :input_ids.shape[1]].unsqueeze(0))
        expected_losses, expected_totals = [], empty_segment_totals("cpu")
        for row in rows:
            inputs, labels, segments = collate([row], 0, "cpu", return_segments=True)
            losses, totals = assistant_loss(Engine()(**inputs, use_cache=False).logits, labels, segments=segments)
            expected_losses.append(losses.item())
            expected_totals += totals
        # Rank one receives row1 then a synchronization-only duplicate of row0.
        # Supply the independently calculated rank-zero contribution.
        other_totals = empty_segment_totals("cpu")
        for row in (rows[0], rows[2]):
            inputs, labels, segments = collate([row], 0, "cpu", return_segments=True)
            _, total = assistant_loss(Engine()(**inputs, use_cache=False).logits, labels, segments=segments)
            other_totals += total
        def reduce(values, *, group=None):
            self.assertIsNone(group)
            values.add_(torch.tensor([expected_losses[0] + expected_losses[2], 2], dtype=torch.float64)
                        if values.ndim == 1 else other_totals)
        def keep_own_sums(values, *, src):
            self.assertEqual(src, 0)
        engine = Engine()
        with (patch("torch.distributed.all_reduce", side_effect=reduce),
              patch("torch.distributed.broadcast", side_effect=keep_own_sums)):
            baseline = evaluate(engine, rows, 0, rank=1, world=2)
            objective, metrics = evaluate(engine, rows, 0, rank=1, world=2, return_segments=True)
        self.assertEqual(objective, baseline)
        self.assertTrue(engine.training)
        self.assertEqual(sum(item["token_count"] for item in metrics["loss_segments"].values()), 9)
        for index, name in enumerate(loss_telemetry_identity()["segments"]):
            self.assertEqual(metrics["loss_segments"][name]["nll_sum"], expected_totals[index, 0].item())

    def test_evaluation_adopts_rank_zero_sums(self):
        """A TP rank whose data-parallel sum differs in the last bits reports rank 0's loss."""
        class Engine:
            device = torch.device("cpu")
            def eval(self): pass
            def train(self): pass
            def __call__(self, input_ids, attention_mask, use_cache):
                return SimpleNamespace(logits=torch.zeros(1, input_ids.shape[1], 7))
        rows = self.rows()
        rank_zero_sums = torch.tensor([0.18358735153512834 * 3, 3], dtype=torch.float64)
        def reduce(values, *, group=None):
            values.copy_(torch.tensor([0.18358718938083926 * 3, 3], dtype=torch.float64))
        def broadcast(values, *, src):
            self.assertEqual(src, 0)
            values.copy_(rank_zero_sums)
        with (patch("torch.distributed.all_reduce", side_effect=reduce),
              patch("torch.distributed.broadcast", side_effect=broadcast)):
            loss = evaluate(Engine(), rows, 0, rank=4, world=8)
        self.assertEqual(loss, (rank_zero_sums[0] / rank_zero_sums[1]).item())


if __name__ == "__main__":
    unittest.main()
