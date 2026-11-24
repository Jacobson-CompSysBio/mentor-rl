"""Exercise real corpus rendering and the distributed partial-batch objective."""

import copy
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from scripts.world_model_comparison_data import (
    ROOT, TokenizedRows, corpus_context, resolve_baseline, tokenize_record,
)
from scripts.world_model_s0_comparison import ReasoningTokenizer
from scripts.world_model_s0_zero3 import cache_identity, load_matrix, local_update_samples
from scripts.world_model_s0_comparison import file_sha256


class CurriculumDataTests(unittest.TestCase):
    def test_cache_planner_needs_only_system_python(self):
        result = subprocess.run([
            "/usr/bin/python3.11", "-c",
            "from pathlib import Path; import sys; "
            "from scripts.world_model_s0_zero3 import load_matrix, cache_location; "
            "matrix, baseline = load_matrix(Path('config/world_model_s0_model_comparison.json')); "
            "path, identity = cache_location(matrix, baseline, 'inkling'); "
            "assert identity['loss_segment_schema'] == 'mentor-rl-native-loss-segments-v1'; "
            "assert 'runtime' not in sys.modules; print(path.name)",
        ], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertRegex(result.stdout.strip(), r"^[0-9a-f]{64}$")

    def test_partial_batch_gradient_matches_mean_of_real_examples(self):
        for count, world in ((3, 8), (13, 4), (15, 2)):
            order = list(range(count))
            batch = 8
            update = (count - 1) // batch
            real = order[update * batch:]
            expected_parameter = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
            expected = sum((expected_parameter * (i + 1) - 2) ** 2 for i in real) / len(real)
            expected.backward()
            parameter = torch.tensor(0.4, dtype=torch.float64, requires_grad=True)
            shards = [list(local_update_samples(order, update, batch, rank, world)) for rank in range(world)]
            self.assertEqual({len(shard) for shard in shards}, {batch // world})
            self.assertEqual(sorted(i for shard in shards for i, weight in shard if weight), real)
            for shard in shards:
                for i, weight in shard:
                    (((parameter * (i + 1) - 2) ** 2) * weight / batch).backward()
            torch.testing.assert_close(parameter.grad, expected_parameter.grad)

    def test_cache_random_access_with_and_without_saved_offsets(self):
        rows = [{"record_id": f"row-{i}", "input_ids": [i, 2], "completion_mask": [0, 1]} for i in range(5)]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            payloads = [(json.dumps(row) + "\n").encode() for row in rows]
            path.write_bytes(b"".join(payloads))
            offsets = [0]
            for payload in payloads:
                offsets.append(offsets[-1] + len(payload))
            index = path.with_suffix(".offsets")
            index.write_bytes(b"".join(struct.pack("<Q", offset) for offset in offsets))
            for saved_index in (None, index):
                cache = TokenizedRows(path, saved_index)
                self.assertEqual(len(cache), 5)
                self.assertEqual(cache[-1], rows[-1])
                self.assertEqual(cache[1::2], rows[1::2])
                with self.assertRaises(IndexError):
                    _ = cache[5]
                cache.close()
            index.write_bytes(struct.pack("<QQ", 0, 1))
            with self.assertRaisesRegex(ValueError, "offsets"):
                TokenizedRows(path, index)

    def test_s2_requires_corrected_validation_and_keeps_training_release(self):
        matrix, baseline = load_matrix(ROOT / "config/world_model_s2_model_comparison.json")
        original = json.loads((ROOT / matrix["baseline_config"]).read_text())
        self.assertEqual(baseline["corpus"]["train_sha256"], original["corpus"]["train_sha256"])
        self.assertEqual(baseline["corpus"]["validation_rows"], 25128)
        self.assertNotEqual(baseline["corpus"]["validation_sha256"], original["corpus"]["validation_sha256"])
        broken = copy.deepcopy(matrix)
        broken.pop("corpus_overrides")
        with self.assertRaisesRegex(ValueError, "v3 style"):
            resolve_baseline(broken, original)

    def test_annotation_source_invalidates_every_stage_cache(self):
        for stage in ("s0", "s1", "s2"):
            matrix, baseline = load_matrix(ROOT / f"config/world_model_{stage}_model_comparison.json")
            for model in matrix["models"]:
                before = cache_identity(matrix, baseline, model)
                def changed_hash(path):
                    return "0" * 64 if path.name == "world_model_comparison_loss_segments.py" else file_sha256(path)
                with patch("scripts.world_model_s0_zero3.file_sha256", side_effect=changed_hash):
                    after = cache_identity(matrix, baseline, model)
                self.assertNotEqual(before, after)
                self.assertEqual(after["loss_segment_adapter_sha256"], "0" * 64)
                self.assertEqual(after["loss_segment_schema"], "mentor-rl-native-loss-segments-v1")
                self.assertTrue(after["schema"].endswith("-v2"))

    def test_real_stage_families_and_replay_render_for_both_tokenizers(self):
        from runtime.world_model_training import tokenize_v3_trace_for_sft
        from runtime.world_model.s2_production_adapter import tokenize_row

        for stage in ("s0", "s1", "s2"):
            matrix, baseline = load_matrix(ROOT / f"config/world_model_{stage}_model_comparison.json")
            context = corpus_context(matrix, baseline)
            manifest = json.loads((ROOT / baseline["corpus"]["root"] / "manifest.json").read_text())
            samples = {}
            for split in ("train", "validation"):
                path = ROOT / baseline["corpus"]["root"] / baseline["corpus"][f"{split}_file"]
                families = {}
                expected = (set(manifest["fact_kind_counts"][split]) if stage == "s0" else
                            set(manifest["family_counts"][split]) if stage == "s1"
                            else {f"S2.{i}" for i in range(1, 14)} | ({"S0", "S1"} if split == "train" else set()))
                with path.open() as stream:
                    for line in stream:
                        row = json.loads(line)
                        meta = row["metadata"]
                        key = meta["fact_kind"] if stage == "s0" else meta.get("source_stage", meta["question_family"])
                        families.setdefault(key, row)
                        # S1 is stored in family blocks; a prefix would test
                        # only S0 replay. Stop once every split family is seen.
                        if expected <= families.keys():
                            break
                self.assertEqual(set(families), expected)
                samples[split] = families
            for name, spec in matrix["models"].items():
                tokenizer = ReasoningTokenizer(AutoTokenizer.from_pretrained(
                    ROOT / spec["path"], local_files_only=True), spec["reasoning_field"])
                for split, families in samples.items():
                    for family, row in families.items():
                        with self.subTest(stage=stage, model=name, split=split, family=family):
                            original = copy.deepcopy(row)
                            encoded = tokenize_record(row, tokenizer, matrix, split, context)
                            prior = (tokenize_row(row, tokenizer, expected_split=split, **context) if stage == "s2"
                                     else tokenize_v3_trace_for_sft(row, tokenizer, matrix["shared_settings"]["max_length"]))
                            self.assertEqual(encoded["input_ids"], prior["input_ids"])
                            self.assertEqual(encoded["completion_mask"], prior["completion_mask"])
                            self.assertEqual(len(encoded["loss_segments"]), len(encoded["input_ids"]))
                            self.assertTrue(set(encoded["loss_segments"]) <= set(range(6)))
                            self.assertEqual([int(bool(value)) for value in encoded["loss_segments"]], encoded["completion_mask"])
                            last_user = max(i for i, msg in enumerate(row["messages"]) if msg["role"] == "user")
                            has_call = any("tool_call" in msg for msg in row["messages"][last_user + 1:])
                            self.assertEqual(2 in encoded["loss_segments"], has_call)
                            self.assertEqual(row, original)
                            self.assertTrue(any(encoded["completion_mask"]))
                            self.assertLessEqual(len(encoded["input_ids"]), matrix["shared_settings"]["max_length"])


if __name__ == "__main__":
    unittest.main()
