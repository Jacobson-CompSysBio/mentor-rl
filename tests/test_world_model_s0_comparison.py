"""Regression checks for the S0 comparison's data and resource safeguards."""

import copy
import json
from pathlib import Path
import struct
import tempfile
import unittest

from scripts.world_model_s0_comparison import (
    ReasoningTokenizer, check_tokenized_trace, check_tool_observations,
    topology_estimate, weight_inventory,
)


class ComparisonTests(unittest.TestCase):
    def test_inventory_rejects_a_truncated_weight_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"weight": "model.safetensors"}}))
            header = json.dumps({"weight": {"shape": [4], "dtype": "BF16", "data_offsets": [0, 8]}}).encode()
            shard = root / "model.safetensors"
            shard.write_bytes(struct.pack("<Q", len(header)) + header + bytes(8))
            self.assertEqual(weight_inventory(root)["tensor_elements"], 4)
            shard.write_bytes(shard.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "size/header mismatch"):
                weight_inventory(root)

    def test_batch_and_pipeline_constraints_are_enforced(self):
        arm = {"mode": "full", "proposed_topology": {"tp": 8, "pp": 1, "dp": 16, "micro_batch_size": 1, "gradient_accumulation_steps": 2, "zero_stage": 2}}
        inventory = {"tensor_elements": 1_000_000, "weight_payload_bytes": 2_000_000}
        topology_estimate(arm, inventory, {"global_batch_size": 32})
        with self.assertRaisesRegex(ValueError, "global batch"):
            topology_estimate(arm, inventory, {"global_batch_size": 64})
        arm["proposed_topology"]["pp"] = 8
        with self.assertRaisesRegex(ValueError, "PipelineEngine"):
            topology_estimate(arm, inventory, {"global_batch_size": 32})

    def test_native_reasoning_adapter_preserves_source_and_tool_call(self):
        class InklingTemplate:
            def apply_chat_template(self, messages, **kwargs):
                return messages[0].get("reasoning_content", ""), messages[0].get("tool_calls")

        message = {"role": "assistant", "thinking": "Resolve the identifier first.", "tool_calls": [{"function": {"name": "lookup_human_gene_symbol", "arguments": {"symbol": "BRCA1"}}}]}
        original = copy.deepcopy(message)
        self.assertEqual(InklingTemplate().apply_chat_template([message])[0], "")
        thought, calls = ReasoningTokenizer(InklingTemplate(), "reasoning_content").apply_chat_template([message])
        self.assertEqual(thought, message["thinking"])
        self.assertEqual(calls, message["tool_calls"])
        self.assertEqual(message, original)

    def test_tool_adapter_serializes_inkling_objects_and_preserves_gpt_objects(self):
        class Template:
            def apply_chat_template(self, messages, **kwargs):
                return messages

        for value in ({"status": "resolved", "ids": ["ENSG000001", None]}, [{"n": 2}, False]):
            message = {"role": "tool", "name": "lookup", "content": value}
            original = copy.deepcopy(message)
            inkling = ReasoningTokenizer(Template(), "reasoning_content").apply_chat_template([message])[0]
            self.assertEqual(inkling["content"], json.dumps(value, ensure_ascii=False, separators=(",", ":")))
            gpt = ReasoningTokenizer(Template(), "thinking").apply_chat_template([message])[0]
            self.assertEqual(gpt, original)
            self.assertEqual(message, original)

    def test_tool_observation_check_rejects_missing_or_supervised_payloads(self):
        record = {"messages": [{"role": "tool", "content": {"observation": "unique-value", "n": 3}}]}
        payload = json.dumps(record["messages"][0]["content"], separators=(",", ":"))
        check_tool_observations(record, ["tool-prefix" + payload + "tool-suffix"])
        with self.assertRaisesRegex(ValueError, "tool observation"):
            check_tool_observations(record, ["tool-prefix", "tool-suffix"])
        with self.assertRaisesRegex(ValueError, "tool observation"):
            check_tool_observations(record, [payload[:20], payload[20:]])

    def test_native_inkling_trace_keeps_full_masked_tool_payload(self):
        from transformers import AutoTokenizer
        from runtime.world_model_training import tokenize_v3_trace_for_sft
        from scripts.world_model_comparison_data import check_supervision
        root = Path(__file__).resolve().parents[1]
        with (root / "data/world_model_v4/corpora/s0/train.jsonl").open() as stream:
            record = json.loads(next(stream))
        native = AutoTokenizer.from_pretrained(root / "../models/Inkling-BF16", local_files_only=True)
        wrapped = ReasoningTokenizer(native, "reasoning_content")
        encoded = tokenize_v3_trace_for_sft(record, wrapped, 4096)
        check_supervision(record, wrapped, encoded, 4096)
        check_tokenized_trace(record, wrapped, 4096)

        class DroppingToolTemplate(ReasoningTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                damaged = [dict(message, content="") if message["role"] == "tool" else message for message in messages]
                return super().apply_chat_template(damaged, **kwargs)

        dropping = DroppingToolTemplate(native, "reasoning_content")
        missing = tokenize_v3_trace_for_sft(record, dropping, 4096)
        with self.assertRaisesRegex(ValueError, "tool observation"):
            check_supervision(record, dropping, missing, 4096)
        with self.assertRaisesRegex(ValueError, "tool observation"):
            check_tokenized_trace(record, dropping, 4096)


if __name__ == "__main__":
    unittest.main()
