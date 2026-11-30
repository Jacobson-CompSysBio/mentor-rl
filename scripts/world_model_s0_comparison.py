"""CPU checks for the proposed S0 base-model and adaptation comparison.

These checks inspect metadata and chat rendering. They do not establish that
a distributed training backend is correct or that a candidate fits in HBM.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import itertools
import json
import math
from pathlib import Path
import struct
from typing import Any


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def weight_inventory(root: Path) -> dict[str, Any]:
    """Read safetensors headers, never materializing checkpoint weights.

    Counts include buffers and auxiliary towers/heads. File sizes and index
    coverage are checked; this is not a cryptographic check of weight payloads.
    """
    index = json.loads((root / "model.safetensors.index.json").read_text())
    weight_map = index["weight_map"]
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Missing weight map")
    elements: Counter[str] = Counter()
    largest = (0, "")
    payload_bytes = 0
    module_bytes: Counter[str] = Counter()
    tensor_count = 0
    for shard in sorted(set(weight_map.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid shard path: {shard!r}")
        path = root / shard
        with path.open("rb") as source:
            raw_length = source.read(8)
            if len(raw_length) != 8:
                raise ValueError(f"Invalid safetensors header: {shard}")
            length = struct.unpack("<Q", raw_length)[0]
            if length > min(path.stat().st_size - 8, 100_000_000):
                raise ValueError(f"Invalid safetensors header length: {shard}")
            header = json.loads(source.read(length))
        names = set(header) - {"__metadata__"}
        if names != {name for name, owner in weight_map.items() if owner == shard}:
            raise ValueError(f"Index/header tensor mismatch: {shard}")
        ranges = []
        for name in sorted(names):
            tensor = header[name]
            shape = tensor["shape"]
            if any(type(size) is not int or size < 0 for size in shape):
                raise ValueError(f"Invalid tensor shape: {name}")
            count = math.prod(shape)
            dtype = tensor["dtype"]
            if dtype not in {"BF16", "F32"}:
                raise ValueError(f"Expected BF16/F32 weights; {name} uses {dtype}")
            start, end = tensor["data_offsets"]
            if type(start) is not int or type(end) is not int or start < 0:
                raise ValueError(f"Invalid data offsets: {name}")
            if end - start != count * {"BF16": 2, "F32": 4}[dtype]:
                raise ValueError(f"Invalid tensor byte count: {name}")
            ranges.append((start, end))
            elements[dtype] += count
            payload_bytes += end - start
            module_bytes[name.rsplit(".", 1)[0]] += end - start
            tensor_count += 1
            largest = max(largest, (end - start, name))
        cursor = 0
        for start, end in sorted(ranges):
            if start != cursor:
                raise ValueError(f"Noncontiguous tensor data: {shard}")
            cursor = end
        if 8 + length + cursor != path.stat().st_size:
            raise ValueError(f"Shard size/header mismatch: {shard}")
    return {
        "tensor_count": tensor_count,
        "shard_count": len(set(weight_map.values())),
        "tensor_elements_by_dtype": dict(elements),
        "tensor_elements": sum(elements.values()),
        "weight_payload_bytes": payload_bytes,
        "largest_tensor_bytes": largest[0],
        "largest_tensor_name": largest[1],
        "largest_module_bytes": max(module_bytes.values()),
        "payload_hashes_verified": False,
    }


def topology_estimate(arm: dict, inventory: dict, shared: dict) -> dict:
    """Return an optimistic, uniform-sharding state-memory estimate.

    Full training assumes BF16 weights, FP32 accumulated gradients, and 12
    bytes per element for an FP32 master and Adam moments. Activations,
    collectives, uneven pipeline
    stages, replicated tensors, and adapter state are deliberately unestimated.
    """
    topology = arm["proposed_topology"]
    for key in ("tp", "pp", "dp", "micro_batch_size", "gradient_accumulation_steps"):
        if type(topology[key]) is not int or topology[key] < 1:
            raise ValueError(f"Topology {key} must be positive")
    if topology["zero_stage"] not in {0, 1, 2, 3}:
        raise ValueError("Invalid ZeRO stage")
    if topology["pp"] > 1 and topology["zero_stage"] >= 2:
        raise ValueError("DeepSpeed PipelineEngine is incompatible with ZeRO-2/3")
    batch = topology["dp"] * topology["micro_batch_size"] * topology["gradient_accumulation_steps"]
    if batch != shared["global_batch_size"]:
        raise ValueError("Topology changes the matched global batch size")
    model_parallel = topology["tp"] * topology["pp"]
    world = model_parallel * topology["dp"]
    if world % 8:
        raise ValueError("Frontier design requires eight GPU ranks per node")
    if topology["zero_stage"] == 3:
        if model_parallel != 1:
            raise ValueError("The common ZeRO-3 trainer uses pure data parallelism")
        # CPU optimizer offload: DeepSpeed's largest-layer working-set bound
        # remains even when all persistent model state is partitioned.
        largest_module = inventory["largest_module_bytes"]
        working_set = largest_module * (2 if arm["mode"] == "full" else 1)
        return {
            "gpu_ranks": world,
            "nodes": world // 8,
            "global_batch_size": batch,
            "partitioned_weight_gib_per_rank": round(inventory["weight_payload_bytes"] / world / 2**30, 2),
            "estimated_gpu_state_and_layer_working_set_gib": round(
                (inventory["weight_payload_bytes"] / world + working_set) / 2**30, 2
            ),
            "estimated_cpu_optimizer_gib_per_rank": round(
                inventory["tensor_elements"] * 16 / world / 2**30, 2
            ) if arm["mode"] == "full" else "adapter_states_only",
            "estimate_excludes": ["activations", "communication_buffers", "allocator_fragmentation", "adapter_state"],
            "optimizer_offload": "cpu",
            "fit_verified": False,
        }
    weight_bytes = inventory["weight_payload_bytes"] / model_parallel
    state_bytes = 0.0
    if arm["mode"] == "full":
        elements = inventory["tensor_elements"] / model_parallel
        grad_partition = topology["dp"] if topology["zero_stage"] >= 2 else 1
        optimizer_partition = topology["dp"] if topology["zero_stage"] >= 1 else 1
        state_bytes = elements * (4 / grad_partition + 12 / optimizer_partition)
    elif arm["mode"] != "lora":
        raise ValueError("Expected lora or full mode")
    return {
        "gpu_ranks": world,
        "nodes": world // 8,
        "global_batch_size": batch,
        "ideal_weight_gib_per_rank": round(weight_bytes / 2**30, 2),
        "ideal_base_training_state_gib_per_rank": round((weight_bytes + state_bytes) / 2**30, 2),
        "estimate_excludes": ["activations", "communication_buffers", "replicated_tensors", "pipeline_imbalance", "adapter_state"],
        "fit_verified": False,
    }


class ReasoningTokenizer:
    """Adapt the existing S0 renderer to a model's native reasoning field.

    The canonical corpus and GPT-OSS rendering remain unchanged. Inkling's
    local chat template reads reasoning_content and string-valued tool output.
    """

    def __init__(self, tokenizer: Any, reasoning_field: str):
        if reasoning_field not in {"thinking", "reasoning_content"}:
            raise ValueError("Unknown native reasoning field")
        self.tokenizer = tokenizer
        self.reasoning_field = reasoning_field

    def __getattr__(self, name: str) -> Any:
        return getattr(self.tokenizer, name)

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def apply_chat_template(self, messages, **kwargs):
        adapted = []
        for message in messages:
            rendered = dict(message)
            if self.reasoning_field != "thinking" and "thinking" in rendered:
                rendered[self.reasoning_field] = rendered.pop("thinking")
            if (self.reasoning_field == "reasoning_content"
                    and rendered.get("role") == "tool"
                    and isinstance(rendered.get("content"), (dict, list))):
                rendered["content"] = json.dumps(
                    rendered["content"], ensure_ascii=False, separators=(",", ":"), allow_nan=False,
                )
            adapted.append(rendered)
        return self.tokenizer.apply_chat_template(adapted, **kwargs)


def check_tool_observations(record: dict, unsupervised_spans: list[str]) -> None:
    """Require full tool observations in context, including earlier user turns.

    GPT-OSS renders objects with JSON's default spacing; Inkling consumes the
    compact string adapter above. Compare each complete serialized observation
    inside one masked span, so splitting its bytes across targets cannot pass.
    """
    for message in record["messages"]:
        if message["role"] != "tool":
            continue
        value = message["content"]
        variants = [value] if isinstance(value, str) else [
            json.dumps(value, ensure_ascii=False, allow_nan=False),
            json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        ]
        if not any(text in span for text in variants for span in unsupervised_spans):
            raise ValueError("Chat template dropped or supervised a tool observation")


def check_tokenized_trace(record: dict, tokenizer: Any, max_length: int) -> dict:
    """Check that all current-turn reasoning and targets survive supervision."""
    from runtime.world_model_training import tokenize_v3_trace_for_sft

    encoded = tokenize_v3_trace_for_sft(record, tokenizer, max_length)
    ids, mask = encoded["input_ids"], encoded["completion_mask"]
    if not any(mask) or all(mask) or len(ids) != len(mask):
        raise ValueError("Invalid assistant-only supervision mask")
    spans = {0: [], 1: []}
    # Decode contiguous spans separately so BPE boundaries do not join
    # independent turns or conceal a wrongly supervised tool response.
    for selected, positions in itertools.groupby(range(len(ids)), key=lambda pos: mask[pos]):
        spans[selected].append(tokenizer.decode([ids[pos] for pos in positions], skip_special_tokens=False))
    check_tool_observations(record, spans[0])
    supervised = "\n".join(spans[1])
    last_user = max(i for i, message in enumerate(record["messages"]) if message["role"] == "user")
    for message in record["messages"][last_user + 1:]:
        if message["role"] == "assistant":
            thought = message.get("thinking", "")
            if thought and thought not in supervised:
                raise ValueError("Chat template silently dropped assistant reasoning")
            if "content" in message:
                answer = json.dumps(message["content"], ensure_ascii=False, separators=(",", ":"))
                if answer not in supervised:
                    raise ValueError("Chat template dropped or changed the final JSON")
            if "tool_call" in message and message["tool_call"]["name"] not in supervised:
                raise ValueError("Chat template dropped the tool call")
    return {"tokens": len(ids), "supervised_tokens": sum(mask)}
