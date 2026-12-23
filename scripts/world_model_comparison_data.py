"""Stage-specific corpus contracts and bounded-memory token-cache access.

S0/S1 use the canonical v3 wire; S2 uses its family-routed production wire,
including the original S0/S1 replay rows. Only train and validation are read.
"""

from __future__ import annotations

from array import array
from collections import deque
from collections.abc import Sequence
from copy import deepcopy
import itertools
import hashlib
import json
import mmap
from pathlib import Path

from scripts.world_model_s0_comparison import file_sha256

ROOT = Path(__file__).resolve().parent.parent
CACHE_CHUNK_ROWS = 16
_CACHE_WORKER = None


def stage_name(matrix):
    return matrix.get("stage", "s0")


def declared_s2_corpus(baseline):
    """New source releases declare their complete corpus contract explicitly."""
    return bool(baseline["corpus"].get("manifest_schema_version"))


def resolve_baseline(matrix, baseline):
    """Resolve explicit, hash-pinned split overrides without changing a release."""
    stage = stage_name(matrix)
    if stage not in {"s0", "s1", "s2", "s3", "s4"}:
        raise ValueError("Unsupported curriculum stage")
    result = deepcopy(baseline)
    corpus = result["corpus"]
    manifest_path = ROOT / corpus["root"] / "manifest.json"
    if file_sha256(manifest_path) != corpus["manifest_sha256"]:
        raise ValueError("The pinned corpus manifest changed")
    override = matrix.get("corpus_overrides", {})
    allowed = {"validation_file", "validation_sha256", "validation_rows",
               "validation_manifest", "validation_manifest_sha256"}
    if override and (stage != "s2" or set(override) != allowed):
        raise ValueError("Only an explicit complete S2 validation override is supported")
    if stage in {"s3", "s4"}:
        manifest = json.loads(manifest_path.read_text())
        if (manifest["schema_version"] != f"mentor-rl-{stage}-production-corpus-v1"
                or manifest["corpus_id"] != corpus["artifact_id"]
                or corpus["max_length"] != matrix["shared_settings"]["max_length"]
                or manifest["splits"]["test"]["evaluator"]["test_panel_id"] != corpus["test_panel_id"]):
            raise ValueError("The stage corpus or sealed panel differs from the training recipe")
        for split in ("train", "validation"):
            details = manifest["splits"][split]
            if (details["path"] != corpus[f"{split}_file"] or Path(details["path"]).name != details["path"]
                    or details["sha256"] != corpus[f"{split}_sha256"] or details["rows"] != corpus[f"{split}_rows"]
                    or details["max_tokens"] != corpus["max_tokens"][split]
                    or details["max_tokens"] > matrix["shared_settings"]["max_length"]):
                raise ValueError(f"The {stage.upper()} {split} split differs from its training recipe")
    if stage == "s2":
        if declared_s2_corpus(result):
            if override:
                raise ValueError("A declared S2 corpus uses its native validation split")
            # Keep scheduler/cache planning independent of the model/runtime
            # stack. The native tokenizer path additionally runs the shared
            # corpus loader before it reads any rows.
            manifest = json.loads(manifest_path.read_text())
            expected = {"schema_version": corpus["manifest_schema_version"],
                        "production_id": corpus["production_id"], "build_id": corpus["build_id"],
                        "max_length": corpus["max_length"]}
            if any(manifest.get(key) != value for key, value in expected.items()):
                raise ValueError("The declared S2 corpus identity or context limit changed")
            if corpus["max_length"] != matrix["shared_settings"]["max_length"]:
                raise ValueError("The declared S2 context differs from this training recipe")
            for split in ("train", "validation"):
                name = corpus[f"{split}_file"]
                if not isinstance(name, str) or Path(name).name != name:
                    raise ValueError("The declared S2 split must name a local corpus file")
                details = manifest["files"][name]
                if (details["sha256"] != corpus[f"{split}_sha256"]
                        or details["row_count"] != corpus[f"{split}_rows"]
                        or manifest["splits"][split]["rows"] != corpus[f"{split}_rows"]
                        or manifest["max_tokens"][split] != corpus["max_tokens"][split]):
                    raise ValueError("The declared S2 split differs from its immutable manifest")
            if (corpus["training_mix"] != manifest["training_mix"]
                    or corpus["test_panel_id"] != manifest["panel_id"]
                    or corpus.get("truncation_allowed") is not False
                    or manifest.get("truncation_applied") is not False
                    or manifest.get("test_bodies_decoded") is not False
                    or manifest.get("corpus_data_ready") is not True):
                raise ValueError("The declared S2 corpus is not a complete ready release")
            return result
        if not override:
            raise ValueError("S2 v3 requires validation reasoning in the v3 style")
        path = ROOT / override["validation_manifest"]
        if file_sha256(path) != override["validation_manifest_sha256"]:
            raise ValueError("The corrected validation manifest changed")
        corrected = json.loads(path.read_text())
        details = corrected["files"]["validation.jsonl"]
        if (corrected.get("reasoning_style") != "v3"
                or corrected.get("split") != "validation"
                or corrected["v3_corpus_manifest"]["sha256"] != corpus["manifest_sha256"]
                or corrected["source_validation"]["sha256"] != corpus["validation_sha256"]
                or details["sha256"] != override["validation_sha256"]
                or details["row_count"] != override["validation_rows"]
                or (ROOT / override["validation_file"]).resolve() != (path.parent / "validation.jsonl").resolve()):
            raise ValueError("The corrected validation split does not match this S2 release")
        corpus.update(override)
        corpus["validation_file"] = str((ROOT / override["validation_file"]).resolve())
    return result


def corpus_context(matrix, baseline):
    stage = stage_name(matrix)
    if stage in {"s3", "s4"}:
        manifest = json.loads((ROOT / baseline["corpus"]["root"] / "manifest.json").read_text())
        return {"contract_routes": manifest["splits"]["test"]["evaluator"]["contract_routes"]}
    if stage == "s2":
        if declared_s2_corpus(baseline):
            from runtime.world_model.s2_training_v4 import load_corpus_manifest
            manifest = load_corpus_manifest(ROOT / baseline["corpus"]["root"] / "manifest.json", corpus=baseline["corpus"])
        else:
            from runtime.world_model.s2_training_v3 import load_corpus_manifest
            manifest = load_corpus_manifest(ROOT / baseline["corpus"]["root"] / "manifest.json")
        return {"contract_routes": manifest["contract_routes"]}
    return {}


def check_supervision(record, tokenizer, encoded, max_length):
    """Ensure every current-turn thought, call and final answer stays supervised."""
    from scripts.world_model_s0_comparison import check_tool_observations
    ids, mask = encoded["input_ids"], encoded["completion_mask"]
    if (not ids or len(ids) > max_length or len(ids) != len(mask)
            or not any(mask[1:]) or all(mask)
            or any(type(flag) is not int or flag not in (0, 1) for flag in mask)):
        raise ValueError(f"Invalid or oversized assistant supervision: {record['row_id']}")
    spans = {0: [], 1: []}
    for selected, positions in itertools.groupby(range(len(ids)), key=lambda pos: mask[pos]):
        spans[selected].append(tokenizer.decode([ids[pos] for pos in positions], skip_special_tokens=False))
    check_tool_observations(record, spans[0])
    supervised = "\n".join(spans[1])
    current_user = max(i for i, message in enumerate(record["messages"]) if message["role"] == "user")
    for message in record["messages"][current_user + 1:]:
        if message["role"] != "assistant":
            continue
        if message.get("thinking") and message["thinking"] not in supervised:
            raise ValueError("Chat template silently dropped current-turn reasoning")
        if "content" in message:
            answer = json.dumps(message["content"], ensure_ascii=False, separators=(",", ":"))
            if answer not in supervised:
                raise ValueError("Chat template changed the supervised final JSON")
        if "tool_call" in message and message["tool_call"]["name"] not in supervised:
            raise ValueError("Chat template dropped a tool call")


def tokenize_record(record, tokenizer, matrix, split, context):
    stage = stage_name(matrix)
    if split not in {"train", "validation"}:
        raise ValueError("Training preprocessing must not read the sealed test split")
    if stage in {"s3", "s4"}:
        from runtime.world_model.s2_3_tokens import tokenize_trace
        if stage == "s4":
            from runtime.world_model.s4.training import validate_row
        else:
            from runtime.world_model.s3.training import validate_row
        metadata = validate_row(record, expected_split=split, **context)
        encoded = tokenize_trace(record, tokenizer)
        if len(encoded["input_ids"]) != metadata["training_tokens"]:
            raise ValueError("Native stage token count differs from the verified corpus")
    elif stage == "s2":
        from runtime.world_model.s2_production_adapter import tokenize_row
        encoded = tokenize_row(record, tokenizer, expected_split=split, **context)
    else:
        from runtime.world_model_training import (
            S0_V4_DATASET_ID, S1_V3_DATASET_ID,
            flatten_v3_trace_for_arrow, tokenize_v3_trace_for_sft,
        )
        flatten_v3_trace_for_arrow(record, expected_split=split,
            dataset_id=S0_V4_DATASET_ID if stage == "s0" else S1_V3_DATASET_ID)
        encoded = tokenize_v3_trace_for_sft(record, tokenizer, matrix["shared_settings"]["max_length"])
    check_supervision(record, tokenizer, encoded, matrix["shared_settings"]["max_length"])
    from scripts.world_model_comparison_loss_segments import assistant_loss_segments
    segments = assistant_loss_segments(record, tokenizer, encoded["input_ids"], encoded["completion_mask"])
    return {"input_ids": encoded["input_ids"], "completion_mask": encoded["completion_mask"],
            "loss_segments": segments,
            "record_id": record["row_id"], "question_family": record["metadata"]["question_family"],
            "source_stage": record["metadata"].get("source_stage", stage.upper())}


def initialize_cache_worker(model_path, reasoning_field, matrix, context):
    """Load one native tokenizer per spawned CPU worker, never model weights."""
    import os
    for name in ("USE_TORCH", "USE_TF", "USE_FLAX"):
        os.environ[name] = "0"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    from scripts.world_model_s0_comparison import ReasoningTokenizer
    global _CACHE_WORKER
    tokenizer = ReasoningTokenizer(AutoTokenizer.from_pretrained(model_path, local_files_only=True), reasoning_field)
    _CACHE_WORKER = (tokenizer, matrix, context)


def _encode_cache_lines(lines, tokenizer, matrix, split, context):
    result = []
    for line in lines:
        encoded = tokenize_record(json.loads(line), tokenizer, matrix, split, context)
        payload = (json.dumps(encoded, separators=(",", ":")) + "\n").encode()
        result.append((payload, len(encoded["input_ids"])))
    return result


def _encode_cache_chunk(split, lines):
    if _CACHE_WORKER is None:
        raise RuntimeError("Token-cache worker has not been initialized")
    tokenizer, matrix, context = _CACHE_WORKER
    return _encode_cache_lines(lines, tokenizer, matrix, split, context)


def tokenized_cache_rows(incoming, tokenizer, matrix, split, context, *, executor=None, workers=1):
    """Yield deterministic cache bytes with at most 2*workers chunks in flight.

    Explicit bounded submission avoids Executor.map's eager consumption of a
    whole corpus on Python 3.12. Only the parent writes files, in source order.
    The process pool is shared across both splits by its caller.
    """
    if type(workers) is not int or workers < 1:
        raise ValueError("Cache workers must be a positive integer")
    if split not in {"train", "validation"}:
        raise ValueError("Token-cache preparation must not read the sealed test split")
    incoming = iter(incoming)
    if executor is None:
        for line in incoming:
            yield from _encode_cache_lines((line,), tokenizer, matrix, split, context)
        return
    pending = deque()

    def submit_next():
        lines = tuple(itertools.islice(incoming, CACHE_CHUNK_ROWS))
        if lines:
            pending.append(executor.submit(_encode_cache_chunk, split, lines))

    for _ in range(2 * workers):
        submit_next()
    while pending:
        yield from pending.popleft().result()
        submit_next()


def smoke_data(matrix, baseline, model_name, *, train_rows, validation_rows=3):
    """Render a bounded real-corpus panel without preparing a production cache."""
    from transformers import AutoTokenizer
    from scripts.world_model_s0_comparison import ReasoningTokenizer
    spec = matrix["models"][model_name]
    tokenizer = ReasoningTokenizer(AutoTokenizer.from_pretrained(
        ROOT / spec["path"], local_files_only=True), spec["reasoning_field"])
    context = corpus_context(matrix, baseline)
    data = {}
    for split, limit in (("train", train_rows), ("validation", validation_rows)):
        source = ROOT / baseline["corpus"]["root"] / baseline["corpus"][f"{split}_file"]
        if file_sha256(source) != baseline["corpus"][f"{split}_sha256"]:
            raise ValueError(f"The canonical {split} corpus changed")
        with source.open() as stream:
            data[split] = [tokenize_record(json.loads(line), tokenizer, matrix, split, context)
                           for line in itertools.islice(stream, limit)]
        if not data[split]:
            raise ValueError("Smoke panel is empty")
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return data, "smoke-" + digest


class TokenizedRows(Sequence):
    """Read one JSON row at a time instead of copying a corpus into every rank.

Offsets are small; file pages are shared by the OS. Old S0 caches can be indexed
read-only in memory, while newly prepared caches include little-endian offsets.
"""

    def __init__(self, path: Path, offsets_path: Path | None = None):
        self.path = Path(path)
        self._file = self.path.open("rb")
        self._data = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        self.offsets = array("Q")
        if offsets_path is not None:
            import sys
            self.offsets.frombytes(offsets_path.read_bytes())
            if sys.byteorder != "little":
                self.offsets.byteswap()
        else:
            self.offsets.append(0)
            while self._data.readline():
                self.offsets.append(self._data.tell())
            self._data.seek(0)
        if (len(self.offsets) < 2 or self.offsets[0] != 0
                or self.offsets[-1] != len(self._data)
                or any(left >= right for left, right in zip(self.offsets, self.offsets[1:]))):
            self.close()
            raise ValueError("Invalid token-cache offsets")

    def __len__(self):
        return len(self.offsets) - 1

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self))) ]
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        return json.loads(self._data[self.offsets[index]:self.offsets[index + 1]])

    def close(self):
        self._data.close()
        self._file.close()

    def __del__(self):
        if hasattr(self, "_data"):
            self.close()
