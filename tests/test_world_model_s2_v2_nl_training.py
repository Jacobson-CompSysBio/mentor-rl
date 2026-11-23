"""Check NL corpus isolation, exact exposure, current-turn masks and cache limits."""
import ast
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from runtime.world_model import s2_training_v2 as original_training
from runtime.world_model import s2_training_v2_nl as training
from runtime.world_model_training import consumed_training_index_plan


ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/world_model_v4/corpora/s2_production_v2_nl_8k"
TRAINER = ROOT / "scripts/train_sft_s2_v2_nl_dp_tp_ep.py"


def test_loader_accepts_only_the_exact_published_nl_manifest(tmp_path):
    manifest = training.load_corpus_manifest(CORPUS / "manifest.json")
    assert manifest["production_id"] == training.S2_DATASET_ID
    assert manifest["budget"]["train"] == 308920
    assert manifest["changed_reasoning_rows"] == 151904
    assert manifest["max_tokens"]["train"] == 8131
    with pytest.raises(ValueError):
        training.load_corpus_manifest(ROOT / "data/world_model_v4/corpora/s2_production_v2_8k/manifest.json")
    with pytest.raises(ValueError):
        original_training.load_corpus_manifest(CORPUS / "manifest.json")
    for field, value in (("data_ready", False), ("truncation_applied", True),
                         ("production_id", "s2_production_v2_8k"), ("max_length", 9000)):
        changed = deepcopy(manifest)
        changed[field] = value
        path = tmp_path / "manifest.json"
        path.write_text(json.dumps(changed))
        with pytest.raises(ValueError, match="hash differs"):
            training.load_corpus_manifest(path)


def test_nl_exposure_records_complete_epoch_and_separate_padding():
    count = 308920
    plan = consumed_training_index_plan(count, total_steps=1679, num_train_epochs=1,
        replica_count=184, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        seed=900913, preserve_order=False)
    args = dict(run_id="nl-run", method_id="method", run_config_sha256="a" * 64,
        corpus_manifest_sha256=training.S2_CORPUS_MANIFEST_SHA256, train_sha256="c" * 64,
        tokenizer_arm_manifest_sha256="d" * 64, tokenizer_manifest_sha256="e" * 64,
        record_ids=[f"row-{i}" for i in range(count)], fact_ids=[f"fact-{i}" for i in range(count)],
        question_families=["S2.1"] * count, prompt_form_ids=["train"] * count,
        source_stages=["S2"] * 247136 + ["S1"] * 46338 + ["S0"] * 15446,
        consumed_indices=plan["logical_indices"], distributed_padding_indices=plan["distributed_padding_indices"],
        seed=900913, total_steps=1679, num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, data_parallel_size=184, preserve_order=False,
        padding_policy=plan["padding_policy"], exposure_scope="all_eligible_train_rows",
        dataset_id=training.S2_DATASET_ID, family_contract_routes_sha256="f" * 64)
    receipt = training.build_training_exposure_manifest(**args, status="complete", completed_global_step=1679)
    assert receipt["corpus"]["dataset_id"] == "s2_production_v2_nl_8k"
    assert receipt["logical_exposure"]["unique_record_count"] == count
    assert receipt["logical_exposure"]["source_stage_counts"] == {"S2": 247136, "S1": 46338, "S0": 15446}
    assert receipt["physical_exposure"]["record_occurrences"] == 308936
    assert receipt["physical_exposure"]["distributed_padding"]["record_occurrences"] == 16
    with pytest.raises(ValueError, match="frozen complete S2"):
        training.build_training_exposure_manifest(**(args | {"dataset_id": "s2_production_v2_8k"}),
            status="complete", completed_global_step=1679)
    with pytest.raises(ValueError, match="every eligible row"):
        training.build_training_exposure_manifest(**(args | {"consumed_indices": plan["logical_indices"][:-1]}),
            status="complete", completed_global_step=1679)


def test_actual_nl_and_replay_rows_preserve_serializer_and_current_turn_masks():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "data/world_model_v2/sft/s0_human_identifier_tokenizers_v4/plain_base_tokenizer/tokenizer",
        local_files_only=True, trust_remote_code=False)
    manifest = training.load_corpus_manifest(CORPUS / "manifest.json")
    expected = training.S2_FAMILIES | training.V3_TRACE_FAMILIES
    selected = {}
    with (CORPUS / "train.jsonl").open() as rows, (CORPUS / "row_checks.jsonl").open() as checks:
        for raw, proof_raw in zip(rows, checks):
            proof = json.loads(proof_raw)
            if proof["disposition"] == "protected":
                continue
            row = json.loads(raw)
            selected.setdefault(row["metadata"]["question_family"], row)
            if set(selected) == expected:
                break
    training.validate_question_families(training.S2_DATASET_ID, selected, label="training")
    for family, row in selected.items():
        encoded = training.tokenize_training_row(row, tokenizer, expected_split="train",
            contract_routes=manifest["contract_routes"])
        plain = training.tokenize_row(row, tokenizer, expected_split="train",
            contract_routes=manifest["contract_routes"])
        assert encoded["input_ids"] == plain["input_ids"]
        assert encoded["completion_mask"] == plain["completion_mask"]
        assert encoded["labels"] == plain["labels"]
        assert all(bool(segment) == bool(active)
            for segment, active in zip(encoded["loss_segments"], encoded["completion_mask"]))
        assert len(encoded["input_ids"]) <= 8192
        if family in training.S2_FAMILIES:
            last_user = max(i for i, message in enumerate(row["messages"]) if message["role"] == "user")
            thinking = [message["thinking"] for message in row["messages"][last_user + 1:]
                        if message["role"] == "assistant"]
            assert thinking and all(text.startswith("Request.") and "{" not in text for text in thinking)


@pytest.mark.parametrize("maximum,accepted", [(8131, True), (8107, False), (8130, False), (8193, False)])
def test_cpu_preparation_requires_the_nl_complete_wire_maximum(tmp_path, maximum, accepted, monkeypatch):
    """Exercise the real preparation function without importing the GPU stack."""
    function = next(node for node in ast.parse(TRAINER.read_text()).body
                    if isinstance(node, ast.FunctionDef) and node.name == "prepare_data_only")
    cache = tmp_path / "cache.arrow"
    cache.write_bytes(b"synthetic-cache")

    class Dataset:
        def __init__(self, label):
            self.label = label
            self._fingerprint = label
            self.cache_files = [{"filename": str(cache)}]
        def __len__(self):
            return 308920 if self.label == "training" else 25216

    def load(*args, label, **kwargs):
        return Dataset(label), set(), {"flattened_fingerprint": label,
            "flattened_cache_files": [str(cache)], "source_stages": ["S2"]}

    namespace = {"os": os, "torch": SimpleNamespace(set_num_threads=lambda value: None),
        "AutoTokenizer": SimpleNamespace(from_pretrained=lambda *args, **kwargs: SimpleNamespace(pad_token_id=1)),
        "cache_input_identity": lambda args: {"tokenizer_artifacts": "f" * 64},
        "load_tokenized_dataset": load, "S2_DATASET_ID": training.S2_DATASET_ID,
        "arrow_length_statistics": lambda dataset: {"rows": len(dataset),
            "max_input_tokens": maximum if dataset.label == "training" else 7216},
        "Path": Path, "sha256_file": lambda path: hashlib.sha256(path.read_bytes()).hexdigest(),
        "prepared_cache_report_path": lambda args: tmp_path / "report.json",
        "_write_json": lambda path, payload: path.write_text(json.dumps(payload)), "json": json}
    monkeypatch.setenv("S0_RUN_CONFIG_SHA256", "a" * 64)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(TRAINER), "exec"), namespace)
    args = SimpleNamespace(tokenizer_path="tokenizer", dataset_path="train", validation_dataset_path="validation",
        max_length=8192, loss_contract="multiplex_sft_v3", segment_loss_telemetry=True,
        preparation_workers=8, output_dir=str(tmp_path / "prepared"))
    if accepted:
        namespace["prepare_data_only"](args)
        report = json.loads((tmp_path / "report.json").read_text())
        assert report["datasets"]["training"]["max_input_tokens"] == 8131
        assert report["datasets"]["validation"]["max_input_tokens"] == 7216
        assert report["truncation_applied"] is False
    else:
        with pytest.raises(ValueError, match="overlength|maximum token count changed"):
            namespace["prepare_data_only"](args)
