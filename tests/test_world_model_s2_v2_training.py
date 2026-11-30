"""Check v2 identity, complete single-epoch exposure, and training semantics."""
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_training_v2 as training
from runtime.world_model_training import consumed_training_index_plan

ROOT = Path(__file__).resolve().parents[1]


def test_only_v2_manifest_is_accepted(tmp_path):
    path = ROOT / "data/world_model_v4/corpora/s2_production_v2_8k/manifest.json"
    manifest = training.load_corpus_manifest(path)
    assert manifest["budget"]["train"] == 308920
    for field, value in [("production_id", "s2_production_v1_8k"),
                         ("data_ready", False), ("truncation_applied", True)]:
        altered = dict(manifest, **{field: value})
        candidate = tmp_path / "manifest.json"
        candidate.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            training.load_corpus_manifest(candidate)


def test_v2_one_epoch_receipt_exposes_every_row_and_sixteen_padding_rows():
    count = 308920
    plan = consumed_training_index_plan(count, total_steps=1679, num_train_epochs=1,
        replica_count=184, per_device_train_batch_size=1, gradient_accumulation_steps=1,
        seed=900913, preserve_order=False)
    args = dict(run_id="run", method_id="method", run_config_sha256="a"*64,
        corpus_manifest_sha256="b"*64, train_sha256="c"*64,
        tokenizer_arm_manifest_sha256="d"*64, tokenizer_manifest_sha256="e"*64,
        record_ids=[f"row-{i}" for i in range(count)], fact_ids=[f"fact-{i}" for i in range(count)],
        question_families=["S2.1"]*count, prompt_form_ids=["train"]*count,
        source_stages=["S2"]*247136 + ["S1"]*46338 + ["S0"]*15446,
        consumed_indices=plan["logical_indices"], distributed_padding_indices=plan["distributed_padding_indices"],
        seed=900913, total_steps=1679, num_train_epochs=1, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, data_parallel_size=184, preserve_order=False,
        padding_policy=plan["padding_policy"], exposure_scope="all_eligible_train_rows",
        dataset_id=training.S2_DATASET_ID, family_contract_routes_sha256="f"*64)
    receipt = training.build_training_exposure_manifest(**args, status="complete", completed_global_step=1679)
    assert receipt["corpus"]["dataset_id"] == "s2_production_v2_8k"
    assert receipt["logical_exposure"]["unique_record_count"] == count
    assert receipt["logical_exposure"]["source_stage_counts"] == {"S2":247136,"S1":46338,"S0":15446}
    assert receipt["physical_exposure"]["record_occurrences"] == 308936
    assert receipt["physical_exposure"]["distributed_padding"]["record_occurrences"] == 16
    args["dataset_id"] = "s2_production_v1_8k"
    with pytest.raises(ValueError):
        training.build_training_exposure_manifest(**args, status="complete", completed_global_step=1679)


def test_v2_training_preserves_original_optimization_code():
    """The versioned trainer changes data routing and three release constants only."""
    baseline = (ROOT / "scripts/train_sft_s2_dp_tp_ep.py").read_text()
    expected = baseline.replace("runtime.world_model.s2_training import", "runtime.world_model.s2_training_v2 import")
    expected = expected.replace("runtime/world_model/s2_training.py", "runtime/world_model/s2_training_v2.py")
    expected = expected.replace("default=1371", "default=1679")
    expected = expected.replace("expected = 252160", "expected = 308920")
    expected = expected.replace("expected_maximum = 7368", "expected_maximum = 8107")
    assert (ROOT / "scripts/train_sft_s2_v2_dp_tp_ep.py").read_text() == expected


def test_actual_v2_mixed_families_preserve_current_turn_masks():
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        ROOT / "data/world_model_v2/sft/s0_human_identifier_tokenizers_v4/plain_base_tokenizer/tokenizer",
        local_files_only=True)
    corpus = ROOT / "data/world_model_v4/corpora/s2_production_v2_8k"
    manifest = training.load_corpus_manifest(corpus / "manifest.json")
    expected = training.S2_FAMILIES | training.V3_TRACE_FAMILIES
    selected = {}
    with (corpus / "train.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            selected.setdefault(row["metadata"]["question_family"], row)
            if set(selected) == expected:
                break
    training.validate_question_families(training.S2_DATASET_ID, selected, label="training")
    for row in selected.values():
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
