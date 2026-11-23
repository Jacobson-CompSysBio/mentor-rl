"""V3 final-evaluation checks use public metadata and synthetic checkpoints."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts import validate_world_model_s2_eval_contract_v3 as contract


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/world_model_s2_120b_test_v3_512n.json"
METHOD = "oss120b-plain-base-tokenizer-lora-r32"


def test_v3_uses_frozen_panel_and_generation_with_established_gate():
    config = json.loads(CONFIG.read_text())
    frozen = contract._validate_frozen_comparison(ROOT, config)
    assert config["generation"] == frozen["generation"]
    assert config["test_panel"] == frozen["test_panel"]
    assert config["corpus"]["train_rows"] == 252160
    assert config["gate"]["profile"] == "structured_95_v1"
    assert config["gate"]["minimum_structured_accuracy"] == .95
    manifest, _, _, _ = contract._validate_corpus(ROOT, config["corpus"])
    assert manifest["production_id"] == "s2_production_v3_8k"


@pytest.mark.parametrize("field,value", [
    ("corpus_data_ready", False),
    ("all_s2_gold_budgets_pass", False),
    ("all_s2_native_and_prefix_checks_pass", False),
    ("held_out_corpus_bytes_unchanged", False),
    ("production_id", "s2_production_v2_nl_8k"),
])
def test_v3_rejects_invalid_corpus_readiness(tmp_path, field, value):
    corpus = json.loads(CONFIG.read_text())["corpus"]
    manifest = json.loads((ROOT / corpus["root"] / "manifest.json").read_text())
    manifest[field] = value
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    corpus.update(root=str(tmp_path), manifest_sha256=contract.sha256_file(path))
    with pytest.raises(contract.S2EvaluationContractError, match="corpus contract"):
        contract._validate_corpus(tmp_path, corpus)


@pytest.fixture
def complete_checkpoint(tmp_path):
    checkpoint = tmp_path / "slurm-123"
    (checkpoint / "run_contract").mkdir(parents=True)
    run_id = f"{METHOD}-slurm-123"
    hashes = {name: str(index) * 64 for index, name in enumerate((
        "model_identity_sha256", "run_config_sha256", "corpus_manifest_sha256",
        "train_sha256", "validation_sha256", "tokenizer_arm_manifest_sha256",
        "tokenizer_manifest_sha256", "tokenizer_artifacts_sha256",
    ), 1)}
    identity = dict(hashes, run_id=run_id, method_id=METHOD,
                    validation_answer_key_sha256=hashes["validation_sha256"])
    settings = {"num_nodes": 184, "gpus_per_node": 8, "tp_size": 8,
                "ep_size": 8, "num_train_epochs": 1}
    adapter = {
        "format": contract.CHECKPOINT_FORMAT,
        "consolidated_peft_adapter": "adapter_model.safetensors",
        "objective": {"loss_contract": contract.LOSS_CONTRACT},
        "identity": identity,
        "topology": {"node_count": 184, "world_size": 1472, "tp_size": 8, "ep_size": 8},
    }
    exposure = {
        "schema_version": contract.EXPOSURE_SCHEMA_VERSION,
        "status": "complete", "method_id": METHOD, "run_id": run_id,
        "identity": identity,
        "corpus": {"dataset_id": "s2_production_v3_8k", "eligible_train_rows": 252160},
        "exposure_contract": {"satisfied": True},
        "logical_exposure": {"all_eligible_train_rows_exposed": True, "record_occurrences": 252160},
        "schedule": {"completed_global_step": 1371, "total_steps": 1371},
    }
    state = {"global_step": 1371, "batches_consumed_in_epoch": 1371, "epoch": 1}
    (checkpoint / "adapter_config.json").write_text("{}")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"synthetic-test-only")
    (checkpoint / "tp_adapter_manifest.json").write_text(json.dumps(adapter))
    (checkpoint / "training_state.json").write_text(json.dumps(state))
    arguments = {
        "checkpoint_path": checkpoint, "configured_checkpoint_path": checkpoint,
        "checkpoint_root": tmp_path, "training": {"train_run_id": run_id},
        "training_config": {"run_settings": settings, "corpus": {"train_rows": 252160},
                            "derived_schedule": {"optimizer_updates": 1371}},
        "method_id": METHOD,
        **{key: value for key, value in hashes.items() if key != "run_config_sha256"},
        "training_config_sha256": hashes["run_config_sha256"],
    }
    return arguments, exposure, state


def write_exposure(arguments, exposure):
    payload = deepcopy(exposure)
    payload["manifest_sha256"] = contract.stable_sha256(payload)
    (arguments["checkpoint_path"] / "run_contract/training_exposure.json").write_text(json.dumps(payload))


def test_complete_v3_checkpoint_is_accepted(complete_checkpoint):
    arguments, exposure, _ = complete_checkpoint
    write_exposure(arguments, exposure)
    run_id, artifact = contract._validate_checkpoint(**arguments)
    assert run_id == f"{METHOD}-slurm-123"
    assert len(artifact) == 64


@pytest.mark.parametrize("fault", ["old_corpus", "partial_exposure", "partial_state", "wrong_run"])
def test_incomplete_or_old_checkpoint_is_rejected(complete_checkpoint, fault):
    arguments, exposure, state = complete_checkpoint
    if fault == "old_corpus":
        exposure["corpus"]["dataset_id"] = "s2_production_v2_nl_8k"
    elif fault == "partial_exposure":
        exposure["schedule"]["completed_global_step"] = 1370
    elif fault == "partial_state":
        state["global_step"] = 1370
        (arguments["checkpoint_path"] / "training_state.json").write_text(json.dumps(state))
    else:
        arguments["training"]["train_run_id"] = f"{METHOD}-slurm-122"
    write_exposure(arguments, exposure)
    with pytest.raises(contract.S2EvaluationContractError):
        contract._validate_checkpoint(**arguments)


def test_queued_evaluation_rejects_changed_config_before_opening_inputs(tmp_path):
    config = tmp_path / "eval.json"
    original = b'{"version":"queued"}\n'
    config.write_bytes(b'{"version":"changed"}\n')
    env = dict(os.environ, RUN_CONFIG=str(config),
               EXPECTED_EVAL_CONFIG_SHA256=hashlib.sha256(original).hexdigest(),
               S2_TRAIN_JOB_ID="123", S2_PYTHON="/nonexistent-python")
    result = subprocess.run(["bash", "world_model_s2_v3_eval.slurm"],
                            cwd=ROOT, env=env, text=True, capture_output=True)
    assert result.returncode == 2
    assert "evaluation config changed after submission" in result.stderr
