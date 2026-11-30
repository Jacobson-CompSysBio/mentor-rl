"""Versioned handoff checks using public configs and synthetic checkpoints only."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess

import pytest

from scripts import validate_world_model_s2_eval_contract_v2_nl as contract


ROOT = Path(__file__).resolve().parents[1]
METHOD = "oss120b-plain-base-tokenizer-lora-r32"


@pytest.mark.parametrize("fault", ["missing", "duplicate", "changed_hash"])
def test_changed_evaluation_implementation_is_rejected(fault):
    pins = [{"path": name, "sha256": contract.sha256_file(ROOT / name)}
            for name in contract.EVALUATION_IMPLEMENTATION_FILES]
    if fault == "missing":
        pins.pop()
    elif fault == "duplicate":
        pins[-1] = pins[0]
    else:
        pins[0]["sha256"] = "0" * 64
    with pytest.raises(contract.S2EvaluationContractError, match="implementation"):
        contract._validate_implementation(ROOT, {"implementation_files": pins})


def test_queued_evaluation_rejects_changed_config_before_contract(tmp_path):
    config = tmp_path / "eval.json"
    original = b'{"version":"queued"}\n'
    config.write_bytes(b'{"version":"changed"}\n')
    env = dict(os.environ, RUN_CONFIG=str(config),
               EXPECTED_EVAL_CONFIG_SHA256=hashlib.sha256(original).hexdigest(),
               EXPECTED_RUN_CONFIG_SHA256="1" * 64,
               S2_TRAIN_JOB_ID="123", S2_PYTHON="/nonexistent-python")
    result = subprocess.run(["bash", "world_model_s2_v2_nl_eval.slurm"],
                            cwd=ROOT, env=env, text=True, capture_output=True)
    assert result.returncode == 2
    assert "evaluation config changed after submission" in result.stderr


def test_frozen_comparison_uses_original_panel_provenance():
    config = json.loads((ROOT / "config/world_model_s2_120b_test_v2_nl_512n.json").read_text())
    frozen = contract._validate_frozen_comparison(ROOT, config)
    assert frozen["corpus"]["manifest_sha256"] != config["corpus"]["manifest_sha256"]
    assert frozen["corpus"]["test_sha256"] == config["corpus"]["test_sha256"]


@pytest.mark.parametrize("section,key,value", [
    ("test_panel", "answer_key_sha256", "0" * 64),
    ("corpus", "test_panel_id", "0" * 64),
    ("generation", "seed", 123),
    ("gate", "minimum_structured_accuracy", 0.93),
])
def test_frozen_comparison_rejects_changed_comparison(section, key, value):
    config = json.loads((ROOT / "config/world_model_s2_120b_test_v2_nl_512n.json").read_text())
    config[section][key] = value
    with pytest.raises(contract.S2EvaluationContractError):
        contract._validate_frozen_comparison(ROOT, config)


@pytest.mark.parametrize("suffix", ["slurm-0", "slurm-12/checkpoint-10", "../v1/slurm-12"])
def test_checkpoint_binding_rejects_nonfinal_job_paths(tmp_path, suffix):
    training = {"checkpoint_root": "checkpoints/v2", "checkpoint_binding": "completed_slurm_job_v1"}
    with pytest.raises(contract.S2EvaluationContractError):
        contract._bind_training_job(tmp_path, training, METHOD, Path("checkpoints/v2") / suffix)


def test_checkpoint_binding_accepts_pending_exact_job(tmp_path):
    training = {"checkpoint_root": "checkpoints/v2", "checkpoint_binding": "completed_slurm_job_v1"}
    bound = contract._bind_training_job(tmp_path, training, METHOD, Path("checkpoints/v2/slurm-123"))
    assert bound["train_run_id"] == f"{METHOD}-slurm-123"
    assert bound["checkpoint_path"] == str(tmp_path / "checkpoints/v2/slurm-123")
    assert not Path(bound["checkpoint_path"]).exists()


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
        "corpus": {"dataset_id": "s2_production_v2_nl_8k", "eligible_train_rows": 308920},
        "exposure_contract": {"satisfied": True},
        "logical_exposure": {"all_eligible_train_rows_exposed": True, "record_occurrences": 308920},
        "schedule": {"completed_global_step": 1679, "total_steps": 1679},
    }
    state = {"global_step": 1679, "batches_consumed_in_epoch": 1679, "epoch": 1}
    (checkpoint / "adapter_config.json").write_text("{}")
    (checkpoint / "adapter_model.safetensors").write_bytes(b"synthetic-test-only")
    (checkpoint / "tp_adapter_manifest.json").write_text(json.dumps(adapter))
    (checkpoint / "training_state.json").write_text(json.dumps(state))
    arguments = {
        "checkpoint_path": checkpoint, "configured_checkpoint_path": checkpoint,
        "checkpoint_root": tmp_path, "training": {"train_run_id": run_id},
        "training_config": {"run_settings": settings, "corpus": {"train_rows": 308920},
                            "derived_schedule": {"optimizer_updates": 1679}},
        "method_id": METHOD,
        **{key: value for key, value in hashes.items() if key != "run_config_sha256"},
        "training_config_sha256": hashes["run_config_sha256"],
    }
    return arguments, exposure, state


def write_exposure(arguments, exposure):
    payload = deepcopy(exposure)
    payload["manifest_sha256"] = contract.stable_sha256(payload)
    (arguments["checkpoint_path"] / "run_contract/training_exposure.json").write_text(json.dumps(payload))


def test_complete_natural_language_checkpoint_is_accepted(complete_checkpoint):
    arguments, exposure, _ = complete_checkpoint
    write_exposure(arguments, exposure)
    run_id, artifact = contract._validate_checkpoint(**arguments)
    assert run_id == f"{METHOD}-slurm-123"
    assert len(artifact) == 64


@pytest.mark.parametrize("fault", ["old_dataset", "partial_exposure", "partial_state", "wrong_run"])
def test_incomplete_or_wrong_checkpoint_is_rejected(complete_checkpoint, fault):
    arguments, exposure, state = complete_checkpoint
    if fault == "old_dataset":
        exposure["corpus"]["dataset_id"] = "s2_production_v2_8k"
    elif fault == "partial_exposure":
        exposure["schedule"]["completed_global_step"] = 1678
    elif fault == "partial_state":
        state["global_step"] = 1678
        (arguments["checkpoint_path"] / "training_state.json").write_text(json.dumps(state))
    else:
        arguments["training"]["train_run_id"] = f"{METHOD}-slurm-122"
    write_exposure(arguments, exposure)
    with pytest.raises(contract.S2EvaluationContractError):
        contract._validate_checkpoint(**arguments)
