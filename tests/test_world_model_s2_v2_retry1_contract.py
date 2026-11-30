"""Keep the retry's optimization fix separate from the frozen training recipe."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import validate_world_model_s2_v2_retry1_train_contract as contract


ROOT = Path(__file__).resolve().parents[1]


def retry_recipe():
    config = json.loads((ROOT / "config/world_model_s2_120b_training_v2_184n.json").read_text())
    config.update(schema_version=contract.SCHEMA, training_id=contract.TRAINING_ID,
                  retry=deepcopy(contract.RETRY_IDENTITY))
    config["trainer"]["path"] = "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py"
    return config


def test_retry_retains_original_exposure_and_hyperparameters():
    contract.validate_recipe(retry_recipe())


@pytest.mark.parametrize("fault", ["old_trainer", "resume_failed_optimizer", "old_identity", "extra_epoch", "different_parent_policy"])
def test_retry_rejects_old_entrypoint_or_changed_recipe(fault):
    config = retry_recipe()
    if fault == "old_trainer":
        config["trainer"]["path"] = "scripts/train_sft_s2_v2_dp_tp_ep.py"
    elif fault == "resume_failed_optimizer":
        config["retry"]["failed_run_optimizer_state_reused"] = True
    elif fault == "old_identity":
        config["training_id"] = "world_model_s2_120b_training_v2_184n"
    elif fault == "extra_epoch":
        config["run_settings"]["num_train_epochs"] = 2
    else:
        config["initialization"]["restore_parent_optimizer"] = True
    with pytest.raises(SystemExit):
        contract.validate_recipe(config)


def test_retry_source_closure_requires_optimization_helper(tmp_path):
    entries = []
    for name in sorted(contract.CORE_SOURCE_PATHS - {"scripts/s2_retry1_optimization.py"}):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic-source\n")
        entries.append({"path": name, "sha256": contract.sha256_file(path)})
    with pytest.raises(SystemExit, match="omit core files"):
        contract.validate_source_pins(tmp_path, entries)
