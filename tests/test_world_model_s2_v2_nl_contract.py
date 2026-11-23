"""Keep the user's NL launch bound to the audited corpus and repaired recipe."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from scripts import validate_world_model_s2_v2_nl_train_contract as contract


ROOT = Path(__file__).resolve().parents[1]


def nl_recipe():
    config = json.loads((ROOT / contract.PREVIOUS_CONFIG["path"]).read_text())
    config.update(schema_version=contract.SCHEMA, training_id=contract.TRAINING_ID)
    config["optimization_lineage"] = config.pop("retry")
    config["corpus"].update(root=contract.CORPUS_ROOT, manifest_sha256=contract.CORPUS_SHA256,
                            train_sha256=contract.SPLITS["train"][1])
    config["trainer"]["path"] = "scripts/train_sft_s2_v2_nl_dp_tp_ep.py"
    config["method"]["output_root"] = "data/world_model_v4/checkpoints/s2_v2_nl_184n/" + contract.METHOD_ID
    return config


def test_old_and_nl_recipe_identities_cannot_be_interchanged():
    config = nl_recipe()
    contract.validate_recipe(config)
    with pytest.raises(SystemExit, match="identity changed"):
        contract.previous_contract.validate_recipe(config)
    old = json.loads((ROOT / contract.PREVIOUS_CONFIG["path"]).read_text())
    with pytest.raises(SystemExit, match="identity changed"):
        contract.validate_recipe(old)


@pytest.mark.parametrize("fault", ["learning_rate", "extra_epoch", "old_trainer", "resume_optimizer", "skip_gpu_preflight", "different_gpu_count"])
def test_recipe_rejects_changes_to_the_validated_training_plan(fault):
    config = nl_recipe()
    if fault == "learning_rate":
        config["run_settings"]["learning_rate"] *= 2
    elif fault == "extra_epoch":
        config["run_settings"]["num_train_epochs"] = 2
    elif fault == "old_trainer":
        config["trainer"]["path"] = "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py"
    elif fault == "resume_optimizer":
        config["initialization"]["restore_parent_optimizer"] = True
    elif fault == "skip_gpu_preflight":
        config["resource_plan"]["gpu_preflight_required"] = False
    else:
        config["resource_plan"]["nodes"] = 32
    with pytest.raises(SystemExit):
        contract.validate_recipe(config)


@pytest.mark.parametrize("fault", ["old_root", "old_manifest", "truncation"])
def test_wrong_corpus_is_rejected_before_accessing_its_files(tmp_path, monkeypatch, fault):
    config = nl_recipe()
    if fault == "old_root":
        config["corpus"]["root"] = contract.previous_contract.CORPUS_ROOT
    elif fault == "old_manifest":
        config["corpus"]["manifest_sha256"] = contract.previous_contract.CORPUS_SHA256
    else:
        config["corpus"]["truncation_allowed"] = True
    monkeypatch.setattr(contract, "verify_file", lambda *args: pytest.fail("Opened rejected corpus"))
    with pytest.raises(SystemExit, match="corpus identity or mixture changed"):
        contract.validate_corpus(tmp_path, config)


def test_source_closure_requires_and_authenticates_clipping_helper(tmp_path):
    entries = []
    for name in sorted(contract.CORE_SOURCE_PATHS):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("synthetic pinned implementation\n")
        entries.append({"path": name, "sha256": contract.sha256_file(path)})
    helper = "scripts/s2_retry1_optimization.py"
    with pytest.raises(SystemExit, match="omit core files"):
        contract.validate_source_pins(tmp_path, [entry for entry in entries if entry["path"] != helper])
    assert contract.validate_source_pins(tmp_path, entries)
    (tmp_path / helper).write_text("changed implementation\n")
    with pytest.raises(SystemExit):
        contract.validate_source_pins(tmp_path, entries)


@pytest.fixture
def handoff(tmp_path, monkeypatch):
    """Use pinned actual NL evidence; stub only the already-tested prior handoff."""
    config = nl_recipe()
    previous = tmp_path / contract.PREVIOUS_CONFIG["path"]
    previous.parent.mkdir(parents=True)
    previous.write_bytes((ROOT / contract.PREVIOUS_CONFIG["path"]).read_bytes())
    base = "diagnostics/s2_v2_natural_language_build/"
    release_name = base + "fresh_rebuild.json"
    release = json.loads((ROOT / release_name).read_bytes())
    names = {release_name, release["fresh_rebuild"]["log"]["path"], release["unit_tests"]["log"]["path"],
             release["independent_audit"]["path"], release["preservation"]["path"]}
    for name in names:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((ROOT / name).read_bytes())
    delegated = []
    monkeypatch.setattr(contract.previous_contract, "validate_training_handoff",
                        lambda root, recipe: delegated.append((root, deepcopy(recipe))))

    def pin(name):
        return {"path": name, "sha256": contract.sha256_file(tmp_path / name)}

    receipt = {
        "schema_version": "mentor-rl-s2-v2-nl-training-handoff-v1",
        "launch_recipe_requested": True, "user_request": contract.NL_USER_REQUEST,
        "submission_mode": "user_managed_slurm", "agent_submission_authorized": False,
        "agent_jobs_submitted": False, "original_corpus_manifest_modified": False,
        "gpu_preflight_pending": True, "previous_training_config": contract.PREVIOUS_CONFIG,
        "corpus_manifest": {"path": contract.CORPUS_ROOT + "/manifest.json", "sha256": contract.CORPUS_SHA256},
        "release_verification": pin(release_name), "post_publication_audit": release["independent_audit"],
        "preservation": release["preservation"],
    }
    handoff_name = "diagnostics/s2_v2_nl_training_preparation/training_handoff.json"

    def save():
        target = tmp_path / handoff_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(receipt))
        config["training_handoff"] = pin(handoff_name)

    def mutate_reference(key, mutate):
        name = receipt[key]["path"]
        value = json.loads((tmp_path / name).read_bytes())
        mutate(value)
        (tmp_path / name).write_text(json.dumps(value))
        receipt[key] = pin(name)

    save()
    return tmp_path, config, receipt, save, mutate_reference, delegated


def test_complete_handoff_delegates_existing_gpu_repair_and_release_evidence(handoff):
    root, config, receipt, save, mutate, delegated = handoff
    contract.validate_training_handoff(root, config)
    assert len(delegated) == 1
    assert delegated[0][0] == root
    assert delegated[0][1]["retry"] == config["optimization_lineage"]


@pytest.mark.parametrize("field,value", [
    ("launch_recipe_requested", False), ("submission_mode", "agent_submission"),
    ("agent_submission_authorized", True), ("agent_jobs_submitted", True),
    ("user_request", "old retry authorization"), ("gpu_preflight_pending", False),
])
def test_handoff_requires_current_manual_launch_scope(handoff, field, value):
    root, config, receipt, save, mutate, delegated = handoff
    receipt[field] = value
    save()
    with pytest.raises(SystemExit, match="launch request, scope, or corpus binding changed"):
        contract.validate_training_handoff(root, config)
    assert not delegated


@pytest.mark.parametrize("field", ["model", "initialization", "run_settings", "checkpoint_selection"])
def test_handoff_rejects_drift_from_the_repaired_recipe(handoff, field):
    root, config, receipt, save, mutate, delegated = handoff
    config[field] = dict(config[field], unexpected_change=True)
    with pytest.raises(SystemExit, match="NL launch changed the validated"):
        contract.validate_training_handoff(root, config)


@pytest.mark.parametrize("fault", ["incomplete", "different_build", "not_identical", "rows_not_retokenized", "tests_failed"])
def test_handoff_rejects_resealed_failed_release_checks(handoff, fault):
    root, config, receipt, save, mutate, delegated = handoff
    def change(release):
        if fault == "incomplete":
            release["fresh_rebuild"]["exit_code"] = 1
        elif fault == "different_build":
            release["build_id"] = "0" * 64
        elif fault == "not_identical":
            release["fresh_rebuild"]["all_published_files_byte_identical"] = False
        elif fault == "rows_not_retokenized":
            release["fresh_rebuild"]["all_training_rows_rerendered_and_retokenized"] = False
        else:
            release["unit_tests"]["exit_code"] = 1
    mutate("release_verification", change)
    save()
    with pytest.raises(SystemExit, match="complete fresh rebuild and unit checks"):
        contract.validate_training_handoff(root, config)


def test_handoff_rejects_a_resealed_unsupported_protected_row_claim(handoff):
    root, config, receipt, save, mutate, delegated = handoff
    mutate("post_publication_audit", lambda value: value.update(protected_and_replay_raw_bytes_unchanged=False))
    mutate("release_verification", lambda value: value.update(independent_audit=receipt["post_publication_audit"]))
    save()
    with pytest.raises(SystemExit, match="actual-row audit failed preservation"):
        contract.validate_training_handoff(root, config)


def test_handoff_rejects_resealed_divergent_preservation_hashes(handoff):
    root, config, receipt, save, mutate, delegated = handoff
    def change(preservation):
        preservation["raw_row_digest_sequences"]["protected"]["output"] = "0" * 64
    mutate("preservation", change)
    mutate("release_verification", lambda value: value.update(preservation=receipt["preservation"]))
    save()
    with pytest.raises(SystemExit, match="Protected/replay rows differ"):
        contract.validate_training_handoff(root, config)
