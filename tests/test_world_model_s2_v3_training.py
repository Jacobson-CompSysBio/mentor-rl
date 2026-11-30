"""Protect v3 corpus binding, training topology and the inherited repaired loop."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from runtime.world_model import s2_training_v3
from scripts import validate_world_model_s2_v3_train_contract as contract


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config/world_model_s2_120b_training_v3_184n.json"


def recipe():
    return json.loads(CONFIG.read_text())


def test_training_keeps_dp184_and_includes_final_alarm_snapshot():
    config = recipe()
    contract.validate_recipe(config)
    contract.validate_training_handoff(ROOT, config)
    assert config["run_settings"]["num_nodes"] == 184
    assert config["resource_plan"]["nodes"] == 216
    assert config["run_settings"]["diagnostic_snapshot_steps"][-1] == 1371


@pytest.mark.parametrize("field,value", [
    (("run_settings", "num_nodes"), 216),
    (("run_settings", "data_parallel_size"), 216),
    (("run_settings", "max_optimizer_updates"), 1679),
    (("run_settings", "diagnostic_snapshot_steps"), [200, 400, 600, 800, 1000, 1200]),
    (("validation_alarm", "enabled"), False),
    (("validation_alarm", "nodes"), 16),
    (("validation_alarm", "warnings_stop_training"), True),
    (("initialization", "restore_parent_optimizer"), True),
])
def test_rejects_training_or_alarm_drift(field, value):
    config = recipe()
    config[field[0]][field[1]] = value
    with pytest.raises(SystemExit):
        contract.validate_recipe(config)


def test_v3_helper_rejects_the_previous_corpus():
    manifest = s2_training_v3.load_corpus_manifest(ROOT / contract.CORPUS_ROOT / "manifest.json")
    assert manifest["budget"]["train"] == 252160
    with pytest.raises(ValueError, match="manifest hash differs"):
        s2_training_v3.load_corpus_manifest(
            ROOT / "data/world_model_v4/corpora/s2_production_v2_nl_8k/manifest.json")


def test_alarm_panel_identity_matches_v3_and_rejects_old_tokenizer():
    config = recipe()
    manifest = s2_training_v3.load_corpus_manifest(ROOT / contract.CORPUS_ROOT / "manifest.json")
    assert contract.validate_alarm(ROOT, config, manifest).name == "s2_v3_validation_alarm"
    changed = deepcopy(config)
    changed["method"]["tokenizer_artifacts_sha256"] = "0" * 64
    with pytest.raises(SystemExit, match="does not match"):
        contract.validate_alarm(ROOT, changed, manifest)


def test_exact_training_token_maximum_is_backed_by_family_receipts():
    manifest = s2_training_v3.load_corpus_manifest(ROOT / contract.CORPUS_ROOT / "manifest.json")
    maxima = []
    for pin in manifest["family_candidates"].values():
        raw = (ROOT / pin["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == pin["sha256"]
        family = json.loads(raw)
        maxima.extend(case["training_tokens"]["max"] for case in family["cases"].values())
    assert max(maxima) == 7355
    # The unchanged S0/S1 replay is shorter than the v3 S2 maximum.
    baseline = json.loads((ROOT / "data/world_model_v4/corpora/s2_production_v1_8k/manifest.json").read_text())
    assert max(stage["max_tokens"] for stage in baseline["replay"]) < 7355


def test_v3_trainer_only_changes_corpus_binding_and_declared_sizes():
    """A new corpus must retain the repaired optimizer, GPU preflight and resume loop.

    The one other declared change opens the W&B run in shared mode, so the
    validation alarm can log into it; each of its pieces must be present.
    """
    original = (ROOT / "scripts/train_sft_s2_v2_nl_retry1_dp_tp_ep.py").read_text()
    updated = (ROOT / "scripts/train_sft_s2_v3_dp_tp_ep.py").read_text()
    shared_mode = {
        '    # The validation alarm logs its generation metrics into this same run from a\n'
        '    # separate process. W&B shared mode lets both write; training is the primary,\n'
        "    # so it alone uploads config and files and sets the run's final state.\n"
        '    shared = os.environ.get("S2_WANDB_SHARED_RUN", "0") == "1"\n': "",
        '"mode": "shared" if shared else mode,': '"mode": mode,',
        '            "wandb_shared_with_validation_alarm": shared,\n': "",
        '    if shared:\n'
        '        init_kwargs["settings"] = wandb.Settings(x_primary=True, x_label="training")\n': "",
    }
    for added, before in shared_mode.items():
        assert updated.count(added) == 1
        updated = updated.replace(added, before)
    normalized = updated.replace("s2_training_v3", "s2_training_v2_nl")
    normalized = normalized.replace("default=1371", "default=1679")
    normalized = normalized.replace("expected = 252160", "expected = 308920")
    normalized = normalized.replace("expected_maximum = 7355", "expected_maximum = 8131")
    normalized = normalized.replace("mentor-rl-s2-update-gpu-preflight-v3",
                                    "mentor-rl-s2-update-gpu-preflight-v2-nl-retry1")
    assert ast.dump(ast.parse(normalized)) == ast.dump(ast.parse(original))


def test_exposure_snapshot_and_loss_helpers_are_unchanged():
    before = ast.parse((ROOT / "runtime/world_model/s2_training_v2_nl.py").read_text())
    after = ast.parse((ROOT / "runtime/world_model/s2_training_v3.py").read_text())
    functions = lambda module: {n.name: ast.dump(n) for n in module.body
        if isinstance(n, ast.FunctionDef) and n.name != "load_corpus_manifest"}
    assert functions(before) == functions(after)
