#!/usr/bin/env python3
"""Seal the additive NL MoE checkpoint repair without submitting any jobs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from scripts import validate_world_model_s2_v2_nl_retry1_train_contract as contract
from scripts.validate_world_model_s2_eval_contract_v2_nl_retry1 import EVALUATION_IMPLEMENTATION_FILES

CONFIG_PATH = "config/world_model_s2_120b_training_v2_nl_retry1_184n.json"
EVAL_CONFIG_PATH = "config/world_model_s2_120b_test_v2_nl_retry1_512n.json"
HANDOFF_PATH = "diagnostics/s2_v2_nl_retry1_training_preparation/training_handoff.json"


def reference(relative):
    path = contract.repo_path(REPO_ROOT, relative)
    return {"path": relative, "sha256": contract.sha256_file(path)}


def write_new_or_identical(path, payload):
    content = json.dumps(payload, indent=2) + "\n"
    if path.exists() and path.read_text() != content:
        raise SystemExit(f"Refusing to replace an existing sealed handoff: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(content)


def prepare():
    _, config = contract.checked_reference(REPO_ROOT, contract.PREVIOUS_CONFIG, "failed NL recipe")
    receipt = {
        "schema_version": "mentor-rl-s2-v2-nl-retry1-training-handoff-v1",
        "user_request": "alright, can we fix this error then?",
        "submission_mode": "user_managed_slurm",
        "agent_submission_authorized": False,
        "agent_jobs_submitted": False,
        "previous_training_config": dict(contract.PREVIOUS_CONFIG),
        "checkpoint_repair": dict(contract.CHECKPOINT_REPAIR),
        "original_corpus_manifest_modified": False,
        "gpu_preflight_pending": True,
        "gpu_preflight_scope": "Longest trace plus the first three actual seeded, strided per-replica training batches; isolated scratch optimizer, restored parameters and RNG.",
        "note": "The request authorizes repairing code. No Slurm jobs are submitted; full-model distributed GPU validation remains pending until the user launches the versioned recipe.",
    }
    config.update(schema_version=contract.SCHEMA, training_id=contract.TRAINING_ID,
                  status="implemented_pending_gpu_preflight", submission_ready=True,
                  checkpoint_repair=dict(contract.CHECKPOINT_REPAIR), jobs_submitted=[])
    config["trainer"]["path"] = "scripts/train_sft_s2_v2_nl_retry1_dp_tp_ep.py"
    config["method"]["output_root"] = "data/world_model_v4/checkpoints/s2_v2_nl_retry1_184n/" + contract.METHOD_ID
    config["hyperparameter_rationale"] = (
        "Preserve the exact NL corpus, S1 parent, LoRA r32, learning rate 1e-4, "
        "global batch 184, one epoch, 1,679 updates, masks and full exposure schedule. "
        "Replay the original MoE router top-k values and indices across non-reentrant "
        "activation checkpoint recomputation while retaining metadata and mutation checks. "
        "Keep the CPU gradient-clipping repair and validate the longest trace plus diverse "
        "actual per-replica training batches with restored scratch optimizer state. "
        "Use separate retry checkpoint, cache and evaluation identities. GPU validation is pending.")
    write_new_or_identical(REPO_ROOT / HANDOFF_PATH, receipt)
    config["training_handoff"] = reference(HANDOFF_PATH)
    paths = set(contract.CORE_SOURCE_PATHS)
    paths.update(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "runtime").rglob("*.py"))
    config["implementation_files"] = [reference(path) for path in sorted(paths)]
    contract.validate_recipe(config)
    contract.validate_training_handoff(REPO_ROOT, config)
    write_new_or_identical(REPO_ROOT / CONFIG_PATH, config)

    old_eval_path = REPO_ROOT / "config/world_model_s2_120b_test_v2_nl_512n.json"
    evaluation = json.loads(old_eval_path.read_text())
    evaluation.update(schema_version="mentor-rl-world-model-s2-test-v2-nl-retry1",
                      evaluation_id="world_model_s2_120b_test_v2_nl_retry1_512n")
    evaluation["training"].update(config=CONFIG_PATH, config_sha256=contract.sha256_file(REPO_ROOT / CONFIG_PATH),
                                  training_id=contract.TRAINING_ID, checkpoint_root=config["method"]["output_root"])
    evaluation["methods"][0]["output_root"] = "data/world_model_v4/eval_runs/s2_v2_nl_retry1_120b_test/" + contract.METHOD_ID
    evaluation["implementation_files"] = [reference(name) for name in EVALUATION_IMPLEMENTATION_FILES]
    write_new_or_identical(REPO_ROOT / EVAL_CONFIG_PATH, evaluation)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate sealed training inputs without writing")
    args = parser.parse_args()
    if not args.check:
        prepare()
    values = contract.validate_contract(REPO_ROOT, Path(CONFIG_PATH))
    print(json.dumps({"valid": True, "training_id": values["S0_CONFIG_ID"],
        "run_config_sha256": values["S0_RUN_CONFIG_SHA256"],
        "corpus_manifest_sha256": values["S0_CORPUS_MANIFEST_SHA256"],
        "train_rows": int(values["S0_TRAIN_ROWS"]), "optimizer_updates": int(values["TRAIN_TOTAL_STEPS"]),
        "gpu_validation": "pending_user_managed_launch", "jobs_submitted": False}, indent=2))


if __name__ == "__main__":
    main()
