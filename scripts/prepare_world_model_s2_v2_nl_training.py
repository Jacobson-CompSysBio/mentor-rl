#!/usr/bin/env python3
"""Seal the English-corpus training recipe for the user's Slurm submission.

This CPU-only handoff leaves the immutable corpus and earlier runs untouched.
It neither submits jobs nor builds the token cache; the prepare Slurm job does
the latter after validating this sealed configuration.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from scripts import validate_world_model_s2_v2_nl_train_contract as contract

CONFIG_PATH = "config/world_model_s2_120b_training_v2_nl_184n.json"
HANDOFF_PATH = "diagnostics/s2_v2_nl_training_preparation/training_handoff.json"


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
    _, config = contract.checked_reference(REPO_ROOT, contract.PREVIOUS_CONFIG,
                                           "previous GPU-repaired recipe")
    receipt = {
        "schema_version": "mentor-rl-s2-v2-nl-training-handoff-v1",
        "launch_recipe_requested": True,
        "user_request": contract.NL_USER_REQUEST,
        "submission_mode": "user_managed_slurm",
        "agent_submission_authorized": False,
        "agent_jobs_submitted": False,
        "previous_training_config": dict(contract.PREVIOUS_CONFIG),
        "corpus_manifest": reference(contract.CORPUS_ROOT + "/manifest.json"),
        "release_verification": reference("diagnostics/s2_v2_natural_language_build/fresh_rebuild.json"),
        "post_publication_audit": reference("diagnostics/s2_v2_natural_language_build/post_publication_audit.json"),
        "preservation": reference(contract.CORPUS_ROOT + "/preservation.json"),
        "original_corpus_manifest_modified": False,
        "gpu_preflight_pending": True,
        "optimization_evidence_scope": "Inherited unchanged retry1 clipping helper and eight-GPU probe; full NL model preflight remains mandatory in the training job.",
        "note": "CPU input readiness for a user-managed launch. No training, evaluation, throughput, or promotion result is claimed.",
    }
    config.update(schema_version=contract.SCHEMA, training_id=contract.TRAINING_ID,
                  status="implemented_pending_gpu_preflight", submission_ready=True)
    config["optimization_lineage"] = config.pop("retry")
    config["corpus"].update(root=contract.CORPUS_ROOT,
                            manifest_sha256=contract.CORPUS_SHA256,
                            train_sha256=contract.SPLITS["train"][1])
    config["trainer"]["path"] = "scripts/train_sft_s2_v2_nl_dp_tp_ep.py"
    config["method"]["output_root"] = "data/world_model_v4/checkpoints/s2_v2_nl_184n/" + contract.METHOD_ID
    config["hyperparameter_rationale"] = (
        "The English overlay preserves all 308,920 training rows and their order. "
        "Retain the validated 184-node recipe, global batch 184, learning rate 1e-4, "
        "LoRA r32, one epoch, 1,679 optimizer updates, 50 warmup steps, and 16 padding rows. "
        "Use the unchanged retry1 CPU clipping coefficient and mandatory scratch-optimizer "
        "GPU preflight. Token cache, checkpoints, and evaluation output use new NL identities.")
    write_new_or_identical(REPO_ROOT / HANDOFF_PATH, receipt)
    config["training_handoff"] = reference(HANDOFF_PATH)
    paths = set(contract.CORE_SOURCE_PATHS)
    paths.update(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "runtime").rglob("*.py"))
    config["implementation_files"] = [reference(path) for path in sorted(paths)]
    contract.validate_recipe(config)
    contract.validate_training_handoff(REPO_ROOT, config)
    write_new_or_identical(REPO_ROOT / CONFIG_PATH, config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate the sealed recipe without writing")
    args = parser.parse_args()
    if not args.check:
        prepare()
    values = contract.validate_contract(REPO_ROOT, Path(CONFIG_PATH))
    print(json.dumps({"valid": True, "training_id": values["S0_CONFIG_ID"],
        "run_config_sha256": values["S0_RUN_CONFIG_SHA256"],
        "corpus_manifest_sha256": values["S0_CORPUS_MANIFEST_SHA256"],
        "train_rows": int(values["S0_TRAIN_ROWS"]),
        "optimizer_updates": int(values["TRAIN_TOTAL_STEPS"]),
        "jobs_submitted": False}, indent=2))


if __name__ == "__main__":
    main()
