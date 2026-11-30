#!/usr/bin/env python3
"""Seal the additive S2 v2 training handoff only after all corpus checks pass.

This CPU-only command never submits jobs or changes the published corpus.
The immutable corpus records readiness at publication time; the separate
handoff records the subsequent user request and successful release checks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
from scripts import validate_world_model_s2_v2_retry1_train_contract as contract

CONFIG_PATH = "config/world_model_s2_120b_training_v2_retry1_184n.json"
HANDOFF_PATH = "diagnostics/s2_v2_retry1_training_preparation/training_handoff.json"
HYPERPARAMETER_RATIONALE = (
    "Preserve the previous S2 run's 184-node topology, global batch 184, S1 learning rate 1e-4, "
    "LoRA settings, and one complete pass. The expanded v2 corpus requires 1679 optimizer "
    "updates and 50 warmup steps, with 16 replica-padding rows. Assess validation and frozen "
    "exact evaluations before promotion; no extra epochs or learning-rate scaling are introduced.")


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
    status = contract.read_json(REPO_ROOT / "diagnostics/s2_v2_pairs_build/release_status.json", "release status")
    if any(status.get(name, {}).get("exit_code") != 0 for name in ("assembly", "verify", "assembly_rebuild")):
        raise SystemExit("Wait for successful assembly, verification, and fresh combined reassembly")
    receipt = {
        "schema_version": "mentor-rl-s2-v2-retry1-training-handoff-v1",
        "retry": contract.RETRY_IDENTITY,
        "retry_submission_authorized": True,
        "retry_user_authorization": contract.RETRY_AUTHORIZATION,
        "failure_analysis": reference("diagnostics/s2_v2_retry1_training_preparation/failure_analysis.json"),
        "optimization_cpu_validation": reference("diagnostics/s2_v2_retry1_training_preparation/optimization_cpu_validation.json"),
        "gpu_probe_verification": reference("diagnostics/s2_v2_retry1_training_preparation/gpu_probe_verification.json"),
        "corpus_manifest": reference(contract.CORPUS_ROOT + "/manifest.json"),
        "submission_authorized": True,
        "user_authorization": "alright, queue up a training and eval job when the corpus completes as well.",
        "original_corpus_manifest_modified": False,
        "original_training_ready": False,
        "human_wording_review_claimed": False,
        "gpu_preflight_pending": True,
        "deferred_pair_category": {"family": "S2.4", "dimension": "complete_vs_bounded", "user_answer": "Defer this category and build v2"},
        "release_status": reference("diagnostics/s2_v2_pairs_build/release_status.json"),
        "verification": reference("diagnostics/s2_v2_pairs_build/verify.log"),
        "assembly_rebuild": reference("diagnostics/s2_v2_pairs_build/assembly_rebuild.log"),
        "source_rebuilds": reference("diagnostics/s2_v2_pairs_build/source_rebuild_verification.json"),
        "note": "This certifies CPU input readiness for the explicitly requested run. GPU preflight and throughput calibration remain required in the training job; no promotion or gate pass is claimed.",
    }
    handoff_path = REPO_ROOT / HANDOFF_PATH
    contract.validate_retry_evidence(REPO_ROOT, receipt)
    write_new_or_identical(handoff_path, receipt)
    config = contract.read_json(REPO_ROOT / "config/world_model_s2_120b_training_v1_184n.json", "v1 training baseline")
    config.update(schema_version=contract.SCHEMA, training_id=contract.TRAINING_ID,
                  status="implemented_pending_gpu_preflight", submission_ready=True)
    config["retry"] = dict(contract.RETRY_IDENTITY)
    config["corpus"].update(root=contract.CORPUS_ROOT, manifest_sha256=contract.CORPUS_SHA256,
                            train_rows=308920, train_sha256=contract.SPLITS["train"][1])
    config.pop("bank_acceptance")
    config.pop("corpus_verification")
    config["training_handoff"] = reference(HANDOFF_PATH)
    config["trainer"]["path"] = "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py"
    config["run_settings"] = dict(contract.RUN_SETTINGS)
    config["derived_schedule"] = {"optimizer_updates": 1679, "warmup_steps": 50,
        "replica_padding_rows": 16, "sampler_seed": 900913, "physical_row_exposures": 308936}
    config["hyperparameter_rationale"] = HYPERPARAMETER_RATIONALE
    config["method"]["output_root"] = "data/world_model_v4/checkpoints/s2_v2_retry1_184n/" + contract.METHOD_ID
    config["resource_plan"]["duration_estimate"] = {
        "basis": "Inherited batch resource limits and unchanged 184-node topology; v2 has more rows and requires fresh in-job throughput calibration.",
        "baseline_partition_analysis": config["resource_plan"]["duration_estimate"],
        "optimizer_updates": 1679, "guaranteed_to_fit_single_allocation": False,
    }
    config["resource_plan"]["cpu_prerequisites"] = {
        "partition": "batch", "account": "SYB114",
        "check": {"nodes": 1, "tasks": 1, "cpus": 1, "walltime": "00:15:00"},
        "prepare": {"nodes": 1, "tasks": 1, "cpus": 8, "walltime": "02:00:00"},
        "reason": "The extended partition was at the user's QOSMaxJobsPerUserLimit when this run was prepared; batch avoids that observed prerequisite delay.",
        "walltime_basis": "One-node batch permits up to two hours. Prior eight-worker preparation logs s2_prepare-5838030.err and s2_prepare-5856262.err show training tokenization in 13m18s and 13m14s, plus validation in 1m32s and 1m31s; v2 has 22.5 percent more training rows.",
    }
    paths = set(contract.CORE_SOURCE_PATHS)
    paths.update(p.relative_to(REPO_ROOT).as_posix() for p in (REPO_ROOT / "runtime").rglob("*.py"))
    config["implementation_files"] = [reference(path) for path in sorted(paths)]
    contract.validate_recipe(config)
    contract.validate_training_handoff(REPO_ROOT, config)
    write_new_or_identical(REPO_ROOT / CONFIG_PATH, config)
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="validate existing sealed config without writing")
    args = parser.parse_args()
    if not args.check:
        prepare()
    values = contract.validate_contract(REPO_ROOT, Path(CONFIG_PATH))
    print(json.dumps({"valid": True, "training_id": values["S0_CONFIG_ID"],
        "run_config_sha256": values["S0_RUN_CONFIG_SHA256"], "train_rows": int(values["S0_TRAIN_ROWS"]),
        "optimizer_updates": int(values["TRAIN_TOTAL_STEPS"]), "jobs_submitted": False}, indent=2))


if __name__ == "__main__":
    main()
