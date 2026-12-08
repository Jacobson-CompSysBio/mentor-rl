#!/usr/bin/env python3
"""Evaluate the completed v4 checkpoint with the established 95% S2 gate.

--prepare-only checks public configs, training/corpus metadata and tokenizer files;
it never opens evaluator files or a pending checkpoint. Full runtime validation
retains the v1 evaluator and complete-exposure checks with v4 training identity.
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
from pathlib import Path
import re
import shlex
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.validate_world_model_s2_eval_contract import (
    CHECKPOINT_FORMAT, EVALUATION_CONTRACT, EXPOSURE_SCHEMA_VERSION,
    LOSS_CONTRACT, RUNTIME_CONTRACT_SHA256,
    TRAINING_WIRE_FILES, S2EvaluationContractError,
    _internal_manifest_identity, _model_metadata_identity, _model_path,
    _read_json, _require_int, _require_sha256, _require_string,
    _resolve_repo_path, _selected_method, _validate_panel, _validate_tokenizer,
    sha256_file, stable_sha256,
)

TEST_SCHEMA_VERSION = "mentor-rl-world-model-s2-test-v4"
S2_GATE_PROFILE = "structured_95_v1"
MINIMUM_STRUCTURED_ACCURACY = 0.95
TRAINING_SCHEMA_VERSION = "mentor-rl-world-model-s2-120b-training-v4"
CORPUS_SCHEMA_VERSION = "mentor-rl-s2-production-v4"
PRODUCTION_ID = "s2_production_v4_8k"
FROZEN_CONFIG_PATH = "config/world_model_s2_120b_test_v1_512n.json"
FROZEN_CONFIG_SHA256 = "8d1149503ff9b708eb1d00b0ab92b9dfb12dd3277551e0d14b06cd4205785356"
EVALUATION_IMPLEMENTATION_FILES = (
    "runtime/world_model_training.py",
    "runtime/world_model/contract.py",
    "runtime/world_model/contract.yaml",
    "runtime/world_model/sources.py",
    "runtime/world_model/s2_3_tokens.py",
    "runtime/world_model/s2_production_adapter.py",
    "scripts/build_world_model_s2_eval_bundle.py",
    "scripts/build_world_model_s2_generation_bundle.py",
    "scripts/evaluate_world_model_s2.py",
    "scripts/merge_world_model_s2_generation_shards.py",
    "scripts/run_world_model_s2_exact_generation.py",
    "scripts/run_world_model_s1_exact_generation.py",
    "scripts/run_world_model_v2_s0_exact_generation.py",
    "scripts/validate_world_model_s2_eval_contract.py",
    "scripts/validate_world_model_s2_eval_contract_v4.py",
    "scripts/validate_world_model_v2_s0_train_contract.py",
    "scripts/world_model_s1_eval_common.py",
    "world_model_s2_v4_eval.slurm",
)



def _validate_gate(gate: object) -> None:
    """Require the explicit user-requested S2 structured-accuracy threshold."""
    if gate != {
        "profile": S2_GATE_PROFILE,
        "minimum_structured_accuracy": MINIMUM_STRUCTURED_ACCURACY,
        "require_complete_coverage": True,
        "require_network_used_false": True,
    }:
        raise S2EvaluationContractError("the 95% S2 scoring gate changed")


def validate_completed_metrics(metrics: Mapping[str, Any], expected_rows: int) -> tuple[float, bool]:
    """Validate a complete scored result, including a legitimate failed gate.

    A below-threshold result remains a valid, published evaluation. The launch
    script propagates that false gate as a nonzero job status only after the
    complete report and publication receipt have been written.
    """
    gate = metrics.get("gate", {})
    overall = metrics.get("overall", {})
    if not isinstance(gate, Mapping) or not isinstance(overall, Mapping):
        raise S2EvaluationContractError("the S2 completion metrics are invalid")
    rate = overall.get("structured_accuracy_rate")
    correct = overall.get("structured_accuracy_count")
    if (metrics.get("complete_coverage") is not True
            or type(expected_rows) is not int or expected_rows <= 0
            or type(overall.get("row_count")) is not int
            or overall["row_count"] != expected_rows
            or type(correct) is not int or not 0 <= correct <= expected_rows
            or type(rate) not in (float, int) or not math.isfinite(rate)
            or not 0.0 <= rate <= 1.0
            or rate != correct / expected_rows
            or gate.get("profile") != S2_GATE_PROFILE
            or gate.get("mode") != "gate"
            or gate.get("minimum_structured_accuracy") != MINIMUM_STRUCTURED_ACCURACY
            or type(gate.get("passed")) is not bool
            or gate["passed"] != (rate >= MINIMUM_STRUCTURED_ACCURACY)):
        raise S2EvaluationContractError("the S2 95% gate completion contract failed")
    return float(rate), gate["passed"]


def _validate_implementation(repo_root: Path, config: Mapping[str, Any]) -> None:
    """Bind the queued evaluator to the reviewed launcher, generator and scorer."""
    pins = config.get("implementation_files")
    if (not isinstance(pins, list)
            or len(pins) != len(EVALUATION_IMPLEMENTATION_FILES)
            or any(not isinstance(pin, Mapping) or not isinstance(pin.get("path"), str)
                   for pin in pins)
            or {pin.get("path") for pin in pins} != set(EVALUATION_IMPLEMENTATION_FILES)):
        raise S2EvaluationContractError("the S2 evaluation implementation pins changed")
    for pin in pins:
        identity = _require_sha256(pin.get("sha256"), "evaluation implementation")
        path = _resolve_repo_path(repo_root, pin["path"], "evaluation implementation")
        if sha256_file(path) != identity:
            raise S2EvaluationContractError(
                f"the S2 evaluation implementation changed: {pin['path']}"
            )


def _bind_training_job(repo_root: Path, training: Mapping[str, Any],
                       method_id: str, checkpoint_path: Path) -> dict[str, Any]:
    """Resolve the queued job's exact final checkpoint without requiring it yet."""
    if training.get("checkpoint_binding") != "completed_slurm_job_v1":
        raise S2EvaluationContractError("the v4 checkpoint binding changed")
    root = _resolve_repo_path(repo_root, training.get("checkpoint_root"),
                              "checkpoint root", must_exist=False)
    path = checkpoint_path if checkpoint_path.is_absolute() else repo_root / checkpoint_path
    path = path.resolve()
    if path.parent != root or re.fullmatch(r"slurm-[1-9][0-9]*", path.name) is None:
        raise S2EvaluationContractError("the checkpoint is not one v4 training Slurm job")
    if "checkpoint_path" in training or "train_run_id" in training:
        raise S2EvaluationContractError("queued v4 config contains an obsolete fixed checkpoint")
    bound = dict(training)
    bound["checkpoint_path"] = str(path)
    bound["train_run_id"] = f"{method_id}-{path.name}"
    return bound


def _validate_frozen_comparison(repo_root: Path, config: Mapping[str, Any]) -> dict[str, Any]:
    """Keep the historical panel provenance and comparison settings unchanged."""
    if config.get("comparison_baseline") != {
        "config": FROZEN_CONFIG_PATH, "config_sha256": FROZEN_CONFIG_SHA256,
        "purpose": "same_inner_test_panel_comparison",
    }:
        raise S2EvaluationContractError("the frozen comparison config link changed")
    path = _resolve_repo_path(repo_root, FROZEN_CONFIG_PATH, "frozen comparison config")
    if sha256_file(path) != FROZEN_CONFIG_SHA256:
        raise S2EvaluationContractError("the frozen comparison config changed")
    frozen = _read_json(path, "frozen comparison config")
    for key in ("test_panel", "generation", "tracking", "model", "evaluation_contract"):
        if config.get(key) != frozen.get(key):
            raise S2EvaluationContractError(f"the frozen S2 comparison {key} changed")
    # v4 re-renders validation reasoning, so only the held-out test identity is v1's.
    for key in ("test_sha256", "test_rows", "test_panel_id"):
        if config.get("corpus", {}).get(key) != frozen.get("corpus", {}).get(key):
            raise S2EvaluationContractError(f"the v4 held-out identity changed: {key}")
    _validate_gate(config.get("gate"))
    return frozen


def _validate_training_link(
    *,
    repo_root: Path,
    config: Mapping[str, Any],
    training: Mapping[str, Any],
    method: Mapping[str, Any],
    method_id: str,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path, str, str]:
    """Bind evaluation to the exact production training config and checkpoint."""

    path = _resolve_repo_path(repo_root, training.get("config"), "training config")
    config_sha256 = _require_sha256(
        training.get("config_sha256"), "training config identity"
    )
    if sha256_file(path) != config_sha256:
        raise S2EvaluationContractError("the linked S2 training config changed")
    train_config = _read_json(path, "training config")
    train_method = train_config.get("method")
    if (
        train_config.get("schema_version") != TRAINING_SCHEMA_VERSION
        or train_config.get("training_id") != training.get("training_id")
        or train_config.get("run_scope") != "production"
        or train_config.get("submission_ready") is not True
        or not isinstance(train_method, Mapping)
        or train_method.get("method_id") != method_id
    ):
        raise S2EvaluationContractError("the linked S2 training contract changed")
    implementation_files = train_config.get("implementation_files")
    wire_pins: dict[str, str] = {}
    if isinstance(implementation_files, list):
        for relative_path in TRAINING_WIRE_FILES:
            matches = [
                item for item in implementation_files
                if isinstance(item, Mapping) and item.get("path") == relative_path
            ]
            if len(matches) != 1:
                raise S2EvaluationContractError(
                    f"the linked S2 training config lacks one {relative_path} pin"
                )
            wire_pins[relative_path] = _require_sha256(
                matches[0].get("sha256"), f"training wire {relative_path}"
            )
    if set(wire_pins) != set(TRAINING_WIRE_FILES):
        raise S2EvaluationContractError(
            "the linked S2 training config lacks its inference wire pins"
        )
    runtime_contract_sha256 = wire_pins["runtime/world_model/contract.yaml"]
    if runtime_contract_sha256 != RUNTIME_CONTRACT_SHA256:
        raise S2EvaluationContractError(
            "the runtime world-model contract pin changed since S2 training"
        )
    for relative_path, identity in wire_pins.items():
        if sha256_file(repo_root / relative_path) != identity:
            raise S2EvaluationContractError(
                f"the S2 training wire changed: {relative_path}"
            )
    corpus = config.get("corpus")
    train_corpus = train_config.get("corpus")
    if (
        train_config.get("model") != config.get("model")
        or not isinstance(corpus, Mapping)
        or not isinstance(train_corpus, Mapping)
        or any(
            train_corpus.get(name) != corpus.get(name)
            for name in (
                "root",
                "manifest_sha256",
                "train_sha256",
                "train_rows",
                "validation_sha256",
                "validation_rows",
                "test_panel_id",
            )
        )
        or any(
            train_method.get(name) != method.get(name)
            for name in (
                "tokenizer_method",
                "tokenizer_path",
                "tokenizer_manifest",
                "tokenizer_manifest_sha256",
                "tokenizer_artifacts_sha256",
            )
        )
    ):
        raise S2EvaluationContractError(
            "the S2 evaluation and training artifact identities disagree"
        )
    checkpoint_root = _resolve_repo_path(
        repo_root, training.get("checkpoint_root"), "checkpoint root", must_exist=False
    )
    expected_root = _resolve_repo_path(
        repo_root, train_method.get("output_root"), "training output root", must_exist=False
    )
    checkpoint_path = _resolve_repo_path(
        repo_root, training.get("checkpoint_path"), "final checkpoint", must_exist=False
    )
    if checkpoint_root != expected_root or checkpoint_path.parent != checkpoint_root:
        raise S2EvaluationContractError("the linked S2 checkpoint path changed")
    return (
        train_config,
        dict(train_method),
        checkpoint_root,
        checkpoint_path,
        config_sha256,
        runtime_contract_sha256,
    )

def _validate_corpus(
    repo_root: Path,
    corpus: Mapping[str, Any],
) -> tuple[dict[str, Any], str, str, str]:
    """Validate the production corpus identities needed by evaluation."""

    root = _resolve_repo_path(repo_root, corpus.get("root"), "S2 corpus root")
    manifest_path = root / "manifest.json"
    manifest_sha256 = _require_sha256(
        corpus.get("manifest_sha256"), "S2 corpus manifest"
    )
    if sha256_file(manifest_path) != manifest_sha256:
        raise S2EvaluationContractError("the S2 corpus manifest identity changed")
    manifest = _read_json(manifest_path, "S2 corpus manifest")
    declared_files = {
        "train.jsonl": (
            _require_sha256(corpus.get("train_sha256"), "S2 train file"),
            _require_int(corpus.get("train_rows"), "S2 train rows"),
        ),
        "validation.jsonl": (
            _require_sha256(corpus.get("validation_sha256"), "S2 validation file"),
            _require_int(corpus.get("validation_rows"), "S2 validation rows"),
        ),
        "test.jsonl": (
            _require_sha256(corpus.get("test_sha256"), "S2 test file"),
            _require_int(corpus.get("test_rows"), "S2 test rows"),
        ),
    }
    files = manifest.get("files")
    if (
        manifest.get("schema_version") != CORPUS_SCHEMA_VERSION
        or manifest.get("production_id") != PRODUCTION_ID
        # v4's assembly publishes only after every family's gold-budget,
        # final-JSON and leak checks pass; test bytes are checked by hash below.
        or manifest.get("test_bodies_decoded") is not False
        or manifest.get("data_changes", {}).get("validation_and_test_touched") is not False
        or manifest.get("panel_id") != corpus.get("test_panel_id")
        or manifest.get("limits") != {
            "max_final_prompt_tokens": 8191,
            "max_new_tokens": 4096,
            "max_tool_call_tokens": 1024,
            "max_total_tokens": 8192,
            "maximum_tool_calls": 4,
        }
        or not isinstance(files, Mapping)
        or manifest.get("retained_cases") != 394
        or len(manifest.get("case_training_rows", {})) != 394
        or set(manifest.get("case_training_rows", {}).values()) != {512}
        or manifest.get("budget") != {
            "replay": {"S0": 12608, "S1": 37824},
            "s2": {"test": 25216, "train": 201728, "validation": 25144},
            "test": 25216, "train": 252160, "validation": 25144,
        }
        or len(manifest.get("contract_routes", {})) != 13
        or any(
            not isinstance(files.get(name), Mapping)
            or files[name].get("sha256") != identity
            or files[name].get("row_count") != rows
            for name, (identity, rows) in declared_files.items()
        )
    ):
        raise S2EvaluationContractError("the S2 production corpus contract changed")
    return (
        manifest,
        manifest_sha256,
        declared_files["train.jsonl"][0],
        declared_files["validation.jsonl"][0],
    )

def _validate_checkpoint(
    *,
    checkpoint_path: Path,
    configured_checkpoint_path: Path,
    checkpoint_root: Path,
    training: Mapping[str, Any],
    training_config: Mapping[str, Any],
    method_id: str,
    model_identity_sha256: str,
    training_config_sha256: str,
    corpus_manifest_sha256: str,
    train_sha256: str,
    validation_sha256: str,
    tokenizer_arm_manifest_sha256: str,
    tokenizer_manifest_sha256: str,
    tokenizer_artifacts_sha256: str,
) -> tuple[str, str]:
    """Validate the exact complete final S2 checkpoint and exposure receipt."""

    checkpoint_path = checkpoint_path.resolve()
    if checkpoint_path != configured_checkpoint_path or not checkpoint_path.is_dir():
        raise S2EvaluationContractError("CHECKPOINT_PATH is not the pinned final checkpoint")
    try:
        checkpoint_path.relative_to(checkpoint_root)
    except ValueError as error:
        raise S2EvaluationContractError(
            "the checkpoint is outside the linked S2 training output"
        ) from error
    identity_files = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "tp_adapter_manifest.json",
        "run_contract/training_exposure.json",
    )
    required_files = identity_files + ("training_state.json",)
    for name in required_files:
        if not (checkpoint_path / name).is_file():
            raise S2EvaluationContractError(f"the checkpoint lacks {name}")
    adapter = _read_json(checkpoint_path / "tp_adapter_manifest.json", "adapter manifest")
    identity = adapter.get("identity")
    train_run_id = _require_string(training.get("train_run_id"), "S2 train run ID")
    run_settings = training_config.get("run_settings")
    topology = adapter.get("topology")
    if (
        adapter.get("format") != CHECKPOINT_FORMAT
        or adapter.get("consolidated_peft_adapter") != "adapter_model.safetensors"
        or adapter.get("objective", {}).get("loss_contract") != LOSS_CONTRACT
        or not isinstance(identity, Mapping)
        or identity.get("run_id") != train_run_id
        or identity.get("method_id") != method_id
        or identity.get("model_identity_sha256") != model_identity_sha256
        or identity.get("run_config_sha256") != training_config_sha256
        or identity.get("corpus_manifest_sha256") != corpus_manifest_sha256
        or identity.get("train_sha256") != train_sha256
        or identity.get("validation_sha256") != validation_sha256
        or identity.get("validation_answer_key_sha256") != validation_sha256
        or identity.get("tokenizer_arm_manifest_sha256")
        != tokenizer_arm_manifest_sha256
        or identity.get("tokenizer_manifest_sha256") != tokenizer_manifest_sha256
        or identity.get("tokenizer_artifacts_sha256") != tokenizer_artifacts_sha256
        or not isinstance(run_settings, Mapping)
        or not isinstance(topology, Mapping)
        or topology.get("node_count") != run_settings.get("num_nodes")
        or topology.get("world_size")
        != run_settings.get("num_nodes") * run_settings.get("gpus_per_node")
        or topology.get("tp_size") != run_settings.get("tp_size")
        or topology.get("ep_size") != run_settings.get("ep_size")
    ):
        raise S2EvaluationContractError("the selected S2 checkpoint contract changed")
    exposure = _read_json(
        checkpoint_path / "run_contract/training_exposure.json",
        "training exposure receipt",
    )
    _internal_manifest_identity(exposure, "training exposure receipt")
    train_rows = training_config.get("corpus", {}).get("train_rows")
    total_steps = training_config.get("derived_schedule", {}).get("optimizer_updates")
    if (
        exposure.get("schema_version") != EXPOSURE_SCHEMA_VERSION
        or exposure.get("status") != "complete"
        or exposure.get("method_id") != method_id
        or exposure.get("run_id") != train_run_id
        or exposure.get("identity", {}).get("run_config_sha256")
        != training_config_sha256
        or exposure.get("identity", {}).get("corpus_manifest_sha256")
        != corpus_manifest_sha256
        or exposure.get("identity", {}).get("train_sha256") != train_sha256
        or exposure.get("identity", {}).get("tokenizer_arm_manifest_sha256")
        != tokenizer_arm_manifest_sha256
        or exposure.get("identity", {}).get("tokenizer_manifest_sha256")
        != tokenizer_manifest_sha256
        or exposure.get("corpus", {}).get("dataset_id") != PRODUCTION_ID
        or exposure.get("corpus", {}).get("eligible_train_rows") != train_rows
        or exposure.get("exposure_contract", {}).get("satisfied") is not True
        or exposure.get("logical_exposure", {}).get(
            "all_eligible_train_rows_exposed"
        ) is not True
        or exposure.get("logical_exposure", {}).get("record_occurrences")
        != train_rows
        or exposure.get("schedule", {}).get("completed_global_step") != total_steps
        or exposure.get("schedule", {}).get("total_steps") != total_steps
    ):
        raise S2EvaluationContractError(
            "the test requires one completely exposed S2 checkpoint"
        )
    state = _read_json(checkpoint_path / "training_state.json", "training state")
    if (
        state.get("global_step") != total_steps
        or state.get("batches_consumed_in_epoch") != total_steps
        or state.get("epoch") != training_config.get("run_settings", {}).get(
            "num_train_epochs"
        )
    ):
        raise S2EvaluationContractError("the final S2 training state is incomplete")
    artifact = {
        "files": {
            name: {
                "size_bytes": (checkpoint_path / name).stat().st_size,
                "sha256": sha256_file(checkpoint_path / name),
            }
            for name in identity_files
        }
    }
    return train_run_id, stable_sha256(artifact)

def validate_and_export(
    *,
    repo_root: Path,
    config_path: Path,
    method_id: str,
    checkpoint_path: Path,
    prepare_only: bool = False,
) -> dict[str, str]:
    """Validate all S2 evaluation inputs and return shell export values."""

    repo_root = repo_root.resolve()
    config_path = (
        config_path if config_path.is_absolute() else repo_root / config_path
    ).resolve()
    try:
        config_path.relative_to(repo_root)
    except ValueError as error:
        raise S2EvaluationContractError("RUN_CONFIG escapes the repository") from error
    config = _read_json(config_path, "S2 evaluation config")
    if (
        config.get("schema_version") != TEST_SCHEMA_VERSION
        or config.get("evaluation_contract") != EVALUATION_CONTRACT
    ):
        raise S2EvaluationContractError("the S2 evaluation config contract changed")
    _validate_implementation(repo_root, config)
    names = ("training", "model", "corpus", "test_panel", "generation", "gate", "tracking")
    sections = [config.get(name) for name in names]
    if not all(isinstance(section, Mapping) for section in sections):
        raise S2EvaluationContractError("the S2 evaluation config has an invalid section")
    training, model, corpus, panel, generation, gate, tracking = sections
    frozen = _validate_frozen_comparison(repo_root, config)
    training = _bind_training_job(repo_root, training, method_id, checkpoint_path)
    checkpoint_path = Path(training["checkpoint_path"])
    method = _selected_method(config, method_id)
    if (
        method.get("tokenizer_method") != "plain_base_tokenizer"
        or method.get("checkpoint_kind") != "lora"
        or method.get("fine_tune_configuration") != "lora_r32"
    ):
        raise S2EvaluationContractError(
            "the S2 evaluation requires the base-tokenizer LoRA-r32 method"
        )
    (
        training_config,
        training_method,
        checkpoint_root,
        configured_checkpoint_path,
        training_config_sha256,
        runtime_contract_sha256,
    ) = _validate_training_link(
        repo_root=repo_root,
        config=config,
        training=training,
        method=method,
        method_id=method_id,
    )
    model_path = _model_path(repo_root, model.get("path"))
    model_identity_sha256 = _require_sha256(
        model.get("model_identity_sha256"), "model identity"
    )
    if (
        _model_metadata_identity(model_path) != model_identity_sha256
        or model.get("base_model_artifact_schema")
        != "mentor-rl-base-model-artifact-v2"
    ):
        raise S2EvaluationContractError("the S2 base-model identity changed")
    base_model_artifact_sha256 = _require_sha256(
        model.get("base_model_artifact_sha256"), "base-model artifact"
    )
    weight_shard_count = _require_int(
        model.get("weight_shard_count"), "model weight shard count"
    )
    corpus_manifest, corpus_manifest_sha256, train_sha256, validation_sha256 = (
        _validate_corpus(repo_root, corpus)
    )
    (
        tokenizer_path,
        tokenizer_manifest_path,
        tokenizer_manifest_sha256,
        tokenizer_artifacts_sha256,
        tokenizer_arm_manifest_sha256,
    ) = _validate_tokenizer(
        repo_root=repo_root,
        method=method,
        training_method=training_method,
    )

    num_nodes = _require_int(generation.get("num_nodes"), "evaluation node count")
    tasks_per_node = _require_int(generation.get("tasks_per_node"), "tasks per node")
    gpus_per_node = _require_int(generation.get("gpus_per_node"), "GPUs per node")
    batch_size = _require_int(generation.get("batch_size"), "generation batch size")
    max_tool_call_tokens = _require_int(
        generation.get("max_tool_call_tokens"), "maximum tool-call tokens"
    )
    max_final_prompt_tokens = _require_int(
        generation.get("max_final_prompt_tokens"), "maximum final prompt tokens"
    )
    max_new_tokens = _require_int(
        generation.get("max_new_tokens"), "maximum new tokens"
    )
    max_total_tokens = _require_int(
        generation.get("max_total_tokens"), "maximum total tokens"
    )
    maximum_tool_calls = _require_int(
        generation.get("maximum_tool_calls"), "maximum tool calls"
    )
    if (
        num_nodes != 512
        or tasks_per_node != 1
        or gpus_per_node != 8
        or maximum_tool_calls != 4
        or generation.get("do_sample") is not False
        or generation.get("enable_thinking") is not True
        or generation.get("reasoning_effort") != "low"
        or generation.get("history_policy") != "retain_current_turn"
        or generation.get("local_files_only") is not True
        or max_total_tokens <= max_new_tokens
        or max_tool_call_tokens > max_new_tokens
        or max_final_prompt_tokens >= max_total_tokens
    ):
        raise S2EvaluationContractError(
            "the deterministic native S2 generation contract changed"
        )
    _validate_gate(gate)
    if tracking != {
        "entity": "jail-ai",
        "project": "mentor-sft",
        "resume_training_run": True,
        "resume_policy": "must",
        "publish_after_complete_scoring": True,
    }:
        raise S2EvaluationContractError("the sequential S2 W&B contract changed")


    if prepare_only:
        return {
            "status": "prepared",
            "evaluation_config": str(config_path),
            "evaluation_config_sha256": sha256_file(config_path),
            "training_config_sha256": training_config_sha256,
            "training_corpus_manifest_sha256": corpus_manifest_sha256,
            "frozen_panel_corpus_manifest_sha256": frozen["corpus"]["manifest_sha256"],
            "checkpoint_path": str(checkpoint_path),
            "train_run_id": training["train_run_id"],
            "checkpoint_validation": "pending_successful_training",
            "evaluator_validation": "deferred_to_evaluation_job",
            "protected_evaluator_files_opened": "false",
            "gate_profile": S2_GATE_PROFILE,
            "minimum_structured_accuracy": MINIMUM_STRUCTURED_ACCURACY,
        }

    corpus_test_sha256 = _require_sha256(corpus.get("test_sha256"), "S2 test file")
    (
        evaluator_path,
        evaluator_sha256,
        questions_path,
        questions_sha256,
        answers_path,
        answers_sha256,
        row_count,
    ) = _validate_panel(
        repo_root=repo_root,
        panel_config=panel,
        corpus_manifest_sha256=frozen["corpus"]["manifest_sha256"],
        corpus_test_sha256=corpus_test_sha256,
        maximum_tool_calls=maximum_tool_calls,
    )
    if row_count != corpus_manifest.get("files", {}).get("test.jsonl", {}).get("row_count"):
        raise S2EvaluationContractError("the evaluator and corpus test row counts disagree")
    train_run_id, checkpoint_artifact_sha256 = _validate_checkpoint(
        checkpoint_path=checkpoint_path,
        configured_checkpoint_path=configured_checkpoint_path,
        checkpoint_root=checkpoint_root,
        training=training,
        training_config=training_config,
        method_id=method_id,
        model_identity_sha256=model_identity_sha256,
        training_config_sha256=training_config_sha256,
        corpus_manifest_sha256=corpus_manifest_sha256,
        train_sha256=train_sha256,
        validation_sha256=validation_sha256,
        tokenizer_arm_manifest_sha256=tokenizer_arm_manifest_sha256,
        tokenizer_manifest_sha256=tokenizer_manifest_sha256,
        tokenizer_artifacts_sha256=tokenizer_artifacts_sha256,
    )

    return {
        "S2_EVAL_CONFIG": str(config_path),
        "S2_EVAL_CONFIG_SHA256": sha256_file(config_path),
        "S2_EVALUATION_ID": _require_string(config.get("evaluation_id"), "evaluation ID"),
        "S2_EVALUATION_CONTRACT": EVALUATION_CONTRACT,
        "S2_METHOD_ID": method_id,
        "S2_TOKENIZER_METHOD": "plain_base_tokenizer",
        "TOKENIZER_PATH": str(tokenizer_path),
        "TOKENIZER_MANIFEST": str(tokenizer_manifest_path),
        "S2_TOKENIZER_MANIFEST_SHA256": tokenizer_manifest_sha256,
        "S2_TOKENIZER_ARTIFACTS_SHA256": tokenizer_artifacts_sha256,
        "S2_TOKENIZER_ARM_MANIFEST_SHA256": tokenizer_arm_manifest_sha256,
        "MODEL_ID": _require_string(model.get("model_id"), "model ID"),
        "MODEL_PATH": str(model_path),
        "MODEL_IDENTITY_SHA256": model_identity_sha256,
        "BASE_MODEL_ARTIFACT_SHA256": base_model_artifact_sha256,
        "BASE_MODEL_WEIGHT_SHARD_COUNT": str(weight_shard_count),
        "S2_CORPUS_MANIFEST_SHA256": corpus_manifest_sha256,
        "S2_RUNTIME_CONTRACT_SHA256": runtime_contract_sha256,
        "S2_EVALUATOR_MANIFEST": str(evaluator_path),
        "S2_EVALUATOR_MANIFEST_SHA256": evaluator_sha256,
        "S2_TEST_QUESTIONS": str(questions_path),
        "S2_TEST_QUESTIONS_SHA256": questions_sha256,
        "S2_TEST_ANSWER_KEY": str(answers_path),
        "S2_TEST_ANSWER_KEY_SHA256": answers_sha256,
        "S2_TEST_PANEL_ID": _require_sha256(panel.get("test_panel_id"), "S2 test panel ID"),
        "S2_TEST_ROWS": str(row_count),
        "CHECKPOINT_PATH": str(checkpoint_path.resolve()),
        "S2_CHECKPOINT_ARTIFACT_SHA256": checkpoint_artifact_sha256,
        "S2_TRAIN_RUN_ID": train_run_id,
        "S2_EVAL_OUTPUT_ROOT": str(_resolve_repo_path(
            repo_root, method.get("output_root"), "S2 evaluation output root", must_exist=False
        )),
        "S2_EVAL_NUM_NODES": str(num_nodes),
        "S2_EVAL_TASKS_PER_NODE": str(tasks_per_node),
        "S2_EVAL_WORLD_SIZE": str(num_nodes * tasks_per_node),
        "S2_EVAL_GPUS_PER_NODE": str(gpus_per_node),
        "S2_MAX_NEW_TOKENS": str(max_new_tokens),
        "S2_MAX_TOTAL_TOKENS": str(max_total_tokens),
        "S2_MAX_TOOL_CALL_TOKENS": str(max_tool_call_tokens),
        "S2_MAX_FINAL_PROMPT_TOKENS": str(max_final_prompt_tokens),
        "S2_MAXIMUM_TOOL_CALLS": str(maximum_tool_calls),
        "S2_REASONING_EFFORT": "low",
        "S2_HISTORY_POLICY": "retain_current_turn",
        "S2_ENABLE_THINKING": "1",
        "S2_EVAL_SEED": str(_require_int(generation.get("seed"), "seed")),
        "S2_EVAL_BATCH_SIZE": str(batch_size),
        "S2_GATE_PROFILE": S2_GATE_PROFILE,
        "S2_MINIMUM_STRUCTURED_ACCURACY": str(MINIMUM_STRUCTURED_ACCURACY),
        "S2_WANDB_ENTITY": "jail-ai",
        "S2_WANDB_PROJECT": "mentor-sft",
    }

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("config_path", type=Path)
    parser.add_argument("method_id")
    parser.add_argument("checkpoint_path", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    try:
        values = validate_and_export(
            repo_root=args.repo_root, config_path=args.config_path,
            method_id=args.method_id, checkpoint_path=args.checkpoint_path,
            prepare_only=args.prepare_only,
        )
    except S2EvaluationContractError as error:
        raise SystemExit(str(error)) from error
    if args.prepare_only:
        print(json.dumps(values, sort_keys=True, indent=2))
    else:
        for name, value in values.items():
            print(f"{name}={shlex.quote(value)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
