#!/usr/bin/env python3
"""Validate the pinned 184-node S2 run without loading GPU libraries.

The launcher sources the default shell output. Full base-model hashing remains
an explicit staging check, using the unchanged S0/S1 artifact validator.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import validate_world_model_s2_v2_retry1_train_contract as previous_contract

from runtime.world_model_training import derive_optimizer_step_schedule  # noqa: E402
from scripts.validate_world_model_v2_s0_train_contract import (  # noqa: E402
    read_json, require_object, require_sha256, sha256_file, stable_sha256,
    validate_base_model, verify_file,
)
from scripts.validate_world_model_s1_eval_contract import (  # noqa: E402
    _model_metadata_identity, _validate_checkpoint, _validate_tokenizer,
)

SCHEMA = "mentor-rl-world-model-s2-120b-training-v2-nl"
TRAINING_ID = "world_model_s2_120b_training_v2_nl_184n"
METHOD_ID = "oss120b-plain-base-tokenizer-lora-r32"
RETRY_AUTHORIZATION = "alright, let's make this fix and then re-submit the job. is it on batch or extended?"
RETRY_IDENTITY = {
    "attempt": 1,
    "previous_training_config": {
        "path": "config/world_model_s2_120b_training_v2_184n.json",
        "sha256": "b13a747471f313f1de1a801f0504003adb31a60b22b3a9256378da614294efa0",
    },
    "failed_training_job_id": "5936188",
    "previous_dependent_evaluation_job_id": "5936191",
    "restart_from": "completed_s1_parent_with_fresh_optimizer",
    "failed_run_optimizer_state_reused": False,
}
CORPUS_ROOT = "data/world_model_v4/corpora/s2_production_v2_nl_8k"
CORPUS_SHA256 = "fbebc10e0a1032306e0692734820e0cdc60aac14ed6aeb070d1ecd02d384fe86"
SPLITS = {
    "train": (308920, "c9c60ababa3f63b95dc83aeb31e41cdb22c4258b414dcaebc81c3868c3276adb"),
    "validation": (25216, "355fb0245a6d8d5d8447ebfe1237086780d57542754fff0c15e6943c36272f29"),
}
RUN_SETTINGS = {
    "num_nodes": 184, "gpus_per_node": 8, "tp_size": 8, "ep_size": 8,
    "data_parallel_size": 184, "num_train_epochs": 1,
    "per_device_train_batch_size": 1, "gradient_accumulation_steps": 1,
    "global_batch_size": 184, "learning_rate": 0.0001,
    "lr_scheduler_type": "cosine", "warmup_ratio": 0.03,
    "weight_decay": 0, "max_grad_norm": 1, "max_length": 8192,
    "logging_steps": 10, "eval_strategy": "steps", "eval_on_start": True,
    "per_device_eval_batch_size": 1, "save_strategy": "steps",
    "save_steps": 200, "save_total_limit": 3, "seed": 900913,
    "preserve_dataset_order": False, "autograd_multithreading": True,
    "local_files_only": True, "strict_tested_stack": True, "bf16": True,
    "diagnostic_snapshot_steps": [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1679],
    "max_optimizer_updates": 1679, "eval_steps": 200, "eval_on_epoch_end": True,
}
CORE_SOURCE_PATHS = {
    "scripts/validate_world_model_s2_v2_retry1_train_contract.py",
    "scripts/prepare_world_model_s2_v2_nl_training.py",
    "scripts/validate_world_model_s2_v2_nl_train_contract.py",
    "scripts/validate_world_model_v2_s0_train_contract.py",
    "scripts/validate_world_model_s1_eval_contract.py",
    "scripts/world_model_s1_eval_common.py",
    "scripts/train_sft_s2_v2_nl_dp_tp_ep.py", "scripts/train_sft_dp_tp_ep.py",
    "scripts/s2_retry1_optimization.py",
    "scripts/world_model_dp_tp_ep.py", "scripts/tp_ep_autograd.py",
    "scripts/submit_world_model_s2_v2_nl.sh", "world_model_s2_v2_nl.slurm",
    "world_model_s2_v2_nl_check.slurm", "world_model_s2_v2_nl_prepare.slurm",
    "runtime/world_model_training.py", "runtime/world_model_loss_metrics.py",
    "runtime/world_model/s2_training_v2_nl.py", "runtime/world_model/s2_loss_metrics.py",
    "runtime/world_model/contract.yaml",
}


def repo_path(root: Path, value: str) -> Path:
    """Resolve a required repository path and reject traversal or symlinks."""
    if not isinstance(value, str) or not value or Path(value).is_absolute():
        raise SystemExit("A pinned path must be repository-relative")
    path = root / value
    try:
        canonical = path.resolve().relative_to(root).as_posix()
    except ValueError as error:
        raise SystemExit(f"A pinned path escapes the repository: {value}") from error
    if canonical.startswith("data/world_model_v4/eval/"):
        raise SystemExit("Training handoff must not read the protected evaluator tree")
    if path.is_symlink() or canonical != value:
        raise SystemExit(f"A pinned path is not canonical: {value}")
    return path


def checked_reference(root: Path, reference: object, name: str) -> tuple[Path, dict]:
    """Verify one exact file pin and read its JSON object."""
    pin = require_object(reference, name)
    if set(pin) != {"path", "sha256"}:
        raise SystemExit(f"The {name} pin fields changed")
    path = repo_path(root, pin["path"])
    verify_file(path, require_sha256(pin["sha256"], name), name)
    return path, read_json(path, name)


def checked_log_result(root: Path, reference: object, name: str) -> dict:
    """Read the final JSON result after a pinned builder's progress lines."""
    pin = require_object(reference, name)
    if set(pin) != {"path", "sha256"}:
        raise SystemExit(f"The {name} pin fields changed")
    path = repo_path(root, pin["path"])
    verify_file(path, require_sha256(pin["sha256"], name), name)
    content = path.read_text()
    start = 0 if content.startswith("{\n") else content.rfind("\n{\n") + 1
    return require_object(json.loads(content[start:]), name)


def validate_recipe(config: dict) -> None:
    """Reject accidental recipe, allocation, objective, or resume changes."""
    if (config.get("schema_version") != SCHEMA or config.get("training_id") != TRAINING_ID
            or config.get("run_scope") != "production" or config.get("submission_ready") is not True):
        raise SystemExit("The S2 training identity changed")
    if config.get("optimization_lineage") != RETRY_IDENTITY:
        raise SystemExit("The inherited optimization repair or restart policy changed")
    if stable_sha256(config.get("run_settings")) != stable_sha256(RUN_SETTINGS):
        raise SystemExit("The S2 training schedule changed")
    schedule = derive_optimizer_step_schedule(
        SPLITS["train"][0], num_train_epochs=1, replica_count=184,
        per_device_train_batch_size=1, gradient_accumulation_steps=1,
    )
    expected = {"optimizer_updates": 1679, "warmup_steps": 50,
                "replica_padding_rows": 16, "sampler_seed": 900913,
                "physical_row_exposures": 308936}
    if config.get("derived_schedule") != expected or schedule["total_steps"] != 1679:
        raise SystemExit("The S2 derived exposure schedule changed")
    resource = require_object(config.get("resource_plan"), "resource plan")
    required = {"nodes": 184, "gpus_per_node": 8, "tensor_parallel_size": 8,
                "expert_parallel_size": 8, "data_parallel_replicas": 184,
                "per_replica_microbatch": 1, "gradient_accumulation_steps": 1,
                "precision": "bf16", "requested_partition": "batch",
                "requested_walltime": "10:00:00", "gpu_preflight_required": True,
                "throughput_calibration_updates": 100}
    if any(stable_sha256(resource.get(k)) != stable_sha256(v) for k, v in required.items()):
        raise SystemExit("The S2 allocation or GPU preflight changed")
    trainer = require_object(config.get("trainer"), "trainer")
    expected_trainer = {
        "path": "scripts/train_sft_s2_v2_nl_dp_tp_ep.py", "fine_tune_configuration": "lora_r32",
        "lora_rank": 32, "lora_alpha": 64, "lora_dropout": 0,
        "lora_targets": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "optimizer": "AdamW", "adam_beta1": 0.9, "adam_beta2": 0.999,
        "adam_epsilon": 1e-08, "weight_decay": 0, "max_grad_norm": 1,
        "uniform_assistant_token_loss_weight": 1, "segment_loss_telemetry": True,
        "activation_checkpointing": True, "checkpointing_use_reentrant": False,
        "loss_contract": "multiplex_sft_v3", "completion_loss_weight": 1,
    }
    if any(stable_sha256(trainer.get(k)) != stable_sha256(v) for k, v in expected_trainer.items()):
        raise SystemExit("The S2 trainer objective changed")
    initialization = require_object(config.get("initialization"), "initialization")
    if (initialization.get("parent") != "s1_checkpoint"
            or initialization.get("continue_existing_adapter") is not True
            or initialization.get("restore_parent_optimizer") is not False
            or initialization.get("restore_parent_scheduler") is not False
            or type(initialization.get("start_step")) is not int
            or initialization["start_step"] != 0):
        raise SystemExit("S2 must initialize S1 adapter weights with a fresh optimizer")
    selection = require_object(config.get("checkpoint_selection"), "checkpoint selection")
    if selection.get("test_panel_access_during_training") is not False:
        raise SystemExit("The S2 test panel cannot be used during training")
    if config.get("tracking") != {"mode": "online", "entity": "jail-ai", "project": "mentor-sft"}:
        raise SystemExit("The S2 tracking destination changed")


def validate_source_pins(root: Path, entries: object) -> str:
    """Verify the sealed training implementation and return its aggregate hash."""
    if not isinstance(entries, list) or not entries:
        raise SystemExit("The S2 implementation file pins are absent")
    names = []
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
            raise SystemExit("An S2 implementation pin is invalid")
        names.append(entry["path"])
        verify_file(repo_path(root, entry["path"]), require_sha256(entry["sha256"], "source"), "training source")
    if names != sorted(set(names)) or not CORE_SOURCE_PATHS.issubset(names):
        raise SystemExit("The S2 implementation pins omit core files or repeat paths")
    return stable_sha256(entries)


def refresh_code_pins(root: Path, config_path: Path) -> None:
    """Seal the final code bytes after all parallel implementation edits finish."""
    config = read_json(config_path, "run config")
    validate_recipe(config)
    paths = set(CORE_SOURCE_PATHS)
    paths.update(p.relative_to(root).as_posix() for p in (root / "runtime").rglob("*.py"))
    config["implementation_files"] = [
        {"path": name, "sha256": sha256_file(repo_path(root, name))}
        for name in sorted(paths)
    ]
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def validate_corpus(root: Path, config: dict) -> tuple[Path, dict]:
    """Verify the frozen train/validation bytes and their prior independent audit."""
    corpus = require_object(config.get("corpus"), "corpus")
    if (corpus.get("root") != CORPUS_ROOT or corpus.get("manifest_sha256") != CORPUS_SHA256
            or corpus.get("truncation_allowed") is not False
            or corpus.get("training_mix") != {"S2": 0.8, "S1": 0.15, "S0": 0.05}):
        raise SystemExit("The frozen S2 corpus identity or mixture changed")
    corpus_root = repo_path(root, CORPUS_ROOT)
    manifest_path = corpus_root / "manifest.json"
    verify_file(manifest_path, CORPUS_SHA256, "S2 corpus manifest")
    manifest = read_json(manifest_path, "S2 corpus manifest")
    if (manifest.get("schema_version") != "mentor-rl-s2-production-corpus-v2-nl"
            or manifest.get("production_id") != "s2_production_v2_nl_8k"
            or manifest.get("data_ready") is not True
            or manifest.get("whole_trace_source_and_supervision_checked") is not True
            or manifest.get("truncation_applied") is not False
            or manifest.get("max_length") != 8192
            or manifest.get("panel_id") != corpus.get("test_panel_id")):
        raise SystemExit("The S2 corpus contract changed")
    for split, (rows, expected_hash) in SPLITS.items():
        filename = split + ".jsonl"
        if (corpus.get(split + "_file") != filename or corpus.get(split + "_rows") != rows
                or corpus.get(split + "_sha256") != expected_hash
                or manifest.get("files", {}).get(filename, {}).get("sha256") != expected_hash
                or manifest["files"][filename].get("row_count") != rows):
            raise SystemExit(f"The S2 {split} declaration changed")
        verify_file(corpus_root / filename, expected_hash, f"S2 {split}")
    if (manifest.get("build_id") != "f201b40c7deffec3b63262afc789c09727571433b279bd15fb36dc5a078ad8f3"
            or manifest.get("max_tokens") != {"train": 8131, "validation": 7216, "test": 8157}
            or manifest.get("training_ready") is not False
            or manifest.get("submission_authorized") is not False
            or manifest.get("budget", {}).get("train") != SPLITS["train"][0]
            or manifest.get("budget", {}).get("s2", {}).get("train") != 247136
            or manifest.get("budget", {}).get("replay") != {"S1": 46338, "S0": 15446}):
        raise SystemExit("The immutable v2 release metadata changed")
    for filename, pin in manifest["sidecars"].items():
        verify_file(repo_path(root, CORPUS_ROOT + "/" + filename),
                    require_sha256(pin["sha256"], "sidecar"), "v2 release sidecar")
    return corpus_root, manifest


PREVIOUS_CONFIG = {
    "path": "config/world_model_s2_120b_training_v2_retry1_184n.json",
    "sha256": "a92e9b66b022a32a833ed0fac5304d2f61f2d1c8c846ef1da1db5a9316e2b2ea",
}
NL_USER_REQUEST = "great, provide the recipe for me to launch the training/eval jobs with slurm now."
NL_BUILD_ID = "f201b40c7deffec3b63262afc789c09727571433b279bd15fb36dc5a078ad8f3"


def validate_training_handoff(root: Path, config: dict) -> None:
    """Bind the user-managed launch to the NL release and unchanged GPU repair."""
    _, receipt = checked_reference(root, config.get("training_handoff"), "NL training handoff")
    expected = {
        "schema_version": "mentor-rl-s2-v2-nl-training-handoff-v1",
        "launch_recipe_requested": True, "user_request": NL_USER_REQUEST,
        "submission_mode": "user_managed_slurm", "agent_submission_authorized": False,
        "agent_jobs_submitted": False, "original_corpus_manifest_modified": False,
        "gpu_preflight_pending": True, "previous_training_config": PREVIOUS_CONFIG,
        "corpus_manifest": {"path": CORPUS_ROOT + "/manifest.json", "sha256": CORPUS_SHA256},
    }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise SystemExit("The NL launch request, scope, or corpus binding changed")
    _, previous = checked_reference(root, PREVIOUS_CONFIG, "previous GPU-repaired recipe")
    previous_contract.validate_recipe(previous)
    previous_contract.validate_training_handoff(root, previous)
    for key in ("model", "initialization", "run_settings", "derived_schedule",
                "checkpoint_selection", "tracking", "baseline_recipe"):
        if config.get(key) != previous.get(key):
            raise SystemExit(f"The NL launch changed the validated {key}")
    _, release = checked_reference(root, receipt.get("release_verification"), "NL release verification")
    rebuild = require_object(release.get("fresh_rebuild"), "NL fresh rebuild")
    if (release.get("valid") is not True or release.get("build_id") != NL_BUILD_ID
            or release.get("manifest") != expected["corpus_manifest"]
            or rebuild.get("exit_code") != 0
            or rebuild.get("all_training_rows_rerendered_and_retokenized") is not True
            or rebuild.get("all_published_files_byte_identical") is not True
            or rebuild.get("compared_files_including_manifest") != 15
            or release.get("unit_tests", {}).get("passed") != 90
            or release.get("unit_tests", {}).get("exit_code") != 0):
        raise SystemExit("The NL corpus lacks its complete fresh rebuild and unit checks")
    rebuilt = checked_log_result(root, rebuild.get("log"), "NL fresh rebuild log")
    if (rebuilt != rebuild.get("result") or rebuilt.get("valid") is not True
            or rebuilt.get("check") is not True or rebuilt.get("build_id") != NL_BUILD_ID
            or rebuilt.get("training_rows") != 308920 or rebuilt.get("max_tokens", {}).get("train") != 8131):
        raise SystemExit("The NL fresh rebuild log does not reproduce this release")
    test_log = release["unit_tests"]["log"]
    verify_file(repo_path(root, test_log["path"]), test_log["sha256"], "NL unit-test log")
    _, audit = checked_reference(root, receipt.get("post_publication_audit"), "NL independent audit")
    if (receipt["post_publication_audit"] != release.get("independent_audit")
            or audit.get("valid") is not True or audit.get("manifest", {}).get("build_id") != NL_BUILD_ID
            or audit.get("rows") != 308920 or audit.get("contrastive_pairs") != 640
            or audit.get("disposition_counts") != {"editable": 151904, "protected": 95232, "replay": 61784}
            or audit.get("max_tokens") != 8131
            or any(audit.get(key) is not True for key in (
                "row_ids_and_order_unchanged", "nonthinking_and_historical_thinking_unchanged",
                "protected_and_replay_raw_bytes_unchanged", "source_fact_payloads_and_list_order_unchanged"))):
        raise SystemExit("The NL actual-row audit failed preservation or coverage")
    _, preservation = checked_reference(root, receipt.get("preservation"), "NL preservation")
    if (receipt["preservation"] != release.get("preservation")
            or preservation.get("rows") != 308920 or preservation.get("changed_thinking_turns") != 279857
            or preservation.get("stage_counts") != {"S2": 247136, "S1": 46338, "S0": 15446}
            or preservation.get("truncation_applied") is not False
            or preservation.get("all_output_rows_tokenized") is not True
            or preservation.get("current_turn_loss_masks_checked") is not True):
        raise SystemExit("The NL preservation and supervision receipt changed")
    for name in ("protected", "replay"):
        digest = preservation["raw_row_digest_sequences"][name]
        if digest["source"] != digest["output"]:
            raise SystemExit("Protected/replay rows differ from the original release")


def validate_parent(root: Path, config: dict, tokenizer: tuple) -> Path:
    """Bind the actual complete S1 adapter to the passing structured gate."""
    init = config["initialization"]
    checkpoint = repo_path(root, init["checkpoint_path"])
    _, verification = checked_reference(root, init.get("parent_gate"), "parent verification")
    if (verification.get("checkpoint_path") != init["checkpoint_path"]
            or verification.get("gate_passed") is not True):
        raise SystemExit("The selected S1 parent has no passing gate")
    _, gate = checked_reference(root, verification.get("gate_receipt"), "S1 gate")
    parent_config_path = checkpoint / "run_contract/run_config.json"
    parent_config = read_json(parent_config_path, "S1 parent run config")
    if parent_config.get("schema_version") != "mentor-rl-world-model-s1-120b-training-v10":
        raise SystemExit("The S2 parent must be completed S1 v10")
    if parent_config.get("model") != config.get("model"):
        raise SystemExit("The S2 base model differs from the completed S1 parent")
    parent_corpus = parent_config["corpus"]
    parent_adapter = read_json(checkpoint / "tp_adapter_manifest.json", "S1 parent adapter")
    parent_identity = parent_adapter["identity"]
    run_id, checkpoint_identity = _validate_checkpoint(
        checkpoint_path=checkpoint, checkpoint_root=checkpoint.parent,
        method_id=METHOD_ID, model_identity_sha256=config["model"]["model_identity_sha256"],
        training_config_sha256=sha256_file(parent_config_path),
        corpus_manifest_sha256=parent_corpus["manifest_sha256"],
        train_sha256=parent_corpus["train_sha256"],
        tokenizer_arm_manifest_sha256=tokenizer[4], tokenizer_manifest_sha256=tokenizer[2],
        tokenizer_artifacts_sha256=tokenizer[3], validation_sha256=parent_corpus["validation_sha256"],
        validation_answer_key_sha256=parent_identity["validation_answer_key_sha256"],
    )
    if (run_id != init.get("run_id") or checkpoint_identity != init.get("checkpoint_identity_sha256")
            or checkpoint_identity != gate.get("checkpoint_identity_sha256")
            or gate.get("train_run_id") != run_id or gate.get("gate", {}).get("passed") is not True
            or gate["gate"].get("profile") != "structured_95_v1"
            or parent_adapter.get("lora") != {"r": 32, "alpha": 64, "dropout": 0.0}):
        raise SystemExit("The S1 gate and selected adapter do not match")
    verify_file(checkpoint / "adapter_model.safetensors", init["adapter_sha256"], "S1 adapter")
    for path, pin in gate.get("artifacts", {}).items():
        verify_file(repo_path(root, path), pin["sha256"], "S1 gate report")
    return checkpoint


def validate_contract(root: Path, config_path: Path) -> dict[str, str]:
    """Validate every CPU-side input and export the trainer/launcher interface."""
    root = root.resolve()
    config_path = config_path if config_path.is_absolute() else root / config_path
    config_path = repo_path(root, config_path.resolve().relative_to(root).as_posix())
    config = read_json(config_path, "S2 run config")
    validate_recipe(config)
    code_hash = validate_source_pins(root, config.get("implementation_files"))
    corpus_root, _ = validate_corpus(root, config)
    validate_training_handoff(root, config)
    method = require_object(config.get("method"), "method")
    if (method.get("method_id") != METHOD_ID or method.get("tokenizer_method") != "plain_base_tokenizer"
            or method.get("token_adapter_manifest") is not None
            or method.get("output_root") != "data/world_model_v4/checkpoints/s2_v2_nl_184n/" + METHOD_ID):
        raise SystemExit("The S2 method identity changed")
    tokenizer = _validate_tokenizer(repo_root=root, method=method, training_method=method)
    model = config["model"]
    model_path = (root / model["path"]).resolve()
    if (model_path != (root.parent / "models/gpt-oss-120b-bf16").resolve()
            or model.get("model_id") != "gpt-oss-120b-bf16"
            or _model_metadata_identity(model_path) != model.get("model_identity_sha256")
            or model.get("base_model_artifact_schema") != "mentor-rl-base-model-artifact-v2"
            or model.get("weight_shard_count") != 36):
        raise SystemExit("The S2 base model identity changed")
    parent = validate_parent(root, config, tokenizer)
    settings = config["run_settings"]
    values = {
        "S0_RUN_CONFIG": str(config_path), "S0_RUN_CONFIG_SHA256": sha256_file(config_path),
        "S0_CONFIG_ID": TRAINING_ID, "S0_RUN_SCOPE": "production", "S0_DATASET_ID": "s2_production_v2_nl_8k",
        "S0_METHOD_ID": METHOD_ID, "S0_TRAIN_MODE": "lora", "S0_TOKENIZER_METHOD": "plain_base_tokenizer",
        "S0_TOKENIZER_ARM_ROOT": str(repo_path(root, method["arm_root"])),
        "S0_TOKENIZER_ARM_MANIFEST_SHA256": tokenizer[4], "TOKENIZER_PATH": str(tokenizer[0]),
        "TOKENIZER_MANIFEST": str(tokenizer[1]), "S0_TOKENIZER_MANIFEST_SHA256": tokenizer[2],
        "S0_TOKENIZER_ARTIFACTS_SHA256": tokenizer[3], "MODEL_ID": model["model_id"],
        "MODEL_PATH": str(model_path), "MODEL_IDENTITY_SHA256": model["model_identity_sha256"],
        "BASE_MODEL_ARTIFACT_SCHEMA": model["base_model_artifact_schema"],
        "BASE_MODEL_ARTIFACT_SHA256": require_sha256(model.get("base_model_artifact_sha256"), "full base model"),
        "BASE_MODEL_WEIGHT_SHARD_COUNT": "36", "S0_CORPUS_ROOT": str(corpus_root),
        "S0_CORPUS_MANIFEST_SHA256": CORPUS_SHA256,
        "S2_CORPUS_MANIFEST_PATH": str(corpus_root / "manifest.json"),
        "S0_TRAIN_PATH": str(corpus_root / "train.jsonl"), "S0_TRAIN_SHA256": SPLITS["train"][1],
        "S0_TRAIN_ROWS": "308920", "S0_VALIDATION_PATH": str(corpus_root / "validation.jsonl"),
        "S0_VALIDATION_SHA256": SPLITS["validation"][1], "S0_VALIDATION_ROWS": "25216",
        "S0_VALIDATION_ANSWER_KEY_PATH": str(corpus_root / "validation.jsonl"),
        "S0_VALIDATION_ANSWER_KEY_SHA256": SPLITS["validation"][1],
        "S0_EVALUATOR_MANIFEST": str(corpus_root / "manifest.json"),
        "S0_EVALUATOR_MANIFEST_SHA256": CORPUS_SHA256,
        "TRAINER_PATH": str(root / config["trainer"]["path"]),
        "OUTPUT_ROOT": str(repo_path(root, method["output_root"])),
        "WORLD_SIZE_EXPECTED": "1472", "RANKS_PER_NODE": "8", "TRAIN_UPDATES_PER_EPOCH": "1679",
        "TRAIN_TOTAL_STEPS": "1679", "LOSS_CONTRACT": "multiplex_sft_v3",
        "LORA_R": "32", "LORA_ALPHA": "64", "LORA_DROPOUT": "0",
        "INIT_ADAPTER_DIR": str(parent), "INIT_ADAPTER_SHA256": config["initialization"]["adapter_sha256"],
        "INIT_ADAPTER_RUN_ID": config["initialization"]["run_id"],
        "S0_TRAINING_CODE_SHA256": code_hash, "SEGMENT_LOSS_TELEMETRY": "1",
        "DIAGNOSTIC_SNAPSHOT_STEPS": ",".join(map(str, settings["diagnostic_snapshot_steps"])),
        "GPU_PREFLIGHT": "1", "THROUGHPUT_CALIBRATION_UPDATES": "100",
        "S0_TRACKING_MODE": "online", "S0_WANDB_ENTITY": "jail-ai", "WANDB_PROJECT": "mentor-sft",
        "REQUESTED_PARTITION": "batch", "REQUESTED_WALLTIME": "10:00:00",
    }
    setting_env = {
        "NUM_NODES": "num_nodes", "GPUS_PER_NODE": "gpus_per_node", "TP_SIZE": "tp_size", "EP_SIZE": "ep_size",
        "DATA_PARALLEL_SIZE": "data_parallel_size", "TRAIN_NUM_EPOCHS": "num_train_epochs",
        "TRAIN_BATCH_SIZE": "per_device_train_batch_size", "GRAD_ACCUM_STEPS": "gradient_accumulation_steps",
        "GLOBAL_BATCH_SIZE": "global_batch_size", "LEARNING_RATE": "learning_rate", "LR_SCHEDULER_TYPE": "lr_scheduler_type",
        "WARMUP_RATIO": "warmup_ratio", "WEIGHT_DECAY": "weight_decay", "MAX_GRAD_NORM": "max_grad_norm",
        "MAX_LENGTH": "max_length", "LOGGING_STEPS": "logging_steps", "EVAL_STRATEGY": "eval_strategy",
        "EVAL_ON_START": "eval_on_start", "EVAL_STEPS": "eval_steps", "EVAL_BATCH_SIZE": "per_device_eval_batch_size",
        "SAVE_STRATEGY": "save_strategy", "SAVE_STEPS": "save_steps", "SAVE_TOTAL_LIMIT": "save_total_limit", "SEED": "seed",
        "PRESERVE_DATASET_ORDER": "preserve_dataset_order", "LOCAL_FILES_ONLY": "local_files_only", "BF16": "bf16",
        "AUTOGRAD_MULTITHREADING": "autograd_multithreading", "STRICT_TESTED_STACK": "strict_tested_stack",
    }
    for name, field in setting_env.items():
        value = settings[field]
        values[name] = str(int(value) if type(value) is bool else value)
    return values


def main() -> int:
    """Print shell assignments, JSON, refresh pins, or hash one staged model."""
    if len(sys.argv) > 1 and sys.argv[1] == "--validate-base-model":
        if len(sys.argv) != 6:
            raise SystemExit("--validate-base-model needs MODEL SHA256 SHARD_COUNT RECEIPT")
        validate_base_model(Path(sys.argv[2]), sys.argv[3], int(sys.argv[4]), Path(sys.argv[5]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_root", type=Path)
    parser.add_argument("run_config", type=Path)
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--refresh-code-pins", action="store_true")
    args = parser.parse_args()
    root = args.repo_root.resolve()
    config_path = args.run_config if args.run_config.is_absolute() else root / args.run_config
    if args.refresh_code_pins:
        refresh_code_pins(root, config_path)
        return 0
    try:
        values = validate_contract(root, config_path)
    except (KeyError, TypeError, ValueError, OSError) as error:
        raise SystemExit(f"Invalid S2 training contract: {error}") from error
    if args.json:
        print(json.dumps(values, indent=2, sort_keys=True))
    else:
        for name, value in values.items():
            print(f"{name}={shlex.quote(value)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
