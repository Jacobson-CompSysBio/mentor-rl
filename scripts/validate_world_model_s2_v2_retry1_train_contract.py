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

from runtime.world_model_training import derive_optimizer_step_schedule  # noqa: E402
from scripts.validate_world_model_v2_s0_train_contract import (  # noqa: E402
    read_json, require_object, require_sha256, sha256_file, stable_sha256,
    validate_base_model, verify_file,
)
from scripts.validate_world_model_s1_eval_contract import (  # noqa: E402
    _model_metadata_identity, _validate_checkpoint, _validate_tokenizer,
)

SCHEMA = "mentor-rl-world-model-s2-120b-training-v2-retry1"
TRAINING_ID = "world_model_s2_120b_training_v2_retry1_184n"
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
CORPUS_ROOT = "data/world_model_v4/corpora/s2_production_v2_8k"
CORPUS_SHA256 = "f2d3036c39d916dec9ff2438e2307df28550d5c5b87d3ffa1d2ef830617a869f"
SPLITS = {
    "train": (308920, "0129a93621f29893232e331fc18e120472cc3f1ec9c804a60a2cd1563a7fd817"),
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
    "scripts/prepare_world_model_s2_v2_retry1_training.py",
    "scripts/validate_world_model_s2_v2_retry1_train_contract.py",
    "scripts/validate_world_model_v2_s0_train_contract.py",
    "scripts/validate_world_model_s1_eval_contract.py",
    "scripts/world_model_s1_eval_common.py",
    "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py", "scripts/train_sft_dp_tp_ep.py",
    "scripts/s2_retry1_optimization.py",
    "scripts/world_model_dp_tp_ep.py", "scripts/tp_ep_autograd.py",
    "scripts/submit_world_model_s2_v2_retry1.sh", "world_model_s2_v2_retry1.slurm",
    "world_model_s2_v2_retry1_check.slurm", "world_model_s2_v2_retry1_prepare.slurm",
    "runtime/world_model_training.py", "runtime/world_model_loss_metrics.py",
    "runtime/world_model/s2_training_v2.py", "runtime/world_model/s2_loss_metrics.py",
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
    if config.get("retry") != RETRY_IDENTITY:
        raise SystemExit("The retry1 run lineage or restart policy changed")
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
        "path": "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py", "fine_tune_configuration": "lora_r32",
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
    if (manifest.get("schema_version") != "mentor-rl-s2-production-corpus-v2"
            or manifest.get("production_id") != "s2_production_v2_8k"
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
    if (manifest.get("build_id") != "e3e841f4957f670b5ee5e097f94666ed2ad305a9b15e08d03b4a7a40956b5a28"
            or manifest.get("max_tokens") != {"train": 8107, "validation": 7216, "test": 8157}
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


def validate_retry_evidence(root: Path, receipt: dict) -> None:
    """Bind the retry to passing CPU checks and the completed eight-rank probe."""
    _, cpu = checked_reference(root, receipt.get("optimization_cpu_validation"), "retry1 CPU validation")
    if (cpu.get("schema_version") != "mentor-rl-s2-v2-retry1-optimization-cpu-validation-v1"
            or cpu.get("valid") is not True or cpu.get("status") != "passed"
            or cpu.get("passed") != 28 or cpu.get("failed") != 0
            or cpu.get("distributed_gpu_validation") != "required_separately"):
        raise SystemExit("The retry1 optimization CPU checks did not pass")
    source_paths = {
        "trainer": "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py",
        "optimization_helper": "scripts/s2_retry1_optimization.py",
        "tests": "tests/test_s2_retry1_optimization.py",
    }
    for name, expected_path in source_paths.items():
        pin = require_object(cpu.get(name), name)
        if set(pin) != {"path", "sha256"} or pin["path"] != expected_path:
            raise SystemExit("A retry1 CPU validation source identity changed")
        verify_file(repo_path(root, pin["path"]), require_sha256(pin["sha256"], name), name)
    _, gpu = checked_reference(root, receipt.get("gpu_probe_verification"), "retry1 GPU verification")
    expected = {
        "schema_version": "mentor-rl-s2-v2-retry1-gpu-probe-verification-v1",
        "status": "passed", "job_id": "5937626", "slurm_state": "COMPLETED",
        "slurm_exit_code": "0:0", "fixed_exit_code": 0,
        "world_size": 8, "tp_size": 8, "dp_size": 1, "rank_count": 8,
        "scratch_optimizer_restoration_checks": 16, "dense_reference_comparisons": 816,
        "total_comparison_records": 832,
        "original_node_failure_reproduced": False,
        "helper_sha256": cpu["optimization_helper"]["sha256"],
        "trainer_sha256": cpu["trainer"]["sha256"],
        "probe_sha256": sha256_file(repo_path(root, "scripts/probe_s2_v2_gradient_retry1.py")),
    }
    if any(gpu.get(name) != value for name, value in expected.items()):
        raise SystemExit("The retry1 GPU verification or tested source identity changed")
    probe_root = "diagnostics/s2_v2_retry1_training_preparation/gpu_probe-5937626"
    expected_references = {
        probe_root + "/launcher_result.json", probe_root + "/fixed/summary.json",
        probe_root + "/baseline/summary.json", probe_root + "/source_sha256.txt",
        "scripts/s2_retry1_optimization.py", "scripts/probe_s2_v2_gradient_retry1.py",
        "scripts/train_sft_s2_v2_retry1_dp_tp_ep.py", "world_model_s2_v2_retry1_probe.slurm",
        *(probe_root + f"/fixed/rank-{rank:05d}.json" for rank in range(8)),
    }
    references = gpu.get("references")
    if not isinstance(references, list) or any(
        not isinstance(pin, dict) or set(pin) != {"path", "sha256"} for pin in references
    ):
        raise SystemExit("The retry1 GPU evidence references changed")
    pins = {pin["path"]: pin for pin in references}
    if set(pins) != expected_references or len(pins) != len(references):
        raise SystemExit("The retry1 GPU evidence closure is incomplete")
    for pin in references:
        verify_file(repo_path(root, pin["path"]), require_sha256(pin["sha256"], "GPU evidence"), "GPU evidence")
    _, launch = checked_reference(root, pins[probe_root + "/launcher_result.json"], "GPU probe launch")
    if launch.get("fixed_exit_code") != 0 or launch.get("fixed_passed") is not True:
        raise SystemExit("The retry1 GPU launch did not succeed")
    _, summary = checked_reference(root, pins[probe_root + "/fixed/summary.json"], "GPU probe summary")
    if (any(summary.get(name) != expected[name] for name in ("status", "tp_size", "dp_size", "helper_sha256", "probe_sha256"))
            or summary.get("mode") != "fixed"):
        raise SystemExit("The retry1 GPU summary disagrees with its verification")
    ranks = summary.get("ranks")
    if (not isinstance(ranks, list) or len(ranks) != 8
            or {rank.get("rank") for rank in ranks} != set(range(8))
            or any(rank.get("status") != "passed" or rank.get("scratch_exact_restore_checks") != 2
                   or rank.get("comparisons") != 104 for rank in ranks)):
        raise SystemExit("Not all eight GPU ranks passed restoration and parity checks")
    for rank in range(8):
        _, result = checked_reference(root, pins[probe_root + f"/fixed/rank-{rank:05d}.json"], "GPU rank result")
        rank_expected = {"status": "passed", "current_phase": "complete", "rank": rank,
                         "world_size": 8, "tp_size": 8, "dp_size": 1, "mode": "fixed",
                         "helper_sha256": expected["helper_sha256"], "probe_sha256": expected["probe_sha256"]}
        if any(result.get(name) != value for name, value in rank_expected.items()):
            raise SystemExit("A retry1 GPU rank result changed")
        comparisons = result.get("comparisons")
        if (not isinstance(comparisons, list) or len(comparisons) != 104
                or any(not isinstance(item, dict) or not isinstance(item.get("name"), str)
                       for item in comparisons)):
            raise SystemExit("A retry1 GPU rank comparison record is incomplete")
        restored = [item for item in comparisons if item["name"].startswith("scratch_exact_restore:")]
        numerical = [item for item in comparisons if not item["name"].startswith("scratch_exact_restore:")]
        if (len(restored) != 2 or len(numerical) != 102
                or any(item.get(name) is not True for item in restored for name in
                       ("parameters_unchanged", "optimizer_state_unchanged", "cpu_rng_unchanged", "gpu_rng_unchanged"))):
            raise SystemExit("A retry1 GPU rank did not restore weights, optimizer, and RNG exactly")


def validate_training_handoff(root: Path, config: dict) -> None:
    """Require completed release checks and the subsequent explicit run request."""
    _, receipt = checked_reference(root, config.get("training_handoff"), "v2 training handoff")
    validate_retry_evidence(root, receipt)
    if (receipt.get("retry") != RETRY_IDENTITY
            or receipt.get("retry_submission_authorized") is not True
            or receipt.get("retry_user_authorization") != RETRY_AUTHORIZATION):
        raise SystemExit("The retry1 handoff authorization or lineage changed")
    _, failure = checked_reference(root, receipt.get("failure_analysis"), "retry1 failure analysis")
    expected_failure = {
        "schema_version": "mentor-rl-s2-v2-retry1-failure-analysis-v1",
        "failed_job_id": RETRY_IDENTITY["failed_training_job_id"],
        "state": "FAILED", "exit_code": "2:0",
        "failed_operation": "clip_grad_norm_ coefficient DTensor reciprocal",
        "error": "HIP error: no kernel image is available for execution on the device",
        "completed_synchronized_optimizer_updates": 0,
        "checkpoint_available": False,
        "underlying_binary_device_or_runtime_cause": "not established by logs",
        "retry_authorization": RETRY_AUTHORIZATION,
    }
    if any(failure.get(name) != value for name, value in expected_failure.items()):
        raise SystemExit("The retry1 failure evidence or authorization changed")
    expected_evidence = {
        "logs/s2_v2_184n-5936188.err", "logs/s2_v2_184n-5936188.out",
        "data/world_model_v4/checkpoints/s2_v2_184n/" + METHOD_ID + "/slurm-5936188/gpu_preflight.json",
    }
    if not isinstance(failure.get("files"), dict) or set(failure["files"]) != expected_evidence:
        raise SystemExit("The retry1 failed-run evidence closure changed")
    for name, identity in failure["files"].items():
        verify_file(repo_path(root, name), require_sha256(identity, "failure evidence"), "failure evidence")
    _, previous = checked_reference(root, RETRY_IDENTITY["previous_training_config"], "previous training config")
    for name in ("model", "corpus", "initialization", "run_settings", "derived_schedule",
                 "checkpoint_selection", "tracking"):
        if config.get(name) != previous.get(name):
            raise SystemExit(f"Retry1 changed the previous training {name}")
    if (receipt.get("schema_version") != "mentor-rl-s2-v2-retry1-training-handoff-v1"
            or receipt.get("corpus_manifest") != {"path": CORPUS_ROOT + "/manifest.json", "sha256": CORPUS_SHA256}
            or receipt.get("submission_authorized") is not True
            or receipt.get("user_authorization") != "alright, queue up a training and eval job when the corpus completes as well."
            or receipt.get("original_corpus_manifest_modified") is not False
            or receipt.get("original_training_ready") is not False
            or receipt.get("human_wording_review_claimed") is not False
            or receipt.get("gpu_preflight_pending") is not True
            or receipt.get("deferred_pair_category") != {"family": "S2.4", "dimension": "complete_vs_bounded", "user_answer": "Defer this category and build v2"}):
        raise SystemExit("The v2 training authorization or release exception changed")
    _, status = checked_reference(root, receipt.get("release_status"), "release checks")
    if any(status.get(name, {}).get("exit_code") != 0 for name in ("assembly", "verify", "assembly_rebuild")):
        raise SystemExit("The v2 corpus is not complete: assembly, verification, and reassembly must pass")
    for name in ("verification",):
        _, result = checked_reference(root, receipt.get(name), name)
        if (result.get("valid") is not True
                or result.get("build_id") != "e3e841f4957f670b5ee5e097f94666ed2ad305a9b15e08d03b4a7a40956b5a28"
                or result.get("training_rows") != SPLITS["train"][0]
                or result.get("stage_counts") != {"S2": 247136, "S1": 46338, "S0": 15446}
                or result.get("held_out_bodies_parsed") is not False
                or result.get("contrastive_pairs") != 640
                or result.get("contrastive_coverage_valid") is not True):
            raise SystemExit(f"The final v2 {name} did not certify this corpus")
    rebuilt = checked_log_result(root, receipt.get("assembly_rebuild"), "combined reassembly")
    if (rebuilt.get("build_id") != "e3e841f4957f670b5ee5e097f94666ed2ad305a9b15e08d03b4a7a40956b5a28"
            or rebuilt.get("data_ready") is not True or rebuilt.get("training_ready") is not False
            or rebuilt.get("max_tokens") != {"train": 8107, "validation": 7216, "test": 8157}
            or rebuilt.get("budget") != {"replay": {"S0": 15446, "S1": 46338}, "retained_cases": 394,
                "s2": {"test": 25216, "train": 247136, "validation": 25216},
                "test": 25216, "train": 308920, "validation": 25216}):
        raise SystemExit("The combined reassembly did not reproduce this corpus")
    _, sources = checked_reference(root, receipt.get("source_rebuilds"), "source rebuilds")
    if (sources.get("valid") is not True or sources.get("family_count") != 13
            or sources.get("all_final_candidate_artifacts_identical") is not True
            or {item.get("family") for item in sources.get("families", [])} != {f"S2.{i}" for i in range(1, 14)}):
        raise SystemExit("All thirteen final source rebuilds must pass")
    for item in sources["families"]:
        if item.get("all_artifacts_identical") is not True or item.get("status", {}).get("exit_code") != 0:
            raise SystemExit("A final source candidate was not reproduced")
        for name in ("candidate", "entrypoint", "log"):
            pin = item[name]
            verify_file(repo_path(root, pin["path"]), pin["sha256"], "source rebuild " + name)
        if item["family"] == "S2.2":
            base = item.get("base_source_rebuild", {})
            if base.get("status", {}).get("exit_code") != 0:
                raise SystemExit("The S2.2 base source rebuild did not pass")
            for name in ("candidate", "log"):
                pin = base[name]
                verify_file(repo_path(root, pin["path"]), pin["sha256"], "S2.2 source rebuild " + name)
    _, baseline = checked_reference(root, config.get("baseline_recipe"), "S1 baseline recipe")
    if baseline.get("schema_version") != "mentor-rl-world-model-s1-120b-training-v10":
        raise SystemExit("The S1 baseline recipe changed")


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
            or method.get("output_root") != "data/world_model_v4/checkpoints/s2_v2_retry1_184n/" + METHOD_ID):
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
        "S0_CONFIG_ID": TRAINING_ID, "S0_RUN_SCOPE": "production", "S0_DATASET_ID": "s2_production_v2_8k",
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
