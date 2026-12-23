"""Verify curriculum parents and stream native full models or trainable adapters.

An export is immutable: ``comparison_export.json`` records every other file's
SHA256. Structured validation metrics must already identify that receipt's hash
as their checkpoint identity; this module cannot assign old scores to new weights.
Keep validation reports and the optional gate receipt outside the export folder.

Supported metrics contain split="validation", stage, method_id, train_run_id,
checkpoint_identity_sha256, evaluation_contract, evaluator_manifest_sha256,
overall.row_count, and gate.{checks,passed}. ``report.metrics`` is also accepted.
The legacy evaluators need an export-capable generation path and these explicit
validation identities before their results can qualify a new curriculum parent.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.world_model_s0_comparison import file_sha256

GATE_SCHEMA = "mentor-rl-curriculum-parent-validation-v1"
# A user-approved exception for a complete validation panel that missed its
# gate. It names exactly the failed checks; any other failure still rejects.
GATE_OVERRIDE_SCHEMA = "mentor-rl-curriculum-parent-validation-override-v1"
NON_OVERRIDABLE_CHECKS = frozenset({"complete_coverage", "network_disabled", "promotion_eligible"})
COMPLETION_IDENTITY_FIELDS = (
    "run_id", "matrix_sha256", "cache_key", "code_sha256", "stack",
    "stage", "model", "mode", "lora", "model_identity", "tokenizer_hashes",
    "world_size", "tiny_model", "execution_device", "initialization",
)


def validate_completed_run_summary(export_identity: dict, summary: dict) -> None:
    """Qualify a retained best/final checkpoint from the same completed run.

    This checks metadata before export; the copied summary must additionally be
    covered by the export's file hashes before it can qualify a curriculum parent.
    """
    if summary.get("completed_training") is not True:
        raise ValueError("The supporting training run did not complete")
    for key in COMPLETION_IDENTITY_FIELDS:
        if key not in export_identity or key not in summary or summary[key] != export_identity[key]:
            raise ValueError(f"Completed training run {key} differs from the exported checkpoint")
    step, final_step = export_identity.get("step"), summary.get("step")
    if type(step) is not int or type(final_step) is not int or not 0 < step <= final_step:
        raise ValueError("Completed training run does not contain this checkpoint step")
    checkpoint = f"checkpoint-step-{step:06d}"
    if (summary.get("final_checkpoint") != f"checkpoint-step-{final_step:06d}"
            or checkpoint not in {summary.get("best_tag"), summary.get("final_checkpoint")}):
        raise ValueError("Exported checkpoint is not the completed run's retained best or final checkpoint")


def _local_file(directory: Path, name: str) -> Path:
    if not isinstance(name, str) or Path(name).name != name or name in {"", ".", ".."}:
        raise ValueError(f"Unsafe export filename: {name!r}")
    path = directory / name
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"Missing or linked export file: {name}")
    return path


def _verify_export_files(directory: Path, files: dict) -> None:
    for name, digest in files.items():
        if file_sha256(_local_file(directory, name)) != digest:
            raise ValueError(f"Parent export file changed: {name}")


def _read_export(parent_dir: Path, *, allow_tiny: bool = False,
                 allow_incomplete: bool = False, file_verifier=None) -> tuple[dict, str]:
    parent_dir = Path(parent_dir).resolve()
    if parent_dir.name.endswith(".incomplete"):
        raise ValueError("Parent export is incomplete")
    receipt = _local_file(parent_dir, "comparison_export.json")
    identity = json.loads(receipt.read_text())
    files = identity.get("files")
    if not isinstance(files, dict) or not files or "comparison_export.json" in files:
        raise ValueError("Parent export lacks its complete file-hash manifest")
    observed = {path.name for path in parent_dir.iterdir() if path.name != receipt.name}
    if observed != set(files):
        raise ValueError("Parent export file inventory changed")
    (file_verifier or _verify_export_files)(parent_dir, files)
    completion_fields = ("training_run_completed", "training_run_summary_file", "training_run_summary_sha256")
    completed_run = False
    if any(key in identity for key in completion_fields):
        summary_name = identity.get("training_run_summary_file")
        if (identity.get("training_run_completed") is not True
                or summary_name != "completed_run_summary.json"
                or identity.get("training_run_summary_sha256") != files.get(summary_name)):
            raise ValueError("Parent export lacks valid completed-run evidence")
        summary = json.loads(_local_file(parent_dir, summary_name).read_text())
        validate_completed_run_summary(identity, summary)
        completed_run = True
    if (identity.get("completed_training") is not True and not completed_run and not allow_incomplete
            and not (allow_tiny and identity.get("tiny_model") is True)):
        raise ValueError("Parent training did not complete")
    return identity, file_sha256(receipt)


def _failed_checks(checks) -> set:
    return {name for name, value in checks.items() if value is not True}


def _validation_metrics(report_path: Path, export: dict, receipt_sha256: str,
                        overridden_checks: frozenset = frozenset()) -> dict:
    report = json.loads(Path(report_path).read_text())
    metrics = report.get("metrics", report)
    if not isinstance(metrics, dict):
        raise ValueError("Expected structured validation metrics")
    expected = {
        "split": "validation", "stage": export["stage"],
        "checkpoint_identity_sha256": receipt_sha256,
        "method_id": export["method_id"], "train_run_id": export["run_id"],
    }
    for key, value in expected.items():
        if metrics.get(key) != value:
            raise ValueError(f"Parent validation {key} does not identify this export")
    gate = metrics.get("gate", {})
    checks = gate.get("checks")
    if not isinstance(checks, dict) or not checks:
        raise ValueError("Parent structured validation gate did not pass")
    if overridden_checks:
        if (gate.get("passed") is not False or _failed_checks(checks) != set(overridden_checks)
                or overridden_checks & NON_OVERRIDABLE_CHECKS
                or metrics.get("complete_coverage") is not True):
            raise ValueError("Gate override must name exactly the failed, overridable checks")
    elif gate.get("passed") is not True or _failed_checks(checks):
        raise ValueError("Parent structured validation gate did not pass")
    if metrics["stage"] == "s4":
        # S4 gates structured correctness by family and near-cutoff stratum,
        # rather than the single accuracy check used by earlier stages.
        floors = gate.get("thresholds", {}).get("family_floors", {})
        required = {*floors, "valid_trajectory", "exact_tool_calls", "just_beyond", "family_coverage",
                    "network_used_false", "complete_coverage", "promotion_eligible"}
        if (metrics.get("evaluation_contract") != "held_out_s4_structured_rollout_v1"
                or gate.get("profile") != "s4_tiered_v1" or gate.get("mode") != "gate"
                or not floors or set(floors) != set(metrics.get("families", {}))
                or not required.issubset(checks)
                or metrics.get("complete_coverage") is not True or metrics.get("diagnostic") is not False):
            raise ValueError("Parent gate lacks supported S4 structured-answer correctness checks")
    elif not ({"structured_answer_accuracy", "family_final_answer_accuracy", "final_answer"} & set(checks)):
        raise ValueError("Parent gate lacks a supported structured-answer correctness check")
    overall = metrics.get("overall", {})
    count = overall.get("row_count")
    if type(count) is not int or count <= 0:
        raise ValueError("Parent validation has no scored examples")
    if not metrics.get("evaluation_contract") or not metrics.get("evaluator_manifest_sha256"):
        raise ValueError("Parent validation lacks its evaluator identity")
    return metrics


def create_parent_validation_receipt(parent_dir: Path, report_path: Path, output_path: Path) -> dict:
    """Pin an existing passing report; never supply or override its checkpoint ID."""
    parent_dir, report_path, output_path = map(lambda p: Path(p).resolve(),
                                             (parent_dir, report_path, output_path))
    if output_path.is_relative_to(parent_dir):
        raise ValueError("Keep validation receipts outside the immutable parent export")
    export, digest = _read_export(parent_dir)
    metrics = _validation_metrics(report_path, export, digest)
    receipt = {
        "schema_version": GATE_SCHEMA,
        "parent_export_sha256": digest,
        "report_path": str(report_path), "report_sha256": file_sha256(report_path),
        "stage": export["stage"], "method_id": export["method_id"],
        "gate": metrics["gate"],
    }
    with output_path.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return receipt


def create_gate_override(parent_dir: Path, report_path: Path, output_path: Path, *,
                         approved_by: str, approved_on: str, reason: str) -> dict:
    """Record a user's decision to accept a complete validation that missed its gate."""
    parent_dir, report_path, output_path = map(lambda p: Path(p).resolve(),
                                             (parent_dir, report_path, output_path))
    if output_path.is_relative_to(parent_dir):
        raise ValueError("Keep validation receipts outside the immutable parent export")
    if not all(isinstance(value, str) and value.strip() for value in (approved_by, approved_on, reason)):
        raise ValueError("A gate override needs who approved it, when, and why")
    export, digest = _read_export(parent_dir)
    report = json.loads(report_path.read_text())
    failed = frozenset(_failed_checks(report.get("metrics", report).get("gate", {}).get("checks") or {}))
    if not failed:
        raise ValueError("The validation gate passed; use a normal validation receipt")
    metrics = _validation_metrics(report_path, export, digest, overridden_checks=failed)
    receipt = {
        "schema_version": GATE_OVERRIDE_SCHEMA,
        "parent_export_sha256": digest,
        "report_path": str(report_path), "report_sha256": file_sha256(report_path),
        "stage": export["stage"], "method_id": export["method_id"],
        "overridden_checks": sorted(failed),
        "approval": {"approved_by": approved_by, "approved_on": approved_on, "reason": reason},
        "gate": metrics["gate"],
    }
    with output_path.open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    return receipt


def _validate_gate(path: Path, export: dict, export_sha256: str, *,
                   expected_evaluator_sha256: str | None = None) -> dict:
    path = Path(path).resolve()
    report = json.loads(path.read_text())
    source = path
    overridden = frozenset()
    if report.get("schema_version") in {GATE_SCHEMA, GATE_OVERRIDE_SCHEMA}:
        source = Path(report["report_path"])
        if not source.is_absolute():
            source = path.parent / source
        if (report.get("parent_export_sha256") != export_sha256
                or file_sha256(source) != report.get("report_sha256")):
            raise ValueError("Parent validation receipt or report changed")
        if report["schema_version"] == GATE_OVERRIDE_SCHEMA:
            approval = report.get("approval") or {}
            overridden = frozenset(report.get("overridden_checks") or ())
            if not overridden or not all(isinstance(approval.get(key), str) and approval[key].strip()
                                         for key in ("approved_by", "approved_on", "reason")):
                raise ValueError("Gate override lacks its checks or approval")
    metrics = _validation_metrics(source, export, export_sha256, overridden_checks=overridden)
    if (expected_evaluator_sha256 is not None
            and (overridden or metrics["evaluator_manifest_sha256"] != expected_evaluator_sha256)):
        raise ValueError("The parent must pass validation on the pinned S1 evaluator")
    result = {"path": str(path), "sha256": file_sha256(path),
              "source_report_sha256": file_sha256(source), "gate": metrics["gate"]}
    if overridden:
        result["gate_override"] = {"overridden_checks": sorted(overridden),
                                   "approval": report["approval"]}
    return result


def _validate_native_s1_lora_gate(report_path: Path, export: dict, export_sha256: str, pin: dict) -> dict:
    """Validate the recorded gate for an explicitly imported native S1 adapter."""
    if export["stage"] != "s1" or export["mode"] != "lora" or export_sha256 != pin["export_sha256"]:
        raise ValueError("The native S1 adapter export differs from its launch pin")
    path = Path(report_path).resolve()
    if path != (ROOT / pin["verification"]["path"]).resolve() or file_sha256(path) != pin["verification"]["sha256"]:
        raise ValueError("The native S1 gate verification differs from its launch pin")
    verification = json.loads(path.read_text())
    gate_pin = verification["gate_receipt"]
    gate_path = ROOT / gate_pin["path"]
    if file_sha256(gate_path) != gate_pin["sha256"]:
        raise ValueError("The archived S1 gate receipt changed")
    report = json.loads(gate_path.read_text())
    gate = report["gate"]
    correct, total = verification["gate_correct"], verification["gate_total"]
    accuracy = gate["details"]["structured_answer_accuracy"]
    checkpoint = export["native_checkpoint_identity_sha256"]
    if (verification["gate_passed"] is not True or gate["passed"] is not True
            or gate["profile"] != pin["gate_profile"] or not 0 < correct <= total
            or _failed_checks(gate["checks"])
            or (accuracy["correct"], accuracy["total"]) != (correct, total)
            or correct / total < pin["minimum_structured_accuracy"]
            or verification["checkpoint_identity_sha256"] != checkpoint
            or report["checkpoint_identity_sha256"] != checkpoint or report["train_run_id"] != export["run_id"]
            or verification["adapter_sha256"] != export["files"]["adapter_model.safetensors"]):
        raise ValueError("The archived S1 gate does not qualify the exact native adapter")
    return {"path": str(path), "sha256": pin["verification"]["sha256"],
            "source_report_sha256": gate_pin["sha256"], "gate": gate}


def validate_parent_export(parent_dir: Path, matrix: dict, arm: dict, *,
                           allow_tiny: bool = False,
                           parent_validation_report: Path | None = None) -> dict:
    """Validate one same-arm, previous-stage export before constructing a model.

    Production always requires structured validation evidence. Explicit tiny
    tests may omit it; their returned identity records that the gate was skipped.
    Optimizer state is intentionally absent: a new curriculum stage starts fresh.
    """
    parent_dir = Path(parent_dir).resolve()
    export, digest = _read_export(parent_dir, allow_tiny=allow_tiny)
    stage = matrix.get("stage")
    if (matrix.get("initialization") != "previous_stage_export" or stage not in {"s1", "s2", "s3", "s4"}
            or matrix.get("parent_stage") != f"s{int(stage[1:]) - 1}"):
        raise ValueError("Expected an adjacent curriculum transition")
    expected_method = arm.get("parent_method_id", arm["method_id"].replace(f"-{stage}-", f"-{matrix['parent_stage']}-"))
    for key, expected in {"stage": matrix["parent_stage"], "model": arm["model"],
                          "mode": arm["mode"], "method_id": expected_method,
                          "lora": arm.get("lora")}.items():
        if key not in export or export[key] != expected:
            raise ValueError(f"Parent export {key} differs from this curriculum arm")
    parent_evaluator = None
    if stage in {"s3", "s4"} and export.get("matrix_sha256") != matrix["qualified_parent_recipe"]["sha256"]:
        raise ValueError("The preceding-stage parent was not trained with the pinned recipe")
    native_lora = matrix.get("native_s1_lora_parent") if arm["mode"] == "lora" else None
    if matrix.get("lattice_promotion") is not None:
        recipe = matrix["qualified_parent_recipe"]
        path = ROOT / recipe["path"]
        if file_sha256(path) != recipe["sha256"]:
            raise ValueError("The pinned S1 parent recipe changed")
        if not native_lora and export.get("matrix_sha256") != recipe["sha256"]:
            raise ValueError("The parent export was not trained with the pinned S1 recipe")
        parent_matrix = json.loads(path.read_text())
        baseline = ROOT / parent_matrix["baseline_config"]
        if file_sha256(baseline) != parent_matrix["baseline_config_sha256"]:
            raise ValueError("The pinned S1 training configuration changed")
        if native_lora and export.get("native_training_config_sha256") != parent_matrix["baseline_config_sha256"]:
            raise ValueError("The native adapter was not trained with the pinned S1 recipe")
        parent_corpus = json.loads(baseline.read_text())["corpus"]
        if parent_corpus["manifest_sha256"] != matrix["parent_corpus_manifest_sha256"]:
            raise ValueError("The parent S1 training corpus differs from the replay release")
        parent_evaluator = parent_corpus["evaluator_manifest_sha256"]
    tiny = export.get("tiny_model")
    if type(tiny) is not bool or (tiny and not allow_tiny):
        raise ValueError("Tiny or unidentified exports cannot initialize production")
    if not isinstance(export.get("run_id"), str) or not export["run_id"]:
        raise ValueError("Parent export lacks a training run identity")
    spec = matrix["models"][arm["model"]]
    expected_identity = {key: spec[key] for key in ("config_sha256", "index_sha256")}
    if export.get("model_identity") != expected_identity:
        raise ValueError("Parent base-model identity changed")
    model_path = ROOT / spec["path"]
    for filename, key in (("config.json", "config_sha256"), ("model.safetensors.index.json", "index_sha256")):
        if file_sha256(model_path / filename) != spec[key]:
            raise ValueError(f"Native base-model metadata changed: {filename}")
    tokenizer_hashes = {
        path.name: file_sha256(path) for path in sorted(model_path.iterdir())
        if path.is_file() and (path.name.startswith("tokenizer")
            or path.name in {"chat_template.jinja", "special_tokens_map.json"})
    }
    if not tokenizer_hashes or export.get("tokenizer_hashes") != tokenizer_hashes:
        raise ValueError("Parent native tokenizer identity changed")
    expected_format = "peft" if arm["mode"] == "lora" else "huggingface_full"
    if export.get("format") != expected_format:
        raise ValueError("Parent export format differs from this fine-tuning mode")
    if arm["mode"] == "full":
        if export.get("weight_layout") != "native_model_state_dict":
            raise ValueError("Parent full export must use native model tensor names")
        _local_file(parent_dir, "model.safetensors.index.json")
    else:
        adapter = json.loads(_local_file(parent_dir, "adapter_config.json").read_text())
        lora = arm["lora"]
        if (adapter.get("peft_type") != "LORA" or adapter.get("r") != lora["rank"]
                or adapter.get("lora_alpha") != lora["alpha"]
                or adapter.get("lora_dropout") != lora["dropout"]
                or set(adapter.get("target_modules", [])) != set(lora["targets"])
                or adapter.get("bias", "none") != "none"
                or adapter.get("modules_to_save") or adapter.get("use_dora")
                or adapter.get("use_rslora") or adapter.get("rank_pattern")
                or adapter.get("alpha_pattern")):
            raise ValueError("Parent adapter configuration differs from this LoRA arm")
        _local_file(parent_dir, "adapter_model.safetensors")
    if parent_validation_report is None:
        if not (allow_tiny and tiny):
            raise ValueError("A passing structured parent validation report is required")
        validation = {"skipped_for_tiny_test": True}
    elif native_lora:
        validation = _validate_native_s1_lora_gate(parent_validation_report, export, digest, native_lora)
    else:
        validation = _validate_gate(parent_validation_report, export, digest,
                                    expected_evaluator_sha256=parent_evaluator)
    return {"parent_export": str(parent_dir), "parent_export_sha256": digest,
            "stage": export["stage"], "model": export["model"], "mode": export["mode"],
            "method_id": export["method_id"], "run_id": export["run_id"],
            "tiny_model": tiny, "validation": validation}


def _load_native_tensors(targets: dict, parent_dir: Path, weight_map: dict, rank: int,
                         *, model=None, parallel=None) -> None:
    """Validate all keys/shapes first, then gather/copy one tensor per collective."""
    import torch
    from safetensors import safe_open
    from scripts.world_model_s0_zero3 import gathered, sequential_shards
    # Each TP slice's reader (ParallelTopology.load_dp_rank) sits on its own node.
    reader = 0 if parallel is None else parallel.load_dp_rank
    leader = rank == 0 if parallel is None else parallel.dp_rank == reader
    group = None if parallel is None else parallel.dp_group
    source_rank = 0 if parallel is None else parallel.load_source_rank
    if parallel is not None and model is not None:
        from scripts.world_model_comparison_parallel import native_parameter_shape, shard_parameter

    if set(weight_map) != set(targets):
        raise ValueError("Parent export tensor keys differ from the destination model")
    shards = sorted(set(weight_map.values()))
    for shard in shards:
        with safe_open(_local_file(parent_dir, shard), framework="pt", device="cpu") as source:
            names = {name for name, owner in weight_map.items() if owner == shard}
            if set(source.keys()) != names:
                raise ValueError("Parent export index differs from its shard tensors")
            for name in names:
                expected = tuple(getattr(targets[name], "ds_shape", targets[name].shape))
                if parallel is not None and model is not None:
                    expected = native_parameter_shape(model, name, parallel)
                if tuple(source.get_slice(name).get_shape()) != expected:
                    raise ValueError(f"Parent export tensor shape differs: {name}")
    with torch.no_grad():
        for shard in sequential_shards(parent_dir, shards, read_ahead=leader):
            with safe_open(parent_dir / shard, framework="pt", device="cpu") as source:
                for name in sorted(source.keys()):
                    target = targets[name]
                    value = source.get_tensor(name) if leader else None
                    if value is not None and parallel is not None and model is not None:
                        value = shard_parameter(model, name, value, parallel)
                    with gathered(target, parallel=parallel, modifier_rank=reader):
                        if leader:
                            target.copy_(value.to(device=target.device, dtype=target.dtype))
                    if not hasattr(target, "ds_id") and torch.distributed.is_initialized():
                        torch.distributed.broadcast(target, src=source_rank, group=group)
                    del value


def load_parent_full_weights(model, parent_dir: Path, rank: int, *, parallel=None) -> None:
    """Load native exported tensors without applying original-checkpoint conversions."""
    parent_dir = Path(parent_dir)
    index = json.loads(_local_file(parent_dir, "model.safetensors.index.json").read_text())
    _load_native_tensors(model.state_dict(keep_vars=True), parent_dir, index["weight_map"], rank,
                         model=model, parallel=parallel)


def load_parent_adapter(model, parent_dir: Path, rank: int, *, parallel=None) -> None:
    """Populate the trainable default adapter after configure_fine_tuning()."""
    from peft import get_peft_model_state_dict
    from safetensors import safe_open

    if set(getattr(model, "peft_config", {})) != {"default"}:
        raise ValueError("Expected exactly one configured default LoRA adapter")
    targets = get_peft_model_state_dict(model, state_dict=model.state_dict(keep_vars=True),
                                       adapter_name="default", save_embedding_layers=False)
    if not targets or any(not value.requires_grad for value in targets.values()):
        raise ValueError("Parent adapter destination must remain trainable")
    parent_dir = Path(parent_dir)
    filename = "adapter_model.safetensors"
    with safe_open(_local_file(parent_dir, filename), framework="pt", device="cpu") as source:
        weight_map = {name: filename for name in source.keys()}
    # Attention adapters remain replicated across TP, so their native shape
    # and keys are unchanged; only the ZeRO group and source rank differ.
    _load_native_tensors(targets, parent_dir, weight_map, rank, parallel=parallel)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parent-export", type=Path, required=True)
    parser.add_argument("--validation-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    override = parser.add_argument_group("user-approved override of a failed gate")
    override.add_argument("--override-approved-by")
    override.add_argument("--override-approved-on")
    override.add_argument("--override-reason")
    args = parser.parse_args()
    if args.override_approved_by or args.override_approved_on or args.override_reason:
        receipt = create_gate_override(
            args.parent_export, args.validation_report, args.output,
            approved_by=args.override_approved_by or "", approved_on=args.override_approved_on or "",
            reason=args.override_reason or "")
    else:
        receipt = create_parent_validation_receipt(args.parent_export, args.validation_report, args.output)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
