#!/usr/bin/env python3
"""Inspect the matched S0 experiment without loading weights or submitting jobs."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.world_model_s0_comparison import (  # noqa: E402
    ReasoningTokenizer,
    check_tokenized_trace,
    file_sha256,
    topology_estimate,
    weight_inventory,
)


def verify_file(path: Path, expected: str) -> None:
    if file_sha256(path) != expected:
        raise ValueError(f"Pinned file changed: {path}")


def rendering_check(model_path: Path, model_spec: dict, baseline: dict, limit: int) -> dict:
    """Use local tokenizers; validate canonical rows and exact reasoning retention."""
    from transformers import AutoTokenizer
    from runtime.world_model_training import S0_V4_DATASET_ID, flatten_v3_trace_for_arrow

    tokenizer = ReasoningTokenizer(
        AutoTokenizer.from_pretrained(model_path, local_files_only=True),
        model_spec["reasoning_field"],
    )
    result = {}
    for split in ("train", "validation"):
        corpus = baseline["corpus"]
        path = REPO_ROOT / corpus["root"] / corpus[f"{split}_file"]
        lengths = []
        with path.open() as source:
            for line in source:
                record = json.loads(line)
                flatten_v3_trace_for_arrow(
                    record, expected_split=split, dataset_id=S0_V4_DATASET_ID
                )
                checked = check_tokenized_trace(
                    record, tokenizer, baseline["run_settings"]["max_length"]
                )
                lengths.append(checked["tokens"])
                if len(lengths) % 2048 == 0:
                    print(f"{model_path.name}: checked {len(lengths)} {split} rows", file=sys.stderr)
                if limit and len(lengths) >= limit:
                    break
        result[split] = {
            "checked_rows": len(lengths),
            "maximum_tokens": max(lengths),
            "all_rows_checked": len(lengths) == corpus[f"{split}_rows"],
        }
    return result


def model_api_check(model_path: Path, arm: dict) -> dict:
    """Build only a meta-device skeleton; check the local loader and LoRA targets."""
    import torch
    import transformers

    config = transformers.AutoConfig.from_pretrained(model_path, local_files_only=True)
    loader = (
        transformers.AutoModelForCausalLM
        if config.model_type == "gpt_oss"
        else transformers.AutoModelForImageTextToText
    )
    with torch.device("meta"):
        model = loader.from_config(config, attn_implementation="eager")
    targets = (arm.get("lora") or {
        "targets": ["q_proj", "k_proj", "v_proj", "o_proj"]
    })["targets"]
    modules = {
        name: module for name, module in model.named_modules()
        if name.rsplit(".", 1)[-1] in targets
    }
    text_config = config.get_text_config() if hasattr(config, "get_text_config") else config
    expected = text_config.num_hidden_layers * len(targets)
    if len(modules) != expected or not all(
        isinstance(module, torch.nn.Linear) for module in modules.values()
    ):
        raise ValueError(f"Expected {expected} attention linear targets, found {len(modules)}")
    rank = 32
    adapter_elements = sum(rank * (module.in_features + module.out_features) for module in modules.values())
    result = {
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "model_class": type(model).__name__,
        "meta_model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "attention_target_count": len(modules),
        "rank32_attention_adapter_parameters": adapter_elements,
        "weights_loaded": False,
        "gpu_execution_verified": False,
    }
    from scripts.world_model_s0_zero3 import check_checkpoint_layout
    result["streamed_checkpoint_layout"] = check_checkpoint_layout(model, model_path)
    del model
    return result


def build_plan(
    config_path: Path,
    *,
    check_rendering: bool = False,
    tokenization_limit: int = 8,
    check_model_api: bool = False,
) -> dict:
    matrix = json.loads(config_path.read_text())
    if matrix["schema_version"] != "mentor-rl-s0-model-comparison-v2":
        raise ValueError("Unsupported comparison schema")
    if matrix["initialization"] != "original_model_weights_no_curriculum_parent":
        raise ValueError("All arms must start from original weights at S0")
    baseline_path = REPO_ROOT / matrix["baseline_config"]
    verify_file(baseline_path, matrix["baseline_config_sha256"])
    baseline = json.loads(baseline_path.read_text())
    shared = matrix["shared_settings"]
    for name in (
        "num_train_epochs", "max_length", "seed",
        "lr_scheduler_type", "warmup_ratio", "weight_decay", "max_grad_norm",
    ):
        if shared[name] != baseline["run_settings"][name]:
            raise ValueError(f"Comparison changed the baseline {name}")
    if (
        shared["loss_contract"] != baseline["trainer"]["loss_contract"]
        or shared["truncation_allowed"]
    ):
        raise ValueError("Comparison must preserve the uniform assistant loss without truncation")
    corpus = baseline["corpus"]
    corpus_root = REPO_ROOT / corpus["root"]
    verify_file(corpus_root / "manifest.json", corpus["manifest_sha256"])
    for split in ("train", "validation"):
        path = corpus_root / corpus[f"{split}_file"]
        verify_file(path, corpus[f"{split}_sha256"])
        with path.open() as source:
            if sum(1 for _ in source) != corpus[f"{split}_rows"]:
                raise ValueError(f"Changed {split} row count")
    if corpus["train_rows"] % shared["global_batch_size"]:
        raise ValueError("Matched S0 schedule must not need replica padding")
    updates_per_epoch = corpus["train_rows"] // shared["global_batch_size"]
    report = {
        "status": matrix["status"],
        "matrix_sha256": file_sha256(config_path),
        "initialization": matrix["initialization"],
        "corpus": {name: corpus[name] for name in (
            "root", "train_sha256", "train_rows", "validation_sha256", "validation_rows"
        )},
        "optimizer_updates_per_epoch": updates_per_epoch,
        "optimizer_updates": updates_per_epoch * shared["num_train_epochs"],
        "warmup_updates": math.ceil(
            updates_per_epoch * shared["num_train_epochs"] * shared["warmup_ratio"]
        ),
        "physical_row_exposures": corpus["train_rows"] * shared["num_train_epochs"],
        "shared_settings": shared,
        "trainer": matrix["trainer"],
        "zero3": matrix["zero3"],
        "sealed_test_opened": False,
        "models": {},
        "arms": [],
        "jobs_submitted": False,
    }
    for name, spec in matrix["models"].items():
        model_root = (REPO_ROOT / spec["path"]).resolve()
        verify_file(model_root / "config.json", spec["config_sha256"])
        verify_file(model_root / "model.safetensors.index.json", spec["index_sha256"])
        model_config = json.loads((model_root / "config.json").read_text())
        if model_config["model_type"] != spec["model_type"] or model_config.get("quantization_config"):
            raise ValueError(f"Unexpected model type/quantization for {name}")
        inventory = weight_inventory(model_root)
        inventory["path"] = str(model_root)
        inventory["config_sha256"] = spec["config_sha256"]
        inventory["index_sha256"] = spec["index_sha256"]
        inventory["tokenizer_hashes"] = {
            path.name: file_sha256(path)
            for path in sorted(model_root.iterdir())
            if path.is_file() and (
                path.name.startswith("tokenizer")
                or path.name in {"chat_template.jinja", "special_tokens_map.json"}
            )
        }
        if check_rendering:
            inventory["rendering"] = rendering_check(model_root, spec, baseline, tokenization_limit)
        if check_model_api:
            arm = next(arm for arm in matrix["arms"] if arm["model"] == name)
            inventory["model_api"] = model_api_check(model_root, arm)
        from scripts.world_model_s0_zero3 import cache_location
        cache_path, expected_cache_identity = cache_location(matrix, baseline, name)
        if (cache_path / "manifest.json").is_file():
            cache_manifest = json.loads((cache_path / "manifest.json").read_text())
            if cache_manifest["identity"] != expected_cache_identity:
                raise ValueError("Prepared cache identity differs from the model/corpus")
            for split, details in cache_manifest["splits"].items():
                verify_file(cache_path / f"{split}.jsonl", details["sha256"])
            inventory["prepared_cache"] = {"path": str(cache_path), **cache_manifest}
        report["models"][name] = inventory
    expected_cells = {(model, mode) for model in matrix["models"] for mode in ("lora", "full")}
    cells = [(arm["model"], arm["mode"]) for arm in matrix["arms"]]
    if set(cells) != expected_cells or len(cells) != len(expected_cells):
        raise ValueError("Expected exactly one arm per model and fine-tuning mode")
    for arm in matrix["arms"]:
        if (arm["mode"] == "full") != (arm["lora"] is None):
            raise ValueError("Full fine-tuning must not contain LoRA settings")
        report["arms"].append({
            "method_id": arm["method_id"],
            "mode": arm["mode"],
            "learning_rate": arm["learning_rate"],
            "implementation": arm["implementation"],
            "proposed_topology": arm["proposed_topology"],
            "memory_estimate": topology_estimate(
                arm, report["models"][arm["model"]], shared
            ),
            "production_ready": False,
        })
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "config/world_model_s0_model_comparison.json")
    parser.add_argument("--check-rendering", action="store_true")
    parser.add_argument("--tokenization-limit", type=int, default=8, help="Rows per split/model; zero checks every train and validation row.")
    parser.add_argument("--check-model-api", action="store_true", help="Build meta-device model skeletons; no weights or GPU allocations.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tokenization_limit < 0:
        parser.error("--tokenization-limit must be nonnegative")
    result = build_plan(args.config, check_rendering=args.check_rendering, tokenization_limit=args.tokenization_limit, check_model_api=args.check_model_api)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
