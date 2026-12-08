#!/usr/bin/env python3
"""Validate config-selected S2 training and its frozen validation alarm on CPU.

The launcher sources the default shell output. Full base-model hashing remains
an explicit staging check, using the unchanged S0/S1 artifact validator.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import shlex
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.world_model_training import derive_optimizer_step_schedule  # noqa: E402
from runtime.world_model.s2_training_v4 import load_corpus_manifest  # noqa: E402
from scripts.validate_world_model_v2_s0_train_contract import (  # noqa: E402
    read_json, require_object, require_sha256, sha256_file, stable_sha256,
    validate_base_model, verify_file,
)
from scripts.validate_world_model_s1_eval_contract import (  # noqa: E402
    _model_metadata_identity, _validate_checkpoint, _validate_tokenizer,
)

METHOD_ID = "oss120b-plain-base-tokenizer-lora-r32"
CORE_SOURCE_PATHS = {
    "scripts/prepare_world_model_s2_v4_training.py",
    "scripts/validate_world_model_s2_v4_train_contract.py",
    "scripts/validate_world_model_v2_s0_train_contract.py",
    "scripts/validate_world_model_s1_eval_contract.py",
    "scripts/world_model_s1_eval_common.py",
    "scripts/train_sft_s2_v4_dp_tp_ep.py", "scripts/train_sft_dp_tp_ep.py",
    "scripts/s2_retry1_optimization.py", "scripts/s2_moe_checkpointing.py",
    "scripts/world_model_dp_tp_ep.py", "scripts/tp_ep_autograd.py",
    "scripts/submit_world_model_s2_v4.sh", "world_model_s2_v4.slurm",
    "world_model_s2_v4_check.slurm", "world_model_s2_v4_prepare.slurm",
    "runtime/world_model_training.py", "runtime/world_model_loss_metrics.py",
    "runtime/world_model/s2_training_v4.py", "runtime/world_model/s2_loss_metrics.py",
    "runtime/world_model/contract.yaml", "world_model_s2_validation_alarm.slurm",
    "scripts/run_world_model_s2_validation_alarm.py",
    "scripts/publish_world_model_s2_validation_alarm.py",
    "scripts/run_world_model_s2_exact_generation.py",
    "scripts/run_world_model_s1_exact_generation.py",
    "scripts/run_world_model_v2_s0_exact_generation.py",
    "scripts/evaluate_world_model_s2.py",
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


def derived_schedule(config: dict) -> dict:
    """Derive one-epoch exposure from the pinned rows and inherited DP recipe."""
    settings = config['run_settings']
    schedule = derive_optimizer_step_schedule(config['corpus']['train_rows'],
        num_train_epochs=settings['num_train_epochs'], replica_count=settings['data_parallel_size'],
        per_device_train_batch_size=settings['per_device_train_batch_size'],
        gradient_accumulation_steps=settings['gradient_accumulation_steps'])
    physical = (schedule['total_steps'] * settings['data_parallel_size']
        * settings['per_device_train_batch_size'] * settings['gradient_accumulation_steps'])
    return {'optimizer_updates': schedule['total_steps'],
        'warmup_steps': int(schedule['total_steps'] * settings['warmup_ratio']),
        'replica_padding_rows': physical - config['corpus']['train_rows'],
        'sampler_seed': settings['seed'], 'physical_row_exposures': physical}


def validate_recipe(config: dict, root: Path = REPO_ROOT) -> None:
    """Reject accidental recipe, allocation, objective, or resume changes."""
    if (not isinstance(config.get('schema_version'), str)
            or re.fullmatch(r'mentor-rl-world-model-s2-120b-training-v[1-9][0-9]*', config['schema_version']) is None
            or not isinstance(config.get('training_id'), str) or not config['training_id']
            or config.get("run_scope") != "production" or config.get("submission_ready") is not True):
        raise SystemExit("The S2 training identity changed")
    _, previous = checked_reference(root, config.get('previous_training_recipe'), 'previous training recipe')
    binding_fields = {'source_training_recipe', 'frozen_panel', 'binding_root'}
    alarm = {k: v for k, v in config['validation_alarm'].items() if k not in binding_fields}
    old_alarm = {k: v for k, v in previous['validation_alarm'].items()
                 if k not in binding_fields | {'panel_manifest', 'panel_id'}}
    if {k: v for k, v in alarm.items() if k not in ('panel_manifest', 'panel_id')} != old_alarm:
        raise SystemExit("The coallocated validation alarm configuration changed")
    expected_settings = dict(previous['run_settings'])
    derived = derived_schedule(config)
    total = derived['optimizer_updates']
    expected_settings['max_optimizer_updates'] = total
    cadence = alarm['cadence_steps']
    expected_settings['diagnostic_snapshot_steps'] = list(range(cadence, total, cadence)) + [total]
    if stable_sha256(config.get("run_settings")) != stable_sha256(expected_settings):
        raise SystemExit("The S2 training schedule changed")
    if config.get("derived_schedule") != derived:
        raise SystemExit("The S2 derived exposure schedule changed")
    resource = require_object(config.get("resource_plan"), "resource plan")
    if stable_sha256(resource) != stable_sha256(previous['resource_plan']):
        raise SystemExit("The S2 allocation or GPU preflight changed")
    trainer = require_object(config.get("trainer"), "trainer")
    expected_trainer = {
        "path": "scripts/train_sft_s2_v4_dp_tp_ep.py", "fine_tune_configuration": "lora_r32",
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
    if (selection.get("test_panel_access_during_training") is not False
            or selection.get("retain_immutable_adapter_snapshots") is not True):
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
    validate_recipe(config, root)
    paths = set(CORE_SOURCE_PATHS)
    paths.update(p.relative_to(root).as_posix() for p in (root / "runtime").rglob("*.py"))
    config["implementation_files"] = [
        {"path": name, "sha256": sha256_file(repo_path(root, name))}
        for name in sorted(paths)
    ]
    config_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")


def validate_corpus(root: Path, config: dict) -> tuple[Path, dict]:
    """Verify config-selected manifest and training bytes; leave test bodies sealed."""
    corpus = require_object(config.get("corpus"), "corpus")
    corpus_root = repo_path(root, corpus['root'])
    manifest_path = corpus_root / "manifest.json"
    verify_file(manifest_path, require_sha256(corpus['manifest_sha256'], 'corpus manifest'), "S2 corpus manifest")
    try:
        manifest = load_corpus_manifest(manifest_path, corpus=corpus)
    except ValueError as error:
        raise SystemExit(str(error)) from error
    _, previous = checked_reference(root, config['previous_training_recipe'], 'previous training recipe')
    previous_corpus = previous['corpus']
    _, old_manifest = checked_reference(root, {'path': previous_corpus['root'] + '/manifest.json',
        'sha256': previous_corpus['manifest_sha256']}, 'previous corpus manifest')
    if (corpus['training_mix'] != previous_corpus['training_mix']
            or manifest['limits'] != old_manifest['limits']
            or manifest['tokenizer'] != old_manifest['tokenizer']
            or manifest.get('panel_id') != corpus['test_panel_id']
            or manifest['files']['test.jsonl'] != old_manifest['files']['test.jsonl']):
        raise SystemExit('The frozen tokenizer, budgets, stage mixture, or sealed test identity changed')
    for split in ['train', 'validation']:
        verify_file(corpus_root / corpus[split + '_file'], corpus[split + '_sha256'], 'S2 ' + split)
    return corpus_root, manifest


def validate_training_handoff(root: Path, config: dict) -> None:
    """Retain the repaired run's model, S1 parent, objective and optimizer."""
    _, previous = checked_reference(root, config.get("previous_training_recipe"), "previous training recipe")
    for key in ("model", "initialization", "checkpoint_selection", "tracking"):
        if config.get(key) != previous.get(key):
            raise SystemExit(f"The v4 handoff changed validated {key}")
    expected_trainer = dict(previous["trainer"])
    expected_trainer["path"] = "scripts/train_sft_s2_v4_dp_tp_ep.py"
    if config.get("trainer") != expected_trainer:
        raise SystemExit("The v4 handoff changed the optimizer or training objective")


def alarm_binding_manifest(config: dict, frozen: dict) -> dict:
    """Change only the training identity around an unchanged scored question set."""
    bound = deepcopy(frozen)
    corpus = config['corpus']
    bound['expected_identity'].update(corpus_manifest_sha256=corpus['manifest_sha256'],
        train_sha256=corpus['train_sha256'], validation_sha256=corpus['validation_sha256'])
    bound['source_frozen_panel'] = config['validation_alarm']['frozen_panel']
    bound['binding_provenance'] = {'schema_version': 'mentor-rl-s2-frozen-panel-training-binding-v1',
        'source_panel_id': frozen['panel_id'], 'question_selection_changed': False,
        'question_order_changed': False, 'questions_fixtures_answers_changed': False,
        'parser_decoding_budgets_gates_changed': False}
    bound['panel_id'] = stable_sha256({k: v for k, v in bound.items() if k != 'panel_id'})
    return bound


def validate_alarm(root: Path, config: dict, corpus_manifest: dict) -> Path:
    """Validate the frozen panel's exact bytes and an optional new run binding."""
    alarm = config['validation_alarm']
    path, panel = checked_reference(root, alarm['panel_manifest'], 'validation alarm panel')
    source_config = config
    if alarm.get('source_training_recipe'):
        _, source_config = checked_reference(root, alarm['source_training_recipe'], 'alarm source training recipe')
    source = source_config['corpus']
    source_panel = panel
    source_path = path
    if alarm.get('frozen_panel'):
        if alarm['frozen_panel'] != source_config['validation_alarm']['panel_manifest']:
            raise SystemExit('The alarm binding names a different frozen source panel')
        source_path, source_panel = checked_reference(root, alarm['frozen_panel'], 'frozen source alarm panel')
        if panel != alarm_binding_manifest(config, source_panel):
            raise SystemExit('The alarm binding changed scored content or semantic settings')
        if path.parent != repo_path(root, alarm['binding_root']):
            raise SystemExit('The alarm binding root differs from its configured path')
    expected = {'corpus_manifest_sha256': source['manifest_sha256'], 'train_sha256': source['train_sha256'],
        'validation_sha256': source['validation_sha256'], 'method_id': METHOD_ID,
        'model_identity_sha256': config['model']['model_identity_sha256'],
        'tokenizer_manifest_sha256': config['method']['tokenizer_manifest_sha256'],
        'tokenizer_artifacts_sha256': config['method']['tokenizer_artifacts_sha256']}
    if (source_panel.get('split') != 'validation' or type(source_panel.get('rows')) is not int
            or source_panel['rows'] <= 0
            or source_panel.get('expected_identity') != expected
            or source_panel.get('model') != config['model']
            or source_panel.get('tokenizer') != corpus_manifest['tokenizer']
            or source_panel.get('cadence_steps') != alarm['cadence_steps']
            or source_panel.get('include_final_snapshot') is not True or source_panel.get('test_gate') is not False
            or panel.get('panel_id') != alarm['panel_id']):
        raise SystemExit('The validation alarm does not match its frozen source run')
    for filename, pin in source_panel['files'].items():
        if filename not in {'questions.jsonl', 'tool_fixtures.jsonl', 'answers.jsonl'}:
            raise SystemExit('Unexpected validation alarm artifact')
        verify_file(source_path.parent / filename, pin['sha256'], 'frozen validation alarm artifact')
        verify_file(path.parent / filename, pin['sha256'], 'bound validation alarm artifact')
    return path.parent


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
    validate_recipe(config, root)
    code_hash = validate_source_pins(root, config.get("implementation_files"))
    corpus_root, corpus_manifest = validate_corpus(root, config)
    alarm_panel = validate_alarm(root, config, corpus_manifest)
    validate_training_handoff(root, config)
    method = require_object(config.get("method"), "method")
    if (method.get("method_id") != METHOD_ID or method.get("tokenizer_method") != "plain_base_tokenizer"
            or method.get("token_adapter_manifest") is not None):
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
    settings, corpus = config["run_settings"], config['corpus']
    total_steps = config['derived_schedule']['optimizer_updates']
    cache_root = repo_path(root, config.get('data_preparation', {}).get('cache_root',
        'data/world_model_v4/cache/' + config['training_id'].removeprefix('world_model_').replace('_120b_', '_')))
    values = {
        "S0_RUN_CONFIG": str(config_path), "S0_RUN_CONFIG_SHA256": sha256_file(config_path),
        "S0_CONFIG_ID": config['training_id'], "S0_RUN_SCOPE": "production", "S0_DATASET_ID": corpus_manifest['production_id'],
        "S0_METHOD_ID": METHOD_ID, "S0_TRAIN_MODE": "lora", "S0_TOKENIZER_METHOD": "plain_base_tokenizer",
        "S0_TOKENIZER_ARM_ROOT": str(repo_path(root, method["arm_root"])),
        "S0_TOKENIZER_ARM_MANIFEST_SHA256": tokenizer[4], "TOKENIZER_PATH": str(tokenizer[0]),
        "TOKENIZER_MANIFEST": str(tokenizer[1]), "S0_TOKENIZER_MANIFEST_SHA256": tokenizer[2],
        "S0_TOKENIZER_ARTIFACTS_SHA256": tokenizer[3], "MODEL_ID": model["model_id"],
        "MODEL_PATH": str(model_path), "MODEL_IDENTITY_SHA256": model["model_identity_sha256"],
        "BASE_MODEL_ARTIFACT_SCHEMA": model["base_model_artifact_schema"],
        "BASE_MODEL_ARTIFACT_SHA256": require_sha256(model.get("base_model_artifact_sha256"), "full base model"),
        "BASE_MODEL_WEIGHT_SHARD_COUNT": "36", "S0_CORPUS_ROOT": str(corpus_root),
        "S0_CORPUS_MANIFEST_SHA256": corpus['manifest_sha256'],
        "S2_CORPUS_MANIFEST_PATH": str(corpus_root / "manifest.json"),
        "S0_TRAIN_PATH": str(corpus_root / corpus['train_file']), "S0_TRAIN_SHA256": corpus['train_sha256'],
        "S0_TRAIN_ROWS": str(corpus['train_rows']), "S0_VALIDATION_PATH": str(corpus_root / corpus['validation_file']),
        "S0_VALIDATION_SHA256": corpus['validation_sha256'], "S0_VALIDATION_ROWS": str(corpus['validation_rows']),
        "S0_VALIDATION_ANSWER_KEY_PATH": str(corpus_root / "validation.jsonl"),
        "S0_VALIDATION_ANSWER_KEY_SHA256": corpus['validation_sha256'],
        "S0_EVALUATOR_MANIFEST": str(corpus_root / "manifest.json"),
        "S0_EVALUATOR_MANIFEST_SHA256": corpus['manifest_sha256'],
        "TRAINER_PATH": str(root / config["trainer"]["path"]),
        "OUTPUT_ROOT": str(repo_path(root, method["output_root"])),
        "WORLD_SIZE_EXPECTED": str(settings['num_nodes'] * settings['gpus_per_node']),
        "RANKS_PER_NODE": str(settings['gpus_per_node']), "TRAIN_UPDATES_PER_EPOCH": str(total_steps),
        "TRAIN_TOTAL_STEPS": str(total_steps), "LOSS_CONTRACT": config['trainer']['loss_contract'],
        "LORA_R": "32", "LORA_ALPHA": "64", "LORA_DROPOUT": "0",
        "INIT_ADAPTER_DIR": str(parent), "INIT_ADAPTER_SHA256": config["initialization"]["adapter_sha256"],
        "INIT_ADAPTER_RUN_ID": config["initialization"]["run_id"],
        "S0_TRAINING_CODE_SHA256": code_hash, "SEGMENT_LOSS_TELEMETRY": "1",
        "DIAGNOSTIC_SNAPSHOT_STEPS": ",".join(map(str, settings["diagnostic_snapshot_steps"])),
        "GPU_PREFLIGHT": "1", "THROUGHPUT_CALIBRATION_UPDATES": "100",
        "S0_TRACKING_MODE": "online", "S0_WANDB_ENTITY": "jail-ai", "WANDB_PROJECT": "mentor-sft",
        "REQUESTED_PARTITION": "batch", "REQUESTED_WALLTIME": "12:00:00",
        "ALLOCATION_NODES": "216", "ALARM_NODES": "32", "S2_ALARM_PANEL": str(alarm_panel),
        "S2_ALARM_BATCH_SIZE": "4", "S2_ALARM_POLL_SECONDS": "30", "S2_ALARM_PUBLISH_WANDB": "1",
        "S2_ALARM_PANEL_SHA256": config['validation_alarm']['panel_manifest']['sha256'],
        "HF_DATASETS_CACHE": str(cache_root / 'arrow'),
        "S2_DATA_PREPARATION_DIR": str(cache_root / 'preparation'),
        "S2_LAUNCH_RECEIPTS_ROOT": str(repo_path(root, config.get('submission', {}).get('receipts_root',
            'data/world_model_v4/launch_reports/' + Path(method['output_root']).parent.name))),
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
