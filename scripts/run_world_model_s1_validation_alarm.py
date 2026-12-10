#!/usr/bin/env python3
"""S1 generation alarm for the legacy GPT-OSS LoRA runner (world_model_v2_s0.slurm).

The training launcher starts two long-lived roles on its own allocation while
training runs, one alarm step per diagnostic snapshot plus the final adapter:

  serve       One process per alarm node. It loads the base model once, swaps
              in each new adapter, and generates its share of the fixed S1
              validation alarm panel. This is the type-balanced panel the
              comparison arms use (scripts/world_model_comparison_alarm_panel.py).
              Tool calls run offline against the panel's deterministic-evidence
              runtime, behind the irreversible S1 network guard.
  coordinate  One process on the batch host. Once every shard of a step
              finishes, it scores the panel with the canonical S1 scorer. It
              then publishes the ten generation metrics into the training run's
              W&B record at generation_global_step, as a secondary shared-mode
              writer. After training ends it completes the shared run.
  finalize    The launcher's fallback when the coordinator could not complete
              the shared run.

Both roles import their code and load the panel when they start. Edits that
other sessions make in the checkout during a run therefore change neither the
panel nor the scorer partway through.

The launcher writes training_finished.json and servers_exited.json under the
alarm directory. Predictions and reports stay local under step-NNNNNN/. The
alarm is diagnostic: it never selects checkpoints or stops training.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCHEMA = "mentor-rl-s1-legacy-generation-alarm-v1"
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors", "tp_adapter_manifest.json")
STEP_NAME = re.compile(r"step-(\d{6})")
FINISHED = "training_finished.json"
SERVERS_EXITED = "servers_exited.json"
FINALIZED = "wandb_finalized.json"


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_sha256(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temporary.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def log(event, **fields):
    print(json.dumps({"event": event, "time": round(time.time(), 1), **fields}, sort_keys=True), flush=True)


def load_panel(args):
    """The fixed S1 alarm panel of the pinned comparison matrix for this run's corpus."""
    from scripts.world_model_s0_zero3 import load_matrix
    from scripts.world_model_comparison_alarm_panel import load_alarm_panel
    if sha256_file(args.matrix) != args.matrix_sha256:
        raise ValueError("The alarm panel's comparison matrix changed")
    matrix, _ = load_matrix(Path(args.matrix))
    if matrix.get("stage") != "s1":
        raise ValueError("The S1 alarm requires an S1 comparison matrix")
    if matrix.get("baseline_config_sha256") != args.baseline_config_sha256:
        raise ValueError("The comparison matrix names another training config")
    return load_alarm_panel(matrix, "s1")


def panel_binding(panel):
    """The questions a shard answered. Code-file hashes in panel_id are left out."""
    return {"source_panel_id": panel.selection["source_panel_id"],
            "selected_record_ids": panel.selection["selected_record_ids"]}


def adapter_identity(adapter_dir, *, step, final, run_id):
    """Bind one immutable snapshot, or the completed final adapter, to this run."""
    adapter_dir = Path(adapter_dir).resolve()
    manifest = read_json(adapter_dir / "tp_adapter_manifest.json")
    if manifest.get("identity", {}).get("run_id") != run_id:
        raise ValueError("The alarm adapter belongs to another training run")
    if final:
        exposure = read_json(adapter_dir / "run_contract" / "training_exposure.json")
        if exposure.get("status") != "complete" or exposure.get("schedule", {}).get("completed_global_step") != step:
            raise ValueError("The final adapter lacks its completed exposure receipt")
    else:
        if adapter_dir.parent.name != "diagnostic_snapshots" or adapter_dir.name != f"step-{step:06d}":
            raise ValueError("Not this step's diagnostic snapshot")
        metadata = read_json(adapter_dir / "snapshot_metadata.json")
        marker = (adapter_dir / "SNAPSHOT_COMPLETE").read_text().strip()
        if (marker != stable_sha256(metadata) or metadata.get("global_step") != step
                or metadata.get("run_id") != run_id or metadata.get("diagnostic_only") is not True):
            raise ValueError("The diagnostic snapshot receipt differs")
        for name, digest in metadata["files"].items():
            if sha256_file(adapter_dir / name) != digest:
                raise ValueError(f"Snapshot file changed: {name}")
    return {"path": str(adapter_dir), "step": step, "final": final, "run_id": run_id,
            "files": {name: sha256_file(adapter_dir / name) for name in ADAPTER_FILES}}


def alarm_requests(run_root, output):
    """Completed snapshots in step order, then the final adapter once training succeeds."""
    finished = read_json(output / FINISHED) if (output / FINISHED).is_file() else None
    final_step = finished["final_step"] if finished and finished["status"] == "complete" else None
    requests = []
    snapshots = run_root / "diagnostic_snapshots"
    for path in sorted(snapshots.iterdir()) if snapshots.is_dir() else []:
        match = STEP_NAME.fullmatch(path.name)
        if match and (path / "SNAPSHOT_COMPLETE").is_file():
            step = int(match.group(1))
            if final_step is None or step < final_step:
                requests.append((step, path, False))
    if final_step is not None:
        requests.append((final_step, run_root, True))
    return finished, requests


def step_dir(output, step):
    return output / f"step-{step:06d}"


def shard_rows(panel, index, count):
    if not 0 <= index < count:
        raise ValueError("Invalid alarm shard")
    keys = list(panel.questions)[index::count]
    return [panel.questions[key] for key in keys]


def verify_loaded_adapter(model, name, adapter_dir):
    """Require the active adapter's weights to equal the files just bound."""
    import torch
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import load_file
    if model.active_adapter != name:
        raise ValueError("The requested adapter is not active")
    expected = load_file(str(Path(adapter_dir) / "adapter_model.safetensors"))
    loaded = get_peft_model_state_dict(model, adapter_name=name)
    if set(loaded) != set(expected) or any(
            not torch.equal(loaded[key].detach().to("cpu", torch.float32), expected[key].to(torch.float32))
            for key in expected):
        raise ValueError("The loaded adapter differs from its files")


def serve(args):
    from scripts.run_world_model_s1_exact_generation import (
        NETWORK_POLICY, generate_trajectory_batch, install_network_guard,
    )
    from scripts.run_world_model_v2_s0_exact_generation import load_backend
    from scripts.run_world_model_s2_exact_generation import use_routed_experts
    import torch

    panel = load_panel(args)
    if install_network_guard() != NETWORK_POLICY:
        raise ValueError("The offline network policy changed")
    settings = panel.settings
    rows = shard_rows(panel, args.shard_index, args.shard_count)
    record_ids = [row["record_id"] for row in rows]
    shard = f"shard-{args.shard_index:05d}"
    model = tokenizer = active = None
    handled = set()
    log("s1_alarm_server_ready", shard=args.shard_index, rows=len(rows), panel_id=panel.panel_id)
    while True:
        finished, requests = alarm_requests(args.run_root, args.output)
        if finished is not None and finished["status"] != "complete":
            break
        pending = [request for request in requests if request[0] not in handled]
        if not pending:
            if finished is not None:
                break
            time.sleep(args.poll_seconds)
            continue
        step, adapter_path, final = pending[0]
        handled.add(step)
        directory = step_dir(args.output, step) / shard
        started = time.monotonic()
        try:
            adapter = adapter_identity(adapter_path, step=step, final=final, run_id=args.run_id)
            binding = {"schema_version": SCHEMA, "panel": panel_binding(panel), "adapter": adapter,
                       "shard_index": args.shard_index, "shard_count": args.shard_count,
                       "record_ids": record_ids}
            receipt = directory / "complete.json"
            if receipt.is_file() and read_json(receipt).get("binding") == binding:
                log("s1_alarm_shard_reused", step=step, shard=args.shard_index)
                continue
            if model is None:
                model, tokenizer = load_backend(base_model_path=Path(args.base_model_path).resolve(),
                    checkpoint_path=Path(adapter["path"]), tokenizer_path=Path(args.tokenizer_path).resolve(),
                    local_files_only=True)
                if settings["batch_size"] > 1:
                    tokenizer.padding_side = "left"
                active = "default"
            else:
                name = f"step_{step}"
                model.load_adapter(adapter["path"], adapter_name=name, is_trainable=False)
                model.set_adapter(name)
                model.delete_adapter(active)
                active = name
            verify_loaded_adapter(model, active, adapter["path"])
            model.eval()
            # Eval-mode GPT-OSS experts otherwise compute all 128 experts per
            # token. eval() resets the flag, so set it after every load.
            use_routed_experts(model)
            device = next(model.parameters()).device
            loaded = time.monotonic()
            torch.manual_seed(settings["seed"])
            predictions = []
            for start in range(0, len(rows), settings["batch_size"]):
                predictions.extend(generate_trajectory_batch(rows[start:start + settings["batch_size"]],
                    model=model, tokenizer=tokenizer, device=device, torch_module=torch,
                    runtime=panel.runtime, contract=panel.contract,
                    max_new_tokens=settings["max_new_tokens"], max_total_tokens=settings["max_total_tokens"],
                    max_tool_call_tokens=settings["max_tool_call_tokens"],
                    max_final_prompt_tokens=settings["max_final_prompt_tokens"],
                    reasoning_effort=settings["reasoning_effort"], shard_index=args.shard_index,
                    network_guarded=True, history_policy=settings["history_policy"],
                    expected_split="validation"))
            if [prediction["record_id"] for prediction in predictions] != record_ids:
                raise ValueError("Generated alarm rows differ from the shard")
            directory.mkdir(parents=True, exist_ok=True)
            path = directory / "predictions.jsonl"
            path.write_text("".join(json.dumps(p, sort_keys=True, allow_nan=False) + "\n" for p in predictions))
            write_json(receipt, {"binding": binding, "predictions_sha256": sha256_file(path),
                                 "load_seconds": loaded - started,
                                 "generation_seconds": time.monotonic() - loaded})
            log("s1_alarm_shard_complete", step=step, shard=args.shard_index, rows=len(rows),
                seconds=round(time.monotonic() - started, 1))
        except Exception as error:  # One failed step must not end the alarm.
            write_json(directory / "failed.json", {"step": step, "shard_index": args.shard_index,
                                                   "error": f"{type(error).__name__}: {error}"})
            log("s1_alarm_shard_failed", step=step, shard=args.shard_index, error=repr(error))
            # Reload cleanly next time; a failed swap can leave adapters half-loaded.
            model = tokenizer = active = None
            gc.collect()
            torch.cuda.empty_cache()
    log("s1_alarm_server_exit", shard=args.shard_index, handled=sorted(handled))


def finalize_run(*, run_id, entity, project, directory, exit_code):
    """Complete the shared run; training and the final alarm have both stopped."""
    import wandb
    run = wandb.init(entity=entity, project=project, id=run_id, mode="shared", dir=str(directory),
        settings=wandb.Settings(x_primary=True, x_label="completion", x_disable_stats=True,
                               console="off", x_update_finish_state=True))
    run.finish(exit_code=exit_code)
    write_json(Path(directory) / FINALIZED, {"run_id": run_id, "exit_code": exit_code})


def merge_step(args, panel, tokenizer, step, adapter_path, final, history, summarize):
    directory = step_dir(args.output, step)
    adapter = adapter_identity(adapter_path, step=step, final=final, run_id=args.run_id)
    predictions = {}
    for index in range(args.shard_count):
        shard = directory / f"shard-{index:05d}"
        receipt = read_json(shard / "complete.json")
        binding = receipt["binding"]
        if (binding["panel"] != panel_binding(panel) or binding["adapter"] != adapter
                or binding["shard_index"] != index or binding["shard_count"] != args.shard_count
                or sha256_file(shard / "predictions.jsonl") != receipt["predictions_sha256"]):
            raise ValueError(f"Alarm shard {index} belongs to another request or changed")
        for line in (shard / "predictions.jsonl").read_text().splitlines():
            prediction = json.loads(line)
            predictions[prediction["record_id"]] = prediction
    report = summarize(panel, predictions, tokenizer=tokenizer,
                       previous_report=history[-1] if history else None, previous_reports=history)
    report.update(step=step, is_final=final, run_id=args.run_id, adapter=adapter,
                  alarm_schema=SCHEMA, runner_sha256=sha256_file(Path(__file__)))
    write_json(directory / "report.json", report)
    log("s1_alarm_report", step=step, final=final, **report["generation_metrics"])
    return report


def coordinate(args):
    from transformers import AutoTokenizer
    from scripts.world_model_comparison_alarm_metrics import summarize_alarm_predictions
    from scripts.world_model_comparison_tracking import publish_alarm_metrics
    # Import the scorer now; its first use would otherwise read the checkout mid-run.
    import scripts.evaluate_world_model_s1  # noqa: F401
    import scripts.world_model_s1_eval_common  # noqa: F401
    if args.publish_wandb:
        import wandb  # noqa: F401

    panel = load_panel(args)
    tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_path), local_files_only=True)
    write_json(args.output / "panel.json", {"panel_id": panel.panel_id, "binding": panel_binding(panel),
                                            "settings": panel.settings, "runner_sha256": sha256_file(Path(__file__))})
    history = sorted((read_json(path) for path in args.output.glob("step-*/report.json")
                      if read_json(path).get("panel_identity", {}).get("panel_id") == panel.panel_id),
                     key=lambda report: report["step"])
    settled = {report["step"] for report in history}
    log("s1_alarm_coordinator_ready", panel_id=panel.panel_id, resumed_steps=sorted(settled))
    while True:
        finished, requests = alarm_requests(args.run_root, args.output)
        servers_gone = (args.output / SERVERS_EXITED).is_file()
        training_failed = finished is not None and finished["status"] != "complete"
        for step, adapter_path, final in requests:
            if step in settled:
                continue
            shards = [step_dir(args.output, step) / f"shard-{index:05d}" for index in range(args.shard_count)]
            complete = all((shard / "complete.json").is_file() for shard in shards)
            failed = [str(shard) for shard in shards if (shard / "failed.json").is_file()]
            if not complete and not failed and not servers_gone and not training_failed:
                break  # Servers work in step order; later steps cannot be ready first.
            settled.add(step)
            if not complete:
                write_json(step_dir(args.output, step) / "incomplete.json",
                           {"step": step, "failed_shards": failed, "servers_exited": servers_gone})
                log("s1_alarm_step_incomplete", step=step, failed_shards=len(failed))
                continue
            try:
                report = merge_step(args, panel, tokenizer, step, adapter_path, final, history,
                                    summarize_alarm_predictions)
            except Exception as error:
                write_json(step_dir(args.output, step) / "incomplete.json", {"step": step, "error": repr(error)})
                log("s1_alarm_merge_failed", step=step, error=repr(error))
                continue
            history.append(report)
            if args.publish_wandb:
                try:
                    logged = publish_alarm_metrics(report["generation_metrics"], step=step, run_id=args.run_id,
                        entity=args.wandb_entity, project=args.wandb_project, directory=step_dir(args.output, step))
                    write_json(step_dir(args.output, step) / "wandb_status.json", {"status": "complete", "logged": logged})
                except Exception as error:  # A W&B outage must not end the alarm.
                    write_json(step_dir(args.output, step) / "wandb_status.json",
                               {"status": "failed", "error": repr(error)})
                    log("s1_alarm_publish_failed", step=step, error=repr(error))
        if finished is not None and (training_failed or servers_gone or finished["final_step"] in settled):
            break
        time.sleep(args.poll_seconds)
    if args.publish_wandb:
        finalize_run(run_id=args.run_id, entity=args.wandb_entity, project=args.wandb_project,
                     directory=args.output, exit_code=0 if finished["status"] == "complete" else 1)
    log("s1_alarm_coordinator_exit", settled=sorted(settled))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("serve", "coordinate", "finalize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--run-root", type=Path)
    parser.add_argument("--matrix", type=Path)
    parser.add_argument("--matrix-sha256")
    parser.add_argument("--baseline-config-sha256")
    parser.add_argument("--tokenizer-path", type=Path)
    parser.add_argument("--shard-count", type=int)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--base-model-path", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--publish-wandb", action="store_true")
    parser.add_argument("--exit-code", type=int)
    parser.add_argument("--wandb-entity", default="jail-ai")
    parser.add_argument("--wandb-project", default="mentor-sft")
    args = parser.parse_args(argv)
    required = {"serve": ("run_root", "matrix", "matrix_sha256", "baseline_config_sha256", "tokenizer_path",
                          "shard_count", "shard_index", "base_model_path"),
                "coordinate": ("run_root", "matrix", "matrix_sha256", "baseline_config_sha256",
                               "tokenizer_path", "shard_count"),
                "finalize": ("exit_code",)}[args.action]
    missing = [f"--{name.replace('_', '-')}" for name in required if getattr(args, name) is None]
    if missing:
        parser.error(f"{args.action} requires {' '.join(missing)}")
    if args.shard_count is not None and args.shard_count < 1:
        parser.error("the shard count must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.action == "finalize":
        finalize_run(run_id=args.run_id, entity=args.wandb_entity, project=args.wandb_project,
                     directory=args.output, exit_code=args.exit_code)
    else:
        (serve if args.action == "serve" else coordinate)(args)


if __name__ == "__main__":
    main()
