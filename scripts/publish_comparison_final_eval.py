#!/usr/bin/env python3
"""Publish a complete comparison evaluation's headline scores to its training W&B run.

The scorer's metrics.json names the run it scored (train_run_id). This joins
that run as a secondary shared-mode writer, the way the generation alarm does,
and logs eight numbers under final_eval/<evaluated stage>_<split>/, so the W&B
runs table compares arms on the same panel. Per-family and per-type detail
stays in metrics.json and on the curriculum dashboard.

The free-text summary is never scored here (AGENTS.md). S1 reports give
structured-answer accuracy directly, and S2-S4 reports give structured_accuracy
(status, result, continuation decision, provenance, blocked-reason presence,
and the exact tool calls all correct). S0's final_answer_exact compares only
the parsed structured payload (status, result, continuation decision); its
explanation is scored separately and is left out.

Only complete, non-diagnostic panels are published. The export directory must
be the one the panel scored: its receipt hash must equal the report's
checkpoint identity. A receipt, wandb_final_eval.json, is written next to
metrics.json, and an unchanged report is not published twice.

    python scripts/publish_comparison_final_eval.py \\
        --metrics OUTPUT_DIR/metrics.json --export-dir EXPORT_DIR [--dry-run]
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SCHEMA = "mentor-rl-comparison-final-eval-wandb-v1"
STEP = "final_eval_step"
RECEIPT = "wandb_final_eval.json"
# Report fields per evaluated stage: (structured accuracy, valid trajectory, exact tool calls).
FIELDS = {
    "s0": ("final_answer", "valid_tool_trajectory", "exact_tool_argument"),
    "s1": ("structured_answer_accuracy", "valid_trajectory", "exact_tool_arguments"),
    "s2": ("structured_accuracy", "valid_trajectory", "exact_tool_calls"),
    "s3": ("structured_accuracy", "valid_trajectory", "exact_tool_calls"),
    "s4": ("structured_accuracy", "valid_trajectory", "exact_tool_calls"),
}


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _count(section, name):
    """(correct, total) for one report rate; S0 names its rate *_accuracy and its total record_count."""
    correct = section.get(f"{name}_count", section.get(f"{name}_exact_count"))
    total = section.get(f"{name}_total", section.get("record_count", section.get("row_count")))
    if type(correct) is not int or type(total) is not int or total < 1 or not 0 <= correct <= total:
        raise ValueError(f"Report has no usable counts for {name}")
    return correct, total


def headline(metrics):
    """The eight published numbers for one complete panel."""
    stage = metrics.get("stage")
    if stage not in FIELDS:
        raise ValueError(f"No final-eval mapping for evaluated stage {stage!r}")
    if metrics.get("complete_coverage") is not True or metrics.get("diagnostic") is not False:
        raise ValueError("Only complete, non-diagnostic panels are published")
    accuracy, trajectory, tools = FIELDS[stage]
    correct, rows = _count(metrics["overall"], accuracy)
    rate = correct / rows
    family_rates = [_count(section, accuracy) for section in metrics.get("families", {}).values()
                    if section.get("record_count", section.get("row_count"))]
    values = {
        "structured_accuracy": rate,
        # Test-row sampling error only, not run-to-run training variance; 0 at 0% and 100%.
        "structured_accuracy_se": math.sqrt(rate * (1 - rate) / rows),
        "correct_rows": correct,
        "rows": rows,
        "worst_family_accuracy": min((c / t for c, t in family_rates), default=rate),
        "valid_trajectory_rate": _count(metrics["overall"], trajectory)[0] / rows,
        "exact_tool_calls": _count(metrics["overall"], tools)[0] / rows,
        "gate_passed": int(bool(metrics.get("gate", {}).get("passed"))),
    }
    for name, value in values.items():
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid final-eval value: {name}")
    return values


def prefix(metrics):
    return f"final_eval/{metrics['stage']}_{metrics['split']}"


def payload(metrics_path, export_dir):
    metrics_path, export_dir = Path(metrics_path).resolve(), Path(export_dir).resolve()
    metrics = json.loads(metrics_path.read_text())
    receipt = export_dir / "comparison_export.json"
    export = json.loads(receipt.read_text())
    if file_sha256(receipt) != metrics.get("checkpoint_identity_sha256"):
        raise ValueError("The export directory is not the checkpoint this report scored")
    run_id = metrics.get("train_run_id")
    if not isinstance(run_id, str) or not run_id or export.get("run_id") != run_id:
        raise ValueError("Report and export name different training runs")
    if type(export.get("step")) is not int:
        raise ValueError("Export receipt has no integer step")
    values = {f"{prefix(metrics)}/{name}": value for name, value in headline(metrics).items()}
    return {"schema_version": SCHEMA, "run_id": run_id, "method_id": metrics.get("method_id"),
            "evaluated_stage": metrics["stage"], "checkpoint_stage": metrics.get("checkpoint_stage"),
            "split": metrics["split"], "panel_id": metrics.get("test_panel_id"),
            "metrics": str(metrics_path), "metrics_sha256": file_sha256(metrics_path),
            "export_dir": str(export_dir), "step": export["step"], "values": values}


def publish(record, *, entity, project, directory=None):
    """Log the values to the existing run; never create a run.

    A secondary writer reopens a finished run as "running", and W&B merges its
    values into the run summary only when the run finishes again. So a run that
    was finished is completed again afterwards, as the generation alarm's
    coordinator does (finalize_shared_run); any other state is left alone.
    """
    from scripts.world_model_comparison_tracking import _wandb, finalize_shared_run
    wandb = _wandb()
    path = f"{entity}/{project}/{record['run_id']}"
    state = wandb.Api(timeout=60).run(path).state  # raises when the training run does not exist
    kwargs = {"dir": str(directory)} if directory is not None else {}
    run = wandb.init(entity=entity, project=project, id=record["run_id"], mode="shared", **kwargs,
        settings=wandb.Settings(x_primary=False, x_label="final-eval", x_disable_stats=True,
                                console="off", x_update_finish_state=False))
    try:
        run.define_metric(STEP, hidden=True)
        for name in record["values"]:
            run.define_metric(name, step_metric=STEP, step_sync=False)
        run.log({STEP: record["step"], **record["values"]})
    finally:
        run.finish()
    if state == "finished":
        finalize_shared_run(run_id=record["run_id"], entity=entity, project=project, directory=directory)
    return path, state


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--entity", default=os.environ.get("WANDB_ENTITY", "jail-ai"))
    parser.add_argument("--project", default=os.environ.get("WANDB_PROJECT", "mentor-sft"))
    parser.add_argument("--dry-run", action="store_true", help="print the values without publishing")
    parser.add_argument("--force", action="store_true", help="publish again although the receipt matches")
    args = parser.parse_args()
    record = payload(args.metrics, args.export_dir)
    receipt = Path(record["metrics"]).with_name(RECEIPT)
    if args.dry_run:
        print(json.dumps(record, indent=2))
        return
    if receipt.is_file() and not args.force:
        previous = json.loads(receipt.read_text())
        if previous.get("metrics_sha256") == record["metrics_sha256"]:
            print(f"Already published to {previous['wandb_run']}; pass --force to publish again")
            return
    record["wandb_run"], record["run_state_before"] = publish(
        record, entity=args.entity, project=args.project, directory=Path(record["metrics"]).parent)
    record["published_at_utc"] = datetime.now(timezone.utc).isoformat()
    temporary = receipt.with_name(receipt.name + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(receipt)
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
