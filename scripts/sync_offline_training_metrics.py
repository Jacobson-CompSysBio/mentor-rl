#!/usr/bin/env python3
"""Publish training metrics that the offline W&B fallback kept local.

When a training allocation cannot reach W&B at start, the trainer runs on an
offline W&B run (scripts/wandb_offline_fallback/sitecustomize.py) and still
writes every train/eval loss line to <training>/metrics.jsonl. After the
training step, world_model_comparison_pipeline.slurm runs this script. It joins
the training run as a secondary shared-mode writer, as the generation alarm and
final-eval publishers do, and logs each saved metric whose global_step is newer
than the newest value W&B already has for that metric. Nothing is published
twice, so a failed sync can simply be rerun by hand:

    python scripts/sync_offline_training_metrics.py --training-dir RUN/s1/training [--dry-run]

Without a fallback record (wandb_offline_fallback-<job>.json) it does nothing.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.world_model_comparison_tracking import STEP, TRAIN_METRICS, _define_metrics, _wandb, metric_values


def saved_metrics(training):
    """The trainer's logged values by step; a step redone after a crash keeps its newest line."""
    lines = {}
    for line in (training / "metrics.jsonl").read_text().splitlines():
        record = json.loads(line)
        step = record.get("step")
        values = metric_values(record, step) if type(step) is int else {}
        if values:
            lines.setdefault(step, {}).update(values)
    return [lines[step] for step in sorted(lines)]


def newest_published(api_run):
    """Highest global_step W&B holds for each training metric."""
    newest = {}
    for name in TRAIN_METRICS:
        steps = [row[STEP] for row in api_run.scan_history(keys=[STEP, name], page_size=1000)
                 if row.get(name) is not None and row.get(STEP) is not None]
        newest[name] = max(steps, default=-1)
    return newest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="print what would be published")
    args = parser.parse_args()
    training = args.training_dir.resolve()
    pending = [path for path in sorted(training.glob("wandb_offline_fallback-*.json"))
               if json.loads(path.read_text()).get("synced") is not True]
    if not pending:
        print("No unsynced offline W&B fallback in this run")
        return
    records = [json.loads(path.read_text()) for path in pending]
    targets = {(record["entity"], record["project"], record["run_id"]) for record in records}
    if len(targets) != 1 or None in next(iter(targets)):
        raise ValueError("Offline fallback records must name one W&B run")
    entity, project, run_id = targets.pop()
    wandb = _wandb()
    newest = newest_published(wandb.Api(timeout=60).run(f"{entity}/{project}/{run_id}"))
    rows = []
    for values in saved_metrics(training):
        step = values[STEP]
        missing = {name: value for name, value in values.items() if name != STEP and step > newest[name]}
        if missing:
            rows.append({STEP: step, **missing})
    print(json.dumps({"run": f"{entity}/{project}/{run_id}", "rows_to_publish": len(rows),
                      "steps": [row[STEP] for row in rows]}))
    if args.dry_run:
        return
    if rows:
        run = wandb.init(entity=entity, project=project, id=run_id, mode="shared", dir=str(training),
            settings=wandb.Settings(x_primary=False, x_label="offline-sync", x_disable_stats=True,
                                    console="off", x_update_finish_state=False))
        try:
            _define_metrics(run)
            for row in rows:
                run.log(row)
        finally:
            run.finish()
    synced_at = datetime.now(timezone.utc).isoformat()
    for path, record in zip(pending, records):
        path.write_text(json.dumps(dict(record, synced=True, synced_at_utc=synced_at,
                                        published_rows=len(rows)), indent=2) + "\n")


if __name__ == "__main__":
    main()
