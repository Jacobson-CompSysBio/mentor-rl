#!/usr/bin/env python3
"""Resumable, sharded native-model evaluations and complete-panel scoring."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.world_model_s0_zero3 import load_matrix, select_arm
from scripts.world_model_s0_comparison import file_sha256
from scripts.world_model_comparison_pipeline import write_json
from scripts.world_model_comparison_eval import load_panel, generate_trajectory, score_panel, stable_sha256


def read_predictions(path):
    rows = {}
    if not path.is_file():
        return rows
    with path.open() as source:
        for line in source:
            item = json.loads(line)
            if item["record_id"] in rows:
                raise ValueError("Duplicate generated row")
            rows[item["record_id"]] = item["prediction"]
    return rows


def shard_identity(args, panel):
    return {"schema": "comparison-evaluation-shard-v1", "panel": panel.identity,
        "checkpoint_identity_sha256": file_sha256(args.export_dir / "comparison_export.json"),
        "replicas": args.replicas, "replica": args.replica,
        "diagnostic": bool(args.diagnostic or args.tiny_model),
        "runner_sha256": file_sha256(Path(__file__)),
        "inference_sha256": file_sha256(ROOT / "scripts/world_model_comparison_inference.py"),
        "tp_sha256": file_sha256(ROOT / "scripts/world_model_comparison_tp.py")}


def panel_for(args, matrix):
    sample = None if args.sample_rows is None else {"rows": args.sample_rows, "seed": args.sample_seed}
    return load_panel(matrix, args.evaluated_stage, args.split,
                      validation_report=args.validation_report, export_dir=args.export_dir, sample=sample)


def generate(args, matrix, arm):
    from scripts.world_model_comparison_inference import ComparisonInferenceBackend
    started = time.monotonic()
    backend = ComparisonInferenceBackend(matrix, arm, args.export_dir,
        tiny=args.tiny_model, diagnostic=args.diagnostic, cpu=args.cpu_smoke)
    if backend.rank != 0:
        backend.worker_loop()
        return
    try:
        panel = panel_for(args, matrix)
        identity = shard_identity(args, panel)
        prefix = args.output_dir / f"replica-{args.replica:04d}"
        identity_path = prefix.with_suffix(".identity.json")
        prediction_path = prefix.with_suffix(".jsonl")
        status_path = prefix.with_suffix(".status.json")
        if identity_path.is_file():
            if json.loads(identity_path.read_text()) != identity:
                raise ValueError("Cannot resume changed model/panel/generation code")
        else:
            if prediction_path.exists():
                raise ValueError("Unidentified existing predictions")
            write_json(identity_path, identity)
        ids = list(panel.questions)[args.replica::args.replicas]
        predictions = read_predictions(prediction_path)
        initial_count = len(predictions)
        if not set(predictions).issubset(ids):
            raise ValueError("Predictions belong to another shard")
        from scripts.run_world_model_s1_exact_generation import install_network_guard
        guard = install_network_guard()
        with prediction_path.open("a") as output:
            for record_id in ids:
                if record_id in predictions:
                    continue
                if args.run_seconds and time.monotonic() - started >= args.run_seconds:
                    break
                prediction = generate_trajectory(panel.stage, panel.questions[record_id], backend=backend,
                    model_name=arm["model"], settings=panel.settings, contract=panel.contract,
                    runtime=panel.runtime, fixture=panel.fixtures.get(record_id),
                    expected_split=panel.split, network_guarded=True)
                output.write(json.dumps({"record_id": record_id, "prediction": prediction}, ensure_ascii=False, allow_nan=False) + "\n")
                output.flush()
                predictions[record_id] = prediction
                if len(predictions) % 10 == 0:
                    print(json.dumps({"replica": args.replica, "completed": len(predictions), "total": len(ids),
                                      "elapsed_seconds": time.monotonic()-started}), flush=True)
        write_json(status_path, {"identity_sha256": stable_sha256(identity), "complete": set(predictions) == set(ids),
            "completed_rows": len(predictions), "expected_rows": len(ids),
            "invocation_completed_rows": len(predictions) - initial_count,
            "predictions_sha256": file_sha256(prediction_path), "network_guard": guard,
            "elapsed_seconds": time.monotonic() - started})
    finally:
        backend.close()


def merge(args, matrix):
    panel = panel_for(args, matrix)
    predictions, manifests, incomplete = {}, [], []
    for replica in range(args.replicas):
        args.replica = replica
        prefix = args.output_dir / f"replica-{replica:04d}"
        identity = shard_identity(args, panel)
        if json.loads(prefix.with_suffix(".identity.json").read_text()) != identity:
            raise ValueError("Evaluation shard identity changed")
        status = json.loads(prefix.with_suffix(".status.json").read_text())
        prediction_path = prefix.with_suffix(".jsonl")
        if (status["identity_sha256"] != stable_sha256(identity)
                or status["predictions_sha256"] != file_sha256(prediction_path)):
            raise ValueError("Evaluation shard content changed after completion")
        rows = read_predictions(prediction_path)
        expected = set(list(panel.questions)[replica::args.replicas])
        if not set(rows).issubset(expected) or set(rows) & set(predictions):
            raise ValueError("Unknown or duplicate prediction rows across shards")
        complete = set(rows) == expected
        if status["complete"] is not complete or status["completed_rows"] != len(rows):
            raise ValueError("Evaluation shard coverage receipt is incorrect")
        if not complete:
            if status.get("invocation_completed_rows", 0) < 1:
                raise ValueError("Evaluation allocation completed no new rows; inspect startup/throughput before resubmission")
            incomplete.append(replica)
        predictions.update(rows)
        manifests.append(dict(identity=identity, status=status))
    if incomplete:
        write_json(args.output_dir / "merge_status.json", {"complete": False, "incomplete_replicas": incomplete,
            "completed_rows": len(predictions), "expected_rows": len(panel.questions)})
        return
    report, metrics = score_panel(panel, predictions, export_dir=args.export_dir,
        generation_manifest={"shards": manifests, "decoder": "resident_tp_greedy_cached"},
        diagnostic=args.diagnostic or args.tiny_model)
    write_json(args.output_dir / "report.json", report)
    write_json(args.output_dir / "metrics.json", metrics)
    write_json(args.output_dir / "merge_status.json", {"complete": True,
        "gate_passed": metrics["gate"]["passed"], "rows": len(predictions),
        "metrics_sha256": file_sha256(args.output_dir / "metrics.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--method-id", required=True)
    parser.add_argument("--export-dir", type=Path, required=True)
    parser.add_argument("--evaluated-stage", choices=("s0", "s1", "s2", "s3", "s4"), required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--validation-report", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--replica", type=int, default=0)
    parser.add_argument("--run-seconds", type=int)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--tiny-model", action="store_true")
    parser.add_argument("--cpu-smoke", action="store_true")
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--sample-rows", type=int,
                        help="Score a stratified sample of this many sealed test rows (see stratified_sample)")
    parser.add_argument("--sample-seed", type=int, default=0)
    args = parser.parse_args()
    if args.replicas < 1 or not 0 <= args.replica < args.replicas:
        parser.error("Invalid replica index/count")
    if args.cpu_smoke and not args.tiny_model:
        parser.error("CPU inference is only a tiny smoke test")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    matrix, _ = load_matrix(args.config)
    arm = select_arm(matrix, args.method_id)
    (merge(args, matrix) if args.merge else generate(args, matrix, arm))


if __name__ == "__main__":
    main()
