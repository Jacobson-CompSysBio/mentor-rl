#!/usr/bin/env python3
"""Freeze committed comparison code and queue the requested GPT S1/eval chain.

Receipts are written beside this script. No existing snapshot or checkpoint is
modified. Inkling uses the same snapshot with its own qualification dependencies.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREVIOUS = ROOT / "diagnostics/model_comparison_production/tp184_transition/production_plan.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def freeze():
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    snapshot = ROOT.parent / f"mentor-rl-model-comparison-recovery-{stamp}"
    snapshot.mkdir()
    with tempfile.TemporaryFile() as archive:
        subprocess.run(["git", "archive", commit], cwd=ROOT, stdout=archive, check=True)
        archive.seek(0)
        with tarfile.open(fileobj=archive) as source:
            source.extractall(snapshot, filter="data")
    links = {"data": ROOT / "data", "logs": ROOT / "logs", ".env": ROOT / ".env",
             "models": ROOT.parent / "models"}
    hashes = {str(p.relative_to(snapshot)): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    for name, target in links.items():
        (snapshot / name).symlink_to(target, target_is_directory=name != ".env")
    code = """
import json
from pathlib import Path
from scripts.train_sft_s0_zero3 import code_identity
from scripts.world_model_comparison_tracking import tracking_identity
from scripts.world_model_s0_zero3 import load_matrix,cache_location,read_cache
contracts={}
for stage in ('s0','s1','s2'):
    matrix,baseline=load_matrix(Path(f'config/world_model_{stage}_model_comparison.json'))
    contracts[stage]={}
    for model in ('gpt_oss_120b','inkling'):
        path,identity=cache_location(matrix,baseline,model)
        read_cache(matrix,baseline,model,verify_files=False)
        contracts[stage][model]={'key':path.name,'path':str(path.resolve()),'identity':identity}
print(json.dumps({'cache_contracts':contracts,'trainer_code_sha256':code_identity(),
                  'tracking_contract':tracking_identity()}))
"""
    contracts = json.loads(subprocess.check_output([sys.executable, "-B", "-c", code], cwd=snapshot, text=True))
    identity = dict(schema_version="mentor-rl-tp184-snapshot-v1", kind="training",
        snapshot_path=str(snapshot), source_repository=str(ROOT), source_git_commit=commit,
        created_at_utc=datetime.now(timezone.utc).isoformat(), file_sha256=hashes,
        symlinks={name: str(path) for name, path in links.items()},
        secret_policy=".env is symlinked only; never copied or hashed", **contracts)
    write_new(snapshot / "snapshot_identity.json", identity)
    receipt = dict(snapshot=str(snapshot), snapshot_identity_sha256=sha(snapshot / "snapshot_identity.json"),
                   source_git_commit=commit, created_at_utc=identity["created_at_utc"])
    write_new(HERE / "snapshot.json", receipt)
    return receipt


def submit_gpt():
    if (HERE / "gpt_submissions.json").exists():
        raise ValueError("GPT submission receipt already exists; refusing duplicate training")
    receipt = json.loads((HERE / "snapshot.json").read_text())
    snapshot = Path(receipt["snapshot"])
    identity = json.loads((snapshot / "snapshot_identity.json").read_text())
    previous = json.loads(PREVIOUS.read_text())
    output = Path(previous["output_root"])
    parent = output / "oss120b-s0-full/s0"
    export = parent / "training/export-checkpoint-step-000270"
    report = parent / "validation-s0/report.json"
    summary = json.loads((parent / "training/training_summary.json").read_text())
    metrics = json.loads(report.read_text())["metrics"]
    if (not summary["completed_training"] or summary["best_tag"] != "checkpoint-step-000270"
            or not metrics["gate"]["passed"]
            or metrics["checkpoint_identity_sha256"] != sha(export / "comparison_export.json")):
        raise ValueError("S0 parent is not the completed, selected, gate-passing export")
    selection = dict(export_dir=str(export), checkpoint=summary["best_tag"],
                     selection="lowest_validation_assistant_loss", completed_training=True)
    if (parent / "selection.json").exists():
        if json.loads((parent / "selection.json").read_text()) != selection:
            raise ValueError("S0 selection already identifies another export")
    else:
        write_new(parent / "selection.json", selection)
    plan = {key: previous[key] for key in ("evaluation", "max_evaluation_allocations",
        "max_alarm_drain_allocations", "generation_alarms", "cache_dependencies")}
    plan.update(schema_version="mentor-rl-tp184-production-plan-v1", snapshot=str(snapshot),
        source_git_commit=receipt["source_git_commit"], output_root=str(output),
        source_sha256=dict(identity["file_sha256"], snapshot_identity=receipt["snapshot_identity_sha256"]),
        arms=["oss120b-s0-full"], requested_runs=[dict(stage="s1", method_id="oss120b-s1-full")],
        training_walltime_hours={"oss120b-s1-full": 12}, max_training_allocations=1,
        evaluation_submission="explicit", sealed_test_opened=False,
        parent_export_receipt_sha256=sha(export / "comparison_export.json"),
        parent_validation_report_sha256=sha(report))
    plan["source_sha256"].pop("snapshot_identity")
    plan["source_sha256"]["snapshot_identity.json"] = receipt["snapshot_identity_sha256"]
    plan_path = HERE / "gpt_s1_plan.json"
    write_new(plan_path, plan)
    code = """
from pathlib import Path
import sys
from scripts.world_model_comparison_pipeline import verify_plan,submit
p=Path(sys.argv[1]);plan=verify_plan(p)
submit(p,plan,'oss120b-s0-full','s1','train')
"""
    training = subprocess.check_output([sys.executable, "-B", "-c", code, str(plan_path)],
                                       cwd=snapshot, text=True)
    train_id = json.loads(training.strip().splitlines()[-1])["submitted"]
    jobs = dict(training=dict(job_id=train_id, plan=str(plan_path), submission=training.strip()))
    write_new(HERE / "gpt_submissions.json", jobs)
    stage_dir = output / "oss120b-s0-full/s1"
    for split, evaluated in (("validation", "s1"), ("test", "s0"), ("test", "s1")):
        dependency = train_id if split == "validation" else jobs["validation_s1"]["job_id"]
        environment = dict(os.environ, STAGE="s1", METHOD_ID="oss120b-s1-full",
            TRAINING_DIR=str(stage_dir / "training"), SPLIT=split, EVALUATED_STAGE=evaluated,
            OUTPUT_DIR=str(stage_dir / f"{split}-{evaluated}"), NODES_PER_REPLICA="1",
            VALIDATION_REPORT="" if split == "validation" else str(stage_dir / "validation-s1/report.json"),
            WANDB_MODE="disabled")
        environment.pop("EXPORT_DIR", None)
        command = ["sbatch", "--parsable", "--nodes=64", "--ntasks=512", "--time=02:00:00",
            f"--job-name=cmp_oss120b-s1-full_{split}_{evaluated}",
            f"--dependency=afterok:{dependency}", "--export=ALL",
            "world_model_comparison_validation_eval.slurm"]
        result = subprocess.run(command, cwd=snapshot, env=environment, check=True, capture_output=True, text=True)
        job_id = result.stdout.strip().split(";", 1)[0]
        if not job_id.isdigit():
            raise ValueError(f"Unexpected scheduler response: {result.stdout}")
        jobs[f"{split}_{evaluated}"] = dict(job_id=job_id, dependency=dependency, command=command,
            source_git_commit=receipt["source_git_commit"], snapshot=str(snapshot),
            submitted_at_utc=datetime.now(timezone.utc).isoformat())
        (HERE / "gpt_submissions.json").write_text(json.dumps(jobs, indent=2) + "\n")
    return jobs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "submit-gpt"))
    args = parser.parse_args()
    print(json.dumps(freeze() if args.action == "freeze" else submit_gpt(), indent=2))
