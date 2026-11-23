"""Check S2 launch guards without contacting Slurm or loading GPU libraries."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


REPO = Path(__file__).resolve().parents[1]


@pytest.fixture
def launcher_repo(tmp_path: Path, monkeypatch) -> Path:
    """Provide a trusted validator fixture and poison every scheduler command."""
    monkeypatch.setenv("WANDB_API_KEY", "fixture-test-key")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "config").mkdir()
    for name in ("world_model_s2_v2_nl.slurm", "world_model_s2_v2_nl_check.slurm",
                 "world_model_s2_v2_nl_prepare.slurm", "world_model_s2_v2_nl_eval.slurm",
                 "scripts/submit_world_model_s2_v2_nl.sh"):
        shutil.copyfile(REPO / name, tmp_path / name)
    (tmp_path / "config/world_model_s2_120b_training_v2_nl_184n.json").write_text("{}\n")
    (tmp_path / "scripts/validate_world_model_s2_v2_nl_train_contract.py").write_text(
        "import hashlib, pathlib, shlex, sys\n"
        "root=pathlib.Path(sys.argv[1]); config=root/sys.argv[2]\n"
        "values={'S0_RUN_CONFIG_SHA256':hashlib.sha256(config.read_bytes()).hexdigest(),"
        "'REQUESTED_PARTITION':'batch','REQUESTED_WALLTIME':'10:00:00',"
        "'NUM_NODES':'184','RANKS_PER_NODE':'8','WORLD_SIZE_EXPECTED':'1472',"
        "'S0_METHOD_ID':'fixture-lora','OUTPUT_ROOT':str(root/'checkpoints')}\n"
        "for k,v in values.items(): print(k+'='+shlex.quote(v))\n"
    )
    (tmp_path / "scripts/validate_world_model_s2_eval_contract_v2_nl.py").write_text(
        "import json, pathlib, sys\n"
        "assert sys.argv[-1]=='--prepare-only', 'Unsafe evaluation validation'\n"
        "root=pathlib.Path(sys.argv[1])\n"
        "(root/'eval_prepare_args.json').write_text(json.dumps(sys.argv[2:]))\n"
    )
    eval_source = tmp_path / "world_model_s2_v2_nl_eval.slurm"
    (tmp_path / "config/world_model_s2_120b_test_v2_nl_512n.json").write_text(json.dumps({
        "implementation_files": [{"path": eval_source.name,
                                  "sha256": hashlib.sha256(eval_source.read_bytes()).hexdigest()}]}))
    binary_dir = tmp_path / "bin"
    binary_dir.mkdir()
    for name in ("sbatch", "srun", "scontrol"):
        target = binary_dir / name
        target.write_text('#!/bin/bash\necho "Unexpected scheduler access" >&2\nexit 99\n')
        target.chmod(0o755)
    return tmp_path


def run_launcher(root: Path, **overrides: str) -> subprocess.CompletedProcess[str]:
    """Run the real shell guards against the fixture's shell-safe contract."""
    env = {
        **os.environ,
        "S2_PYTHON": sys.executable,
        "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
        "CONTRACT_ONLY": "1",
        "PREPARE_DATA_ONLY": "0",
    }
    for key in ("EXPECTED_RUN_CONFIG_SHA256", "SLURM_SUBMIT_DIR", "S2_RESUME_CHECKPOINT"):
        env.pop(key, None)
    env.update(overrides)
    return subprocess.run(
        ["bash", "world_model_s2_v2_nl.slurm"], cwd=root, env=env, text=True,
        capture_output=True, check=False,
    )


def test_contract_only_does_not_touch_scheduler(launcher_repo: Path) -> None:
    result = run_launcher(launcher_repo)
    assert result.returncode == 0, result.stderr
    assert "No GPU work or Slurm job ran" in result.stdout
    assert not (launcher_repo / "checkpoints").exists()


def test_model_staging_defaults_to_one_allocation_wide_wave() -> None:
    """Keep the 184-node production launch out of sequential staging waves."""
    source = (REPO / "world_model_s2_v2_nl.slurm").read_text()
    assert 'MODEL_STAGE_WAVE_SIZE="${MODEL_STAGE_WAVE_SIZE:-${NUM_NODES}}"' in source
    assert "MODEL_STAGE_WAVE_SIZE=4" not in source
    assert "first += MODEL_STAGE_WAVE_SIZE" in source


def test_changed_queued_config_is_rejected_before_validation(launcher_repo: Path) -> None:
    result = run_launcher(launcher_repo, EXPECTED_RUN_CONFIG_SHA256="0" * 64)
    assert result.returncode == 2
    assert "queued run config identity changed" in result.stderr


def test_production_requires_sealed_config_identity(launcher_repo: Path) -> None:
    result = run_launcher(launcher_repo, CONTRACT_ONLY="0")
    assert result.returncode == 2
    assert "EXPECTED_RUN_CONFIG_SHA256 is required" in result.stderr


def test_wrong_allocation_is_rejected_before_gpu_setup(launcher_repo: Path) -> None:
    config = launcher_repo / "config/world_model_s2_120b_training_v2_nl_184n.json"
    result = run_launcher(
        launcher_repo, CONTRACT_ONLY="0", SLURM_JOB_ID="123",
        SLURM_NNODES="32", SLURM_NTASKS="256",
        EXPECTED_RUN_CONFIG_SHA256=hashlib.sha256(config.read_bytes()).hexdigest(),
    )
    assert result.returncode == 2
    assert "allocation node/rank count differs" in result.stderr


def test_resume_check_requires_complete_same_topology(launcher_repo: Path) -> None:
    checkpoint = launcher_repo / "checkpoints/slurm-1/checkpoint-200"
    checkpoint.mkdir(parents=True)
    for name in ("CHECKPOINT_COMPLETE", "training_state.json", "scheduler.pt"):
        (checkpoint / name).write_text("fixture\n")
    manifest = checkpoint / "tp_adapter_manifest.json"
    manifest.write_text(json.dumps({"topology": {"world_size": 256}}))
    result = run_launcher(launcher_repo, S2_RESUME_CHECKPOINT=str(checkpoint))
    assert result.returncode != 0
    assert "original 184-node topology" in result.stderr
    config = launcher_repo / "config/world_model_s2_120b_training_v2_nl_184n.json"
    manifest.write_text(json.dumps({
        "topology": {"world_size": 1472},
        "identity": {"run_id": "original-s2-run", "run_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()},
    }))
    result = run_launcher(launcher_repo, S2_RESUME_CHECKPOINT=str(checkpoint))
    assert result.returncode == 0, result.stderr


def test_submission_helper_defaults_to_check(launcher_repo: Path) -> None:
    env = {**os.environ, "S2_PYTHON": sys.executable, "PATH": f"{launcher_repo / 'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(
        ["bash", "scripts/submit_world_model_s2_v2_nl.sh"], cwd=launcher_repo,
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "No job submitted" in result.stdout
    assert json.loads((launcher_repo / "eval_prepare_args.json").read_text())[-1] == "--prepare-only"
    assert not (launcher_repo / "data").exists()


def test_explicit_submit_seals_inputs_and_queues_dependent_evaluation(launcher_repo: Path) -> None:
    """Prepared-cache submission binds both recipes and uses afterok for eval."""
    config = launcher_repo / "config/world_model_s2_120b_training_v2_nl_184n.json"
    source = launcher_repo / "world_model_s2_v2_nl.slurm"
    config.write_text(json.dumps({"implementation_files": [{
        "path": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
    }]}))
    preparation = launcher_repo / "data/world_model_v4/cache/s2_training_v2_nl_184n/preparation"
    preparation.mkdir(parents=True)
    (preparation / "data_preparation.json").write_text(json.dumps({
        "status": "complete", "run_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "cache_files": [str(source)],
    }))
    scheduler = launcher_repo / "bin/sbatch"
    scheduler.write_text(
        f"#!{sys.executable}\n"
        "import json,os,pathlib,sys\n"
        "p=pathlib.Path('scheduler_calls.json')\n"
        "calls=json.loads(p.read_text()) if p.exists() else []\n"
        "calls.append({'args':sys.argv[1:],'modes':[os.environ['CONTRACT_ONLY'],os.environ['PREPARE_DATA_ONLY']]})\n"
        "p.write_text(json.dumps(calls));print(12344+len(calls))\n")
    scheduler.chmod(0o755)
    env = {**os.environ, "S2_PYTHON": sys.executable, "PATH": f"{launcher_repo / 'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    env.update(CONTRACT_ONLY="1", PREPARE_DATA_ONLY="1")
    result = subprocess.run(
        ["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit"], cwd=launcher_repo,
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    calls = json.loads((launcher_repo / "scheduler_calls.json").read_text())
    assert len(calls) == 2
    assert {"--nodes=184", "--ntasks=1472", "--partition=batch", "--time=10:00:00"} <= set(calls[0]['args'])
    assert all(call['modes'] == ['0', '0'] for call in calls)
    assert calls[1]['args'][-1] == 'world_model_s2_v2_nl_eval.slurm'
    assert '--dependency=afterok:12345' in calls[1]['args']
    reports = list((launcher_repo / "data/world_model_v4/launch_reports/s2_v2_nl_184n").glob("prepared-*/preparation.json"))
    assert len(reports) == 1
    receipt = json.loads(reports[0].read_text())
    assert receipt["submitted"] is True and receipt["job_id"] == "12345"
    assert receipt['jobs'] == [
        {'role': 'train', 'job_id': '12345', 'dependency': None},
        {'role': 'eval', 'job_id': '12346', 'dependency': 'afterok:12345'}]
    assert receipt["run_config_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert (reports[0].parent / "sources/world_model_s2_v2_nl.slurm").read_bytes() == source.read_bytes()
    eval_config = launcher_repo / 'config/world_model_s2_120b_test_v2_nl_512n.json'
    assert receipt['evaluation_config'] == {'path': str(eval_config.relative_to(launcher_repo)),
                                           'sha256': hashlib.sha256(eval_config.read_bytes()).hexdigest()}
    assert (reports[0].parent / 'sources' / eval_config.relative_to(launcher_repo)).read_bytes() == eval_config.read_bytes()


def test_stale_cache_is_rejected_before_submission(launcher_repo: Path) -> None:
    preparation = launcher_repo / "data/world_model_v4/cache/s2_training_v2_nl_184n/preparation"
    preparation.mkdir(parents=True)
    (preparation / "data_preparation.json").write_text(json.dumps({
        "status": "complete", "run_config_sha256": "0" * 64,
        "cache_files": [str(launcher_repo / "world_model_s2_v2_nl.slurm")],
    }))
    env = {**os.environ, "S2_PYTHON": sys.executable, "PATH": f"{launcher_repo / 'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(
        ["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit"], cwd=launcher_repo,
        env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "Prepared S2 cache is stale or incomplete" in result.stderr
    assert not (launcher_repo / "data/world_model_v4/launch_reports").exists()


@pytest.mark.parametrize("old_version", ["v2", "v2_retry1"])
def test_old_json_caches_cannot_satisfy_nl_preparation(launcher_repo: Path, old_version: str) -> None:
    """Matching metadata must not redirect the prose run to either JSON cache."""
    config = launcher_repo / "config/world_model_s2_120b_training_v2_nl_184n.json"
    old_preparation = launcher_repo / f"data/world_model_v4/cache/s2_training_{old_version}_184n/preparation"
    old_preparation.mkdir(parents=True)
    receipt = old_preparation / "data_preparation.json"
    receipt.write_text(json.dumps({
        "status": "complete", "run_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "cache_files": [str(launcher_repo / "world_model_s2_v2_nl.slurm")],
    }))
    before = receipt.read_bytes()
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo / 'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(
        ["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit"],
        cwd=launcher_repo, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode != 0
    assert "Run --prepare first" in result.stderr
    assert receipt.read_bytes() == before
    assert not (launcher_repo / "data/world_model_v4/launch_reports").exists()


def test_pipeline_queues_four_dependent_jobs_without_local_preparation(launcher_repo: Path) -> None:
    """Queue CPU prerequisites and training with pinned inputs and afterok gates."""
    names = ["world_model_s2_v2_nl.slurm", "world_model_s2_v2_nl_check.slurm",
             "world_model_s2_v2_nl_prepare.slurm", "scripts/submit_world_model_s2_v2_nl.sh",
             "scripts/validate_world_model_s2_v2_nl_train_contract.py"]
    config = launcher_repo / "config/world_model_s2_120b_training_v2_nl_184n.json"
    config.write_text(json.dumps({"implementation_files": [
        {"path": name, "sha256": hashlib.sha256((launcher_repo/name).read_bytes()).hexdigest()}
        for name in names]}))
    scheduler = launcher_repo / "bin/sbatch"
    scheduler.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        "path=pathlib.Path('scheduler_calls.json')\n"
        "calls=json.loads(path.read_text()) if path.exists() else []\n"
        "calls.append({'args':sys.argv[1:], 'config_sha':os.environ['EXPECTED_RUN_CONFIG_SHA256'],"
        "'modes':[os.environ['CONTRACT_ONLY'],os.environ['PREPARE_DATA_ONLY']],"
        "'env':{k:os.environ.get(k) for k in ('RUN_CONFIG','S2_TRAIN_JOB_ID','EXPECTED_EVAL_CONFIG_SHA256','PREFLIGHT_ONLY','PUBLISH_WANDB','S2_RESUME_SHARDS_ROOT','S2_METHOD_ID','S2_GENERATION_ATTEMPTS')}})\n"
        "path.write_text(json.dumps(calls))\n"
        "print(str(42000+len(calls))+';frontier')\n"
    )
    scheduler.chmod(0o755)
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo/'bin'}:{os.environ['PATH']}",
           "CONTRACT_ONLY": "1", "PREPARE_DATA_ONLY": "1",
           "S2_METHOD_ID": "stale-method", "S2_GENERATION_ATTEMPTS": "99"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit-pipeline"],
        cwd=launcher_repo, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    calls = json.loads((launcher_repo/"scheduler_calls.json").read_text())
    assert len(calls) == 4
    assert calls[0]["args"][-1] == "world_model_s2_v2_nl_check.slurm"
    assert calls[1]["args"][-1] == "world_model_s2_v2_nl_prepare.slurm"
    assert "--dependency=afterok:42001" in calls[1]["args"]
    assert calls[2]["args"][-1] == "world_model_s2_v2_nl.slurm"
    assert {"--dependency=afterok:42002", "--nodes=184", "--ntasks=1472",
            "--partition=batch", "--time=10:00:00"} <= set(calls[2]["args"])
    assert calls[3]["args"][-1] == "world_model_s2_v2_nl_eval.slurm"
    assert "--dependency=afterok:42003" in calls[3]["args"]
    assert "--kill-on-invalid-dep=yes" in calls[3]["args"]
    eval_config = launcher_repo / "config/world_model_s2_120b_test_v2_nl_512n.json"
    assert calls[3]["env"] == {
        "RUN_CONFIG": str(eval_config.relative_to(launcher_repo)), "S2_TRAIN_JOB_ID": "42003",
        "EXPECTED_EVAL_CONFIG_SHA256": hashlib.sha256(eval_config.read_bytes()).hexdigest(),
        "PREFLIGHT_ONLY": "0", "PUBLISH_WANDB": "1", "S2_RESUME_SHARDS_ROOT": "",
        "S2_METHOD_ID": "oss120b-plain-base-tokenizer-lora-r32", "S2_GENERATION_ATTEMPTS": "2"}
    assert all(call["env"]["RUN_CONFIG"] == str(config.relative_to(launcher_repo)) for call in calls[:3])
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    assert all(call["config_sha"] == digest and call["modes"] == ["0", "0"] for call in calls)
    reports = list((launcher_repo/"data/world_model_v4/launch_reports/s2_v2_nl_184n").glob("prepared-*/preparation.json"))
    assert len(reports) == 1
    receipt = json.loads(reports[0].read_text())
    assert receipt["job_id"] == "42003"
    assert receipt["jobs"] == [
        {"role": "check", "job_id": "42001", "dependency": None},
        {"role": "prepare", "job_id": "42002", "dependency": "afterok:42001"},
        {"role": "train", "job_id": "42003", "dependency": "afterok:42002"},
        {"role": "eval", "job_id": "42004", "dependency": "afterok:42003"},
    ]
    assert not (launcher_repo/"data/world_model_v4/cache").exists()


@pytest.mark.parametrize("continuation", [False, True])
@pytest.mark.parametrize("failed_role", ["prepare", "eval"])
def test_partial_submission_resumes_without_duplicate_jobs(launcher_repo, continuation, failed_role):
    """A failed RPC preserves successes and correctly binds resumed eval output."""
    config = launcher_repo / "config/world_model_s2_120b_training_v2_nl_184n.json"
    source = launcher_repo / "world_model_s2_v2_nl.slurm"
    config.write_text(json.dumps({"implementation_files": [{
        "path": source.name, "sha256": hashlib.sha256(source.read_bytes()).hexdigest()}]}))
    scheduler = launcher_repo / "bin/sbatch"
    scheduler.write_text(
        f"#!{sys.executable}\n"
        "import json,os,pathlib,sys\n"
        "p=pathlib.Path('scheduler_calls.json')\n"
        "calls=json.loads(p.read_text()) if p.exists() else []\n"
        "calls.append({'args':sys.argv[1:], 'checkpoint_job':os.environ.get('S2_TRAIN_JOB_ID')});p.write_text(json.dumps(calls))\n"
        "failed=pathlib.Path('failed_once')\n"
        f"if sys.argv[-1]=='world_model_s2_v2_nl_{failed_role}.slurm' and not failed.exists():\n"
        "    failed.touch();raise SystemExit(17)\n"
        "print(51000+len(calls))\n")
    scheduler.chmod(0o755)
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo/'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    command = ["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit-pipeline"]
    if continuation:
        checkpoint = launcher_repo / "checkpoints/slurm-1/checkpoint-200"
        checkpoint.mkdir(parents=True)
        for name in ("CHECKPOINT_COMPLETE", "training_state.json", "scheduler.pt"):
            (checkpoint/name).write_text("fixture\n")
        (checkpoint/"tp_adapter_manifest.json").write_text(json.dumps({
            "topology": {"world_size": 1472}, "identity": {"run_id": "prior-s2-v2-run",
            "run_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest()}}))
        command += ["--resume", str(checkpoint)]
    first = subprocess.run(command, cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert first.returncode == 17, first.stderr
    reports = list((launcher_repo/"data/world_model_v4/launch_reports/s2_v2_nl_184n").glob("prepared-*/preparation.json"))
    assert len(reports) == 1
    initial_roles = [job['role'] for job in json.loads(reports[0].read_text())['jobs']]
    assert initial_roles == (['check'] if failed_role == 'prepare' else ['check', 'prepare', 'train'])
    resumed = subprocess.run(command + ["--resume-submission", str(reports[0])],
        cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert resumed.returncode == 0, resumed.stderr
    calls = json.loads((launcher_repo/"scheduler_calls.json").read_text())
    assert len(calls) == 5
    jobs = json.loads(reports[0].read_text())['jobs']
    assert [job['role'] for job in jobs] == ['check', 'prepare', 'train', 'eval']
    assert jobs[1]['dependency'] == 'afterok:' + jobs[0]['job_id']
    assert jobs[2]['dependency'] == 'afterok:' + jobs[1]['job_id']
    assert jobs[3]['dependency'] == 'afterok:' + jobs[2]['job_id']
    assert calls[-1]['args'][-1] == 'world_model_s2_v2_nl_eval.slurm'
    assert '--dependency=afterok:' + jobs[2]['job_id'] in calls[-1]['args']
    assert calls[-1]['checkpoint_job'] == ('1' if continuation else jobs[2]['job_id'])
    repeated = subprocess.run(command + ["--resume-submission", str(reports[0])],
        cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert repeated.returncode == 0, repeated.stderr
    assert json.loads((launcher_repo/"scheduler_calls.json").read_text()) == calls


def test_pipeline_validates_before_any_scheduler_submission(launcher_repo):
    validator = launcher_repo / "scripts/validate_world_model_s2_v2_nl_train_contract.py"
    validator.write_text("raise SystemExit('Corpus handoff incomplete')\n")
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo/'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit-pipeline"],
        cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "Corpus handoff incomplete" in result.stderr
    assert "Unexpected scheduler access" not in result.stderr
    assert not (launcher_repo/"data").exists()


def test_eval_prepare_failure_stops_before_any_scheduler_submission(launcher_repo):
    validator = launcher_repo / "scripts/validate_world_model_s2_eval_contract_v2_nl.py"
    validator.write_text("raise SystemExit('Evaluation handoff incomplete')\n")
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo/'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit-pipeline"],
        cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "Evaluation handoff incomplete" in result.stderr
    assert "Unexpected scheduler access" not in result.stderr
    assert not (launcher_repo / "data").exists()


def test_missing_wandb_key_stops_before_any_scheduler_submission(launcher_repo):
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo/'bin'}:{os.environ['PATH']}"}
    env.pop("SLURM_SUBMIT_DIR", None)
    env.pop("WANDB_API_KEY", None)
    result = subprocess.run(["bash", "scripts/submit_world_model_s2_v2_nl.sh", "--submit-pipeline"],
        cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "WANDB_API_KEY" in result.stderr
    assert "Unexpected scheduler access" not in result.stderr
    assert not (launcher_repo / "data").exists()


def test_changed_queued_eval_config_is_rejected_before_validation(launcher_repo):
    env = {**os.environ, "S2_PYTHON": sys.executable,
           "PATH": f"{launcher_repo/'bin'}:{os.environ['PATH']}",
           "S2_TRAIN_JOB_ID": "1", "EXPECTED_EVAL_CONFIG_SHA256": "0" * 64,
           "RUN_CONFIG": "config/world_model_s2_120b_test_v2_nl_512n.json"}
    env.pop("SLURM_SUBMIT_DIR", None)
    result = subprocess.run(["bash", "world_model_s2_v2_nl_eval.slurm"],
        cwd=launcher_repo, env=env, text=True, capture_output=True)
    assert result.returncode != 0
    assert "evaluation config changed after submission" in result.stderr
    assert not (launcher_repo / "eval_prepare_args.json").exists()
    assert not (launcher_repo / "data").exists()
