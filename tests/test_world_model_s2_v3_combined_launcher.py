"""Exercise combined allocation guards and step failure handling without Slurm."""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = "world_model_s2_v3.slurm"
CONFIG = "config/world_model_s2_120b_training_v3_184n.json"


@pytest.fixture
def launch_repo(tmp_path):
    (tmp_path / "scripts").mkdir()
    (tmp_path / "config").mkdir()
    (tmp_path / "bin").mkdir()
    shutil.copyfile(ROOT / LAUNCHER, tmp_path / LAUNCHER)
    config = tmp_path / CONFIG
    config.write_text("{}\n")
    values = {
        "S0_RUN_CONFIG": str(config),
        "S0_RUN_CONFIG_SHA256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "S0_TRAINING_CODE_SHA256": "1" * 64,
        "REQUESTED_PARTITION": "batch", "REQUESTED_WALLTIME": "12:00:00",
        "NUM_NODES": "184", "RANKS_PER_NODE": "8", "WORLD_SIZE_EXPECTED": "1472",
        "ALLOCATION_NODES": "216", "ALARM_NODES": "32",
        "S0_METHOD_ID": "fixture-lora", "OUTPUT_ROOT": str(tmp_path / "checkpoints"),
        "MODEL_PATH": str(tmp_path / "model"),
    }
    (tmp_path / "scripts/validate_world_model_s2_v3_train_contract.py").write_text(
        "import shlex\nvalues=" + repr(values) + "\n"
        "for key,value in values.items(): print(key+'='+shlex.quote(value))\n"
    )
    preparation = tmp_path / "data/world_model_v4/cache/s2_training_v3_184n/preparation"
    preparation.mkdir(parents=True)
    (preparation / "data_preparation.json").write_text(json.dumps({
        "status": "complete", "run_config_sha256": values["S0_RUN_CONFIG_SHA256"],
        "cache_files": [str(config)],
    }))
    (tmp_path / "hosts").write_text("".join(f"node-{i:03d}\n" for i in range(216)))
    for name, body in {
        "scontrol": 'cat hosts\n',
        "module": 'echo "Stopped before GPU setup" >&2\nexit 88\n',
        "srun": 'echo "Unexpected GPU step" >&2\nexit 99\n',
        "sbatch": 'echo "Unexpected submission" >&2\nexit 99\n',
    }.items():
        path = tmp_path / "bin" / name
        path.write_text("#!/bin/bash\n" + body)
        path.chmod(0o755)
    return tmp_path


def run_launcher(root, **overrides):
    env = {key: value for key, value in os.environ.items()
           if not key.startswith(("SLURM_", "S2_", "BASH_FUNC_")) and key not in {"BASH_ENV", "ENV"}}
    env.update({
        "S2_PYTHON": sys.executable, "PATH": f"{root / 'bin'}:{os.environ['PATH']}",
        "CONTRACT_ONLY": "0", "PREPARE_DATA_ONLY": "0", "SLURM_JOB_ID": "123",
        "SLURM_NNODES": "216", "SLURM_NTASKS": "1728", "SLURM_NTASKS_PER_NODE": "8",
        "SLURM_JOB_PARTITION": "batch", "SLURM_JOB_NODELIST": "fixture-allocation",
        "EXPECTED_RUN_CONFIG_SHA256": hashlib.sha256((root / CONFIG).read_bytes()).hexdigest(),
    })
    env.update(overrides)
    return subprocess.run(["bash", LAUNCHER], cwd=root, env=env, capture_output=True, text=True)


def test_contract_only_avoids_allocation_and_run_creation(launch_repo):
    (launch_repo / "bin/scontrol").write_text("#!/bin/bash\nexit 99\n")
    result = run_launcher(launch_repo, CONTRACT_ONLY="1")
    assert result.returncode == 0, result.stderr
    assert "184 training + 32 alarm" in result.stdout
    assert not (launch_repo / "checkpoints").exists()


@pytest.mark.parametrize("overrides,message", [
    ({"EXPECTED_RUN_CONFIG_SHA256": "0" * 64}, "queued run config identity changed"),
    ({"EXPECTED_RUN_CONFIG_SHA256": ""}, "EXPECTED_RUN_CONFIG_SHA256 is required"),
    ({"SLURM_NNODES": "184", "SLURM_NTASKS": "1472"}, "allocation node/rank count differs"),
    ({"SLURM_NTASKS": "1472"}, "allocation node/rank count differs"),
])
def test_invalid_allocation_or_pin_stops_before_run_creation(launch_repo, overrides, message):
    result = run_launcher(launch_repo, **overrides)
    assert result.returncode == 2
    assert message in result.stderr
    assert not (launch_repo / "checkpoints").exists()


def test_allocation_is_partitioned_without_changing_training_topology(launch_repo):
    result = run_launcher(launch_repo)
    assert result.returncode == 88, result.stderr
    receipt = launch_repo / "checkpoints/slurm-123/run_contract/launch.env"
    values = dict(line.split("=", 1) for line in receipt.read_text().splitlines())
    train, alarm = values["training_nodelist"].split(","), values["alarm_nodelist"].split(",")
    assert train == [f"node-{i:03d}" for i in range(184)]
    assert alarm == [f"node-{i:03d}" for i in range(184, 216)]
    assert set(train).isdisjoint(alarm)
    assert values["allocation_nodes"] == "216"
    assert values["nodes"] == "184" and values["world_size"] == "1472"
    assert values["total_steps"] == "1371" and values["walltime"] == "12:00:00"


@pytest.mark.parametrize("fault,message", [("duplicate", "repeats a node"), ("missing", "node list is incomplete")])
def test_incomplete_or_duplicated_hosts_are_rejected(launch_repo, fault, message):
    hosts = (launch_repo / "hosts").read_text().splitlines()
    if fault == "duplicate":
        hosts[-1] = hosts[0]
    else:
        hosts.pop()
    (launch_repo / "hosts").write_text("\n".join(hosts) + "\n")
    result = run_launcher(launch_repo)
    assert result.returncode == 2 and message in result.stderr
    assert not (launch_repo / "checkpoints").exists()


def shell_function(name):
    source = (ROOT / LAUNCHER).read_text()
    return re.search(r"^" + name + r"\(\) \{\n.*?^\}", source, re.M | re.S)[0]


def test_alarm_failure_is_reported_without_changing_training_exit_status(tmp_path):
    """Run the real process-monitor loop with a failed alarm and mocked srun."""
    script = "\n".join([
        "set -euo pipefail",
        shell_function("observe_alarm"), shell_function("launch_training"),
        'srun() { printf "%s\\n" "$@" > srun.args; command sleep 0.06; return 37; }',
        'sleep() { command sleep 0.01; }',
        'TRAIN_HOSTS=node-a,node-b NUM_NODES=184 WORLD_SIZE_EXPECTED=1472 RANKS_PER_NODE=8',
        'TRAINER_PATH=unused train_args=() launch_receipt_dir=. RUN_CONTRACT_DIR=.',
        'alarm_status=""; (exit 42) & alarm_pid=$!',
        'command sleep 0.01',
        'status=0; launch_training || status=$?',
        'printf "%s\\n" "$status" "$alarm_status" > statuses',
    ])
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "statuses").read_text().splitlines() == ["37", "42"]
    assert (tmp_path / "validation_alarm_exit_code").read_text().strip() == "42"
    assert "training continues" in result.stderr
    assert {"--exact", "--nodelist=node-a,node-b", "--nodes=184", "--ntasks=1472"} <= set(
        (tmp_path / "srun.args").read_text().splitlines())


def test_all_training_steps_have_explicit_node_and_task_bounds():
    source = (ROOT / LAUNCHER).read_text().replace("\\\n", " ")
    commands = [line for line in source.splitlines() if line.strip().startswith("srun ")]
    assert len(commands) == 6
    for command in commands:
        assert "--exact" in command and "--nodes=" in command and "--ntasks=" in command
        assert '--nodelist="${TRAIN_HOSTS}"' in command or '-w "${HEAD_NODE}"' in command or '-w "${hosts}"' in command
