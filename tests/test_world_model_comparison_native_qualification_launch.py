"""Check the canonical native launcher with metadata and shell stand-ins only."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / 'world_model_comparison_native_qualification.slurm'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def launch_environment(tmp_path):
    # These are minimal test doubles, not repository/source snapshots.
    scripts = tmp_path / 'scripts';scripts.mkdir()
    (scripts / 'qualify_world_model_comparison_native.py').write_text('# validator stand-in\n')
    (scripts / 'check_comparison_nodes.sh').write_text('echo node-preflight >> "${TRACE_PATH}"\n')
    (tmp_path / 'world_model_comparison.slurm').write_text('''#!/bin/bash
set -euo pipefail
echo "train|${PILOT_UPDATES}|${QUALIFY_LONGEST_BATCH}|${PARENT_EXPORT:-none}|${RESUME_CHECKPOINT:-none}" >> "${TRACE_PATH}"
printf -v tag 'checkpoint-step-%06d' "${PILOT_UPDATES}"
mkdir -p "${OUTPUT_DIR}/${tag}"
echo complete > "${OUTPUT_DIR}/${tag}/CHECKPOINT_COMPLETE"
echo "{\\"step\\":${PILOT_UPDATES},\\"run_id\\":\\"native-pilot\\"}" > "${OUTPUT_DIR}/${tag}/comparison_state.json"
echo '{"step":4}' > "${OUTPUT_DIR}/training_summary.json"
echo '{"train/loss":1.0}' > "${OUTPUT_DIR}/metrics.jsonl"
''')
    python = tmp_path / 'record_qualification'
    python.write_text('#!' + sys.executable + '\n' + '''import json,os,sys
from pathlib import Path
args=sys.argv[1:]
with Path(os.environ['PYTHON_TRACE']).open('a') as stream:
 stream.write(json.dumps(args)+'\\n')
output=Path(args[args.index('--output')+1]);output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps({'passed':True,'preflight':'--preflight-only' in args}))
''')
    python.chmod(0o755)
    receipt = tmp_path / 'launch_reports/source.json';receipt.parent.mkdir();receipt.write_text('{}\n')
    matrix = tmp_path / 'config/matrix.json';matrix.parent.mkdir();matrix.write_text('{}\n')
    parent = tmp_path / 'parent';parent.mkdir();(parent / 'comparison_export.json').write_text('{}\n')
    gate = tmp_path / 'parent-gate.json';gate.write_text('{}\n')
    env = dict(os.environ)
    for name in ('RANK', 'WORLD_SIZE', 'LOCAL_RANK', 'RESUME_CHECKPOINT', 'EXPORT_DIR', 'CONTRACT_ONLY',
                 'PARENT_EXPORT', 'PARENT_VALIDATION_REPORT', 'QUALIFICATION_EVIDENCE_DIR'):
        env.pop(name, None)
    env.update(SLURM_SUBMIT_DIR=str(tmp_path), SLURM_JOB_ID='123', SLURM_JOB_NUM_NODES='184', SLURM_NTASKS='1472',
               STAGE='s2', METHOD_ID='oss120b-s2-full', RUN_CONFIG=str(matrix), MATRIX_SHA256=digest(matrix),
               SOURCE_RECEIPT=str(receipt), SOURCE_RECEIPT_SHA256=digest(receipt),
               NATIVE_OUTPUT_ROOT=str(tmp_path / 'data/world_model_v4/checkpoints/diagnostic_runs/planned-run'),
               PARENT_EXPORT=str(parent), PARENT_EXPORT_SHA256=digest(parent / 'comparison_export.json'),
               PARENT_VALIDATION_REPORT=str(gate), PARENT_VALIDATION_SHA256=digest(gate),
               COMPARISON_PYTHON=str(python), PLANNER_PYTHON=sys.executable,
               TRACE_PATH=str(tmp_path / 'shell-trace'), PYTHON_TRACE=str(tmp_path / 'python-trace'))
    return tmp_path, env


@pytest.mark.parametrize('stage', ['s1', 's2'])
def test_curriculum_native_launcher_qualifies_longest_batch_then_resumes_to_four(launch_environment, stage):
    directory, env = launch_environment
    env.update(STAGE=stage, METHOD_ID=f'oss120b-{stage}-full')
    subprocess.run(['bash', str(LAUNCHER)], env=env, check=True, capture_output=True, text=True)
    shell = (directory / 'shell-trace').read_text().splitlines()
    assert shell[0] == 'node-preflight'
    assert shell[1].startswith('train|3|1|' + env['PARENT_EXPORT'] + '|none')
    assert shell[2].startswith('train|4|1|none|' + env['NATIVE_OUTPUT_ROOT'])
    calls = [json.loads(line) for line in (directory / 'python-trace').read_text().splitlines()]
    assert len(calls) == 2 and '--preflight-only' in calls[0] and '--preflight-report' in calls[1]
    for args in calls:
        assert args[args.index('--source-receipt') + 1] == env['SOURCE_RECEIPT']
        assert args[args.index('--snapshot-sha256') + 1] == env['SOURCE_RECEIPT_SHA256']
        assert args[args.index('--matrix-sha256') + 1] == env['MATRIX_SHA256']
    evidence = directory / f'diagnostics/model_comparison_production/native_qualification/oss120b-{stage}-full/job-123'
    assert {p.name for p in evidence.iterdir()} == {'preflight.json', 'qualification.json', 'training_summary.json', 'metrics.jsonl', 'resume_source.json'}
    pilot = Path(env['NATIVE_OUTPUT_ROOT']) / f'oss120b-{stage}-full/job-123'
    assert (pilot / 'resume_source.json').read_bytes() == (evidence / 'resume_source.json').read_bytes()


def test_existing_s0_native_arm_retains_three_updates_without_curriculum_resume(launch_environment):
    directory, env = launch_environment
    env.update(STAGE='s0', METHOD_ID='oss120b-s0-full')
    subprocess.run(['bash', str(LAUNCHER)], env=env, check=True, capture_output=True, text=True)
    shell = (directory / 'shell-trace').read_text().splitlines()
    assert shell == ['node-preflight', 'train|3|0|none|none']


def test_extended_native_pilot_resumes_from_twenty_to_twenty_one(launch_environment):
    directory, env = launch_environment
    env.update(STAGE='s4', METHOD_ID='oss120b-s4-full', NATIVE_PILOT_UPDATES='20')
    subprocess.run(['bash', str(LAUNCHER)], env=env, check=True, capture_output=True, text=True)
    shell = (directory / 'shell-trace').read_text().splitlines()
    assert shell[1].startswith('train|20|1|')
    assert shell[2].startswith('train|21|1|none|') and shell[2].endswith('checkpoint-step-000020')


@pytest.mark.parametrize('change,message', [('production_weights', 'diagnostic_runs'), ('source_outside', 'launch_reports'),
    ('source_hash', 'metadata or matrix changed'), ('matrix_hash', 'metadata or matrix changed'),
    ('parent_hash', 'Parent validation identity changed'), ('wrong_nodes', 'eight ranks per node')])
def test_launcher_rejects_unpinned_or_wrongly_placed_inputs_before_node_work(launch_environment, change, message):
    directory, env = launch_environment
    if change == 'production_weights': env['NATIVE_OUTPUT_ROOT'] = str(directory / 'data/world_model_v4/checkpoints/production')
    elif change == 'source_outside':
        path = directory / 'source.json';path.write_text('{}\n');env['SOURCE_RECEIPT'] = str(path)
    elif change == 'source_hash': env['SOURCE_RECEIPT_SHA256'] = '0' * 64
    elif change == 'matrix_hash': env['MATRIX_SHA256'] = '0' * 64
    elif change == 'parent_hash': env['PARENT_VALIDATION_SHA256'] = '0' * 64
    else: env['SLURM_JOB_NUM_NODES'] = '183'
    result = subprocess.run(['bash', str(LAUNCHER)], env=env, capture_output=True, text=True)
    assert result.returncode != 0 and message in result.stderr
    assert not (directory / 'shell-trace').exists() and not (directory / 'python-trace').exists()
