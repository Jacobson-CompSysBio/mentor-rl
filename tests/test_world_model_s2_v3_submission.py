"""Exercise the submission graph without contacting Slurm or loading a model."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def submission(tmp_path):
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'config').mkdir()
    shutil.copyfile(ROOT / 'scripts/submit_world_model_s2_v3.sh',
                    tmp_path / 'scripts/submit_world_model_s2_v3.sh')
    for name in ('training_v3_184n', 'test_v3_512n'):
        (tmp_path / f'config/world_model_s2_120b_{name}.json').write_text(
            json.dumps({'implementation_files': []}))
    (tmp_path / 'world_model_s2_v3.slurm').write_text(
        '#!/bin/bash\n[[ "${CONTRACT_ONLY}" == 1 ]] || exit 90\n')
    (tmp_path / 'scripts/validate_world_model_s2_eval_contract_v3.py').write_text(
        'import sys\nassert sys.argv[-1] == "--prepare-only"\n')
    binary = tmp_path / 'bin'
    binary.mkdir()
    fake = binary / 'sbatch'
    fake.write_text(f'#!{sys.executable}\n' +
        'import json, os, pathlib, sys\n'
        'path=pathlib.Path(os.environ["CALL_LOG"])\n'
        'calls=json.loads(path.read_text()) if path.exists() else []\n'
        'calls.append(sys.argv[1:]); path.write_text(json.dumps(calls))\n'
        'if os.environ.get("FAIL_SUBMISSION") == str(len(calls)): sys.exit(1)\n'
        'print(8000 + len(calls))\n')
    fake.chmod(0o755)
    env = dict(os.environ, S2_PYTHON=sys.executable, WANDB_API_KEY='test-only',
               PATH=f'{binary}:{os.environ["PATH"]}', CALL_LOG=str(tmp_path / 'calls.json'))
    for name in ('SLURM_SUBMIT_DIR', 'EXPECTED_RUN_CONFIG_SHA256', 'S2_RESUME_CHECKPOINT'):
        env.pop(name, None)
    return tmp_path, env


def run(submission, *args):
    root, env = submission
    return subprocess.run(['bash', 'scripts/submit_world_model_s2_v3.sh', *args],
                          cwd=root, env=env, text=True, capture_output=True)


def test_check_does_not_submit_or_create_run(submission):
    root, _ = submission
    result = run(submission, '--check')
    assert result.returncode == 0, result.stderr
    assert not (root / 'calls.json').exists()
    assert not (root / 'data').exists()


def test_pipeline_queues_combined_training_after_cpu_prerequisites_and_resumes(submission):
    root, _ = submission
    result = run(submission, '--submit-pipeline')
    assert result.returncode == 0, result.stderr
    calls = json.loads((root / 'calls.json').read_text())
    assert [call[-1] for call in calls] == [
        'world_model_s2_v3_check.slurm', 'world_model_s2_v3_prepare.slurm',
        'world_model_s2_v3.slurm']
    assert '--dependency=afterok:8001' in calls[1]
    assert '--dependency=afterok:8002' in calls[2]
    assert {'--nodes=216', '--ntasks=1728', '--time=12:00:00'} <= set(calls[2])
    receipts = list((root / 'data/world_model_v4/launch_reports/s2_v3_184n').glob('*/preparation.json'))
    assert len(receipts) == 1
    receipt = json.loads(receipts[0].read_text())
    assert (receipt['training_nodes'], receipt['alarm_nodes'], receipt['world_size']) == (184, 32, 1472)
    assert [job['role'] for job in receipt['jobs']] == ['check', 'prepare', 'train']
    result = run(submission, '--submit-pipeline', '--resume-submission', str(receipts[0]))
    assert result.returncode == 0, result.stderr
    assert json.loads((root / 'calls.json').read_text()) == calls


def test_failed_prerequisite_submission_does_not_queue_training(submission):
    root, env = submission
    env['FAIL_SUBMISSION'] = '2'
    result = run(submission, '--submit-pipeline')
    assert result.returncode != 0
    assert len(json.loads((root / 'calls.json').read_text())) == 2
    receipt = next((root / 'data/world_model_v4/launch_reports/s2_v3_184n').glob('*/preparation.json'))
    env.pop('FAIL_SUBMISSION')
    result = run(submission, '--submit-pipeline', '--resume-submission', str(receipt))
    assert result.returncode != 0
    assert 'unresolved scheduler response' in result.stderr
    assert len(json.loads((root / 'calls.json').read_text())) == 2
