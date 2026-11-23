"""Keep the MoE repair isolated, pinned, and bound to the unchanged NL objective."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts import validate_world_model_s2_v2_nl_retry1_train_contract as contract
from scripts import validate_world_model_s2_eval_contract_v2_nl_retry1 as evaluation

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = 'config/world_model_s2_120b_training_v2_nl_retry1_184n.json'


def recipe():
    return json.loads((ROOT / CONFIG_PATH).read_text())


def test_repair_preserves_the_sealed_training_objective_and_exposure():
    config = recipe()
    previous = json.loads((ROOT / contract.PREVIOUS_CONFIG['path']).read_text())
    contract.validate_recipe(config)
    for key in ('model', 'initialization', 'corpus', 'run_settings', 'derived_schedule',
                'resource_plan', 'checkpoint_selection', 'tracking', 'optimization_lineage'):
        assert config[key] == previous[key]
    expected_trainer = dict(previous['trainer'], path='scripts/train_sft_s2_v2_nl_retry1_dp_tp_ep.py')
    assert config['trainer'] == expected_trainer
    assert config['method']['output_root'] != previous['method']['output_root']
    assert config['checkpoint_repair']['failed_training_job_id'] == '5938809'
    assert config['checkpoint_repair']['policy'] == 'moe_topk_replay_v1'
    contract.validate_training_handoff(ROOT, config)


@pytest.mark.parametrize('fault', ['policy', 'resume_failed_optimizer', 'remove_repair',
    'previous_recipe', 'learning_rate', 'old_trainer', 'skip_gpu_preflight'])
def test_changed_repair_or_training_semantics_are_rejected(fault):
    config = recipe()
    if fault == 'policy':
        config['checkpoint_repair']['policy'] = 'disable_metadata_check'
    elif fault == 'resume_failed_optimizer':
        config['checkpoint_repair']['failed_run_optimizer_state_reused'] = True
    elif fault == 'remove_repair':
        config.pop('checkpoint_repair')
    elif fault == 'previous_recipe':
        config['checkpoint_repair']['previous_training_config']['sha256'] = '0' * 64
    elif fault == 'learning_rate':
        config['run_settings']['learning_rate'] *= 2
    elif fault == 'old_trainer':
        config['trainer']['path'] = 'scripts/train_sft_s2_v2_nl_dp_tp_ep.py'
    else:
        config['resource_plan']['gpu_preflight_required'] = False
    with pytest.raises(SystemExit):
        contract.validate_recipe(config)


@pytest.mark.parametrize('changed', ['scripts/s2_moe_checkpointing.py',
                                    'scripts/train_sft_s2_v2_nl_retry1_dp_tp_ep.py'])
def test_repair_source_is_required_and_tamper_evident(tmp_path, changed):
    entries = []
    for name in sorted(contract.CORE_SOURCE_PATHS):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('synthetic pinned implementation\n')
        entries.append({'path': name, 'sha256': contract.sha256_file(path)})
    assert contract.validate_source_pins(tmp_path, entries)
    with pytest.raises(SystemExit, match='omit core files'):
        contract.validate_source_pins(tmp_path, [pin for pin in entries if pin['path'] != changed])
    (tmp_path / changed).write_text('changed implementation\n')
    with pytest.raises(SystemExit):
        contract.validate_source_pins(tmp_path, entries)


def test_retry_evaluation_retains_frozen_comparison_and_binds_new_training():
    path = ROOT / 'config/world_model_s2_120b_test_v2_nl_retry1_512n.json'
    config = json.loads(path.read_text())
    evaluation._validate_frozen_comparison(ROOT, config)
    evaluation._validate_implementation(ROOT, config)
    training = config['training']
    assert training['config'] == CONFIG_PATH
    assert training['config_sha256'] == contract.sha256_file(ROOT / CONFIG_PATH)
    assert training['checkpoint_root'] == recipe()['method']['output_root']
    assert config['gate']['minimum_structured_accuracy'] is None


def test_check_uses_retry_identities_without_scheduler_or_protected_evaluator(tmp_path):
    (tmp_path / 'scripts').mkdir()
    (tmp_path / 'config').mkdir()
    for name in ('scripts/submit_world_model_s2_v2_nl_retry1.sh',
                 'world_model_s2_v2_nl_retry1.slurm'):
        shutil.copyfile(ROOT / name, tmp_path / name)
    for kind in ('training_v2_nl_retry1_184n', 'test_v2_nl_retry1_512n'):
        (tmp_path / f'config/world_model_s2_120b_{kind}.json').write_text('{}\n')
    validator = tmp_path / 'scripts/validate_world_model_s2_v2_nl_retry1_train_contract.py'
    validator.write_text(
        "import hashlib,pathlib,shlex,sys\n"
        "root=pathlib.Path(sys.argv[1]);config=root/sys.argv[2]\n"
        "assert 'v2_nl_retry1' in config.name\n"
        "values={'S0_RUN_CONFIG_SHA256':hashlib.sha256(config.read_bytes()).hexdigest(),"
        "'REQUESTED_PARTITION':'batch','REQUESTED_WALLTIME':'10:00:00',"
        "'NUM_NODES':'184','RANKS_PER_NODE':'8','WORLD_SIZE_EXPECTED':'1472'}\n"
        "for k,v in values.items():print(k+'='+shlex.quote(v))\n")
    (tmp_path / 'scripts/validate_world_model_s2_eval_contract_v2_nl_retry1.py').write_text(
        "import json,pathlib,sys\n"
        "assert sys.argv[-1]=='--prepare-only'\n"
        "assert 'v2_nl_retry1' in sys.argv[2] and 's2_v2_nl_retry1_184n' in sys.argv[4]\n"
        "(pathlib.Path(sys.argv[1])/'public_metadata_checked').touch()\n")
    binary = tmp_path / 'bin'
    binary.mkdir()
    for name in ('sbatch', 'srun', 'scontrol'):
        path = binary / name
        path.write_text('#!/bin/bash\necho "Unexpected scheduler access" >&2\nexit 99\n')
        path.chmod(0o755)
    env = dict(os.environ, S2_PYTHON=sys.executable, PATH=f'{binary}:{os.environ["PATH"]}')
    for key in ('SLURM_SUBMIT_DIR', 'EXPECTED_RUN_CONFIG_SHA256', 'S2_RESUME_CHECKPOINT'):
        env.pop(key, None)
    result = subprocess.run(['bash', 'scripts/submit_world_model_s2_v2_nl_retry1.sh', '--check'],
                            cwd=tmp_path, env=env, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert 'No job submitted' in result.stdout
    assert (tmp_path / 'public_metadata_checked').exists()
    assert not (tmp_path / 'data').exists()
