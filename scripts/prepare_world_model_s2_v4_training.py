#!/usr/bin/env python3
"""Bind config-selected S2 training to frozen panels and seal its code pins."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_world_model_s2_v4_train_contract as contract
from scripts import validate_world_model_s2_eval_contract_v4 as evaluation

CONFIG = Path('config/world_model_s2_120b_training_v4_184n.json')
EVAL_CONFIG = Path('config/world_model_s2_120b_test_v4_512n.json')


def prepare_alarm_binding(config_path):
    """Copy exact panel data and bind only its metadata to this training corpus."""
    config = json.loads(config_path.read_text())
    alarm = config['validation_alarm']
    if not alarm.get('frozen_panel'):
        return
    source_path, frozen = contract.checked_reference(ROOT, alarm['frozen_panel'], 'frozen alarm panel')
    output = contract.repo_path(ROOT, alarm['binding_root'])
    if output == source_path.parent:
        raise SystemExit('The training alarm binding must preserve the original panel directory')
    output.mkdir(parents=True, exist_ok=True)
    for filename, pin in frozen['files'].items():
        if filename not in {'questions.jsonl', 'tool_fixtures.jsonl', 'answers.jsonl'}:
            raise SystemExit('Unexpected frozen alarm artifact')
        source, target = source_path.parent / filename, output / filename
        contract.verify_file(source, pin['sha256'], 'frozen alarm data')
        if target.exists():
            contract.verify_file(target, pin['sha256'], 'existing bound alarm data')
        else:
            shutil.copyfile(source, target)
        contract.verify_file(target, pin['sha256'], 'bound alarm data')
    bound = contract.alarm_binding_manifest(config, frozen)
    manifest_path = output / 'manifest.json'
    raw = (json.dumps(bound, indent=2) + '\n').encode()
    if manifest_path.exists() and manifest_path.read_bytes() != raw:
        raise SystemExit('An existing alarm binding has a different identity')
    manifest_path.write_bytes(raw)
    alarm['panel_manifest'] = {'path': str(manifest_path.relative_to(ROOT)),
                              'sha256': contract.sha256_file(manifest_path)}
    alarm['panel_id'] = bound['panel_id']
    config_path.write_text(json.dumps(config, indent=2) + '\n')


def prepare(config_path=CONFIG):
    """Refresh only implementation identities after all source edits finish."""
    config_path = ROOT / config_path
    prepare_alarm_binding(config_path)
    contract.refresh_code_pins(ROOT, config_path)
    training = json.loads(config_path.read_text())
    if training.get('evaluation_backend') == 'comparison':
        return
    eval_path = ROOT / training.get('evaluation_config', str(EVAL_CONFIG))
    config = json.loads(eval_path.read_text())
    config['training']['config_sha256'] = contract.sha256_file(config_path)
    config['implementation_files'] = [
        {'path': name, 'sha256': contract.sha256_file(ROOT / name)}
        for name in sorted(evaluation.EVALUATION_IMPLEMENTATION_FILES)
    ]
    eval_path.write_text(json.dumps(config, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='check existing pins without writing')
    parser.add_argument('--config', type=Path, default=Path(os.environ.get('RUN_CONFIG', str(CONFIG))))
    args = parser.parse_args()
    if not args.check:
        prepare(args.config)
    values = contract.validate_contract(ROOT, args.config)
    training = json.loads((ROOT / args.config).read_text())
    if training.get('evaluation_backend') != 'comparison':
        config = json.loads((ROOT / training.get('evaluation_config', str(EVAL_CONFIG))).read_text())
        evaluation._validate_frozen_comparison(ROOT, config)
        evaluation._validate_implementation(ROOT, config)
        if config['training']['config_sha256'] != values['S0_RUN_CONFIG_SHA256']:
            raise SystemExit('Evaluation handoff differs from the pinned training configuration')
    print(json.dumps({'valid': True, 'training_id': values['S0_CONFIG_ID'],
        'run_config_sha256': values['S0_RUN_CONFIG_SHA256'],
        'train_rows': int(values['S0_TRAIN_ROWS']),
        'optimizer_updates': int(values['TRAIN_TOTAL_STEPS']),
        'training_nodes': int(values['NUM_NODES']), 'alarm_nodes': int(values['ALARM_NODES']),
        'allocation_nodes': int(values['ALLOCATION_NODES']),
        'gpu_validation': 'pending_combined_launch', 'jobs_submitted': False}, indent=2))


if __name__ == '__main__':
    main()
