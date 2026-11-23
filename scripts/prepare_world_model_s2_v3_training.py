#!/usr/bin/env python3
"""Seal v3 training and evaluation code pins, then validate the launch inputs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import validate_world_model_s2_v3_train_contract as contract
from scripts import validate_world_model_s2_eval_contract_v3 as evaluation

CONFIG = Path('config/world_model_s2_120b_training_v3_184n.json')
EVAL_CONFIG = Path('config/world_model_s2_120b_test_v3_512n.json')


def prepare():
    """Refresh only implementation identities after all source edits finish."""
    contract.refresh_code_pins(ROOT, ROOT / CONFIG)
    config = json.loads((ROOT / EVAL_CONFIG).read_text())
    config['training']['config_sha256'] = contract.sha256_file(ROOT / CONFIG)
    config['implementation_files'] = [
        {'path': name, 'sha256': contract.sha256_file(ROOT / name)}
        for name in sorted(evaluation.EVALUATION_IMPLEMENTATION_FILES)
    ]
    (ROOT / EVAL_CONFIG).write_text(json.dumps(config, indent=2) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='check existing pins without writing')
    args = parser.parse_args()
    if not args.check:
        prepare()
    values = contract.validate_contract(ROOT, CONFIG)
    config = json.loads((ROOT / EVAL_CONFIG).read_text())
    evaluation._validate_frozen_comparison(ROOT, config)
    evaluation._validate_implementation(ROOT, config)
    if config['training']['config_sha256'] != values['S0_RUN_CONFIG_SHA256']:
        raise SystemExit('Evaluation handoff differs from the pinned v3 training configuration')
    print(json.dumps({'valid': True, 'training_id': values['S0_CONFIG_ID'],
        'run_config_sha256': values['S0_RUN_CONFIG_SHA256'],
        'train_rows': int(values['S0_TRAIN_ROWS']),
        'optimizer_updates': int(values['TRAIN_TOTAL_STEPS']),
        'training_nodes': int(values['NUM_NODES']), 'alarm_nodes': int(values['ALARM_NODES']),
        'allocation_nodes': int(values['ALLOCATION_NODES']),
        'gpu_validation': 'pending_combined_launch', 'jobs_submitted': False}, indent=2))


if __name__ == '__main__':
    main()
