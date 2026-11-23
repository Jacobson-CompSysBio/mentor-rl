#!/usr/bin/env python3
"""Build expanded repair families from authenticated native TRAIN seed wires.

This additive entrypoint retains the frozen pair builder and all validators.
Its explicit builder hooks restore original reasoning and remove the existing
production wording projection before generating another wording projection.
No diagnostic validation/test seed file is opened.
"""

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import build_world_model_s2_pairs_release as builder
from scripts.build_world_model_s2_8_trace_pilot import without_thinking
from runtime.world_model.s2_case_specs_v2 import fingerprint
from runtime.world_model.s2_production_identity import model_trace_sha256


_original_bootstrap = builder.bootstrap
_active = {}


def bootstrap():
    inputs, policy, baseline, bundle = _original_bootstrap()
    inputs.read({'path': str(Path(__file__))})
    inventory = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/train_inventory.jsonl'
    training = inputs.path(baseline['baseline_manifest']['path']).parent / 'train.jsonl'
    inputs.verify({'path': str(inventory), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    inputs.verify({'path': str(training), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    _active.update(inputs=inputs, inventory=inventory, training=training)
    return inputs, policy, baseline, bundle


def native_seed(row, context):
    """Reverse exactly the original validator's production wording projection."""
    from runtime.world_model import s2_production_cases_7_10 as producer
    restored = deepcopy(row)
    binding = restored['metadata'].pop('production_wording')
    builder.require(binding['schema_version'] == producer.PRODUCTION,
                    'seed has an unrecognized production wording binding')
    restored['row_id'] = binding['base_row_id']
    restored['metadata'].update(wrapper_index=binding['base_wrapper_index'],
                                request_template_index=binding['base_request_template_index'])
    restored['messages'][2]['content'] = producer._render(
        restored, context, binding['base_wrapper_index'], binding['base_request_template_index'], original=True)
    return restored


def seed_training_only(context, family, pool):
    from runtime.world_model import s2_production_cases_7_10 as producer
    builder.require(family in ('S2.8', 'S2.9', 'S2.10'), 'native seed entrypoint is limited to the repaired families')
    producer.prepare_context(context, family)
    expected = {row['row_id']: fingerprint(without_thinking(row))
                for row in pool.rows(original_only=True)}
    found, seeds = set(), defaultdict(dict)
    with _active['training'].open('rb') as training, _active['inventory'].open() as inventory:
        for line in inventory:
            entry = json.loads(line)
            if entry['stage'] != 'S2' or entry['case_id'].rsplit('.', 1)[0] != family:
                continue
            builder.require(entry['split'] == 'train' and entry['row_id'] in expected,
                            'native seed escapes original family training coverage')
            training.seek(entry['byte_offset'])
            raw = training.read(entry['byte_length'])
            builder.require(hashlib.sha256(raw).hexdigest() == entry['raw_row_sha256'],
                            'native training seed differs from the frozen inventory')
            row = json.loads(raw)
            builder.require(row['row_id'] == entry['row_id']
                            and model_trace_sha256(row) == entry['model_trace_sha256']
                            and fingerprint(without_thinking(row)) == expected[entry['row_id']],
                            'native seed differs from original non-reasoning fields')
            found.add(row['row_id'])
            producer._add_seed(seeds, entry['case_id'], native_seed(row, context), context)
    builder.require(found == set(expected), 'native training seed coverage is incomplete')
    context['_production_seed_pools'][family] = seeds
    builder.progress(f'{family}: restored native training-only seed wires from {len(found)} authenticated original rows')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', type=int, choices=(8, 9, 10), required=True)
    parser.add_argument('--candidate-root', type=Path, default=builder.CANDIDATES)
    parser.add_argument('--target-per-case', type=int, default=1024)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    # Only this builder process is configured; no source module or validator
    # file is edited, and both hooks are pinned in its output manifest.
    builder.bootstrap = bootstrap
    builder.seed_training_only = seed_training_only
    report = (builder.check_family(args.family, output_root=args.candidate_root) if args.check else
              builder.build_family(args.family, target_per_case=args.target_per_case, output_root=args.candidate_root))
    print(json.dumps({key: report[key] for key in ('family', 'build_id', 'candidate_counts', 'pair_count', 'added_rows')}, indent=2))


if __name__ == '__main__':
    main()
