#!/usr/bin/env python3
"""Audit all thirteen family candidates without assembling a training release."""

from collections import Counter, defaultdict
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish
from runtime.world_model.s2_case_specs_v2 import load_case_specs, encoded, fingerprint
from runtime.world_model.s2_production_identity import model_trace_sha256

OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_family_rollouts'
ORDER = (8, 7, 4, 13, 9, 10, 1, 2, 11, 12, 3, 5, 6)
FILES = {'rows.jsonl', 'row_checks.jsonl', 'plans.jsonl', 'preview.md'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit(output=OUTPUT, *, publish_result=True):
    require(type(publish_result) is bool, 'publication selection must be boolean')
    inputs = Inputs(ROOT)
    output = inputs.path(output)
    require(output == OUTPUT.resolve(), 'the family audit has one dedicated immutable destination')
    inputs.read({'path': str(Path(__file__).resolve())})
    bundle = load_case_specs()
    baseline, _ = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline identity differs')
    inventory_path = Path(bundle['baseline']['path']).parent / 'train_inventory.jsonl'
    inputs.verify({'path': str(inventory_path), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    inventory, family_order = {}, defaultdict(list)
    with inputs.path(inventory_path).open() as stream:
        for line in stream:
            record = json.loads(line)
            if record['stage'] != 'S2':
                continue
            require(record['split'] == 'train' and record['row_id'] not in inventory, 'invalid frozen S2 training inventory')
            inventory[record['row_id']] = record
            family_order[record['case_id'].rsplit('.', 1)[0]].append(record['row_id'])
    expected_cases = {case['case_id']: case for case in baseline['cases']}
    identities, row_ids, cases, families, decisions = set(), set(), {}, [], Counter()
    revised = protected = 0
    token_min, token_max = 8192, 0
    for number in ORDER:
        family = 'S2.' + str(number)
        directory = ROOT / ('data/world_model_v4/diagnostics/s2_v2_s2_' + str(number) + '_rollout')
        manifest, _ = inputs.json({'path': str(directory / 'manifest.json')})
        require(manifest['build_id'] == fingerprint({key: value for key, value in manifest.items() if key != 'build_id'}), family + ': manifest identity differs')
        require(manifest['family'] == family and manifest['baseline_id'] == baseline['baseline_id']
                and manifest['case_spec_bundle_id'] == bundle['bundle_id']
                and manifest['full_family_rollout_complete'] is True, family + ': incomplete or detached family candidate')
        require(manifest['original_corpus_rows_modified'] == 0 and manifest['tokens']['limit'] == 8192
                and manifest['tokens']['truncation_applied'] is False
                and manifest['native_source_replay'] and manifest['independent_validation']
                and manifest['source_predicates_checked'], family + ': required family checks are absent')
        require(set(manifest['files']) == FILES
                and {path.name for path in directory.iterdir()} == FILES | {'manifest.json'}, family + ': artifact set differs')
        for name, expected in manifest['files'].items():
            path = inputs.path(directory / name)
            require(artifact(path) == expected, family + ': artifact bytes differ: ' + name)
            inputs.verify({'path': str(path), 'sha256': expected['sha256']})
        for pin in manifest['input_pins']:
            inputs.verify(pin)
        count, output_hashes, observed_order = Counter(), defaultdict(list), []
        with (directory / 'row_checks.jsonl').open() as stream, (directory / 'rows.jsonl').open('rb') as rows:
            for line, raw in zip(stream, rows, strict=True):
                row = json.loads(line)
                require(raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest() == row['output_raw_sha256'],
                        family + ': actual candidate bytes differ from the row check')
                candidate = json.loads(raw)
                identity, key = row['model_trace_sha256'], row['row_id']
                require(key in inventory and key not in row_ids and identity not in identities,
                        family + ': missing, duplicated, or globally identical training trace')
                frozen = inventory[key]
                require(set(candidate) == {'row_id', 'messages', 'tools', 'metadata'}
                        and candidate['row_id'] == key
                        and candidate['metadata']['catalog_case_id'] == frozen['case_id']
                        and candidate['metadata']['question_family'] == family
                        and candidate['metadata']['split'] == 'train'
                        and candidate['metadata']['split_unit'] == frozen['split_unit']
                        and model_trace_sha256(candidate) == identity,
                        family + ': actual candidate identity, split, or model trace differs')
                require(row['case_id'] == frozen['case_id'] and row['case_id'].rsplit('.', 1)[0] == family
                        and row['split_unit'] == frozen['split_unit']
                        and row['disposition'] == frozen['disposition']
                        and row['original_raw_sha256'] == frozen['raw_row_sha256'], family + ': baseline row binding differs')
                if frozen['disposition'] == 'protected':
                    require(row['raw_bytes_identical'] is True and row['output_raw_sha256'] == frozen['raw_row_sha256']
                            and identity == frozen['model_trace_sha256'], family + ': protected row changed')
                    protected += 1
                else:
                    require(row['independent_validation']['valid'] and row['independent_validation']['independent']
                            and row['independent_validation']['source_verified'] and row['source_predicate_checked']
                            and row['original_family_validator_passed'] and row['supervision_checked']
                            and row['truncation_applied'] is False
                            and 0 < row['assistant_tokens'] <= row['revised_tokens'] <= 8192,
                            family + ': revised row lacks required validation')
                    revised += 1
                    token_min = min(token_min, row['revised_tokens'])
                    token_max = max(token_max, row['revised_tokens'])
                count[row['case_id']] += 1
                output_hashes[row['case_id']].append(bytes.fromhex(row['output_raw_sha256']))
                row_ids.add(key)
                identities.add(identity)
                observed_order.append(key)
        require(observed_order == family_order[family], family + ': frozen row coverage or order differs')
        require(sum(count.values()) == manifest['training_rows'], family + ': row count differs')
        for case in manifest['cases']:
            key = case['case_id']
            require(key not in cases and key in expected_cases and count[key] == case['rows_before'] == case['rows_after'] == 512
                    and case['disposition'] == expected_cases[key]['disposition']
                    and case['source_groups_before'] == case['source_groups_after'] == expected_cases[key]['source_groups']
                    and hashlib.sha256(b''.join(output_hashes[key])).hexdigest() == case['output_raw_rows_sha256'],
                    family + ': case quota, source groups, or row digest differs')
            if case['disposition'] == 'protected':
                require(case['output_raw_rows_sha256'] == expected_cases[key]['raw_rows_sha256'], family + ': protected case digest differs')
            cases[key] = case
        families.append({'family': family, 'build_id': manifest['build_id'], 'manifest': str((directory / 'manifest.json').relative_to(ROOT)),
                         'revised_rows': manifest['revised_rows'], 'protected_rows': manifest['protected_rows_copied_exactly'],
                         'editable_types': manifest['changed_types'], 'protected_types': manifest['protected_types'],
                         'unique_plans': manifest['unique_plans'], 'tokens': manifest['tokens']})
        decisions.update(manifest['turn_decisions'])
    require(set(cases) == set(expected_cases) and row_ids == set(inventory)
            and len(identities) == 201728 and revised == 106496 and protected == 95232,
            'complete S2 training candidate coverage differs from the frozen revision scope')
    require(sum(case['disposition'] == 'editable' for case in cases.values()) == 208
            and sum(case['disposition'] == 'protected' for case in cases.values()) == 186
            and not set(cases).intersection(baseline['excluded_case_ids']), 'case dispositions or exclusions differ')
    report = {'schema_version': 'mentor-rl-s2-family-rollout-audit-v2', 'baseline_id': baseline['baseline_id'],
              'case_spec_bundle_id': bundle['bundle_id'], 'step_6_complete': True, 'families': families,
              'training_rows': len(row_ids), 'revised_rows': revised, 'protected_rows_copied_exactly': protected,
              'editable_types': 208, 'protected_types': 186, 'excluded_case_ids': baseline['excluded_case_ids'],
              'all_model_visible_traces_globally_unique': True, 'tokens': {'min': token_min, 'max': token_max, 'limit': 8192},
              'cases': [cases[key] for key in sorted(cases, key=lambda key: tuple(map(int, key.split('.')[1:])))],
              'turn_decisions': dict(decisions), 'original_corpus_rows_modified': 0,
              'replay_rows_unchanged': baseline['files']['replay_inventory.jsonl']['row_count'],
              'full_release_assembled': False, 'llm_rewrites_applied': False, 'jobs_submitted': False,
              'input_pins': sorted([{'path': inputs.name(path), 'sha256': digest} for path, digest in inputs.verified.items()], key=lambda pin: pin['path'])}
    report['audit_id'] = fingerprint(report)
    inputs.assert_unchanged()
    if not publish_result:
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-family-audit-', dir=output.parent) as temporary:
        staging = Path(temporary)
        (staging / 'manifest.json').write_bytes(encoded(report))
        inputs.assert_unchanged()
        publish(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only', action='store_true', help='check every actual candidate row without publishing the audit receipt')
    args = parser.parse_args()
    report = audit(publish_result=not args.verify_only)
    print(json.dumps({key: report[key] for key in ('audit_id', 'training_rows', 'revised_rows', 'protected_rows_copied_exactly', 'tokens')}, indent=2))


if __name__ == '__main__':
    main()
