#!/usr/bin/env python3
"""Assemble the checked S2 v3 family candidates in immutable v1 training order."""
import argparse
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_7_pagination_repair_v3 import validate_repair_delta
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS
from scripts.build_world_model_s2_reasoning_v3 import BASELINE, without_thinking, require
from scripts.build_world_model_s2_8_trace_pilot import wire
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

OUTPUT = ROOT / 'data/world_model_v4/corpora/s2_production_v3_8k'
REPAIR_FAILURES = {
    'path': 'data/world_model_v4/diagnostics/s2_v3_s2_7_reasoning_review/budget_failures.jsonl',
    'sha256': 'dc425b902ecb3d5281c5dc382b7fd317dbddaee243a952d42bede32dcdb66251',
}


def authorized_repairs(inputs):
    """Admit only the 64 original six-call rows explicitly approved by the user."""
    inputs.verify(REPAIR_FAILURES)
    with inputs.path(REPAIR_FAILURES['path']).open() as stream:
        failures = [json.loads(line) for line in stream]
    ids = {row['row_id'] for row in failures}
    require(len(failures) == len(ids) == 64 and all(
        row['case_id'] == 'S2.7.13' and row['tool_calls'] == 6
        and row['maximum_tool_calls'] == LIMITS['maximum_tool_calls'] == 4
        and row['violations'] == ['tool_count_limit']
        and row['unchanged_native_trajectory'] is True for row in failures),
        'authorized pagination failure inventory differs')
    return ids


def build(*, check=False):
    require(not check or OUTPUT.is_dir(), 'no completed v3 corpus exists to check')
    inputs = Inputs(ROOT)
    repair_ids = authorized_repairs(inputs)
    bundle = load_case_specs()
    baseline, baseline_pin = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline identity changed')
    source_manifest, _ = inputs.json(baseline['baseline_manifest'])
    source = inputs.path(Path(baseline['baseline_manifest']['path']).parent)
    inventory = BASELINE.parent / 'train_inventory.jsonl'
    inputs.verify({'path': str(inventory), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    families = {}
    for number in range(1, 14):
        directory = BASELINE.parent.parent / f's2_v3_s2_{number}_reasoning'
        if number == 6:
            directory = directory.with_name(directory.name + '_refined')
        manifest, pin = inputs.json({'path': str(directory / 'manifest.json')})
        family = f'S2.{number}'
        require(manifest['family'] == family and manifest['baseline_id'] == baseline['baseline_id']
                and manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}),
                'family manifest identity differs: ' + family)
        require(manifest['limits'] == LIMITS and manifest['tokenizer'] == baseline['tokenizer']
                and manifest['source_train_sha256'] == baseline['corpus_files']['train.jsonl']['sha256'],
                'family changed its source or generation contract: ' + family)
        for flag in ('all_final_json_valid', 'all_gold_budgets_pass', 'native_source_and_predicate_checks_pass',
                     'independent_prefix_and_value_checks_pass'):
            require(manifest[flag] is True, 'family lacks required check: ' + flag)
        if family == 'S2.7':
            repair = manifest['pagination_repair']
            require(repair['rows'] == len(repair['row_ids']) == 64
                    and set(repair['row_ids']) == repair_ids
                    and {'runtime/world_model/s2_7_pagination_repair_v3.py',
                         'scripts/build_world_model_s2_7_pagination_repair_v3.py'} <= set(manifest['code_sha256']),
                    'S2.7 repair manifest does not match the authorized rows or code')
        require(manifest['truncation_applied'] is False, 'family truncated gold')
        expected_cases = {c['case_id'] for c in baseline['cases'] if c['family'] == family}
        require(set(manifest['types_changed']) == expected_cases
                and manifest['rows'] == 512 * len(expected_cases), 'family coverage receipt differs')
        require(set(manifest['files']) == {'rows.jsonl', 'row_checks.jsonl', 'plans.jsonl', 'preview.md'},
                'family artifact set is incomplete or unexpected')
        require(manifest['files']['rows.jsonl']['row_count'] == manifest['files']['row_checks.jsonl']['row_count']
                == manifest['rows'], 'family artifact row counts differ')
        for name, receipt in manifest['files'].items():
            require(Path(name).name == name, 'family artifact escapes directory')
            inputs.verify({'path': str(directory / name), 'sha256': receipt['sha256']})
        for name, sha in manifest['code_sha256'].items():
            inputs.verify({'path': name, 'sha256': sha})
        for source_pin in manifest['source_input_pins']:
            inputs.verify(source_pin)
        families[family] = {'directory': directory, 'manifest': manifest, 'pin': pin}
    for name, receipt in baseline['corpus_files'].items():
        inputs.verify({'path': str(source / name), 'sha256': receipt['sha256']})
    cases, stages, cohorts = Counter(), Counter(), Counter()
    ids, traces = set(), set()
    replay_before, replay_after = hashlib.sha256(), hashlib.sha256()
    unchanged_before, unchanged_after = hashlib.sha256(), hashlib.sha256()
    reasoning_only_before, reasoning_only_after = hashlib.sha256(), hashlib.sha256()
    repaired = set()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-v3-assembly-', dir=OUTPUT.parent) as temporary, ExitStack() as stack:
        staging = Path(temporary)
        candidates = {f: stack.enter_context((v['directory'] / 'rows.jsonl').open('rb')) for f, v in families.items()}
        receipts = {f: stack.enter_context((v['directory'] / 'row_checks.jsonl').open('rb')) for f, v in families.items()}
        old_stream = stack.enter_context((source / 'train.jsonl').open('rb'))
        inventory_stream = stack.enter_context(inventory.open())
        output = stack.enter_context((staging / 'train.jsonl').open('wb'))
        for number, record_line in enumerate(inventory_stream, 1):
            record, raw = json.loads(record_line), old_stream.readline()
            require(hashlib.sha256(raw).hexdigest() == record['raw_row_sha256'], 'source row sequence changed')
            old = json.loads(raw)
            require(old['row_id'] == record['row_id'], 'source row identity changed')
            stage = record['stage']
            stages[stage] += 1
            if stage == 'S2':
                family = old['metadata']['question_family']
                revised_raw, check_raw = candidates[family].readline(), receipts[family].readline()
                require(bool(revised_raw) and bool(check_raw), 'family candidate ended early')
                revised, receipt = json.loads(revised_raw), json.loads(check_raw)
                require(receipt['row_id'] == old['row_id'] == revised['row_id']
                        and receipt['case_id'] == record['case_id']
                        and receipt['source_raw_sha256'] == record['raw_row_sha256']
                        and receipt['output_raw_sha256'] == hashlib.sha256(revised_raw).hexdigest(),
                        'family row receipt or order differs')
                before, after = wire(without_thinking(old)), wire(without_thinking(revised))
                require(hashlib.sha256(before).hexdigest() == receipt['nonthinking_sha256'],
                        'candidate source preservation receipt differs')
                if old['row_id'] in repair_ids:
                    require(family == 'S2.7' and record['case_id'] == 'S2.7.13'
                            and receipt.get('pagination_repair') is True
                            and hashlib.sha256(after).hexdigest() == receipt['output_nonthinking_sha256'],
                            'authorized pagination repair receipt differs')
                    validate_repair_delta(old, revised)
                    repaired.add(old['row_id'])
                else:
                    require(not receipt.get('pagination_repair') and before == after,
                            'candidate changes non-reasoning fields outside the authorized 64 rows')
                    reasoning_only_before.update(before); reasoning_only_after.update(after)
                require(receipt['native_source_and_predicate_checked'] is True
                        and receipt['independent_prefix_and_value_checked'] is True
                        and receipt['budget']['violations'] == []
                        and receipt['budget']['final_json_valid'] is True, 'row checks did not pass')
                require([m.get('thinking') for m in old['messages'][3:] if m['role'] == 'assistant']
                        != [m.get('thinking') for m in revised['messages'][3:] if m['role'] == 'assistant'],
                        'selected S2 row was not rewritten')
                unchanged_before.update(before); unchanged_after.update(after)
                cases[record['case_id']] += 1
                cohorts[record['disposition']] += 1
            else:
                require(stage in ('S0', 'S1'), 'unexpected replay stage')
                revised, revised_raw = old, raw
                replay_before.update(raw); replay_after.update(revised_raw)
            flatten_row(revised, expected_split='train', contract_routes=baseline['contract_routes'])
            trace = model_trace_sha256(revised)
            require(revised['row_id'] not in ids and trace not in traces, 'duplicate training identity or model trace')
            ids.add(revised['row_id']); traces.add(trace)
            output.write(revised_raw)
            if number % 25000 == 0:
                print(f'Assembled and checked {number:,} training rows.', flush=True)
        require(not old_stream.read(1), 'source rows remain after inventory')
        require(all(not s.read(1) for s in [*candidates.values(), *receipts.values()]), 'unused family rows remain')
        output.close()
        require(dict(stages) == {'S2': 201728, 'S1': 37824, 'S0': 12608}, 'training/replay budget changed')
        require(set(cases) == {c['case_id'] for c in baseline['cases']} and set(cases.values()) == {512},
                'retained type coverage or quota changed')
        require(cohorts == {'protected': 186 * 512, 'editable': 208 * 512}, 'original cohort coverage changed')
        require(repaired == repair_ids, 'authorized pagination repair coverage changed')
        require(reasoning_only_before.digest() == reasoning_only_after.digest()
                and replay_before.digest() == replay_after.digest(), 'preserved training fields changed')
        # Preserve held-out corpus bytes opaquely. No held-out row is decoded,
        # and the sealed evaluator tree is never opened.
        for name in ('validation.jsonl', 'test.jsonl'):
            shutil.copyfile(source / name, staging / name)
            require(artifact(staging / name) == baseline['corpus_files'][name], 'held-out bytes changed')
        inputs.assert_unchanged()
        manifest = {'schema_version': 'mentor-rl-s2-production-reasoning-v3',
            'production_id': OUTPUT.name, 'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'],
            'comparison': 's2_production_v1_8k', 'corpus_data_ready': True, 'training_handoff_prepared': False,
            'pending_training_work': 'Generation alarm and new pinned training/evaluation handoff.',
            'retained_cases': len(cases), 'excluded_case_ids': baseline['excluded_case_ids'],
            'per_case_quotas': source_manifest['per_case_quotas'], 'budget': source_manifest['budget'],
            'panel_id': source_manifest['panel_id'], 'contract_routes': baseline['contract_routes'],
            'scope': baseline['scope'], 'catalog': baseline['catalog'], 'tokenizer': baseline['tokenizer'],
            'limits': LIMITS, 's2_types_changed': 394, 's2_reasoning_rows_changed': stages['S2'],
            'original_cohort_rows': dict(cohorts), 'case_training_rows': dict(sorted(cases.items())),
            'family_candidates': {f: {**v['pin'], 'build_id': v['manifest']['build_id']} for f, v in families.items()},
            's2_nonthinking_before_sha256': unchanged_before.hexdigest(),
            's2_nonthinking_after_sha256': unchanged_after.hexdigest(),
            's2_reasoning_only_rows': stages['S2'] - len(repaired),
            's2_reasoning_only_nonthinking_before_sha256': reasoning_only_before.hexdigest(),
            's2_reasoning_only_nonthinking_after_sha256': reasoning_only_after.hexdigest(),
            'pagination_repair': {'authorization': 'User: Allow the 64-row pagination repair.',
                'source_failure_inventory': REPAIR_FAILURES, 'rows': len(repaired), 'row_ids': sorted(repaired),
                'case_id': 'S2.7.13', 'old_calls_per_row': 6, 'new_calls_per_row': 4,
                'questions_and_computed_results_unchanged': True,
                'change': 'Remove injected empty pages; regenerate native calls, responses and provenance.'},
            'replay_before_sha256': replay_before.hexdigest(), 'replay_after_sha256': replay_after.hexdigest(),
            'all_s2_gold_budgets_pass': True, 'all_s2_native_and_prefix_checks_pass': True,
            'held_out_corpus_bytes_unchanged': True, 'held_out_bodies_decoded': False,
            'validation_reasoning_style': 'v1; revised-format validation remains separate work',
            'model_screen': 'Waived by the user for the direct overnight rebuild.',
            'jobs_submitted': False, 'generation_alarm_implemented': False,
            'assembly_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, OUTPUT)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='rebuild and require identical published corpus')
    args = parser.parse_args()
    result = build(check=args.check)
    print(json.dumps({'build_id': result['build_id'], 'rows': result['budget']['train'], 'check': args.check}))
