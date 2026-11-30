#!/usr/bin/env python3
"""Build an immutable S2.8.16 reasoning-only pilot from frozen training rows.

The output is a candidate delta, not the combined v2 release or permission to
train. No held-out corpus body, evaluator artifact, model, or scheduler opens.
"""

from copy import deepcopy
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish
from runtime.world_model.s2_case_specs_v2 import SPEC_PATH, load_case_specs, encoded, fingerprint
from runtime.world_model.s2_production_adapter import flatten_row, tokenize_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_3_tokens import load_tokenizer, RENDER_DATE


CASE_ID = 'S2.8.16'
VERSION = 'mentor-rl-s2-8-16-trace-pilot-v2'
BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
VALIDATION = ROOT / 'data/world_model_v4/diagnostics/s2_v2_trace_validation/manifest.json'
VALIDATION_AUDIT_ID = '6a293f2f15c5a8f9e92013bf0447266aff5a9df10456ca599da5555bf9e917d5'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_8_16_pilot'
CODE = [Path(__file__), ROOT / 'runtime/world_model/s2_8_trace_pilot_v2.py']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def wire(row):
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def safe_directory(inputs, value):
    path = inputs.path(value)
    for name in ('data/world_model_v4/corpora', 'data/world_model_v4/eval_runs', 'dashboard', 'site_data', 'site'):
        require(not path.is_relative_to((ROOT / name).resolve()), 'corpus/evaluator/dashboard output is forbidden')
    return path


def output_path(inputs, value):
    output = safe_directory(inputs, value)
    for name in ('s2_v2_baseline', 's2_v2_conventions', 's2_v2_case_specs', 's2_v2_trace_plans', 's2_v2_trace_validation'):
        protected = (ROOT / 'data/world_model_v4/diagnostics' / name).resolve()
        require(not output.is_relative_to(protected) and not protected.is_relative_to(output), 'output overlaps immutable prior receipts')
    require(not any(path.is_relative_to(output) for path in inputs.verified), 'output overlaps pinned input files')
    return output


def select_inventory(inputs, baseline, case_id=CASE_ID):
    require(case_id == CASE_ID, 'this initial pilot accepts only S2.8.16')
    cases = [case for case in baseline['cases'] if case['case_id'] == case_id]
    require(len(cases) == 1 and cases[0]['disposition'] == 'editable', 'pilot case is not approved editable')
    path = BASELINE.parent / 'train_inventory.jsonl'
    pin = baseline['files']['train_inventory.jsonl']
    inputs.verify({'path': str(path), 'sha256': pin['sha256']})
    selected, lines, seen = [], 0, set()
    with inputs.path(path).open() as stream:
        for line in stream:
            lines += 1
            record = json.loads(line)
            if record['case_id'] != case_id:
                continue
            require(record['split'] == 'train' and record['stage'] == 'S2' and record['disposition'] == 'editable',
                    'inventory pilot entry is not an editable training row')
            require(record['row_id'] not in seen, 'duplicate training inventory row')
            seen.add(record['row_id'])
            selected.append(record)
    case = cases[0]
    require(lines == pin['row_count'] and len(selected) == case['training_rows'] == 512, 'pilot inventory count differs')
    require(len({item['split_unit'] for item in selected}) == case['source_groups'], 'pilot source-group count differs')
    digest = hashlib.sha256(b''.join(bytes.fromhex(item['raw_row_sha256']) for item in selected)).hexdigest()
    require(digest == case['raw_rows_sha256'], 'pilot per-case baseline row digest differs')
    require([item['byte_offset'] for item in selected] == sorted({item['byte_offset'] for item in selected}),
            'inventory offsets overlap or are out of order')
    require(all(first['byte_offset'] + first['byte_length'] <= second['byte_offset']
                for first, second in zip(selected, selected[1:])), 'frozen training byte ranges overlap')
    return selected


def read_training_row(stream, record):
    require(record['case_id'] == CASE_ID and record['split'] == 'train' and record['disposition'] == 'editable'
            and record['stage'] == 'S2',
            'only approved pilot training rows can be read')
    require(type(record['byte_offset']) is int and record['byte_offset'] >= 0
            and type(record['byte_length']) is int and record['byte_length'] > 0, 'invalid frozen training byte range')
    stream.seek(record['byte_offset'])
    raw = stream.read(record['byte_length'])
    require(raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest() == record['raw_row_sha256'], 'frozen training row hash differs')
    row = json.loads(raw)
    meta = row['metadata']
    require(row['row_id'] == record['row_id'] and meta['catalog_case_id'] == CASE_ID
            and meta['question_family'] == 'S2.8' and meta['split'] == 'train'
            and meta['split_unit'] == record['split_unit'] and 'source_stage' not in meta, 'training row identity or split differs')
    require(model_trace_sha256(row) == record['model_trace_sha256'], 'original model-visible trace identity differs')
    return row


def without_thinking(row):
    row = deepcopy(row)
    for message in row['messages']:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return row


def inputs_and_baseline(output_dir):
    inputs = Inputs(ROOT)
    output_path(inputs, output_dir)  # Reject unsafe destinations before inputs open.
    bundle = load_case_specs()
    inputs.read({'path': str(SPEC_PATH)})
    for pin in bundle['metadata_input_pins']:
        inputs.verify(pin)
    baseline, _ = inputs.json(bundle['baseline'])
    require(bundle['baseline_id'] == baseline['baseline_id'], 'baseline binding differs')
    audit, _ = inputs.json({'path': str(VALIDATION)})
    require(audit['audit_id'] == VALIDATION_AUDIT_ID and audit['valid'] is True and audit['failure_count'] == 0
            and audit['case_spec_bundle_id'] == bundle['bundle_id']
            and audit['audit_id'] == fingerprint({key: value for key, value in audit.items() if key != 'audit_id'}),
            'independent-validator handoff is not intact')
    require(set(audit['files']) == {'plan_checks.jsonl'}, 'independent-validator receipt artifact set differs')
    for pin in audit['input_pins']:
        inputs.verify(pin)
    for name, expected in audit['files'].items():
        path = inputs.path(VALIDATION.parent / name)
        require(artifact(path) == expected, 'independent-validator receipt artifact differs')
        inputs.verify({'path': str(path), 'sha256': expected['sha256']})
    for path in CODE:
        inputs.read({'path': str(path)})
    selected = select_inventory(inputs, baseline)
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    pin = baseline['corpus_files']['train.jsonl']
    require(train.stat().st_size == pin['bytes'], 'original training corpus size differs')
    # Full opaque hash proves that all original rows, including protected and
    # replay rows, still match the frozen baseline without parsing them.
    inputs.verify({'path': str(train), 'sha256': pin['sha256']})
    for source in baseline['source_views'][:1]:
        inputs.verify(source['manifest'])
        for source_pin in source['native_source_pins']:
            inputs.verify(source_pin)
    for name, sha in baseline['tokenizer']['artifacts'].items():
        inputs.verify({'path': str(Path(baseline['tokenizer']['path']) / name), 'sha256': sha})
    return inputs, output_path(inputs, output_dir), baseline, bundle, selected, train


def _preview(examples):
    lines = ['# S2.8.16 pilot: before and after', '',
             'These are frozen training examples with revised current-turn reasoning. Structured targets and context are preserved.', '']
    for old, new in examples:
        lines.extend(['## ' + old['row_id'], '', 'Request:', '', old['messages'][2]['content'], '',
                      'Before:', '', old['messages'][-1]['thinking'], '', 'After:', '',
                      new['messages'][-1]['thinking'], '', 'Preserved final answer:', '', '```json',
                      json.dumps(new['messages'][-1]['content'], ensure_ascii=False, indent=2), '```', ''])
    return '\n'.join(lines).encode()


def build(output_dir=OUTPUT):
    from runtime.world_model.s2_8_trace_pilot_v2 import prepare_context, adapt_row
    inputs, output, baseline, bundle, selected, train = inputs_and_baseline(output_dir)
    context = prepare_context(baseline, bundle)
    source_inputs = context['_pilot_inputs']
    for path, sha in source_inputs.verified.items():
        inputs.verify({'path': str(path), 'sha256': sha})
    tokenizer = load_tokenizer(baseline['tokenizer'])
    rows, checks, plans, previews = [], [], {}, []
    identities, original_tokens, revised_tokens, revised_raw = set(), [], [], []
    for index, record in enumerate(selected):
        with train.open('rb') as stream:
            old = read_training_row(stream, record)
        result = adapt_row(old, context, bundle)
        row, plan = result['row'], result['plan']
        require(encoded(without_thinking(old)) == encoded(without_thinking(row)), 'pilot changed a field other than assistant thinking')
        require(row['messages'][-1]['thinking'] != old['messages'][-1]['thinking'], 'pilot did not revise the reasoning')
        before = flatten_row(old, expected_split='train', contract_routes=baseline['contract_routes'])
        after = flatten_row(row, expected_split='train', contract_routes=baseline['contract_routes'])
        require(set(after) == {'trace_json', 'metadata_json', 'question_family', 'record_id', 'fact_id', 'prompt_form_id', 'split'}
                and all(before[key] == after[key] for key in before if key != 'trace_json'), 'seven-column trainer identity differs')
        old_tokens = tokenize_row(old, tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
        new_tokens = tokenize_row(row, tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
        identity = model_trace_sha256(row)
        require(identity not in identities, 'revised pilot contains duplicate model-visible traces')
        identities.add(identity)
        data = wire(row)
        raw_sha = hashlib.sha256(data).hexdigest()
        rows.append(data)
        revised_raw.append(bytes.fromhex(raw_sha))
        original_tokens.append(len(old_tokens['input_ids']))
        revised_tokens.append(len(new_tokens['input_ids']))
        binding = {'row_id': row['row_id'], 'case_id': CASE_ID, 'split_unit': record['split_unit'],
                   'original_raw_sha256': record['raw_row_sha256'], 'revised_raw_sha256': raw_sha,
                   'preserved_fields_sha256': fingerprint(without_thinking(row)), 'model_trace_sha256': identity,
                   'plan_id': plan['plan_id'], 'source_predicate_checked': True, 'original_family_validator_passed': True,
                   'independent_validation': result['validation'], 'original_tokens': len(old_tokens['input_ids']),
                   'revised_tokens': len(new_tokens['input_ids']), 'assistant_tokens': sum(new_tokens['completion_mask']),
                   'supervision_checked': True, 'truncation_applied': False}
        checks.append(encoded(binding))
        plans.setdefault(plan['plan_id'], {'plan': plan, 'slots': result['slots'], 'independent_validation': result['validation']})
        if index in (0, len(selected) // 2, len(selected) - 1):
            previews.append((old, row))
    require(len(rows) == 512 and len(plans) == 1, 'initial pilot row or literal execution-group count differs')
    # Rehash, rather than relying only on timestamps, after the entire build.
    require(artifact(train) == baseline['corpus_files']['train.jsonl'], 'original training corpus changed during pilot build')
    selected_case = next(case for case in baseline['cases'] if case['case_id'] == CASE_ID)
    report = {'schema_version': VERSION, 'case_id': CASE_ID, 'baseline_id': baseline['baseline_id'],
              'case_spec_bundle_id': bundle['bundle_id'], 'pilot_rows_revised': len(rows), 'unique_plans': len(plans),
              'rows_before': selected_case['training_rows'], 'rows_after': len(rows),
              'source_groups_before': selected_case['source_groups'], 'source_groups_after': len({row['split_unit'] for row in selected}),
              'execution_cache_stats': deepcopy(context['pilot_stats']),
              'original_case_raw_sha256': selected_case['raw_rows_sha256'],
              'revised_case_raw_sha256': hashlib.sha256(b''.join(revised_raw)).hexdigest(),
              'original_training_file': {'path': inputs.name(train), **baseline['corpus_files']['train.jsonl']},
              'original_training_rehashed_before_and_after': True,
              'protected_case_hashes': {case['case_id']: case['raw_rows_sha256'] for case in baseline['cases'] if case['disposition'] == 'protected'},
              'other_s2_cases_unchanged': len(baseline['cases']) - 1,
              'protected_s2_rows_unchanged': baseline['files']['protected_inventory.jsonl']['row_count'],
              'replay_rows_unchanged': baseline['files']['replay_inventory.jsonl']['row_count'], 'original_corpus_rows_modified': 0,
              'native_source_replay': True, 'independent_validation': True, 'source_predicate_checked': True,
              'seven_column_interface_checked': True, 'all_revised_model_traces_unique': True,
              'remaining_editable_s2_8_cases': [case['case_id'] for case in baseline['cases']
                                               if case['family'] == 'S2.8' and case['disposition'] == 'editable' and case['case_id'] != CASE_ID],
              'family_exclusions_unchanged': [case for case in baseline['excluded_case_ids'] if case.startswith('S2.8.')],
              'tokens': {'baseline_min': min(original_tokens), 'baseline_max': max(original_tokens),
                         'revised_min': min(revised_tokens), 'revised_max': max(revised_tokens),
                         'limit': 8192, 'truncation_applied': False, 'render_date': RENDER_DATE},
              'scope': 'single_case_training_candidate_delta', 'full_family_rollout_complete': False,
              'full_release_assembled': False, 'llm_rewrites_applied': False, 'jobs_submitted': False,
              'heldout_bodies_opened': False, 'skipped_cases': [],
              'package_versions': {name: importlib.metadata.version(name) for name in ('transformers', 'tokenizers', 'jinja2', 'jsonschema')},
              'input_pins': sorted([{'path': inputs.name(path), 'sha256': sha} for path, sha in inputs.verified.items()], key=lambda pin: pin['path'])}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-8-16-pilot-', dir=output.parent) as temporary:
        staging = Path(temporary)
        (staging / 'rows.jsonl').write_bytes(b''.join(rows))
        (staging / 'row_checks.jsonl').write_bytes(b''.join(checks))
        (staging / 'plans.jsonl').write_bytes(b''.join(encoded(plans[key]) for key in sorted(plans)))
        (staging / 'preview.md').write_bytes(_preview(previews))
        report['files'] = {name: artifact(staging / name) for name in ('rows.jsonl', 'row_checks.jsonl', 'plans.jsonl', 'preview.md')}
        report['build_id'] = fingerprint(report)
        (staging / 'manifest.json').write_bytes(encoded(report))
        source_inputs.assert_unchanged()
        inputs.assert_unchanged()
        publish(staging, output)
    return report


def check(output_dir=OUTPUT):
    inputs = Inputs(ROOT)
    output = output_path(inputs, output_dir)
    actual, _ = inputs.json({'path': str(output / 'manifest.json')})
    require(actual['build_id'] == fingerprint({key: value for key, value in actual.items() if key != 'build_id'}), 'pilot build identity differs')
    require(set(actual['files']) == {'rows.jsonl', 'row_checks.jsonl', 'plans.jsonl', 'preview.md'}, 'pilot artifact set differs')
    for name, expected in actual['files'].items():
        require(artifact(inputs.path(output / name)) == expected, 'pilot artifact hash differs: ' + name)
    with tempfile.TemporaryDirectory(prefix='s2-8-16-pilot-check-') as temporary:
        fresh = Path(temporary) / 'pilot'
        expected = build(fresh)
        require(actual == expected, 'pilot receipt differs from fresh source execution')
        for name in actual['files']:
            require(artifact(inputs.path(output / name)) == artifact(fresh / name), 'pilot artifact differs from fresh execution: ' + name)
    inputs.assert_unchanged()
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    try:
        report = check(args.output_dir) if args.check else build(args.output_dir)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'S2.8.16 pilot failed: {error}\n')
    print(json.dumps({key: report[key] for key in ('build_id', 'pilot_rows_revised', 'unique_plans', 'tokens')}, indent=2))


if __name__ == '__main__':
    main()
