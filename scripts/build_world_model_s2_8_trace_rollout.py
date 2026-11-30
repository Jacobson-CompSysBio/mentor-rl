#!/usr/bin/env python3
"""Build the S2.8 family candidate: revise 13 editable types, copy 16 protected.

Reads only hash-verified frozen training rows and pinned native sources. This
is a family candidate, not the combined corpus, LLM rewrite stage, or a job.
"""

from collections import Counter, defaultdict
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
from scripts.build_world_model_s2_8_trace_pilot import wire, without_thinking
from runtime.world_model.s2_case_specs_v2 import SPEC_PATH, load_case_specs, encoded, fingerprint
from runtime.world_model.s2_production_adapter import flatten_row, tokenize_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_3_tokens import load_tokenizer, RENDER_DATE


VERSION = 'mentor-rl-s2-8-trace-rollout-v2'
BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
VALIDATION = ROOT / 'data/world_model_v4/diagnostics/s2_v2_trace_validation/manifest.json'
VALIDATION_AUDIT_ID = '6a293f2f15c5a8f9e92013bf0447266aff5a9df10456ca599da5555bf9e917d5'
PILOT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_8_16_pilot/manifest.json'
PILOT_BUILD_ID = '7dfbf66f5d5fc4c75f12e51c21c13ace872d371aedd135a4bfd8b1561ce51618'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_s2_8_rollout'
CODE = [Path(__file__), *(ROOT / 'runtime/world_model' / name for name in (
    's2_8_trace_rollout_v2.py', 's2_8_trace_validation_v2.py', 's2_8_trace_render_v2.py'))]
FILES = {'rows.jsonl', 'row_checks.jsonl', 'plans.jsonl', 'preview.md'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_directory(inputs, value):
    path = inputs.path(value)
    for name in ('data/world_model_v4/corpora', 'data/world_model_v4/eval_runs', 'dashboard', 'site_data', 'site'):
        require(not path.is_relative_to((ROOT / name).resolve()), 'corpus/evaluator/dashboard output is forbidden')
    return path


def output_path(inputs, value):
    path = safe_directory(inputs, value)
    for name in ('s2_v2_baseline', 's2_v2_conventions', 's2_v2_case_specs', 's2_v2_trace_plans',
                 's2_v2_trace_validation', 's2_v2_s2_8_16_pilot'):
        protected = (ROOT / 'data/world_model_v4/diagnostics' / name).resolve()
        require(not path.is_relative_to(protected) and not protected.is_relative_to(path), 'output overlaps immutable prior receipts')
    require(not any(pin.is_relative_to(path) for pin in inputs.verified), 'output overlaps pinned input files')
    return path


def _cases(baseline):
    return {case['case_id']: case for case in baseline['cases'] if case['family'] == 'S2.8'}


def select_inventory(inputs, baseline, case_ids=None, include_protected=False):
    cases = _cases(baseline)
    editable = {key for key, case in cases.items() if case['disposition'] == 'editable'}
    protected = set(cases) - editable
    require(len(editable) == 13 and len(protected) == 16, 'frozen S2.8 editability scope differs')
    wanted = set(cases) if include_protected else editable
    if case_ids is not None:
        require(isinstance(case_ids, (list, tuple, set)) and bool(case_ids), 'case selection must be nonempty')
        requested = set(case_ids)
        require(requested <= wanted, 'case is protected, excluded, or outside the S2.8 scope')
        wanted = requested
    path = BASELINE.parent / 'train_inventory.jsonl'
    pin = baseline['files']['train_inventory.jsonl']
    inputs.verify({'path': str(path), 'sha256': pin['sha256']})
    rows, by_case, seen, line_count = [], defaultdict(list), set(), 0
    with inputs.path(path).open() as stream:
        for line in stream:
            line_count += 1
            record = json.loads(line)
            if record['case_id'] not in wanted:
                continue
            case = cases[record['case_id']]
            require(record['split'] == 'train' and record['stage'] == 'S2'
                    and record['disposition'] == case['disposition'], 'inventory identity or training disposition differs')
            require(record['row_id'] not in seen, 'duplicate frozen training inventory row')
            seen.add(record['row_id'])
            rows.append(record)
            by_case[record['case_id']].append(record)
    require(line_count == pin['row_count'] and set(by_case) == wanted, 'inventory coverage differs')
    for key, selected in by_case.items():
        case = cases[key]
        require(len(selected) == case['training_rows'] == 512, 'per-case row quota differs: ' + key)
        require(len({row['split_unit'] for row in selected}) == case['source_groups'], 'source groups differ: ' + key)
        raw_hash = hashlib.sha256(b''.join(bytes.fromhex(row['raw_row_sha256']) for row in selected)).hexdigest()
        require(raw_hash == case['raw_rows_sha256'], 'frozen per-case raw digest differs: ' + key)
    require(all(first['byte_offset'] + first['byte_length'] <= second['byte_offset']
                for first, second in zip(rows, rows[1:])), 'training byte ranges overlap or are out of order')
    return rows


def read_training_row(stream, record):
    require(isinstance(record['case_id'], str) and record['case_id'].startswith('S2.8.')
            and record['split'] == 'train' and record['stage'] == 'S2'
            and record['disposition'] in ('editable', 'protected'), 'only frozen S2.8 training rows are accepted')
    require(type(record['byte_offset']) is int and record['byte_offset'] >= 0
            and type(record['byte_length']) is int and record['byte_length'] > 0, 'invalid frozen training byte range')
    stream.seek(record['byte_offset'])
    raw = stream.read(record['byte_length'])
    require(raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest() == record['raw_row_sha256'], 'frozen training row hash differs')
    row = json.loads(raw)
    meta = row['metadata']
    require(row['row_id'] == record['row_id'] and meta['catalog_case_id'] == record['case_id']
            and meta['question_family'] == 'S2.8' and meta['split'] == 'train'
            and meta['split_unit'] == record['split_unit'] and 'source_stage' not in meta, 'training row identity or split differs')
    require(model_trace_sha256(row) == record['model_trace_sha256'], 'original model-visible trace identity differs')
    return row


def inputs_and_baseline(output_dir):
    inputs = Inputs(ROOT)
    output_path(inputs, output_dir)
    bundle = load_case_specs()
    inputs.read({'path': str(SPEC_PATH)})
    for pin in bundle['metadata_input_pins']:
        inputs.verify(pin)
    baseline, _ = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline binding differs')
    for path, identity_field, identity in ((VALIDATION, 'audit_id', VALIDATION_AUDIT_ID), (PILOT, 'build_id', PILOT_BUILD_ID)):
        receipt, _ = inputs.json({'path': str(path)})
        require(receipt[identity_field] == identity
                and identity == fingerprint({key: value for key, value in receipt.items() if key != identity_field}),
                'prior implementation handoff identity differs')
        for pin in receipt['input_pins']:
            inputs.verify(pin)
        expected_files = {'plan_checks.jsonl'} if path == VALIDATION else FILES
        require(set(receipt['files']) == expected_files, 'prior receipt artifact set differs')
        for name, expected in receipt['files'].items():
            child = inputs.path(path.parent / name)
            require(artifact(child) == expected, 'prior receipt artifact differs')
            inputs.verify({'path': str(child), 'sha256': expected['sha256']})
    for path in CODE:
        inputs.read({'path': str(path)})
    selected = select_inventory(inputs, baseline, include_protected=True)
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    train_pin = baseline['corpus_files']['train.jsonl']
    require(train.stat().st_size == train_pin['bytes'], 'original training corpus size differs')
    inputs.verify({'path': str(train), 'sha256': train_pin['sha256']})
    for name, value in baseline['tokenizer']['artifacts'].items():
        inputs.verify({'path': str(Path(baseline['tokenizer']['path']) / name), 'sha256': value})
    return inputs, output_path(inputs, output_dir), baseline, bundle, selected, train


def _preview(examples):
    lines = ['# S2.8 before and after', '',
             'One frozen training example per revised type. Prompts, tools, evidence, and structured targets are preserved.', '']
    for old, revised in examples:
        lines.extend(['## ' + old['metadata']['catalog_case_id'] + ' — ' + old['row_id'], '',
                      'Request:', '', next(message['content'] for message in old['messages'] if message['role'] == 'user'), ''])
        before = [message['thinking'] for message in old['messages'] if message['role'] == 'assistant']
        after = [message['thinking'] for message in revised['messages'] if message['role'] == 'assistant']
        for index, (original, updated) in enumerate(zip(before, after)):
            lines.extend(['### Assistant turn ' + str(index + 1), '', 'Before:', '', original, '', 'After:', '', updated, ''])
        lines.extend(['Preserved final answer:', '', '```json', json.dumps(revised['messages'][-1]['content'], ensure_ascii=False, indent=2), '```', ''])
    return '\n'.join(lines).encode()


def build(output_dir=OUTPUT, *, progress=lambda message: None):
    from runtime.world_model.s2_8_trace_rollout_v2 import prepare_context, adapt_row
    inputs, output, baseline, bundle, selected, train = inputs_and_baseline(output_dir)
    context = prepare_context(baseline, bundle)
    progress('Loaded the pinned complete S2.8 native source context.')
    source_inputs = context['_pilot_inputs']
    for path, value in source_inputs.verified.items():
        inputs.verify({'path': str(path), 'sha256': value})
    tokenizer = load_tokenizer(baseline['tokenizer'])
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, case_hashes, tokens, before_tokens = Counter(), defaultdict(list), defaultdict(list), defaultdict(list)
    plans, previews, preview_aliases, identities, row_ids, decisions = {}, {}, {}, set(), set(), Counter()
    case_plans, case_groups = defaultdict(set), defaultdict(set)
    changed = protected = 0
    with tempfile.TemporaryDirectory(prefix='.s2-8-rollout-', dir=output.parent) as temporary:
        staging = Path(temporary)
        with (staging / 'rows.jsonl').open('wb') as rows_out, (staging / 'row_checks.jsonl').open('wb') as checks_out, train.open('rb') as source:
            for record in selected:
                old = read_training_row(source, record)
                key = record['case_id']
                require(old['row_id'] not in row_ids, 'duplicate family row ID')
                row_ids.add(old['row_id'])
                check_row = {'row_id': old['row_id'], 'case_id': key, 'disposition': record['disposition'],
                             'split_unit': record['split_unit'], 'original_raw_sha256': record['raw_row_sha256']}
                if record['disposition'] == 'protected':
                    source.seek(record['byte_offset'])
                    raw = source.read(record['byte_length'])
                    require(hashlib.sha256(raw).hexdigest() == record['raw_row_sha256'], 'protected raw row changed during copying')
                    identity = record['model_trace_sha256']
                    check_row.update(raw_bytes_identical=True, model_trace_sha256=identity)
                    protected += 1
                else:
                    try:
                        result = adapt_row(old, context, bundle)
                    except ValueError as error:
                        raise ValueError(f'{key} {old["row_id"]}: {error}') from error
                    revised, plan = result['row'], result['plan']
                    require(encoded(without_thinking(old)) == encoded(without_thinking(revised)), 'a non-thinking field changed')
                    require(any(first.get('thinking') != second.get('thinking') for first, second in zip(old['messages'], revised['messages'])
                                if first['role'] == 'assistant'), 'row reasoning was not revised')
                    before = flatten_row(old, expected_split='train', contract_routes=baseline['contract_routes'])
                    after = flatten_row(revised, expected_split='train', contract_routes=baseline['contract_routes'])
                    require(set(after) == {'trace_json', 'metadata_json', 'question_family', 'record_id', 'fact_id', 'prompt_form_id', 'split'}
                            and all(before[field] == after[field] for field in before if field != 'trace_json'), 'seven-column trainer identity differs')
                    original_wire = tokenize_row(old, tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
                    revised_wire = tokenize_row(revised, tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
                    before_tokens[key].append(len(original_wire['input_ids']))
                    tokens[key].append(len(revised_wire['input_ids']))
                    raw, identity = wire(revised), model_trace_sha256(revised)
                    check_row.update(preserved_fields_sha256=fingerprint(without_thinking(revised)), plan_id=plan['plan_id'],
                                     model_trace_sha256=identity, independent_validation=result['validation'],
                                     original_tokens=len(original_wire['input_ids']), revised_tokens=len(revised_wire['input_ids']),
                                     assistant_tokens=sum(revised_wire['completion_mask']), source_predicate_checked=True,
                                     original_family_validator_passed=True, supervision_checked=True, truncation_applied=False)
                    plans.setdefault(plan['plan_id'], {'plan': plan, 'slots': result['slots'], 'independent_validation': result['validation']})
                    case_plans[key].add(plan['plan_id'])
                    decisions.update(turn['decision']['kind'] for turn in plan['turns'])
                    has_alias = any(turn.get('direction_equivalence_proof') is not None
                                    or (turn.get('partial_degree_proof') or {}).get('direction_equivalence_proof') is not None
                                    for turn in plan['turns'])
                    if key not in previews or has_alias and not preview_aliases[key]:
                        previews[key] = (old, revised)
                        preview_aliases[key] = has_alias
                    changed += 1
                require(identity not in identities, 'family candidate contains duplicate model-visible traces')
                identities.add(identity)
                output_hash = hashlib.sha256(raw).hexdigest()
                check_row['output_raw_sha256'] = output_hash
                case_hashes[key].append(bytes.fromhex(output_hash))
                case_groups[key].add(record['split_unit'])
                counts[key] += 1
                rows_out.write(raw)
                checks_out.write(encoded(check_row))
                if (changed + protected) % 2048 == 0:
                    progress(f'Checked {changed + protected}/{len(selected)} family rows ({changed} revised, {protected} copied exactly).')
        cases = _cases(baseline)
        require(changed == 13 * 512 and protected == 16 * 512 and len(selected) == 29 * 512,
                'full family candidate coverage differs')
        case_reports = []
        for key, case in cases.items():
            raw_sha = hashlib.sha256(b''.join(case_hashes[key])).hexdigest()
            require(counts[key] == case['training_rows'] == 512 and len(case_groups[key]) == case['source_groups'],
                    'case rows/source groups differ: ' + key)
            if case['disposition'] == 'protected':
                require(raw_sha == case['raw_rows_sha256'], 'protected per-case raw-byte digest changed: ' + key)
            case_reports.append({'case_id': key, 'disposition': case['disposition'], 'rows_before': case['training_rows'],
                                 'rows_after': counts[key], 'source_groups_before': case['source_groups'],
                                 'source_groups_after': len(case_groups[key]), 'original_raw_rows_sha256': case['raw_rows_sha256'],
                                 'output_raw_rows_sha256': raw_sha, 'unique_plans': len(case_plans[key]),
                                 'baseline_tokens_min': min(before_tokens[key]) if before_tokens[key] else None,
                                 'baseline_tokens_max': max(before_tokens[key]) if before_tokens[key] else None,
                                 'revised_tokens_min': min(tokens[key]) if tokens[key] else None,
                                 'revised_tokens_max': max(tokens[key]) if tokens[key] else None})
        require(artifact(train) == baseline['corpus_files']['train.jsonl'], 'original training file changed during rollout')
        (staging / 'plans.jsonl').write_bytes(b''.join(encoded(plans[key]) for key in sorted(plans)))
        (staging / 'preview.md').write_bytes(_preview([previews[key] for key in sorted(previews, key=lambda value: int(value.rsplit('.', 1)[1]))]))
        measured = [value for values in tokens.values() for value in values]
        report = {'schema_version': VERSION, 'family': 'S2.8', 'baseline_id': baseline['baseline_id'],
                  'case_spec_bundle_id': bundle['bundle_id'], 'training_rows': len(selected), 'revised_rows': changed,
                  'protected_rows_copied_exactly': protected, 'changed_types': 13, 'protected_types': 16,
                  'unique_plans': len(plans), 'cases': case_reports, 'turn_decisions': dict(decisions),
                  'excluded_case_ids': [key for key in baseline['excluded_case_ids'] if key.startswith('S2.8.')],
                  'original_training_file': {'path': inputs.name(train), **baseline['corpus_files']['train.jsonl']},
                  'original_training_rehashed_before_and_after': True, 'original_corpus_rows_modified': 0,
                  'protected_all_s2_rows_unchanged': baseline['files']['protected_inventory.jsonl']['row_count'],
                  'replay_rows_unchanged': baseline['files']['replay_inventory.jsonl']['row_count'],
                  'native_source_replay': True, 'independent_validation': True, 'source_predicates_checked': True,
                  'seven_column_interface_checked': True, 'all_model_traces_unique': True,
                  'tokens': {'revised_min': min(measured), 'revised_max': max(measured), 'limit': 8192,
                             'truncation_applied': False, 'render_date': RENDER_DATE},
                  'execution_cache_stats': deepcopy(context.get('rollout_stats', context.get('pilot_stats', {}))),
                  'direction_equivalence_plans': sum(any(turn.get('direction_equivalence_proof') is not None
                                                         or (turn.get('partial_degree_proof') or {}).get('direction_equivalence_proof') is not None
                                                         for turn in item['plan']['turns']) for item in plans.values()),
                  'literal_direction_labels_preserved': True,
                  'full_family_rollout_complete': True, 'full_release_assembled': False, 'llm_rewrites_applied': False,
                  'heldout_bodies_opened': False, 'jobs_submitted': False, 'skipped_cases': [],
                  'workflow_continuation': 'Original user requests name no later scientific operation; retain unspecified downstream continuation without inventing one.',
                  'package_versions': {name: importlib.metadata.version(name) for name in ('transformers', 'tokenizers', 'jinja2', 'jsonschema')},
                  'input_pins': sorted([{'path': inputs.name(path), 'sha256': value} for path, value in inputs.verified.items()], key=lambda pin: pin['path'])}
        report['files'] = {name: artifact(staging / name) for name in sorted(FILES)}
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
    require(actual['build_id'] == fingerprint({key: value for key, value in actual.items() if key != 'build_id'}), 'family build identity differs')
    require(set(actual['files']) == FILES and {path.name for path in output.iterdir()} == FILES | {'manifest.json'},
            'family artifact set differs')
    for name, expected in actual['files'].items():
        require(artifact(inputs.path(output / name)) == expected, 'family artifact hash differs: ' + name)
    with tempfile.TemporaryDirectory(prefix='s2-8-rollout-check-') as temporary:
        fresh = Path(temporary) / 'family'
        expected = build(fresh)
        require(actual == expected, 'family receipt differs from fresh source execution')
        for name in FILES:
            require(artifact(inputs.path(output / name)) == artifact(fresh / name), 'family artifact differs from fresh execution: ' + name)
    inputs.assert_unchanged()
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    try:
        report = check(args.output_dir) if args.check else build(args.output_dir, progress=lambda message: print(message, file=sys.stderr, flush=True))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'S2.8 family rollout failed: {error}\n')
    print(json.dumps({key: report[key] for key in ('build_id', 'training_rows', 'revised_rows', 'protected_rows_copied_exactly', 'unique_plans', 'tokens')}, indent=2))


if __name__ == '__main__':
    main()
