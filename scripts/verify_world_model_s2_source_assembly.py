#!/usr/bin/env python3
"""Verify saved source-corpus assembly bytes without replaying native generators.

Every saved row is checked against its immutable source line and token receipt.
The existing trainer annotates representative rows from every type/cohort/route.
Sealed test files are hashed only; test reservations come from identity receipts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import MAX_LENGTH, flatten_row, tools_sha256
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_training_v4 import tokenize_training_row
from runtime.world_model.source_foundation import fingerprint
from runtime.world_model_training import LOSS_FIELD_NAMES, LOSS_SEGMENT_NAMES


def require(condition, message):
    if not condition:
        raise ValueError(message)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def artifact(path):
    digest, size = hashlib.sha256(), 0
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return {'sha256': digest.hexdigest(), 'bytes': size}


class Pins:
    """Hash each distinct input initially and again before issuing a verdict."""

    def __init__(self):
        self.values = {}

    def check(self, pin):
        value = Path(pin['path'])
        require(not value.is_absolute(), 'pinned inputs must be repository-relative')
        path = ROOT / value
        require(path.resolve().is_relative_to(ROOT.resolve()) and path.is_file()
                and not path.is_symlink() and path.resolve() == path.absolute(),
                'pinned input is missing, noncanonical, or escapes the repository')
        name = value.as_posix()
        if name not in self.values:
            self.values[name] = artifact(path)
        actual = self.values[name]
        require(actual['sha256'] == pin['sha256'], 'input hash differs: ' + name)
        if 'bytes' in pin:
            require(actual['bytes'] == pin['bytes'], 'input size differs: ' + name)
        return path

    def json(self, pin):
        return json.loads(self.check(pin).read_text())

    def recheck(self):
        for name, expected in self.values.items():
            require(artifact(ROOT / name) == expected, 'input changed during verification: ' + name)


def scoped_source(meta, namespaces):
    unit = meta.get('source_unit')
    if unit is None:
        return None
    domain = meta.get('source_domain', meta.get('source_stage'))
    require(domain in namespaces, 'source unit lacks an immutable source population')
    source = namespaces[domain]
    require(meta.get('graph_version') == source['graph_version']
            and meta.get('source_representation') == source['representation'],
            'row source population differs from its ingredient manifest')
    return compact({'source_domain': domain, 'multiplex_id': source['multiplex_id'],
                    'graph_version': source['graph_version'], 'representation': source['representation'],
                    'source_unit': unit})


def request_group(meta):
    request = meta.get('request') if isinstance(meta.get('request'), dict) else {}
    return '/'.join([meta['question_family'], meta.get('question_kind') or meta.get('request_kind') or 'native_lookup',
                     meta.get('mode') or request.get('mode') or 'not_applicable', str(meta.get('framing'))])


def contract_route(row):
    meta = row['metadata']
    return compact({'contract_version': meta['tool_contract_version'],
                    'system_prompt_sha256': meta['system_prompt_sha256'],
                    'tools_sha256': tools_sha256(row['tools'])})


def row_record(raw, row, spec, line_number, seed):
    meta = row['metadata']
    stage = meta.get('source_stage', 'S2')
    if spec['cohort'] == 'stage_replay' and stage not in ('S0', 'S1'):
        return None
    require(raw.endswith(b'\n') and raw.count(b'\n') == 1, 'source is not a complete JSONL row')
    require(meta.get('split', 'train') == ('validation' if spec['split'] == 'legacy_validation' else spec['split']),
            'source row has another native split')
    require((stage == 'S2' and spec['cohort'] != 'stage_replay'
             and meta['question_family'] == spec['family'])
            or (stage in ('S0', 'S1') and spec['cohort'] == 'stage_replay'),
            'source stage/family differs from its configured export')
    trace = model_trace_sha256(row)
    return {'uid': f"{spec['path']}:{line_number}", 'source_file': spec['path'], 'source_line': line_number,
            'split': spec['split'], 'cohort': spec['cohort'], 'row_id': row['row_id'], 'trace': trace,
            'raw_sha256': sha(raw), 'stage': stage, 'family': meta['question_family'],
            'case': meta.get('catalog_case_id', meta['question_family']), 'split_unit': meta['split_unit'],
            'source_unit': scoped_source(meta, spec.get('namespaces', {})),
            'ordering': sha(f'{seed}:{trace}'.encode()), 'balance_group': request_group(meta),
            'source_record_id': meta.get('source_record_id'),
            'route': contract_route(row) if stage == 'S2' else 'legacy/' + stage}


def load_sources(config, pins):
    """Index only configured train/validation exports; never open test bodies."""
    specs, cases, required_pins = [], set(), {}
    for entry in config['families']:
        candidate = pins.json(entry['config'])
        manifest_path = pins.check(entry['manifest'])
        manifest = json.loads(manifest_path.read_text())
        require(manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}),
                'ingredient manifest identity differs')
        require(manifest_path.parent == (ROOT / candidate['output']).resolve()
                and manifest['config']['sha256'] == entry['config']['sha256'], 'ingredient output/config differs')
        verification = pins.json(entry['verification'])
        require(verification['build_id'] == manifest['build_id'], 'ingredient receipt names another build')
        require(all(verification.get(k) == v for k, v in entry['required_verification_values'].items()),
                'ingredient verification gates differ')
        expected_cases = set(manifest['splits']['train']['cases'])
        require(expected_cases == set(manifest['splits']['validation']['cases']), 'ingredient lost validation types')
        cases.update(expected_cases)
        for name, pin in manifest['files'].items():
            require(Path(name).name == name, 'ingredient file escapes its directory')
            path = str((manifest_path.parent / name).relative_to(ROOT))
            required_pins[path] = {'path': path, **pin}
            pins.check(required_pins[path])
        for key in ('config', 'manifest', 'verification', 'provenance'):
            if entry.get(key):
                pins.check(entry[key])
                required_pins[entry[key]['path']] = entry[key]
        for cohort, split, default in [('fresh', 'train', 'train.jsonl'), ('fresh', 'validation', 'validation.jsonl'),
                                       ('protected', 'train', 'replay_train.jsonl'), ('legacy', 'legacy_validation', 'legacy_validation.jsonl')]:
            name = entry.get('exports', {}).get(f'{cohort}_{split}', default)
            require(name in manifest['files'], 'trainer export is not ingredient-pinned')
            specs.append({'path': str((manifest_path.parent / name).relative_to(ROOT)), 'cohort': cohort,
                          'split': split, 'family': candidate['family'], 'namespaces': manifest['source_domains'],
                          'expected_rows': manifest['splits'][split]['rows'] if cohort == 'fresh' else None})
    previous = pins.json(config['previous_training_recipe'])
    previous_pin = {'path': previous['corpus']['root'] + '/manifest.json', 'sha256': previous['corpus']['manifest_sha256']}
    previous_corpus = pins.json(previous_pin)
    require(set(config['case_exposure_policy']) == cases == set(previous_corpus['case_training_rows']),
            'assembly does not preserve exactly the previous retained type inventory')
    require(config['excluded_case_ids'] == previous_corpus['excluded_case_ids'], 'excluded type inventory differs')
    require(config['training_mix'] == previous['corpus']['training_mix']
            and config['tokenizer'] == previous_corpus['tokenizer']
            and config['limits'] == previous_corpus['limits'], 'reference mixture/tokenizer/budgets changed')
    require(config['stage_replay_pool']['path'] == previous['corpus']['root'] + '/' + previous['corpus']['train_file']
            and config['stage_replay_pool']['sha256'] == previous['corpus']['train_sha256'], 'replay source changed')
    require(config['sealed_test']['path'] == previous['corpus']['root'] + '/test.jsonl'
            and config['sealed_test']['sha256'] == previous_corpus['files']['test.jsonl']['sha256']
            and config['sealed_test_rows'] == previous_corpus['budget']['test'], 'sealed test identity/count differs')
    require(config['legacy_test_panel_id'] == previous['corpus']['test_panel_id'] == previous_corpus['panel_id'],
            'historical scored test panel identity changed')
    alarm_pin = previous.get('validation_alarm', {}).get('panel_manifest')
    if alarm_pin:
        require(any(pin['path'] == alarm_pin['path'] and pin['sha256'] == alarm_pin['sha256']
                    for pin in config['legacy_scored_panels']), 'historical alarm source path/hash changed')
    pins.check(config['stage_replay_pool'])
    specs.append({'path': config['stage_replay_pool']['path'], 'cohort': 'stage_replay', 'split': 'train'})
    for pin in [config['previous_training_recipe'], previous_pin, config['stage_replay_pool'], config['sealed_test'],
                *config['legacy_scored_panels'], *(x['file'] for x in config.get('heldout_identity_reservations', []))]:
        pins.check(pin)
        required_pins[pin['path']] = pin
    helper = next(pin for pin in previous['implementation_files'] if pin['path'] == 'runtime/world_model/s2_training_v4.py')
    pins.check(helper)
    historical_code = {pin['path']: pin['sha256'] for pin in previous['implementation_files']}
    for pin in config['legacy_scored_panels']:
        panel_metadata = pins.json(pin)
        for implementation in panel_metadata.get('implementation_files', []):
            name, digest = implementation['path'], implementation['sha256']
            require(name not in historical_code or historical_code[name] == digest, 'historical source pin declarations contradict one another')
            historical_code[name] = digest
    require(all(name not in historical_code or digest == historical_code[name]
                for name, digest in config['frozen_evaluator_files'].items()), 'frozen evaluator differs from its historical source pin')
    require(len({s['path'] for s in specs}) == len(specs), 'one source file has multiple export meanings')
    records = {}
    for spec in specs:
        count = 0
        with (ROOT / spec['path']).open('rb') as stream:
            for line_number, raw in enumerate(stream, 1):
                if spec['cohort'] == 'stage_replay':
                    marker = b',"metadata":'
                    at = raw.rfind(marker)
                    meta = json.loads(raw[at + len(marker):].rstrip()[:-1]) if at >= 0 else json.loads(raw)['metadata']
                    if meta.get('source_stage') not in ('S0', 'S1'):
                        continue
                record = row_record(raw, json.loads(raw), spec, line_number, config['seed'])
                require(record['uid'] not in records, 'duplicate source coordinate')
                records[record['uid']] = record
                count += 1
        if spec.get('expected_rows') is not None:
            require(count == spec['expected_rows'], 'ingredient source row count differs')
        print(f'Indexed immutable source: {spec["path"]}: {count:,} rows', flush=True)
    return records, cases, required_pins, helper


def reservations_from_inputs(config, sources, pins):
    result = {key: set() for key in ('row_id', 'trace', 'split_unit', 'source_unit')}
    for record in sources.values():
        if record['split'] != 'train':
            for key in result:
                if record[key] is not None:
                    result[key].add(record[key])
    for entry in config.get('heldout_identity_reservations', []):
        data = pins.json(entry['file'])
        require(data['test_bodies_read'] is False, 'reservation source decoded test bodies')
        reconstructed = {key: set() for key in result}
        for pin in data['input_pins']:
            path = pins.check(pin)
            if '$.rows[*].split_unit' not in pin.get('field_paths', []):
                continue
            receipt = json.loads(path.read_text())
            require(receipt['split'] == 'test', 'sealed reservation receipt has another split')
            allowed = {'row_id', 'tokens', 'assistant_tokens', 'model_trace_sha256', 'split_unit', 'wrapper_index', 'request_template_index'}
            for row in receipt['rows']:
                require(set(row) <= allowed, 'sealed receipt contains question/answer bodies')
                reconstructed['split_unit'].add(row['split_unit'])
                reconstructed['trace'].add(row['model_trace_sha256'])
                reconstructed['row_id'].add(row['row_id'])
        for record in sources.values():
            if record['split'] != 'train':
                reconstructed['split_unit'].add(record['split_unit'])
                if record['source_unit'] is not None:
                    reconstructed['source_unit'].add(record['source_unit'])
        for key, values in data['reserved_values'].items():
            require(key in result and set(values) == reconstructed[key], 'reserved metadata values are detached: ' + key)
            result[key].update(values)
    return result


def verify_exclusions(sources, reserved, report):
    excluded = {item['uid']: item for item in report['identity_exclusions']}
    require(len(excluded) == len(report['identity_exclusions']), 'duplicate exclusion receipt')
    source_ids = {}
    for row in sources.values():
        if row['split'] == 'train':
            require(row['row_id'] not in source_ids or source_ids[row['row_id']] == row['trace'],
                    'one training row ID names contradictory model traces')
            source_ids[row['row_id']] = row['trace']
    eligible = {uid: row for uid, row in sources.items() if row['split'] == 'train' and uid not in excluded}
    ids, traces = defaultdict(list), defaultdict(list)
    for row in eligible.values():
        ids[row['row_id']].append(row)
        traces[row['trace']].append(row)
    require(all(len(rows) == 1 for rows in ids.values()) and all(len(rows) == 1 for rows in traces.values()),
            'deduplicated saved input pool still repeats row/model identities')
    for uid, row in sources.items():
        if row['split'] != 'train':
            require(uid not in excluded, 'held-out source was excluded as a training row')
            continue
        conflicts = {'heldout_' + key for key in reserved if row[key] is not None and row[key] in reserved[key]}
        if row['cohort'] == 'protected':
            require(not conflicts and uid not in excluded, 'protected replay was reserved or discarded')
        if conflicts:
            require(uid in excluded and excluded[uid]['reason'] in conflicts, 'held-out training conflict lacks a true exclusion')
        if uid in excluded:
            entry = excluded[uid]
            require(entry['row_id'] == row['row_id'] and entry['case_id'] == row['case'], 'exclusion names another source row')
            if entry['reason'] == 'duplicate_training_identity_or_trace':
                require(bool(ids[row['row_id']] or traces[row['trace']]), 'duplicate exclusion lacks a surviving source witness')
            else:
                require(entry['reason'] in conflicts, 'exclusion reason is not established by pinned held-out units')
    require(set(excluded) <= set(sources), 'exclusion names an unknown source line')
    return eligible


def check_token_receipt(receipt, raw, source, maximum_length):
    require(receipt['raw_sha256'] == sha(raw) == source['raw_sha256'], 'saved row bytes differ from immutable source/receipt')
    require(receipt['row_id'] == source['row_id'] and receipt['model_trace_sha256'] == source['trace']
            and receipt['cohort'] == source['cohort'], 'saved row identity/cohort receipt differs')
    tokens, assistant = receipt['training_tokens'], receipt['assistant_tokens']
    require(type(tokens) is int and type(assistant) is int and 0 < assistant <= tokens <= maximum_length,
            'token receipt has invalid complete-wire or supervision counts')


def verify_training_annotations(encoded, receipt):
    ids, active = encoded['input_ids'], encoded['completion_mask']
    segments, fields = encoded['loss_segments'], encoded['loss_field_masks']
    require(len(ids) == len(active) == len(segments) == len(fields) == len(encoded['labels'])
            == len(encoded['attention_mask'])
            and len(ids) == receipt['training_tokens'] and sum(active) == receipt['assistant_tokens'],
            'trainer tokenization differs from saved complete-wire counts')
    require(all(type(value) is int and value in (0, 1) for value in active) and any(active)
            and all(type(s) is int and s in {0, *LOSS_SEGMENT_NAMES} for s in segments),
            'trainer segmentation contains unknown or empty supervision')
    require(all(bool(segment) == bool(mask) for segment, mask in zip(segments, active)), 'loss segments leak into context or omit supervision')
    all_bits = sum(LOSS_FIELD_NAMES)
    require(all(type(value) is int and 0 <= value <= all_bits and (segment == 3 or value == 0)
                for value, segment in zip(fields, segments)), 'loss field masks are outside structured supervised tokens')
    require(all(label == (token if mask else -100) for token, mask, label in zip(ids, active, encoded['labels'])),
            'trainer labels change the original supervised-token objective')
    require(sum(segment > 0 for segment in segments) == sum(active), 'segment token pooling includes context/padding')
    require(all(value == 1 for value in encoded['attention_mask']), 'complete trainer row was padded or masked')


_tokenizer = _routes = None


def init_tokens(tokenizer_pin, routes):
    global _tokenizer, _routes
    _tokenizer, _routes = load_tokenizer(tokenizer_pin), routes


def token_sample(item):
    key, row, receipt = item
    split = 'train' if key[0] == 'train' else 'validation'
    encoded = tokenize_training_row(row, _tokenizer, expected_split=split,
        contract_routes=_routes, segment_loss_telemetry=True)
    verify_training_annotations(encoded, receipt)
    require(3 in encoded['loss_segments'], 'final structured loss segment is absent')
    union = 0
    for bits in encoded['loss_field_masks']:
        union |= bits
    for bit, name in LOSS_FIELD_NAMES.items():
        if name in row['messages'][-1]['content']:
            require(union & bit, 'trainer field telemetry omitted final field: ' + name)
    return {'cohort_type_route': list(key), 'row_id': row['row_id'], 'training_tokens': len(encoded['input_ids']),
            'assistant_tokens': sum(encoded['completion_mask'])}


def verify_mixture(stage_rows, weights):
    fractions = {key: Fraction(str(value)) for key, value in weights.items()}
    require(set(fractions) == {'S2', 'S1', 'S0'} and sum(fractions.values()) == 1 and min(fractions.values()) > 0,
            'declared stage mixture is not positive and complete')
    total = sum(stage_rows.values())
    require(set(stage_rows) == set(fractions) and total > 0
            and all(Fraction(stage_rows[s], total) == value for s, value in fractions.items()),
            'saved replay is not the exact declared stage mixture')


def equal_capped_quotas(populations, target):
    """Find the capped water level directly, then break its final tie by name."""
    require(type(target) is int and 0 <= target <= sum(populations.values()), 'invalid capped quota total')
    require(all(type(n) is int and n >= 0 for n in populations.values()), 'invalid quota population')
    require(target >= sum(n > 0 for n in populations.values()), 'capped budget loses available type coverage')
    low, high = 0, max(populations.values(), default=0)
    while low < high:
        middle = (low + high + 1) // 2
        if sum(min(n, middle) for n in populations.values()) <= target:
            low = middle
        else:
            high = middle - 1
    result = {name: min(populations[name], low) for name in sorted(populations)}
    remaining = target - sum(result.values())
    for name in result:
        if remaining and result[name] < populations[name]:
            result[name] += 1
            remaining -= 1
    require(remaining == 0, 'capped water level failed to allocate the target')
    return result


def expected_fresh_quotas(eligible, config):
    """Reconstruct policy quotas from source populations, without assembler code."""
    policies = config['case_exposure_policy']
    fresh = Counter({case: 0 for case in policies})
    protected = Counter()
    protected_groups = defaultdict(Counter)
    groups = defaultdict(list)
    for case, policy in policies.items():
        groups[policy.get('balance_group', 'all')].append(case)
    for row in eligible.values():
        if row['stage'] != 'S2':
            continue
        case = row['case'];policy = policies[case]
        if row['cohort'] == 'fresh':
            if config.get('balance_group_rule') == 'actual_request_form':
                require(row['balance_group'] == policy['balance_group'], 'fresh request form differs from its quota policy')
            fresh[case] += 1
        else:
            require(row['cohort'] == 'protected', 'unknown selected S2 source cohort')
            protected[case] += 1
            group = row['balance_group'] if config.get('balance_group_rule') == 'actual_request_form' else policy.get('balance_group', 'all')
            protected_groups[group][policy['class']] += 1
    for group in protected_groups:
        groups.setdefault(group, [])
    quotas, group_eligible = {}, {}
    for group, cases in groups.items():
        ordinary = protected_groups[group]['ordinary'] + sum(fresh[c] for c in cases if policies[c]['class'] == 'ordinary')
        auxiliary = protected_groups[group]['contrast'] + protected_groups[group]['failure']
        populations = {c: fresh[c] for c in cases if policies[c]['class'] != 'ordinary'}
        require(ordinary > auxiliary, 'protected auxiliary request form lacks an attainable majority')
        quotas.update({c: fresh[c] for c in cases if policies[c]['class'] == 'ordinary'})
        quotas.update(equal_capped_quotas(populations, min(sum(populations.values()), ordinary - auxiliary - 1)))
        group_eligible[group] = auxiliary + sum(populations.values())
    divisor = math.lcm(*[(Fraction(str(config['training_mix'][s])) / Fraction(str(config['training_mix']['S2']))).denominator for s in ('S1', 'S0')])
    to_remove = (sum(protected.values()) + sum(quotas.values())) % divisor
    # Integrality gives preference to auxiliary drops, then larger case quotas.
    ordered = sorted(policies, key=lambda c: (policies[c]['class'] == 'ordinary', -quotas[c], sha(f'{config["seed"]}:{c}'.encode())))
    for case in ordered:
        capacity = quotas[case] - int(fresh[case] > 0)
        if policies[case]['class'] == 'ordinary':
            group = policies[case].get('balance_group', 'all')
            counts = Counter(protected_groups[group])
            for other in groups[group]:
                counts[policies[other]['class']] += quotas[other]
            capacity = min(capacity, counts['ordinary'] - counts['contrast'] - counts['failure'] - 1)
        amount = min(to_remove, max(0, capacity))
        quotas[case] -= amount
        to_remove -= amount
        if not to_remove:
            break
    require(to_remove == 0, 'policy cannot attain an integral stage mixture')
    return quotas, divisor, group_eligible


def verify_balance(selected, eligible, config, report):
    policies = config['case_exposure_policy']
    actual_cases, actual_classes, groups = Counter(), Counter(), defaultdict(Counter)
    for row in selected.values():
        if row['stage'] != 'S2':
            continue
        case = row['case'];policy = policies[case];exposure = policy['class']
        require(exposure in ('ordinary', 'contrast', 'failure'), 'unknown exposure class')
        group = row['balance_group'] if config.get('balance_group_rule') == 'actual_request_form' else policy.get('balance_group', 'all')
        groups[group][exposure] += 1
        actual_cases[case] += 1
        actual_classes[exposure] += 1
    require(set(actual_cases) == set(policies), 'selected S2 training lost a retained type')
    require(actual_classes['ordinary'] > actual_classes['contrast'] + actual_classes['failure'], 'ordinary exposure lost its global majority')
    require(set(groups) == set(report['balance_groups']), 'reported request-form groups differ from actual rows')
    for group, counts in groups.items():
        auxiliary = counts['contrast'] + counts['failure']
        require(counts['ordinary'] > auxiliary, 'ordinary exposure lost its request-form majority: ' + group)
        require(report['balance_groups'][group]['ordinary'] == counts['ordinary']
                and report['balance_groups'][group]['contrast_and_failure'] == auxiliary, 'request-form group report differs')
    require(Counter(report['s2_exposure_classes']) == actual_classes, 'exposure-class report differs')
    require(set(report['case_selection']) == set(policies), 'case selection receipt coverage differs')
    quotas, divisor, eligible_groups = expected_fresh_quotas(eligible, config)
    require(report['mixture_integrality_divisor'] == divisor, 'mixture integrality receipt differs')
    require(all(report['balance_groups'][group]['eligible_contrast_and_failure'] == count for group, count in eligible_groups.items()),
            'eligible auxiliary request-form receipt differs')
    fresh_by_case, protected_by_case, saved_by_case = defaultdict(list), defaultdict(set), defaultdict(set)
    for uid, row in eligible.items():
        if row['stage'] == 'S2':
            if row['cohort'] == 'fresh':
                fresh_by_case[row['case']].append(row)
            else:
                protected_by_case[row['case']].add(uid)
    for uid, row in selected.items():
        if row['stage'] == 'S2' and row['cohort'] == 'fresh':
            saved_by_case[row['case']].add(uid)
    for case, entry in report['case_selection'].items():
        fresh, protected, saved = fresh_by_case[case], protected_by_case[case], saved_by_case[case]
        require(entry['class'] == policies[case]['class'] and entry['eligible_fresh'] == len(fresh)
                and entry['selected_fresh'] == len(saved) and entry['protected_replay'] == len(protected), 'case selection count differs')
        require(len(saved) == quotas[case], 'saved case quota differs from capped policy/integrality rules')
        require(not fresh or saved, 'an available retained case lost every fresh example')
        require(saved == {r['uid'] for r in sorted(fresh, key=lambda r: r['ordering'])[:len(saved)]}, 'fresh case selection differs from declared seeded rank')
        expected = len(saved) / len(fresh) if fresh else None
        require(entry['conditional_saved_pool_draw_fraction'] == expected, 'case saved-pool draw fraction differs')
    require(report['excluded_by_exposure_or_integrality'] == sum(map(len, fresh_by_case.values())) - sum(map(len, saved_by_case.values())),
            'exposure/integrality exclusion count differs')
    return {'classes': dict(actual_classes), 'balance_groups': {g: dict(v) for g, v in sorted(groups.items())}}


def verify(config_path, output_report, workers=4):
    config_path = config_path.resolve()
    require(config_path.is_relative_to(ROOT.resolve()), 'assembly config is outside repository')
    own_code = artifact(Path(__file__))
    pins = Pins()
    config_pin = {'path': str(config_path.relative_to(ROOT)), **artifact(config_path)}
    config = pins.json(config_pin)
    require(config['schema_version'] == 'mentor-rl-s2-source-assembly-config-v1', 'unknown assembly config schema')
    output = (ROOT / config['output']).resolve()
    require(output.is_relative_to(ROOT.resolve()), 'assembly output escapes repository')
    manifest_pin = {'path': str((output / 'manifest.json').relative_to(ROOT)), **artifact(output / 'manifest.json')}
    manifest = pins.json(manifest_pin)
    require(manifest['schema_version'] == 'mentor-rl-s2-source-production-v1'
            and manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}), 'assembly manifest identity differs')
    require(manifest['config'] == config_pin and manifest['production_id'] == config['production_id'], 'assembly config/identity differs')
    require(set(manifest['files']) == {'train.jsonl', 'validation.jsonl', 'legacy_validation.jsonl', 'test.jsonl',
                'train_row_receipts.jsonl', 'validation_row_receipts.jsonl', 'legacy_validation_row_receipts.jsonl', 'selection_report.json'}
            and manifest['selection_report'] == 'selection_report.json', 'saved assembly artifact inventory differs')
    require(config['limits']['max_total_tokens'] == MAX_LENGTH, 'configured context limit differs from the production adapter')
    for name, pin in manifest['files'].items():
        require(Path(name).name == name, 'output file escapes corpus directory')
        pins.check({'path': str((output / name).relative_to(ROOT)), **pin})
    require(manifest['previous_training_recipe'] == config['previous_training_recipe']
            and manifest['tokenizer'] == config['tokenizer'] and manifest['limits'] == config['limits']
            and manifest['training_mix'] == config['training_mix'], 'saved reference recipe/serialization contract differs')
    for name, pin in manifest['implementation'].items():
        require(pin['path'] == name, 'implementation pin is attached to another file')
        pins.check(pin)
    require(set(manifest['implementation']) == set(config['implementation_files']), 'implementation pin coverage differs')
    require(manifest['frozen_evaluator_files'] == config['frozen_evaluator_files']
            and manifest['legacy_scored_panels'] == config['legacy_scored_panels']
            and manifest['panel_id'] == config['legacy_test_panel_id'], 'frozen evaluator/panel declarations differ')
    for name, digest in config['frozen_evaluator_files'].items():
        pins.check({'path': name, 'sha256': digest})
    sources, cases, input_pins, trainer_helper = load_sources(config, pins)
    recorded_pins = {pin['path']: pin for pin in manifest['input_pins']}
    require(len(recorded_pins) == len(manifest['input_pins']) and set(recorded_pins) == set(input_pins), 'manifest immutable input inventory differs')
    for name, pin in input_pins.items():
        require(recorded_pins[name]['sha256'] == pin['sha256'], 'manifest input pin differs: ' + name)
        pins.check(recorded_pins[name])
    require(manifest['retained_cases'] == len(cases) and manifest['excluded_case_ids'] == config['excluded_case_ids'], 'saved retained/excluded cases differ')
    sealed = pins.check(config['sealed_test'])
    require(artifact(output / 'test.jsonl') == artifact(sealed), 'opaque sealed test bytes differ')
    require(manifest['files']['test.jsonl']['row_count'] == config['sealed_test_rows'], 'sealed test count receipt differs')
    selection = json.loads((output / manifest['selection_report']).read_text())
    reserved = reservations_from_inputs(config, sources, pins)
    require(selection['heldout_reserved_identity_counts'] == {k: len(v) for k, v in reserved.items()}, 'held-out reservation counts differ')
    eligible = verify_exclusions(sources, reserved, selection)
    samples, selected, seen_by_split, stats = {}, {}, {}, {}
    assistant_stages, assistant_classes = Counter(), Counter()
    assistant_groups = defaultdict(Counter)
    for split in ('train', 'validation', 'legacy_validation'):
        counts, stages, families = Counter(), Counter(), Counter()
        seen_ids, seen_traces, source_refs, maximum = set(), set(), set(), 0
        path = output / f'{split}.jsonl';receipt_path = output / f'{split}_row_receipts.jsonl'
        maximum_sample, previous_order = None, None
        with path.open('rb') as rows, receipt_path.open() as receipts:
            for raw in rows:
                receipt_raw = receipts.readline()
                require(receipt_raw, 'saved row has no token/source receipt')
                receipt = json.loads(receipt_raw)
                uid = f"{receipt['source_file']}:{receipt['source_line']}"
                require(uid in sources and uid not in source_refs, 'saved row points outside configured source exports or repeats a source line')
                source = sources[uid]
                require(source['split'] == split, 'saved row crossed source split/cohort')
                check_token_receipt(receipt, raw, source, config['limits']['max_total_tokens'])
                require(previous_order is None or previous_order <= source['ordering'], 'saved split order differs from its seeded model-trace rank')
                previous_order = source['ordering']
                row = json.loads(raw);meta = row['metadata'];trace = model_trace_sha256(row)
                require(row['row_id'] == source['row_id'] and trace == source['trace'], 'saved model identity differs')
                require(row['row_id'] not in seen_ids and trace not in seen_traces, 'saved split repeats row/model identity')
                flat = flatten_row(row, expected_split='train' if split == 'train' else 'validation', contract_routes=manifest['contract_routes'])
                require(json.loads(flat['trace_json']) == row, 'trainer flattening changed native row values')
                if split == 'train':
                    require(uid in eligible, 'saved training row was reserved or excluded')
                    require(all(source[k] is None or source[k] not in reserved[k] for k in reserved), 'training overlaps fresh/legacy/sealed reservations')
                    selected[uid] = source
                    assistant_stages[source['stage']] += receipt['assistant_tokens']
                    if source['stage'] == 'S2':
                        policy = config['case_exposure_policy'][source['case']]
                        exposure = policy['class']
                        group = source['balance_group'] if config.get('balance_group_rule') == 'actual_request_form' else policy.get('balance_group', 'all')
                        assistant_classes[exposure] += receipt['assistant_tokens']
                        assistant_groups[group][exposure] += receipt['assistant_tokens']
                route = source['route']
                case = source['case'] if source['stage'] == 'S2' else meta.get('source_trace', source['case'])
                sample_key = (split, source['cohort'], case, route)
                samples.setdefault(sample_key, (sample_key, row, receipt))
                if receipt['training_tokens'] > maximum:
                    maximum = receipt['training_tokens']
                    maximum_sample = ((split, source['cohort'], '__maximum__', route), row, receipt)
                seen_ids.add(row['row_id']);seen_traces.add(trace);source_refs.add(uid)
                counts[source['case']] += 1;stages[source['stage']] += 1;families[source['family']] += 1
            require(not receipts.readline(), 'unused token/source receipts remain')
        if maximum_sample:
            samples[maximum_sample[0]] = maximum_sample
        if split != 'train':
            require(source_refs == {uid for uid, r in sources.items() if r['split'] == split}, 'held-out cohort was omitted or extended')
        stats[split] = {'rows': sum(stages.values()), 'stage_rows': dict(stages), 'case_rows': dict(sorted(counts.items())),
                        'family_rows': dict(sorted(families.items())), 'maximum_training_tokens': maximum}
        require(stats[split] == manifest['splits'][split], 'saved split counts/maxima differ: ' + split)
        require(manifest['files'][path.name]['row_count'] == manifest['files'][receipt_path.name]['row_count'] == stats[split]['rows'], 'output row-count pins differ')
        require(manifest['max_tokens'][split] == maximum <= config['limits']['max_total_tokens'], 'maximum token receipt differs')
        seen_by_split[split] = {'row_id': seen_ids, 'trace': seen_traces}
        print(f'Verified saved split: {split}: {stats[split]["rows"]:,} rows', flush=True)
    require(manifest['max_length'] == config['limits']['max_total_tokens'], 'declared context limit differs')
    require(stats['legacy_validation']['rows'] == config['legacy_validation_rows'], 'legacy bridge row count differs')
    require(cases <= set(stats['train']['case_rows']) and cases == set(stats['validation']['case_rows']), 'saved corpus lost retained type coverage')
    protected = {uid for uid, row in sources.items() if row['cohort'] == 'protected'}
    require(protected <= set(selected) and {uid for uid, r in selected.items() if r['cohort'] == 'protected'} == protected, 'protected replay identities were dropped')
    verify_mixture(stats['train']['stage_rows'], config['training_mix'])
    require(selection['stage_rows'] == stats['train']['stage_rows'], 'mixture selection receipt differs')
    balance = verify_balance(selected, eligible, config, selection)
    for stage in ('S1', 'S0'):
        source_ids = [r['source_record_id'] for r in selected.values() if r['stage'] == stage]
        require(all(source_ids) and len(set(source_ids)) == len(source_ids), 'stage replay uses replacement')
        available = defaultdict(list)
        actual = defaultdict(set)
        for uid, row in eligible.items():
            if row['stage'] == stage:
                available[row['family']].append(row)
        for uid, row in selected.items():
            if row['stage'] == stage:
                actual[row['family']].add(uid)
        reported = selection['stage_replay'][stage]
        require(set(available) == set(actual) == set(reported['strata']), 'replay family coverage differs')
        require(reported['eligible_rows'] == sum(map(len, available.values())) and reported['selected_rows'] == len(source_ids), 'replay population/selection count differs')
        quotas = equal_capped_quotas({family: len(rows) for family, rows in available.items()}, len(source_ids))
        for family, rows in available.items():
            saved = actual[family];entry = reported['strata'][family]
            require(len(saved) == quotas[family], 'replay stratum differs from capped equal allocation')
            require(saved == {r['uid'] for r in sorted(rows, key=lambda r: r['ordering'])[:len(saved)]}, 'stage replay differs from seeded source selection')
            require(entry['eligible'] == len(rows) and entry['selected'] == len(saved)
                    and entry['conditional_inclusion_fraction'] == len(saved) / len(rows), 'replay stratum receipt differs')
    for key in ('row_id', 'trace'):
        require(not seen_by_split['train'][key] & (seen_by_split['validation'][key] | seen_by_split['legacy_validation'][key]), 'training identity crosses held-out cohorts')
        overlap = len(seen_by_split['validation'][key] & seen_by_split['legacy_validation'][key])
        require(selection['validation_cohort_overlap'][key] == overlap, 'cohort-scoped overlap receipt differs')
    budget = {'train': stats['train']['rows'], 'validation': stats['validation']['rows'], 'legacy_validation': stats['legacy_validation']['rows'],
              'test': config['sealed_test_rows'], 's2': {'train': stats['train']['stage_rows']['S2'], 'validation': stats['validation']['rows'], 'test': config['sealed_test_rows']},
              'replay': {s: stats['train']['stage_rows'][s] for s in ('S1', 'S0')}}
    require(manifest['budget'] == budget, 'saved trainer budget differs from actual row counts')
    declared_routes = {f: {compact(r) for r in (routes if isinstance(routes, list) else [routes])} for f, routes in manifest['contract_routes'].items()}
    source_routes = defaultdict(set)
    for source in sources.values():
        if source['stage'] == 'S2':
            source_routes[source['family']].add(source['route'])
    require(dict(source_routes) == declared_routes, 'saved contract routes differ from the complete configured source inventory')
    require(manifest['ordering'] == 'SHA256(config.seed:canonical_model_trace_sha256)', 'saved ordering contract differs')
    results = []
    with multiprocessing.get_context('fork').Pool(workers, initializer=init_tokens, initargs=(config['tokenizer'], manifest['contract_routes'])) as pool:
        for index, result in enumerate(pool.imap(token_sample, list(samples.values()), chunksize=4), 1):
            results.append(result)
            if index % 100 == 0:
                print(f'Verified representative trainer telemetry: {index}/{len(samples)}', flush=True)
    require(all(manifest.get(key) is True for key in ('all_saved_rows_production_flattened_and_tokenized', 'all_current_turn_assistant_masks_nonempty',
                'protected_replay_preserved', 'ordinary_exposure_exceeds_aggregate_contrast_failure', 'heldout_unit_reservations_applied', 'corpus_data_ready')),
            'saved readiness gates are not affirmative')
    require(all(manifest.get(key) is False for key in ('truncation_applied', 'test_bodies_decoded', 'training_handoff_prepared', 'jobs_submitted', 'accuracy_improvement_measured')),
            'assembly crossed its declared data-only scope')
    pins.recheck()
    require(artifact(Path(__file__)) == own_code, 'verifier code changed during the check')
    target = output_report.resolve()
    require(target != Path(__file__).resolve() and target not in {(ROOT / p).resolve() for p in pins.values}, 'report would overwrite immutable evidence')
    report = {'schema_version': 'mentor-rl-s2-source-assembly-verification-v1', 'passed': True, 'build_id': manifest['build_id'],
              'assembly_config': config_pin, 'corpus_manifest': manifest_pin, 'verification_code_sha256': own_code['sha256'],
              'immutable_input_files_rehashed': len(pins.values), 'saved_splits': stats, 'protected_replay_rows': len(protected),
              'reserved_identity_counts': {k: len(v) for k, v in reserved.items()}, 'all_saved_rows_byte_identical_to_pinned_source_lines': True,
              'all_saved_rows_production_flattened': True, 'all_row_token_receipts_bound_and_within_limits': True,
              'seeded_source_selection_without_replacement_verified': True, 'exact_stage_mixture_verified': True,
              'retained_type_count': len(cases), 'exposure_balance': balance,
              'supervised_token_exposure': {'stage_tokens': dict(assistant_stages), 's2_class_tokens': dict(assistant_classes),
                  's2_balance_group_tokens': {g: dict(v) for g, v in sorted(assistant_groups.items())},
                  'balance_policy_unit': 'Logical row occurrences; current-turn supervised token counts are reported separately.'},
              'trainer_telemetry_helper': trainer_helper, 'representative_trainer_telemetry_rows': results,
              'trainer_loss_segments_and_field_masks_align_with_supervised_tokens': True,
              'validation_cohort_overlap': selection['validation_cohort_overlap'],
              'sealed_test_bytes_verified_opaquely': True, 'test_bodies_read': False, 'native_replays_repeated': False,
              'frozen_evaluator_and_panel_pins_unchanged': True, 'training_handoff_prepared': False,
              'jobs_submitted': False, 'accuracy_improvement_measured': False}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + '\n')
    print(compact({'passed': True, 'build_id': manifest['build_id'], 'report': str(target),
                   'splits': {s: v['rows'] for s, v in stats.items()}, 'trainer_telemetry_representatives': len(results)}), flush=True)
    return report


def verify_lattice_release(config_path, output_report, workers):
    """Verify the published lattice bytes, source identities and training masks."""
    from runtime.world_model.s2_production_replay import adapt_replay_row
    from scripts.assemble_world_model_s2_source_corpus import behavior, scoped_source_unit

    config = json.loads(config_path.read_text())
    root = ROOT / config['output']
    pins = Pins()
    manifest = json.loads((root / 'manifest.json').read_text())
    require(manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}),
            'production manifest build ID changed')
    pins.check(manifest['config'])
    pinned_sources = {pin['path']: pins.check(pin) for pin in manifest['input_pins']}
    for pin in manifest['implementation'].values():
        pins.check(pin)
    evaluator = pins.json(manifest['promotion_evaluator'])
    require(evaluator['test']['test_panel_id'] == manifest['panel_id'], 'promotion identity differs')
    reservations = pins.json(evaluator['identity_reservations'])
    identities = {name: set(values) for name, values in reservations['reserved_values'].items()}
    expected_cases = set(evaluator['test']['case_counts'])
    sources, protected, samples, splits = defaultdict(dict), set(), {}, {}
    seen = {name: set() for name in identities}
    for split in ('validation', 'train'):
        name = f'{split}.jsonl'
        rows = pins.check({'path': str((root / name).relative_to(ROOT)), **manifest['files'][name]})
        name = f'{split}_row_receipts.jsonl'
        receipts = pins.check({'path': str((root / name).relative_to(ROOT)), **manifest['files'][name]})
        stage_rows, case_rows = Counter(), Counter()
        maximum = 0
        with rows.open('rb') as data, receipts.open('rb') as evidence:
            for raw in data:
                receipt = json.loads(evidence.readline())
                row = json.loads(raw)
                meta = row['metadata']
                stage = meta.get('source_stage', 'S2')
                trace = model_trace_sha256(row)
                require(receipt['raw_sha256'] == sha(raw) and receipt['row_id'] == row['row_id']
                        and receipt['model_trace_sha256'] == trace
                        and 0 < receipt['assistant_tokens'] <= receipt['training_tokens'] <= manifest['max_length'],
                        'saved trace / token receipt changed')
                source_file, source_line = receipt['source_file'], receipt['source_line']
                require(source_file in pinned_sources and source_line not in sources[source_file],
                        'source receipt repeats a line or names an unpinned source')
                sources[source_file][source_line] = (stage, receipt['raw_sha256'])
                unit = None
                if stage == 'S2':
                    lattice = meta['lattice_context']
                    require(meta['source_domain'] == 'lattice' and meta['split'] == lattice['split'] == split
                            and lattice['graph_version'] == meta['graph_version'], 'row escaped its lattice split')
                    unit = scoped_source_unit(meta, {'lattice': {**lattice, 'representation': meta['source_representation']}})
                    if receipt['cohort'] == 'protected':
                        protected.add(behavior(row))
                    case_rows[meta['catalog_case_id']] += 1
                values = {'row_id': row['row_id'], 'trace': trace, 'split_unit': meta['split_unit'], 'source_unit': unit}
                require(all(value not in identities[key] for key, value in values.items()),
                        'training or validation overlaps a later split')
                if split == 'validation':
                    for key, value in values.items():
                        if value is not None:
                            seen[key].add(value)
                flat = flatten_row(row, expected_split=split, contract_routes=manifest['contract_routes'])
                require(json.loads(flat['trace_json']) == row, 'flattening changed saved supervision')
                key = (split, receipt['cohort'], meta.get('catalog_case_id', meta.get('source_trace')),
                       meta.get('tool_contract_version'))
                samples.setdefault(key, (key, row, receipt))
                stage_rows[stage] += 1
                maximum = max(maximum, receipt['training_tokens'])
            require(not evidence.readline(), 'extra row receipt')
        require(set(case_rows) == expected_cases and dict(stage_rows) == manifest['splits'][split]['stage_rows']
                and sum(stage_rows.values()) == manifest['files'][f'{split}.jsonl']['row_count']
                and maximum == manifest['max_tokens'][split], 'saved coverage or budgets differ')
        splits[split] = {'rows': sum(stage_rows.values()), 'stage_rows': dict(stage_rows),
                         'retained_cases': len(case_rows), 'max_tokens': maximum}
        for key in identities:
            identities[key].update(seen[key])

    for filename, selected in sources.items():
        outstanding = set(selected)
        with pinned_sources[filename].open('rb') as stream:
            for line, raw in enumerate(stream, 1):
                if line in selected:
                    stage, digest = selected[line]
                    if stage != 'S2':
                        raw = (compact(adapt_replay_row(json.loads(raw), stage)) + '\n').encode()
                    require(sha(raw) == digest, 'saved payload differs from its pinned source bytes')
                    outstanding.remove(line)
        require(not outstanding, 'saved source line is out of range')
    require(len(protected) == manifest['protected_behavior_replay']['historical_behaviors'],
            'protected behavior was lost')
    verify_mixture(splits['train']['stage_rows'], config['training_mix'])
    with multiprocessing.get_context('fork').Pool(
            workers, initializer=init_tokens, initargs=(manifest['tokenizer'], manifest['contract_routes'])) as pool:
        for _ in pool.imap_unordered(token_sample, samples.values(), chunksize=4):
            pass
    pins.recheck()
    verdict = {'schema_version': 'mentor-rl-s2-lattice-release-verification-v1',
               'build_id': manifest['build_id'], 'verified': True, 'splits': splits,
               'test_panel_id': manifest['panel_id'], 'test_rows': evaluator['test']['row_count'],
               'protected_behaviors': len(protected), 'annotated_trainer_samples': len(samples),
               'test_bodies_decoded': False}
    output_report.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(verdict, indent=2) + '\n'
    if output_report.exists():
        require(output_report.read_text() == encoded, 'immutable verification report changed')
    else:
        with output_report.open('x') as stream:
            stream.write(encoded)
    print(compact(verdict), flush=True)
    return verdict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output-report', '--outputreport', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    require(args.workers > 0, 'workers must be positive')
    config = args.config if args.config.is_absolute() else ROOT / args.config
    report = args.output_report if args.output_report.is_absolute() else ROOT / args.output_report
    if json.loads(config.read_text())['schema_version'] == 'mentor-rl-s2-lattice-production-config-v1':
        verify_lattice_release(config, report, args.workers)
    else:
        verify(config, report, args.workers)


if __name__ == '__main__':
    main()
