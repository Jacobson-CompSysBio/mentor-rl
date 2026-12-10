#!/usr/bin/env python3
"""Assemble checked source-family ingredients using an explicit corpus config.

Selection changes exposure only. Source rows remain byte-identical, native
targets are never recomputed here, and sealed test bodies are copied opaquely.
The saved manifest binds every trainer contract and complete-trace token limit.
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
import shutil
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import MAX_LENGTH, flatten_row, tokenize_row, tools_sha256
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_production_replay import adapt_replay_row
from runtime.world_model.source_foundation import fingerprint, require

_tokenizer = None
_routes = None


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def artifact(path):
    path = Path(path)
    h = hashlib.sha256()
    size = 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
            size += len(block)
    return {'sha256': h.hexdigest(), 'bytes': size}


def reference(path):
    path = Path(path).resolve()
    return {'path': str(path.relative_to(ROOT)), **artifact(path)}


def checked(pin):
    path = (ROOT / pin['path']).resolve()
    require(path.is_relative_to(ROOT) and path.is_file(), 'input is outside repository or missing')
    actual = artifact(path)
    require(actual['sha256'] == pin['sha256'], f'input hash changed: {pin["path"]}')
    if 'bytes' in pin:
        require(actual['bytes'] == pin['bytes'], f'input size changed: {pin["path"]}')
    return path


def rank(seed, value):
    return digest(f'{seed}:{value}'.encode())


def capped_allocation(populations, target, minima=None):
    """Equal capped quotas, retaining explicit minimum coverage before draws."""
    minima = minima or {}
    require(set(minima) <= set(populations), 'minimum quota names an unknown stratum')
    require(type(target) is int and 0 <= target <= sum(populations.values()), 'invalid allocation target')
    result = {k: minima.get(k, 0) for k in sorted(populations)}
    require(all(0 <= result[k] <= populations[k] for k in result), 'unattainable minimum quota')
    require(sum(result.values()) <= target, 'minimum coverage exceeds exposure budget')
    while sum(result.values()) < target:
        active = [k for k in result if result[k] < populations[k]]
        remaining = target - sum(result.values())
        step = max(1, remaining // len(active))
        for key in active:
            amount = min(step, populations[key] - result[key], remaining)
            result[key] += amount
            remaining -= amount
            if not remaining:
                break
    return result


def exact_replay_counts(s2_rows, mixture):
    weights = {key: Fraction(str(value)) for key, value in mixture.items()}
    require(set(weights) == {'S2', 'S1', 'S0'} and sum(weights.values()) == 1
            and min(weights.values()) > 0, 'invalid declared stage mixture')
    result = {'S2': s2_rows}
    for stage in ['S1', 'S0']:
        count = s2_rows * weights[stage] / weights['S2']
        require(count.denominator == 1, 'stage mixture requires an integral S2 selection')
        result[stage] = int(count)
    return result


def mixture_divisor(mixture):
    return math.lcm(*[(Fraction(str(mixture[s])) / Fraction(str(mixture['S2']))).denominator for s in ['S1', 'S0']])


def init_tokens(tokenizer_pin, routes):
    global _tokenizer, _routes
    _tokenizer = load_tokenizer(tokenizer_pin)
    _routes = routes


def check_tokens(item):
    uid, split, raw = item
    row = json.loads(raw)
    flat = flatten_row(row, expected_split=split, contract_routes=_routes)
    require(json.loads(flat['trace_json']) == row, 'production adapter changed saved values')
    encoded = tokenize_row(row, _tokenizer, expected_split=split, contract_routes=_routes)
    return uid, len(encoded['input_ids']), sum(encoded['completion_mask'])


def input_entries(config):
    """Read immutable family receipts, including separately ordered old exports."""
    result, pins, expected = [], [], {}
    for entry in config['families']:
        config_path, manifest_path = checked(entry['config']), checked(entry['manifest'])
        candidate = json.loads(config_path.read_text())
        manifest = json.loads(manifest_path.read_text())
        family = candidate['family']
        require(manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}), 'family manifest identity changed')
        require(manifest_path.parent == (ROOT / candidate['output']).resolve(), 'active family output changed')
        require(reference(config_path)['sha256'] == manifest['config']['sha256'], 'family config pin changed')
        verification_path = checked(entry['verification'])
        verification = json.loads(verification_path.read_text())
        require(verification['build_id'] == manifest['build_id'], 'family verification names another build')
        for key, value in entry['required_verification_values'].items():
            require(verification.get(key) == value, f'{family}: verification gate {key} failed')
        for name, pin in manifest['files'].items():
            require(Path(name).name == name, 'family artifact escapes its directory')
            file_pin = {'path': str((manifest_path.parent / name).relative_to(ROOT)), **pin}
            checked(file_pin)
            pins.append(file_pin)
        for split in ['train', 'validation']:
            cases = set(manifest['splits'][split]['cases'])
            require(not expected.get(family) or expected[family] == cases, 'family train/validation case coverage differs')
            expected[family] = cases
        for cohort, split, default in [('fresh', 'train', 'train.jsonl'), ('fresh', 'validation', 'validation.jsonl'),
                                       ('protected', 'train', 'replay_train.jsonl'), ('legacy', 'legacy_validation', 'legacy_validation.jsonl')]:
            key = f'{cohort}_{split}'
            name = entry.get('exports', {}).get(key, default)
            require(name in manifest['files'], 'configured trainer export is not manifest-pinned')
            result.append({'family': family, 'cohort': cohort, 'split': split, 'path': manifest_path.parent / name,
                           'source_namespaces': manifest['source_domains']})
        pins.extend([entry['config'], entry['manifest'], entry['verification']])
        if entry.get('provenance'):
            checked(entry['provenance'])
            pins.append(entry['provenance'])
    require(set(config['case_exposure_policy']) == set().union(*expected.values()), 'exposure policy does not cover exactly the retained cases')
    return result, pins, expected


def behavior(row):
    """Describe the case and evidence decisions that protected replay must retain."""
    messages = row['messages']
    final = messages[-1]['content']
    calls = [(message['tool_call'], messages[index + 1]['content'])
             for index, message in enumerate(messages) if 'tool_call' in message]
    return compact([
        row['metadata']['catalog_case_id'], final['status'], final['continuation_decision'],
        sorted({response['status'] for _, response in calls if response['status'] != 'resolved'}),
        any(call['arguments'].get('cursor') is not None for call, _ in calls),
    ])


def lattice_input_entries(release):
    """Use the verified lattice cohort and replace protected behaviors on new coordinates."""
    receipt = json.loads(checked(release['eligible_source_receipt']).read_text())
    historical = json.loads(checked(release['previous_assembly']).read_text())
    candidate_path = checked(release['candidate'])
    candidate = json.loads(candidate_path.read_text())
    require(receipt['candidate_config']['sha256'] == release['candidate']['sha256']
            and candidate['excluded_cases'] == receipt['excluded_cases'], 'candidate policy changed')
    base = checked(candidate['base_config'])
    audit = checked(receipt['base_audit'])
    expected = defaultdict(set)
    exposure = {}
    for case, policy in historical['case_exposure_policy'].items():
        if case not in receipt['excluded_cases']:
            family = case.rsplit('.', 1)[0]
            expected[family].add(case)
            exposure[case] = {'class': policy['class'], 'balance_group': family}

    historical_behaviors = Counter()
    pins = [release[key] for key in ('candidate', 'eligible_source_receipt', 'previous_assembly')]
    pins.extend(map(reference, (base, audit)))
    for family in historical['families']:
        manifest_path = checked(family['manifest'])
        manifest = json.loads(manifest_path.read_text())
        filename = family.get('exports', {}).get('protected_train', 'replay_train.jsonl')
        require(Path(filename).name == filename, 'protected export must be local')
        pin = {'path': str((manifest_path.parent / filename).relative_to(ROOT)), **manifest['files'][filename]}
        with checked(pin).open('rb') as stream:
            for raw in stream:
                row = json.loads(raw)
                if row['metadata']['catalog_case_id'] in exposure:
                    historical_behaviors[behavior(row)] += 1
        pins.extend((family['manifest'], pin))
    require(sum(historical_behaviors.values()) == receipt['historical_protected_replay']['retained_case_rows'],
            'historical protected replay inputs changed')

    entries, coverage = [], defaultdict(set)
    representatives = {}
    excluded = receipt['excluded_cases']
    for family, pin in sorted(receipt['verified_fresh_source_manifests'].items()):
        manifest_path = checked(pin)
        manifest = json.loads(manifest_path.read_text())
        require(manifest['family'] == family and manifest['build_id'] == pin['build_id']
                and fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}) == pin['build_id'],
                'lattice source manifest identity changed')
        pins.append(pin)
        for split in ('train', 'validation'):
            filename = split + '.jsonl'
            file_pin = {'path': str((manifest_path.parent / filename).relative_to(ROOT)), **manifest['files'][filename]}
            path = checked(file_pin)
            pins.append(file_pin)
            entries.append({'family': family, 'cohort': 'fresh', 'split': split, 'path': path,
                            'lattice_manifest': manifest['lattice_manifest']['sha256']})
            with path.open('rb') as stream:
                for raw in stream:
                    row = json.loads(raw)
                    meta = row['metadata']
                    case = meta['catalog_case_id']
                    if case in excluded:
                        continue
                    require(case in expected[family] and meta['split'] == split, 'unexpected lattice source case or split')
                    coverage[split].add(case)
                    if split == 'train':
                        key = behavior(row)
                        if key in historical_behaviors:
                            score = rank(release['seed'], row['row_id'])
                            if key not in representatives or score < representatives[key][0]:
                                representatives[key] = (score, row['row_id'])
    require(all(cases == set(exposure) for cases in coverage.values()) and set(coverage) == {'train', 'validation'},
            'verified ingredients lost a retained case')
    require(representatives.keys() == historical_behaviors.keys(),
            'lattice train pool lacks protected behaviors: ' +
            ', '.join(sorted(historical_behaviors.keys() - representatives.keys())))
    protected_ids = {row_id for _, row_id in representatives.values()}
    for entry in entries:
        if entry['split'] == 'train':
            entry['protected_ids'] = protected_ids

    for stage, source in release['stage_replay'].items():
        manifest_path = checked(source['manifest'])
        if 'release' in source:
            anchor = json.loads(checked(source['release']).read_text())
            require(anchor['corpus_manifest'] == {key: source['manifest'][key] for key in ('path', 'sha256')},
                    'S1 replay does not match the declared release')
            pins.append(source['release'])
        manifest = json.loads(manifest_path.read_text())
        train = {'path': str((manifest_path.parent / 'train.jsonl').relative_to(ROOT)),
                 **manifest['files']['train.jsonl']}
        entries.append({'cohort': 'stage_replay', 'split': 'train', 'path': checked(train), 'native_stage': stage})
        pins.extend([source['manifest'], train])
    require(set(release['stage_replay']) == {'S0', 'S1'}, 'expected both replay sources')
    protected = {'historical_rows': sum(historical_behaviors.values()),
                 'historical_behaviors': len(historical_behaviors),
                 'lattice_representatives': len(protected_ids),
                 'definition': 'Case, final status and decision, observed failure statuses, and cursor use'}
    return entries, pins, expected, exposure, protected


def scoped_source_unit(meta, namespaces):
    unit = meta.get('source_unit')
    if unit is None:
        return None
    domain = meta.get('source_domain', meta.get('source_stage'))
    require(domain in namespaces, 'source unit lacks a pinned source identity')
    source = namespaces[domain]
    return compact({'source_domain': domain, 'multiplex_id': source['multiplex_id'],
                    'graph_version': source['graph_version'], 'representation': source['representation'],
                    'source_unit': unit})


def request_balance_group(meta):
    request = meta.get('request') if isinstance(meta.get('request'), dict) else {}
    return '/'.join([meta['question_family'], meta.get('question_kind') or meta.get('request_kind') or 'native_lookup',
                     meta.get('mode') or request.get('mode') or 'not_applicable', str(meta.get('framing'))])


def ingest(connection, entries, config):
    routes, files, counts = defaultdict(dict), {}, Counter()
    seed = config['seed']
    for entry in entries:
        path, cohort, split = entry['path'], entry['cohort'], entry['split']
        name = str(path.relative_to(ROOT))
        files[name] = reference(path)
        with path.open('rb') as stream:
            for line_number, raw in enumerate(stream, 1):
                row = json.loads(raw)
                if native_stage := entry.get('native_stage'):
                    if row['metadata'].get('step') != native_stage:
                        continue
                    row = adapt_replay_row(row, native_stage)
                    raw = (compact(row) + '\n').encode()
                meta = row['metadata']
                stage = meta.get('source_stage', 'S2')
                row_cohort = cohort
                namespaces = entry.get('source_namespaces', {})
                if lattice_manifest := entry.get('lattice_manifest'):
                    if meta['catalog_case_id'] in config['excluded_case_ids']:
                        continue
                    lattice = meta['lattice_context']
                    require(meta['source_domain'] == 'lattice' and lattice['lattice_manifest_sha256'] == lattice_manifest
                            and lattice['split'] == split and lattice['graph_version'] == meta['graph_version'],
                            'source row lacks its verified lattice view')
                    namespaces = {'lattice': {**lattice, 'representation': meta['source_representation']}}
                    if row['row_id'] in entry.get('protected_ids', ()):
                        row_cohort = 'protected'
                if cohort == 'stage_replay' and stage not in ('S0', 'S1'):
                    continue
                family = meta['question_family']
                case = meta.get('catalog_case_id', family)
                if stage == 'S2':
                    require(family == entry['family'], 'source file contains an unexpected family')
                    require(case in config['case_exposure_policy'], 'unexpected S2 case')
                    exposure = config['case_exposure_policy'][case]['class']
                    require(exposure in ('ordinary', 'contrast', 'failure'), 'unknown exposure class')
                    route = {'contract_version': meta['tool_contract_version'], 'system_prompt_sha256': meta['system_prompt_sha256'],
                             'tools_sha256': tools_sha256(row['tools'])}
                    routes[family][compact(route)] = route
                else:
                    require(cohort == 'stage_replay' and split == 'train', 'unexpected replay source')
                    exposure = 'stage_replay'
                expected_split = 'validation' if split == 'legacy_validation' else split
                local_route = {family: route} if stage == 'S2' else {}
                flatten_row(row, expected_split=expected_split, contract_routes=local_route)
                trace = model_trace_sha256(row)
                uid = f'{name}:{line_number}'
                connection.execute('INSERT INTO rows VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
                    (uid, split, stage, family, case, row_cohort, exposure, row['row_id'], trace, meta['split_unit'],
                     scoped_source_unit(meta, namespaces), rank(seed, trace), raw, name, line_number, None, None, 0))
                counts[split, row_cohort] += 1
        connection.commit()
        print(f'Indexed {name}: {counts[split, cohort]:,} cumulative {split}/{cohort} rows', flush=True)
    return {key: [values[k] for k in sorted(values)] for key, values in sorted(routes.items())}, files


def reserve_and_deduplicate(connection, config):
    """Reserve held-out units before selecting any eligible training example."""
    reservations = {'split_unit': set(), 'source_unit': set(), 'trace': set(), 'row_id': set()}
    for column in reservations:
        reservations[column].update(r[0] for r in connection.execute(f'SELECT DISTINCT {column} FROM rows WHERE split != ? AND {column} IS NOT NULL', ('train',)))
    for entry in config.get('heldout_identity_reservations', []):
        data = json.loads(checked(entry['file']).read_text())
        require(data['test_bodies_read'] is False, 'held-out reservations must use identity metadata only')
        for pin in data['input_pins']:
            checked(pin)
        for column, values in data['reserved_values'].items():
            require(column in reservations and isinstance(values, list), 'invalid held-out identity reservation')
            if config.get('require_disjoint_promotion'):
                validation = {value for (value,) in connection.execute(
                    f"SELECT DISTINCT {column} FROM rows WHERE split='validation' AND {column} IS NOT NULL")}
                require(not validation.intersection(values), 'validation overlaps promotion ' + column)
            reservations[column].update(values)
    exclusions = []
    populations = dict(connection.execute("SELECT case_id, COUNT(*) FROM rows WHERE split='train' AND stage='S2' GROUP BY case_id"))
    ids, traces = {}, set()
    protected = list(connection.execute("SELECT uid FROM rows WHERE cohort='protected'"))
    ordered = connection.execute("SELECT uid,cohort,case_id,row_id,trace,split_unit,source_unit FROM rows WHERE split='train'").fetchall()
    priority = {'protected': 0, 'fresh': 1, 'stage_replay': 2}
    ordered.sort(key=lambda row: (priority[row[1]], populations.get(row[2], 0), rank(config['seed'], row[0])))
    for uid, cohort, case, row_id, trace, split_unit, source_unit in ordered:
        reason = None
        for key, value in [('row_id', row_id), ('trace', trace), ('split_unit', split_unit), ('source_unit', source_unit)]:
            if value is not None and value in reservations[key]:
                reason = 'heldout_' + key
                break
        if row_id in ids or trace in traces:
            reason = reason or 'duplicate_training_identity_or_trace'
        if row_id in ids:
            require(ids[row_id][1] == trace, 'one training row ID names contradictory model traces: ' + row_id)
        if reason:
            require(cohort != 'protected', f'protected replay conflicts with reserved/duplicate content: {row_id} ({reason})')
            exclusions.append({'uid': uid, 'row_id': row_id, 'case_id': case, 'reason': reason})
        else:
            ids[row_id] = (uid, trace)
            traces.add(trace)
            if cohort != 'stage_replay':
                connection.execute('UPDATE rows SET selected=1 WHERE uid=?', (uid,))
    connection.execute("UPDATE rows SET selected=1 WHERE split!='train'")
    for split in ['validation', 'legacy_validation']:
        for column in ['row_id', 'trace']:
            duplicates = connection.execute(f'SELECT {column},COUNT(*) FROM rows WHERE split=? GROUP BY {column} HAVING COUNT(*)>1', (split,)).fetchall()
            require(not duplicates, f'duplicate {column} in {split}: {duplicates[:3]}')
    require(connection.execute("SELECT COUNT(*) FROM rows WHERE cohort='protected' AND selected=1").fetchone()[0] == len(protected), 'protected rows were dropped')
    connection.commit()
    return exclusions, {k: len(v) for k, v in reservations.items()}


def select_training(connection, config):
    """Cap aggregate auxiliary exposure without inventing rare source examples."""
    rows = connection.execute("SELECT case_id,exposure,cohort,COUNT(*) FROM rows WHERE stage='S2' AND split='train' AND selected=1 GROUP BY case_id,exposure,cohort").fetchall()
    protected, available, classes = Counter(), Counter(), {}
    for case, exposure, cohort, count in rows:
        classes[case] = exposure
        (protected if cohort == 'protected' else available)[case] += count
    require(set(classes) == set(config['case_exposure_policy']), 'identity filtering removed an entire retained case')
    ordinary = sum(protected[c] + available[c] for c in classes if classes[c] == 'ordinary')
    quotas = {c: available[c] for c in classes if classes[c] == 'ordinary'}
    groups = defaultdict(list)
    for case in classes:
        groups[config['case_exposure_policy'][case].get('balance_group', 'all')].append(case)
    protected_groups = defaultdict(Counter)
    if config.get('balance_group_rule') == 'actual_request_form':
        for case, raw in connection.execute("SELECT case_id,raw FROM rows WHERE cohort='protected' AND selected=1"):
            protected_groups[request_balance_group(json.loads(raw)['metadata'])][classes[case]] += 1
    else:
        for case in classes:
            group = config['case_exposure_policy'][case].get('balance_group', 'all')
            protected_groups[group][classes[case]] += protected[case]
    for group in protected_groups:
        groups.setdefault(group, [])
    group_report = {}
    for group, cases in sorted(groups.items()):
        ordinary_count = protected_groups[group]['ordinary'] + sum(available[c] for c in cases if classes[c] == 'ordinary')
        auxiliary = [c for c in cases if classes[c] != 'ordinary']
        protected_aux = protected_groups[group]['contrast'] + protected_groups[group]['failure']
        require(ordinary_count > protected_aux, f'{group}: protected auxiliary exposure exceeds attainable ordinary majority')
        auxiliary_target = min(sum(available[c] for c in auxiliary), ordinary_count - 1 - protected_aux)
        quotas.update(capped_allocation({c: available[c] for c in auxiliary}, auxiliary_target,
                                      {c: 1 if available[c] else 0 for c in auxiliary}))
        group_report[group] = {'ordinary': ordinary_count,
                               'contrast_and_failure': protected_aux + auxiliary_target,
                               'eligible_contrast_and_failure': protected_aux + sum(available[c] for c in auxiliary)}
    divisor = mixture_divisor(config['training_mix'])
    remainder = (sum(protected.values()) + sum(quotas.values())) % divisor
    for case in sorted(classes, key=lambda c: (classes[c] == 'ordinary', -quotas[c], rank(config['seed'], c))):
        floor = 1 if available[case] else 0
        capacity = quotas[case] - floor
        if classes[case] == 'ordinary':
            group = config['case_exposure_policy'][case].get('balance_group', 'all')
            cases = groups[group]
            ordinary_now = protected_groups[group]['ordinary'] + sum(quotas[c] for c in cases if classes[c] == 'ordinary')
            auxiliary_now = protected_groups[group]['contrast'] + protected_groups[group]['failure'] + sum(quotas[c] for c in cases if classes[c] != 'ordinary')
            capacity = min(capacity, ordinary_now - auxiliary_now - 1)
        amount = min(remainder, max(0, capacity))
        quotas[case] -= amount
        remainder -= amount
        if not remainder:
            break
    require(remainder == 0, 'cannot attain exact stage mixture while preserving case coverage')
    report = {}
    for case in sorted(classes):
        connection.execute("UPDATE rows SET selected=0 WHERE stage='S2' AND split='train' AND cohort='fresh' AND case_id=?", (case,))
        connection.execute("UPDATE rows SET selected=1 WHERE uid IN (SELECT uid FROM rows WHERE stage='S2' AND split='train' AND cohort='fresh' AND case_id=? AND uid NOT IN (SELECT uid FROM exclusions) ORDER BY ordering LIMIT ?)", (case, quotas[case]))
        report[case] = {'class': classes[case], 'eligible_fresh': available[case], 'selected_fresh': quotas[case],
                        'protected_replay': protected[case], 'conditional_saved_pool_draw_fraction': quotas[case] / available[case] if available[case] else None}
    s2_count = sum(protected.values()) + sum(quotas.values())
    target = exact_replay_counts(s2_count, config['training_mix'])
    replay_report = {}
    for stage in ['S1', 'S0']:
        populations = dict(connection.execute("SELECT family,COUNT(*) FROM rows WHERE stage=? AND cohort='stage_replay' AND uid NOT IN (SELECT uid FROM exclusions) GROUP BY family", (stage,)))
        allocation = capped_allocation(populations, target[stage], {family: 1 for family in populations})
        for family, quota in allocation.items():
            connection.execute("UPDATE rows SET selected=1 WHERE uid IN (SELECT uid FROM rows WHERE stage=? AND family=? AND cohort='stage_replay' AND uid NOT IN (SELECT uid FROM exclusions) ORDER BY ordering LIMIT ?)", (stage, family, quota))
        replay_report[stage] = {'eligible_rows': sum(populations.values()), 'selected_rows': target[stage], 'strata': {
            f: {'eligible': populations[f], 'selected': allocation[f], 'conditional_inclusion_fraction': allocation[f] / populations[f]} for f in allocation}}
    connection.commit()
    for column in ['row_id', 'trace', 'split_unit', 'source_unit']:
        train_values = {r[0] for r in connection.execute(f"SELECT {column} FROM rows WHERE split='train' AND selected=1 AND {column} IS NOT NULL")}
        heldout_values = {r[0] for r in connection.execute(f"SELECT {column} FROM rows WHERE split!='train' AND selected=1 AND {column} IS NOT NULL")}
        require(not train_values.intersection(heldout_values), 'selected training row overlaps held-out ' + column)
    totals = Counter()
    for exposure, count in connection.execute("SELECT exposure,COUNT(*) FROM rows WHERE stage='S2' AND split='train' AND selected=1 GROUP BY exposure"):
        totals[exposure] = count
    require(totals['ordinary'] > totals['contrast'] + totals['failure'], 'ordinary exposure does not dominate aggregate auxiliary exposure')
    for group, cases in groups.items():
        ordinary_count = protected_groups[group]['ordinary'] + sum(quotas[c] for c in cases if classes[c] == 'ordinary')
        auxiliary_count = protected_groups[group]['contrast'] + protected_groups[group]['failure'] + sum(quotas[c] for c in cases if classes[c] != 'ordinary')
        require(ordinary_count > auxiliary_count, f'{group}: selected ordinary exposure lost its majority')
        group_report[group].update(ordinary=ordinary_count, contrast_and_failure=auxiliary_count)
    return {'case_selection': report, 'balance_groups': group_report, 's2_exposure_classes': dict(totals), 'stage_rows': target,
            'stage_replay': replay_report, 'mixture_integrality_divisor': divisor,
            'selection_probability_note': 'Fractions refer only to deterministic seeded draws within the deduplicated saved case pools. Original source proposal/conditional frame probabilities remain in the unchanged rows; no unconditional marginal source inclusion probability is inferred.'}


def freeze_lattice_promotion(config_path):
    """Create the answer-separated promotion panel before any training assembly."""
    from scripts.build_world_model_s2_eval_bundle import (
        EVALUATOR_SCHEMA_VERSION, EVALUATION_CONTRACT, PUBLIC_METADATA_KEYS,
        SCORED_TARGET_KEYS, _implementation_pins, ordered_json, project_row,
    )
    from runtime.world_model.context_lattice import ContextLattice
    from scripts.evaluate_world_model_s2 import score_s2_record
    from scripts.freeze_world_model_s2_baseline import publish

    config_pin = reference(config_path)
    config = json.loads(config_path.read_text())
    require(config['schema_version'] == 'mentor-rl-s2-lattice-production-config-v1',
            'unsupported lattice promotion recipe')
    recipe = config['promotion']
    source = (ROOT / recipe['source_output']).resolve()
    output = (ROOT / recipe['output']).resolve()
    evaluator = ROOT / 'data/world_model_v4/eval'
    require(source.is_relative_to(evaluator) and output.is_relative_to(evaluator) and source != output,
            'promotion sources and keys must have separate protected directories')
    receipt = json.loads(checked(config['eligible_source_receipt']).read_text())
    historical = json.loads(checked(config['previous_assembly']).read_text())
    expected = set(historical['case_exposure_policy']) - set(receipt['excluded_cases'])
    lattice_pin = json.loads(checked(config['candidate']).read_text())['base_config']
    lattice_manifest = json.loads(checked(lattice_pin).read_text())['context_lattice']['manifest']
    lattice_hash = lattice_manifest['sha256']
    lattice_index = ContextLattice(checked(lattice_manifest).parent)
    test_networks = {name for name, info in lattice_index.networks.items() if info['split'] == 'test'}
    heldout_networks = set()
    family_counts, case_counts = Counter(), Counter()
    reserved = {key: set() for key in ('row_id', 'trace', 'split_unit', 'source_unit')}
    routes, source_pins = defaultdict(dict), []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.promotion-', dir=output.parent) as temporary:
        staging = Path(temporary)
        question_path = staging / 'test_questions.jsonl'
        answer_path = staging / 'test_answer_key.jsonl'
        raw_path = staging / 'test.jsonl'
        ids = []
        with question_path.open('w') as questions, answer_path.open('w') as answers, raw_path.open('wb') as saved:
            for family in sorted(receipt['verified_fresh_source_manifests']):
                path = source / family / 'manifest.json'
                pin = reference(path)
                document = json.loads(path.read_text())
                require(document['family'] == family and document['promotion_recipe'] == config_pin
                        and document['lattice_manifest']['sha256'] == lattice_hash
                        and set(document['splits']) == {'test'}
                        and document['build_id'] == fingerprint({k: v for k, v in document.items() if k != 'build_id'}),
                        'promotion family is unverified or pins different inputs: ' + family)
                require(document['complete_case_coverage'], 'promotion family lacks cases: ' + family)
                file_pin = {'path': str((path.parent / 'test.jsonl').relative_to(ROOT)),
                            **document['files']['test.jsonl']}
                source_pins.extend((pin, file_pin))
                with checked(file_pin).open('rb') as stream:
                    for raw in stream:
                        row = json.loads(raw)
                        meta = row['metadata']
                        case, lattice = meta['catalog_case_id'], meta['lattice_context']
                        require(case in expected and meta['question_family'] == family
                                and lattice['split'] == meta['split'] == 'test'
                                and lattice['lattice_manifest_sha256'] == lattice_hash,
                                'promotion row is outside its frozen test context or catalog')
                        view = lattice_index.contexts.get((lattice['multiplex_id'], 'test'))
                        require(view and view['graph_version'] == lattice['graph_version']
                                and set(view['pen_layers']) & test_networks,
                                'promotion context does not expose a held-out network')
                        heldout_networks.update(set(view['pen_layers']) & test_networks)
                        route = {'contract_version': meta['tool_contract_version'],
                                 'system_prompt_sha256': meta['system_prompt_sha256'],
                                 'tools_sha256': tools_sha256(row['tools'])}
                        routes[family][compact(route)] = route
                        question, answer = project_row(row, {family: route})
                        identity = question['row_id']
                        trace = model_trace_sha256(row)
                        if identity in reserved['row_id'] or trace in reserved['trace']:
                            continue
                        reserved['row_id'].add(identity)
                        reserved['trace'].add(trace)
                        reserved['split_unit'].add(meta['split_unit'])
                        unit = scoped_source_unit(meta, {'lattice': {**lattice, 'representation': meta['source_representation']}})
                        if unit is not None:
                            reserved['source_unit'].add(unit)
                        count = len(answer['target']['expected_tool_calls'])
                        gold = score_s2_record(question['metadata'], answer, {
                            'row_id': identity, 'generated_messages': row['messages'][len(question['messages']):],
                            'stop_reason': 'final', 'tool_call_count': count, 'executed_tool_call_count': count,
                        })
                        require(gold['structured_accuracy'], 'gold promotion trace fails the structured scorer')
                        ids.append(identity)
                        family_counts[family] += 1
                        case_counts[case] += 1
                        questions.write(ordered_json(question) + '\n')
                        answers.write(ordered_json(answer) + '\n')
                        saved.write(raw)

        require(set(case_counts) == expected, 'promotion panel is missing retained cases')
        for pin in [config_pin, *source_pins]:
            checked(pin)
        for path in (answer_path, raw_path):
            path.chmod(0o600)
        question_path.chmod(0o640)
        panel = {'questions_path': question_path.name, 'questions_sha256': artifact(question_path)['sha256'],
                 'answer_key_path': answer_path.name, 'answer_key_sha256': artifact(answer_path)['sha256'],
                 'row_count': len(ids), 'record_ids_sha256': fingerprint(ids),
                 'family_counts': dict(family_counts), 'case_counts': dict(case_counts)}
        panel['test_panel_id'] = fingerprint(panel)
        raw_pin = {'path': str((output / raw_path.name).relative_to(ROOT)), **artifact(raw_path),
                   'row_count': len(ids)}
        reservations_path = staging / 'identity_reservations.json'
        reservations_path.write_text(compact({'test_bodies_read': False,
            'input_pins': [raw_pin], 'reserved_values': {key: sorted(values) for key, values in reserved.items()}}) + '\n')
        reservations_path.chmod(0o600)
        manifest = {
            'schema_version': EVALUATOR_SCHEMA_VERSION,
            'dataset_id': config['production_id'], 'evaluation_contract': EVALUATION_CONTRACT,
            'source_corpus': {'production_id': config['production_id'], 'test_sha256': raw_pin['sha256'],
                              'panel_id': panel['test_panel_id']},
            'contract_routes': {family: list(values.values()) for family, values in routes.items()},
            'test': panel, 'test_source': raw_pin, 'promotion_recipe': config_pin,
            'promotion_coverage': {'heldout_networks': len(heldout_networks),
                                   'eligible_heldout_networks': len(test_networks),
                                   'gold_structured_passes': len(ids)},
            'identity_reservations': {'path': str((output / reservations_path.name).relative_to(ROOT)),
                                      **artifact(reservations_path)},
            'scoring': {'target_fields': list(SCORED_TARGET_KEYS), 'headline': 'structured_accuracy',
                        'minimum_structured_accuracy': recipe['structured_accuracy_minimum'],
                        'scores_summary_text': False, 'scores_blocked_reason_text': False,
                        'scores_blocked_reason_presence': True},
            'answer_separation': {'public_metadata_fields': list(PUBLIC_METADATA_KEYS),
                                  'public_questions_end_at_current_user': True,
                                  'private_targets_contain_expected_tool_responses': True,
                                  'generation_reads_private_answer_keys': False},
            'implementation_sha256': _implementation_pins(),
        }
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        publish(staging, output)
    print(compact({'test_panel_id': panel['test_panel_id'], 'test_rows': len(ids),
                   'retained_cases': len(case_counts), 'evaluator': recipe['output']}), flush=True)
    return manifest


def assemble(config_path, workers):
    config_pin = reference(config_path)
    config = json.loads(config_path.read_text())
    lattice = config['schema_version'] == 'mentor-rl-s2-lattice-production-config-v1'
    require(lattice or config['schema_version'] == 'mentor-rl-s2-source-assembly-config-v1',
            'unsupported assembly config')
    output = (ROOT / config['output']).resolve()
    require(output.is_relative_to(ROOT) and not output.exists(),
            'output must be a new corpus directory inside the repository')
    output.parent.mkdir(parents=True, exist_ok=True)
    previous_path = checked(config['previous_training_recipe'])
    previous = json.loads(previous_path.read_text())
    previous_corpus_pin = {'path': previous['corpus']['root'] + '/manifest.json', 'sha256': previous['corpus']['manifest_sha256']}
    previous_corpus = json.loads(checked(previous_corpus_pin).read_text())
    require(config['training_mix'] == previous['corpus']['training_mix'], 'reference training mixture changed')
    protected_replay = evaluator_pin = None
    if lattice:
        entries, pins, expected, exposure, protected_replay = lattice_input_entries(config)
        evaluator_pin = reference(ROOT / config['promotion']['output'] / 'manifest.json')
        evaluator = json.loads(checked(evaluator_pin).read_text())
        require(evaluator['promotion_recipe'] == config_pin, 'promotion panel was frozen for a different recipe')
        require(set(evaluator['test']['case_counts']) == set(exposure), 'promotion panel has incorrect case coverage')
        config.update(case_exposure_policy=exposure,
                      excluded_case_ids=sorted(set(previous_corpus['excluded_case_ids']) |
                                               set(json.loads(checked(config['candidate']).read_text())['excluded_cases'])),
                      sealed_test=evaluator['test_source'], sealed_test_rows=evaluator['test']['row_count'],
                      legacy_test_panel_id=evaluator['test']['test_panel_id'],
                      legacy_scored_panels=previous_corpus['legacy_scored_panels'],
                      heldout_identity_reservations=[{'file': evaluator['identity_reservations']}],
                      require_disjoint_promotion=True,
                      frozen_evaluator_files=evaluator['implementation_sha256'],
                      tokenizer=previous_corpus['tokenizer'], limits=previous_corpus['limits'],
                      implementation_files=['scripts/assemble_world_model_s2_source_corpus.py',
                                            'runtime/world_model/s2_production_adapter.py',
                                            'runtime/world_model/s2_production_replay.py'])
        pins.append(evaluator_pin)
    else:
        entries, pins, expected = input_entries(config)
        require(config['tokenizer'] == previous_corpus['tokenizer'] and config['limits'] == previous_corpus['limits'],
                'tokenizer or frozen generation budgets changed')
        require(config['stage_replay_pool']['path'] == previous['corpus']['root'] + '/' + previous['corpus']['train_file']
                and config['stage_replay_pool']['sha256'] == previous['corpus']['train_sha256'], 'historical stage replay pool changed')
        require(config['sealed_test']['sha256'] == previous_corpus['files']['test.jsonl']['sha256'], 'sealed test source differs from reference recipe')
        require(config['sealed_test_rows'] == previous_corpus['budget']['test'], 'sealed test row count differs from reference manifest')
        entries.append({'cohort': 'stage_replay', 'split': 'train', 'path': checked(config['stage_replay_pool'])})
        pins.append(config['stage_replay_pool'])
    require(config['limits']['max_total_tokens'] == MAX_LENGTH,
            'declared context limit differs from the production adapter')
    implementation = {name: reference(ROOT / name) for name in config['implementation_files']}
    for name, expected_hash in config['frozen_evaluator_files'].items():
        require(artifact(ROOT / name)['sha256'] == expected_hash, 'frozen evaluator changed: ' + name)
    sealed = checked(config['sealed_test'])
    pins.extend([config['previous_training_recipe'], previous_corpus_pin, config['sealed_test']])
    for pin in config['legacy_scored_panels']:
        checked(pin)
        pins.append(pin)
    pins.extend(entry['file'] for entry in config.get('heldout_identity_reservations', []))
    with tempfile.TemporaryDirectory(prefix='.source-assembly-', dir=output.parent) as temporary:
        staging = Path(temporary)
        connection = sqlite3.connect(staging / 'assembly.sqlite')
        connection.execute('PRAGMA cache_size=-1048576')
        connection.execute('PRAGMA temp_store=MEMORY')
        connection.execute('CREATE TABLE rows (uid TEXT PRIMARY KEY,split TEXT,stage TEXT,family TEXT,case_id TEXT,cohort TEXT,exposure TEXT,row_id TEXT,trace TEXT,split_unit TEXT,source_unit TEXT,ordering TEXT,raw BLOB,source_file TEXT,source_line INTEGER,tokens INTEGER,assistant_tokens INTEGER,selected INTEGER)')
        routes, row_files = ingest(connection, entries, config)
        connection.execute('CREATE INDEX selection_idx ON rows(split,stage,cohort,case_id,selected,ordering)')
        connection.execute('CREATE INDEX output_order_idx ON rows(split,ordering)')
        exclusions, reservations = reserve_and_deduplicate(connection, config)
        connection.execute('CREATE TABLE exclusions(uid TEXT PRIMARY KEY)')
        connection.executemany('INSERT INTO exclusions VALUES (?)', [(row['uid'],) for row in exclusions])
        selection = select_training(connection, config)
        print(compact({'selection_plan': {'stage_rows': selection['stage_rows'],
            's2_exposure_classes': selection['s2_exposure_classes'], 'identity_exclusions': len(exclusions),
            'contract_route_counts': {family: len(values) for family, values in routes.items()}}}), flush=True)
        if config.get('selection_plan_output'):
            plan_path = ROOT / config['selection_plan_output']
            plan_path.parent.mkdir(parents=True, exist_ok=True)
            plan_path.write_text(json.dumps({**selection, 'identity_exclusions': exclusions,
                'heldout_reserved_identity_counts': reservations, 'published': False,
                'config': config_pin}, indent=2) + '\n')
        selected = connection.execute('SELECT COUNT(*) FROM rows WHERE selected=1').fetchone()[0]
        # Pool.imap feeds inputs on a thread; do not iterate a SQLite cursor
        # from that thread or hold a read transaction while token receipts write.
        items = [(uid, 'validation' if split == 'legacy_validation' else split, raw)
                 for uid, split, raw in connection.execute('SELECT uid,split,raw FROM rows WHERE selected=1').fetchall()]
        with multiprocessing.get_context('fork').Pool(workers, initializer=init_tokens, initargs=(config['tokenizer'], routes)) as pool:
            for count, (uid, tokens, assistant) in enumerate(pool.imap(check_tokens, items, chunksize=8), 1):
                connection.execute('UPDATE rows SET tokens=?,assistant_tokens=? WHERE uid=?', (tokens, assistant, uid))
                if count % 10000 == 0:
                    connection.commit()
                    print(f'Checked complete production tokenization: {count:,}/{selected:,}', flush=True)
        connection.commit()
        del items
        files, split_stats = {}, {}
        output_splits = ['train', 'validation'] if lattice else ['train', 'validation', 'legacy_validation']
        for split in output_splits:
            target, receipts = staging / f'{split}.jsonl', staging / f'{split}_row_receipts.jsonl'
            counts, stages, families = Counter(), Counter(), Counter()
            maximum = 0
            seen_ids, seen_traces = set(), set()
            with target.open('wb') as stream, receipts.open('w') as evidence:
                for raw, row_id, trace, family, case, stage, cohort, tokens, assistant, source_file, source_line in connection.execute('SELECT raw,row_id,trace,family,case_id,stage,cohort,tokens,assistant_tokens,source_file,source_line FROM rows WHERE split=? AND selected=1 ORDER BY ordering', (split,)):
                    require(row_id not in seen_ids and trace not in seen_traces, 'selected split repeats an identity or model trace')
                    seen_ids.add(row_id)
                    seen_traces.add(trace)
                    require(tokens and assistant, 'selected row lacks a complete token receipt')
                    stream.write(raw)
                    evidence.write(compact({'row_id': row_id, 'model_trace_sha256': trace, 'raw_sha256': digest(raw),
                        'source_file': source_file, 'source_line': source_line, 'cohort': cohort,
                        'training_tokens': tokens, 'assistant_tokens': assistant}) + '\n')
                    counts[case] += 1
                    stages[stage] += 1
                    families[family] += 1
                    maximum = max(maximum, tokens)
            split_stats[split] = {'rows': sum(stages.values()), 'stage_rows': dict(stages), 'case_rows': dict(sorted(counts.items())),
                                  'family_rows': dict(sorted(families.items())), 'maximum_training_tokens': maximum}
            files[target.name] = {**artifact(target), 'row_count': sum(stages.values())}
            files[receipts.name] = {**artifact(receipts), 'row_count': sum(stages.values())}
        require(split_stats['train']['stage_rows'] == selection['stage_rows'], 'written training mixture changed')
        for split in ['train', 'validation']:
            require(set().union(*expected.values()) <= set(split_stats[split]['case_rows']), 'written split lost retained case coverage')
        if lattice:
            files['test.jsonl'] = config['sealed_test']
        else:
            require(split_stats['legacy_validation']['rows'] == config['legacy_validation_rows'], 'historical bridge row count changed')
            shutil.copyfile(sealed, staging / 'test.jsonl')
            require(artifact(staging / 'test.jsonl') == artifact(sealed), 'sealed test bytes changed')
            files['test.jsonl'] = {**artifact(staging / 'test.jsonl'), 'row_count': config['sealed_test_rows']}
        selection['identity_exclusions'] = exclusions
        selection['heldout_reserved_identity_counts'] = reservations
        selection['validation_cohort_overlap'] = {}
        for column in ['row_id', 'trace']:
            fresh_values = {r[0] for r in connection.execute(f"SELECT {column} FROM rows WHERE split='validation'")}
            legacy_values = {r[0] for r in connection.execute(f"SELECT {column} FROM rows WHERE split='legacy_validation'")}
            selection['validation_cohort_overlap'][column] = len(fresh_values.intersection(legacy_values))
        selection['validation_cohort_overlap_policy'] = 'Native IDs are scoped by validation cohort. Fresh offline validation and the historical bridge are not pooled as independent evidence; original held-out bytes and IDs remain unchanged.'
        selection['excluded_by_exposure_or_integrality'] = connection.execute("SELECT COUNT(*) FROM rows WHERE stage='S2' AND split='train' AND selected=0 AND uid NOT IN (SELECT uid FROM exclusions)").fetchone()[0]
        (staging / 'selection_report.json').write_text(json.dumps(selection, indent=2) + '\n')
        files['selection_report.json'] = artifact(staging / 'selection_report.json')
        connection.close()
        (staging / 'assembly.sqlite').unlink()
        for pin in [*pins, *row_files.values(), config_pin]:
            checked(pin)
        for name, expected_hash in config['frozen_evaluator_files'].items():
            require(artifact(ROOT / name)['sha256'] == expected_hash, 'frozen evaluator changed during assembly: ' + name)
        for pin in implementation.values():
            checked(pin)
        manifest = {
            'schema_version': 'mentor-rl-s2-source-production-v1', 'production_id': config['production_id'],
            'config': config_pin, 'previous_training_recipe': config['previous_training_recipe'],
            'retained_cases': len(config['case_exposure_policy']), 'excluded_case_ids': config['excluded_case_ids'],
            'contract_routes': routes, 'tokenizer': config['tokenizer'], 'limits': config['limits'],
            'max_length': config['limits']['max_total_tokens'], 'max_tokens': {s: v['maximum_training_tokens'] for s, v in split_stats.items()},
            'splits': split_stats, 'files': files, 'training_mix': config['training_mix'],
            'budget': {'train': split_stats['train']['rows'], 'validation': split_stats['validation']['rows'],
                       'legacy_validation': split_stats.get('legacy_validation', {}).get('rows', 0), 'test': config['sealed_test_rows'],
                       's2': {'train': selection['stage_rows']['S2'], 'validation': split_stats['validation']['rows'], 'test': config['sealed_test_rows']},
                       'replay': {s: selection['stage_rows'][s] for s in ['S1', 'S0']}},
            'input_pins': sorted({p['path']: p for p in [*pins, *row_files.values()]}.values(), key=lambda p: p['path']),
            'implementation': implementation, 'frozen_evaluator_files': config['frozen_evaluator_files'],
            'legacy_scored_panels': config['legacy_scored_panels'], 'panel_id': config['legacy_test_panel_id'],
            'ordering': 'SHA256(config.seed:canonical_model_trace_sha256)',
            'selection_report': 'selection_report.json', 'all_saved_rows_production_flattened_and_tokenized': True,
            'all_current_turn_assistant_masks_nonempty': True, 'protected_replay_preserved': True,
            'ordinary_exposure_exceeds_aggregate_contrast_failure': True, 'truncation_applied': False,
            'heldout_unit_reservations_applied': True, 'test_bodies_decoded': False,
            'validation_role': 'Fresh source-held-out offline teacher-forced validation; catalog generation scoring remains deferred.',
            'legacy_validation_role': 'Separate historical bridge using pinned ordered trainer exports; scored panels remain at unchanged source paths.',
            'corpus_data_ready': True, 'training_handoff_prepared': False, 'jobs_submitted': False,
            'accuracy_improvement_measured': False,
        }
        if lattice:
            manifest.update(promotion_evaluator=evaluator_pin, protected_behavior_replay=protected_replay,
                            validation_role='Lattice validation for teacher-forced selection and structured rollout.',
                            legacy_validation_role='Historical comparison panels remain pinned separately.')
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        staging.rename(output)
    print(compact({'build_id': manifest['build_id'], 'output': config['output'], 'splits': {s: v['rows'] for s, v in split_stats.items()}, 'stage_rows': selection['stage_rows']}), flush=True)
    return manifest


def prepare_lattice_comparison(config_path, previous_matrix_path, parent_matrix_path):
    """Bind the reviewed comparison recipe to a completed lattice release."""
    from scripts.freeze_world_model_s2_baseline import publish

    config_pin = reference(config_path)
    config = json.loads(config_path.read_text())
    corpus_root = ROOT / config['output']
    manifest_pin = reference(corpus_root / 'manifest.json')
    corpus = json.loads(checked(manifest_pin).read_text())
    require(corpus['config'] == config_pin and corpus['corpus_data_ready'],
            'prepare comparison only for the assembled lattice release')
    promotion_pin = {key: corpus['promotion_evaluator'][key] for key in ('path', 'sha256')}
    evaluator_path = checked(promotion_pin)
    evaluator = json.loads(evaluator_path.read_text())
    panel = evaluator['test']
    require(panel['test_panel_id'] == corpus['panel_id'], 'trainer and evaluator panel identities differ')

    previous_matrix_pin = reference(previous_matrix_path)
    previous_matrix = json.loads(checked(previous_matrix_pin).read_text())
    previous = json.loads(checked(config['previous_training_recipe']).read_text())
    require(previous_matrix['stage'] == 's2'
            and previous_matrix['baseline_config_sha256'] == config['previous_training_recipe']['sha256'],
            'comparison template does not match the preceding S2 release')
    parent_pin = reference(parent_matrix_path)
    parent_matrix = json.loads(checked(parent_pin).read_text())
    parent_baseline = json.loads(checked({'path': parent_matrix['baseline_config'],
                                          'sha256': parent_matrix['baseline_config_sha256']}).read_text())
    require(parent_matrix['stage'] == 's1'
            and parent_baseline['corpus']['manifest_sha256'] == config['stage_replay']['S1']['manifest']['sha256'],
            'parent training recipe differs from the S1 replay release')
    previous_eval_pin = previous_matrix['generation_evaluation_config']
    previous_eval = json.loads(checked(previous_eval_pin).read_text())
    # Match the corpus and panel on every independent path the existing loaders read.
    trained = dict(previous['corpus'])
    trained.update(root=config['output'], manifest_sha256=manifest_pin['sha256'],
                   manifest_schema_version=corpus['schema_version'], production_id=corpus['production_id'],
                   build_id=corpus['build_id'], max_length=corpus['max_length'],
                   max_tokens=corpus['max_tokens'], test_panel_id=corpus['panel_id'],
                   training_mix=corpus['training_mix'])
    for split in ('train', 'validation', 'test'):
        name = split + '.jsonl'
        trained.update({split + '_file': name,
                        split + '_sha256': corpus['files'][name]['sha256'],
                        split + '_rows': corpus['files'][name]['row_count']})
    trained['required_manifest_values'] = {key: corpus[key] for key in (
        'all_saved_rows_production_flattened_and_tokenized', 'all_current_turn_assistant_masks_nonempty',
        'protected_replay_preserved', 'ordinary_exposure_exceeds_aggregate_contrast_failure', 'corpus_data_ready')}
    baseline = {'corpus': trained,
                'previous_training_recipe': config['previous_training_recipe'],
                'promotion_evaluator': promotion_pin}
    test_panel = {'evaluator_root': str(evaluator_path.parent.relative_to(ROOT)),
                  'evaluator_manifest': evaluator_path.name,
                  'evaluator_manifest_sha256': promotion_pin['sha256'],
                  'questions_file': panel['questions_path'], 'questions_sha256': panel['questions_sha256'],
                  'answer_key_file': panel['answer_key_path'], 'answer_key_sha256': panel['answer_key_sha256'],
                  'test_panel_id': panel['test_panel_id'], 'row_count': panel['row_count'],
                  'required_family_count': len(panel['family_counts']), 'required_case_count': len(panel['case_counts'])}
    generation = {key: previous_eval[key] for key in ('evaluation_contract', 'model', 'generation', 'gate', 'tracking')}
    require(generation['gate']['minimum_structured_accuracy'] == evaluator['scoring']['minimum_structured_accuracy'],
            'the lattice promotion gate differs from the approved threshold')
    generation.update(previous_evaluation_config=previous_eval_pin, lattice_promotion=promotion_pin,
                      test_panel=test_panel)
    directory = corpus_root.with_name(corpus_root.name + '_handoff')
    with tempfile.TemporaryDirectory(prefix='.lattice-training-', dir=directory.parent) as temporary:
        staging = Path(temporary)
        matrix = dict(previous_matrix)
        matrix.update(baseline_config=str((directory / 'training_data.json').relative_to(ROOT)),
                      generation_evaluation_config={'path': str((directory / 'generation.json').relative_to(ROOT))},
                      previous_training_recipe={key: previous_matrix_pin[key] for key in ('path', 'sha256')},
                      lattice_promotion=promotion_pin,
                      cache_root=previous_matrix['cache_root'].rsplit('/', 1)[0] + '/' + corpus['production_id'],
                      output_root=previous_matrix['output_root'].rsplit('/', 1)[0] + '/' + corpus['production_id'],
                      corpus_version=config['output'].split('_')[-2],
                      qualified_parent_recipe={key: parent_pin[key] for key in ('path', 'sha256')},
                      parent_corpus_manifest_sha256=config['stage_replay']['S1']['manifest']['sha256'],
                      validation_source='lattice_validation', status='awaiting_qualified_parent_exports')
        matrix['hyperparameter_rationale'] = {
            'inheritance': 'Keep the preceding comparison objective, batch size, fine-tuning hyperparameters, and recovery policy.',
            'validation': 'Select on lattice validation and score the separately frozen lattice promotion panel.',
        }
        matrix['arms'] = [{k: v for k, v in arm.items() if k not in ('training_route', 'native_training_config')}
                          for arm in previous_matrix['arms']]
        matrix['common_training_methods'] = [arm['method_id'] for arm in matrix['arms']]
        for name, value in [('training_data.json', baseline), ('generation.json', generation)]:
            (staging / name).write_text(json.dumps(value, indent=2) + '\n')
        matrix['baseline_config_sha256'] = artifact(staging / 'training_data.json')['sha256']
        matrix['generation_evaluation_config']['sha256'] = artifact(staging / 'generation.json')['sha256']
        (staging / 'comparison.json').write_text(json.dumps(matrix, indent=2) + '\n')
        publish(staging, directory)
    prepared = reference(directory / 'comparison.json')
    print(compact({'comparison_config': prepared, 'test_panel_id': panel['test_panel_id'],
                   'methods': matrix['common_training_methods'], 'submitted': False}), flush=True)
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    phase = parser.add_mutually_exclusive_group()
    phase.add_argument('--freeze-promotion', action='store_true', help='Freeze the test evaluator before assembling SFT')
    phase.add_argument('--verify-lattice-inputs', action='store_true', help='Check input and protected behavior coverage')
    phase.add_argument('--prepare-comparison', type=Path, metavar='PREVIOUS_MATRIX',
                       help='Prepare the existing comparison trainer and evaluator for an assembled corpus')
    parser.add_argument('--parent-comparison', type=Path, help='Pinned S1 comparison recipe for a release handoff')
    args = parser.parse_args()
    require(args.workers > 0, 'workers must be positive')
    path = (ROOT / args.config).resolve()
    if args.freeze_promotion:
        freeze_lattice_promotion(path)
    elif args.verify_lattice_inputs:
        print(compact(lattice_input_entries(json.loads(path.read_text()))[-1]))
    elif args.prepare_comparison:
        require(args.parent_comparison is not None, '--prepare-comparison requires --parent-comparison')
        prepare_lattice_comparison(path, (ROOT / args.prepare_comparison).resolve(),
                                   (ROOT / args.parent_comparison).resolve())
    else:
        assemble(path, args.workers)


if __name__ == '__main__':
    main()
