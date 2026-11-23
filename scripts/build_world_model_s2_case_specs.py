#!/usr/bin/env python3
"""Build/check all S2 v2 case specifications from frozen source metadata.

Only the original training corpus is parsed. No graph/model backend, private
evaluator, or generator context is opened. Generated schemas describe observed
structure; approved predicates and source-backed policies remain authoritative.
"""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
from itertools import zip_longest
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish
from scripts.audit_world_model_s2_case_quotas import catalog_inputs, load_bindings
from scripts.build_world_model_s2_production_v2 import generator_module
from runtime.world_model.s2_case_specs_v2 import (
    VERSION, SPEC_PATH, SCHEMA_PATH, RENDERER_SLOTS, PLANNERS, DERIVATIONS, CONTRASTS,
    CONTRAST_VALIDATION, CaseSpecError, case_order, contrastive_candidates, encoded,
    evidence_state, fingerprint, infer_shape, request_view, require, selector_values,
    validate_case_specs,
)
from runtime.world_model.s2_conventions_v2 import CASE_IDS as CONVENTION_CASES, VERSION as CONVENTION_VERSION
from runtime.world_model.s2_production_adapter import tools_sha256


BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline'
CONVENTIONS = ROOT / 'data/world_model_v4/diagnostics/s2_v2_conventions'
RECEIPTS = ROOT / 'data/world_model_v4/diagnostics/s2_v2_case_specs'


def metadata_inputs(baseline_dir, convention_dir):
    inputs = Inputs(ROOT)
    baseline, baseline_pin = inputs.json({'path': str(Path(baseline_dir) / 'manifest.json')})
    require(fingerprint({k: v for k, v in baseline.items() if k != 'baseline_id'}) == baseline['baseline_id'],
            'baseline identity differs')
    convention, convention_pin = inputs.json({'path': str(Path(convention_dir) / 'manifest.json')})
    require(fingerprint({k: v for k, v in convention.items() if k != 'audit_id'}) == convention['audit_id'],
            'convention audit identity differs')
    require(convention['status'] == 'consistent' and convention['issue_count'] == 0
            and convention['baseline_id'] == baseline['baseline_id'], 'convention audit does not certify this baseline')
    inputs.verify(baseline['policy'])
    inputs.verify(baseline['baseline_manifest'])
    inputs.verify(baseline['catalog']['full_file'])
    for pin in [*baseline['freezer_code_pins'], *convention['audit_code_pins']]:
        inputs.verify(pin)
    for pin in baseline['historical_dependency_pins']:
        if pin['path'].endswith('.py') or (pin['path'].startswith('runtime/world_model/') and pin['path'].endswith('.json')):
            inputs.verify(pin)
    scope, _ = inputs.json(baseline['scope'])
    for exclusion in scope['exclusions']:
        inputs.verify(exclusion['evidence'])
    cases, answers, catalog_pin = catalog_inputs()
    require(catalog_pin == {key: baseline['catalog'][key]
                           for key in ('path', 'approved_prefix_bytes', 'approved_prefix_sha256')},
            'approved catalog prefix differs')
    bindings, owners, _ = load_bindings(cases)
    for path in (Path(__file__), ROOT / 'runtime/world_model/s2_case_specs_v2.py', SCHEMA_PATH):
        inputs.read({'path': str(path)})
    return inputs, baseline, baseline_pin, convention, convention_pin, scope, cases, answers, bindings, owners


class Observations:
    """Aggregate source-neutral structures while streaming original rows once."""

    def __init__(self, case_ids):
        self.shapes, self.families = {}, {}
        self.cases = {case: {'rows': 0, 'request_shapes': Counter(), 'result_shapes': Counter(),
                            'evidence': {}, 'execution': {}, 'features': {}, 'fields': set(),
                            'raw_digests': [], 'outcomes': Counter(), 'result_fields': set()} for case in case_ids}

    def shape(self, value, kind):
        shape = infer_shape(value)
        key = kind + '_' + fingerprint(shape)
        require(key not in self.shapes or self.shapes[key] == shape, 'shape hash collision')
        self.shapes[key] = shape
        return key

    @staticmethod
    def pattern(records, value, field):
        key = fingerprint(value)
        if key not in records:
            records[key] = {'pattern_id': key, field: value, 'rows': 0}
        records[key]['rows'] += 1
        return key

    def add(self, row, raw_hash, baseline):
        meta = row['metadata']
        case, family = meta['catalog_case_id'], meta['question_family']
        require(case in self.cases and family == case.rsplit('.', 1)[0], 'unknown or mismatched training case')
        state = self.cases[case]
        state['rows'] += 1
        state['raw_digests'].append(bytes.fromhex(raw_hash))
        final = row['messages'][-1]['content']
        state['outcomes'][(final['status'], final['continuation_decision'], bool(final.get('blocked_reason')))] += 1
        state['result_fields'].add(tuple(sorted(final['result'])))
        route = baseline['contract_routes'][family]
        require(meta['tool_contract_version'] == route['contract_version']
                and meta['system_prompt_sha256'] == route['system_prompt_sha256']
                and tools_sha256(row['tools']) == route['tools_sha256'], f'family contract differs: {case}')
        declaration = {'contract_route': route, 'tool_names': sorted(t['function']['name'] for t in row['tools'])}
        require(family not in self.families or self.families[family] == declaration, 'family tool declarations differ')
        self.families[family] = declaration
        request = request_view(row)
        state['fields'].update(request)
        req_shape = self.shape(request, 'request')
        result_shape = self.shape(row['messages'][-1]['content']['result'], 'result')
        state['request_shapes'][req_shape] += 1
        state['result_shapes'][result_shape] += 1
        for key, value in selector_values(row).items():
            state['features'].setdefault(key, {})[encoded(value)] = value
        context = next(json.loads(m['content']) for m in row['messages'] if m['role'] == 'harness')
        supplied = [evidence_state(item, meta['graph_version']) for item in context.get('observations', [])]
        evidence_id = self.pattern(state['evidence'], supplied, 'observations')
        calls = []
        for index, message in enumerate(row['messages']):
            if 'tool_call' in message:
                response = row['messages'][index + 1]
                require(response['role'] == 'tool' and response['name'] == message['tool_call']['name'],
                        'tool response is detached from its call')
                calls.append({'tool': message['tool_call']['name'], 'response_status': response['content']['status'],
                              'argument_shape_id': self.shape(message['tool_call']['arguments'], 'request')})
        execution_id = self.pattern(state['execution'], calls, 'calls')
        return {'row_id': row['row_id'], 'case_id': case, 'raw_row_sha256': raw_hash,
                'request_shape_id': req_shape, 'result_shape_id': result_shape,
                'evidence_pattern_id': evidence_id, 'execution_pattern_id': execution_id}


def stream_profiles(path, inventory_path, staging, baseline, observations, inputs, progress):
    """Bind all metadata profiles to exact original bytes, including protected rows."""
    before = inputs.signature(path)
    hasher, offset, total, replay, protected = hashlib.sha256(), 0, 0, 0, 0
    with path.open('rb') as source, inventory_path.open('rb') as inventory, \
            (staging / 'training_profiles.jsonl').open('wb') as output:
        for number, pair in enumerate(zip_longest(source, inventory), 1):
            raw, item = pair
            require(raw is not None and item is not None, 'training/inventory row counts differ')
            item = json.loads(item)
            hasher.update(raw)
            raw_hash = hashlib.sha256(raw).hexdigest()
            require(item['line_number'] == number and item['byte_offset'] == offset
                    and item['byte_length'] == len(raw) and item['raw_row_sha256'] == raw_hash,
                    f'baseline training bytes differ at line {number}')
            offset += len(raw)
            total += 1
            if item['stage'] == 'S2':
                row = json.loads(raw)
                require(row['row_id'] == item['row_id'] and row['metadata']['catalog_case_id'] == item['case_id'],
                        'training and inventory identity differ')
                profile = observations.add(row, raw_hash, baseline)
                output.write(encoded(profile))
                protected += int(item['disposition'] == 'protected')
            else:
                replay += 1
            if number % 25000 == 0:
                progress(f'Profiled training line {number:,}')
    expected = baseline['corpus_files']['train.jsonl']
    inputs.check_digest(path, hasher.hexdigest(), expected['sha256'], before=before)
    require(total == expected['row_count'] and offset == expected['bytes'], 'training artifact size/count differs')
    require(protected == baseline['counts']['protected_rows'] and replay == baseline['counts']['replay_rows'],
            'protected/replay coverage differs')
    for original in baseline['cases']:
        state = observations.cases[original['case_id']]
        require(state['rows'] == original['training_rows'], f'case training rows differ: {original["case_id"]}')
        require(hashlib.sha256(b''.join(state.pop('raw_digests'))).hexdigest() == original['raw_rows_sha256'],
                f'case raw-row hashes differ: {original["case_id"]}')
    return {'training_rows_verified': total, 's2_rows_profiled': sum(s['rows'] for s in observations.cases.values()),
            'protected_rows_hash_verified': protected, 'replay_rows_hash_verified': replay,
            'held_out_bodies_parsed': False, 'corpus_modified': False, 'jobs_submitted': False}


def make_case(case, answer, original, binding, owner, adapter, state, observations):
    number = int(case.family.split('.')[1])
    definition = json.loads(json.dumps(binding))
    adapter_name = adapter.__name__
    policy = PLANNERS[number]
    kind = 'evidence_planner'
    if 'diagnostic' in binding['generator'] or case.status in ('invalid_input', 'ambiguous'):
        policy, kind = adapter_name + '.production_candidates', 'diagnostic_builder'
    elif binding['generator'].endswith('.build_family_row'):
        policy, kind = 'runtime.world_model.s2_13_evidence.family_result', 'family_card_solver'
    features = {key: [values[k] for k in sorted(values)] for key, values in sorted(state['features'].items())}
    completion = {'status': case.status, 'decision': case.continuation_decision,
                  'framing': sorted(features.get('framing', [])),
                  'blocked_reason_required': case.continuation_decision == 'defer',
                  'reason_source': 'visible_request_and_execution_state'}
    require(set(state['outcomes']) == {(case.status, case.continuation_decision,
                                       case.continuation_decision == 'defer')}, f'approved outcome differs: {case.case_id}')
    require(state['result_fields'] == {tuple(sorted(answer['result']))}, f'approved result fields differ: {case.case_id}')
    if case.framing_hint is not None:
        require(completion['framing'] == [case.framing_hint], f'approved framing differs: {case.case_id}')
    return {'case_id': case.case_id, 'family': case.family, 'title': case.title, 'catalog_line': case.line,
        'disposition': original['disposition'], 'baseline': deepcopy(original),
        'binding': {'module': owner.__name__, 'predicate': owner.__name__ + '.matches', 'definition': definition},
        'request': {'projection_fields': sorted(state['fields']), 'selector_values': features,
                    'shape_variants': [{'shape_id': key, 'rows': count} for key, count in sorted(state['request_shapes'].items())]},
        'evidence': {'requirements': binding['requirements'], 'patterns': [state['evidence'][key] for key in sorted(state['evidence'])],
                     'sufficiency': 'family_reference_policy_at_visible_prefix'},
        'execution': {'reference_policy': policy, 'policy_kind': kind,
                      'production_adapter': adapter_name + '.production_candidates',
                      'context_preparer': adapter_name + '.prepare_context' if hasattr(adapter, 'prepare_context') else None,
                      'validator': adapter_name + '.validate_row',
                      'patterns': [state['execution'][key] for key in sorted(state['execution'])],
                      'observed_patterns_are_exhaustive': False},
        'result': {'catalog_shape_id': observations.shape(answer['result'], 'result'),
                   'shape_variants': [{'shape_id': key, 'rows': count} for key, count in sorted(state['result_shapes'].items())],
                   'root_fields': sorted(answer['result']), 'schema_scope': 'observed_structure_only_family_validator_is_authority',
                   'value_source': 'reference_policy_and_source_tool_fixtures'},
        'completion': completion, 'derivation_profile': case.family, 'contrastive_candidates': [],
        'convention_profile': CONVENTION_VERSION if case.case_id in CONVENTION_CASES else None}


def build_specs(spec_file=SPEC_PATH, receipt_dir=RECEIPTS, *, baseline_dir=BASELINE,
                convention_dir=CONVENTIONS, progress=lambda message: None):
    (inputs, baseline, baseline_pin, convention, convention_pin, scope, catalog, answers,
     bindings, owners) = metadata_inputs(baseline_dir, convention_dir)
    adapters = {number: generator_module(number) for number in range(1, 14)}
    baseline_pins = {pin['path']: pin for pin in baseline['verified_input_pins']}
    for module in adapters.values():
        for name in getattr(module, 'INPUT_PATHS', ()):
            if name.endswith('.json'):
                require(name in baseline_pins, f'production metadata lacks a baseline pin: {name}')
                inputs.verify(baseline_pins[name])
    original = {case['case_id']: case for case in baseline['cases']}
    exclusions_by_id = {case['case_id']: case for case in scope['exclusions']}
    require(set(original) | set(exclusions_by_id) == {case.case_id for case in catalog}, 'catalog coverage differs')
    corpus = inputs.path(baseline['baseline_manifest']['path']).parent
    for split in ('validation', 'test'):
        inputs.verify({'path': str(corpus / (split + '.jsonl')), 'sha256': baseline['corpus_files'][split + '.jsonl']['sha256']})
    inventory = inputs.path(Path(baseline_dir) / 'train_inventory.jsonl')
    inputs.verify({'path': str(inventory), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    # The row inventory and corpora are bulk data, not runtime loader metadata.
    metadata_pins = [{'path': inputs.name(path), 'sha256': value} for path, value in inputs.verified.items()
                     if path not in (inventory, corpus / 'validation.jsonl', corpus / 'test.jsonl')]
    target, receipt_dir = inputs.path(spec_file), inputs.path(receipt_dir)
    for destination in (target, receipt_dir):
        require(not destination.is_relative_to(corpus) and not corpus.is_relative_to(destination)
                and all(not destination.is_relative_to(inputs.path(source))
                        and not inputs.path(source).is_relative_to(destination)
                        for source in (baseline_dir, convention_dir))
                and all(not source.is_relative_to(destination) for source in inputs.verified),
                'output overlaps immutable baseline inputs')
    require(not target.is_relative_to(receipt_dir) and not receipt_dir.is_relative_to(target),
            'specification and receipt destinations overlap')
    require(target.suffix == '.json', 'specification destination must be a JSON file')
    receipt_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-case-specs-', dir=receipt_dir.parent) as temporary:
        staging = Path(temporary)
        observed = Observations(original)
        progress('Streaming frozen training profiles')
        checks = stream_profiles(inputs.path(corpus / 'train.jsonl'), inventory, staging,
                                 baseline, observed, inputs, progress)
        cases, exclusions = [], []
        for case in catalog:
            if case.case_id in exclusions_by_id:
                exclusions.append({'case_id': case.case_id, 'family': case.family, 'title': case.title,
                                   **{key: exclusions_by_id[case.case_id][key]
                                      for key in ('kind', 'reason', 'authorization', 'evidence')}})
                continue
            cases.append(make_case(case, answers[case.case_id], original[case.case_id], bindings[case.case_id],
                                   owners[case.case_id], adapters[int(case.family.split('.')[1])],
                                   observed.cases[case.case_id], observed))
        contrastive_candidates(cases)
        document = {'schema_version': VERSION, 'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'],
            'convention_audit': convention_pin, 'convention_audit_id': convention['audit_id'],
            'release_policy': baseline['policy'],
            'training_artifact': {'path': inputs.name(corpus / 'train.jsonl'), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']},
            'metadata_input_pins': sorted(metadata_pins, key=lambda pin: pin['path']),
            'renderer_slots': RENDERER_SLOTS, 'derivation_profiles': DERIVATIONS,
            'contrastive_rules': {'dimensions': CONTRASTS, 'required_validation': CONTRAST_VALIDATION},
            'families': observed.families, 'shape_definitions': observed.shapes,
            'cases': sorted(cases, key=lambda c: case_order(c['case_id'])),
            'exclusions': sorted(exclusions, key=lambda c: case_order(c['case_id']))}
        document['bundle_id'] = fingerprint(document)
        validate_case_specs(document, baseline=baseline, catalog=catalog, bindings=bindings, check_entrypoints=True)
        inputs.assert_unchanged()
        payload = (json.dumps(document, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + '\n').encode()
        require(not target.exists() or target.read_bytes() == payload, 'existing case specs differ; use a new versioned destination')
        report = {'schema_version': 'mentor-rl-s2-case-spec-build-v2', 'bundle_id': document['bundle_id'],
                  'specification': {'path': inputs.name(target), 'sha256': hashlib.sha256(payload).hexdigest()},
                  'baseline_id': baseline['baseline_id'], 'convention_audit_id': convention['audit_id'],
                  'case_counts': dict(Counter(c['family'] for c in cases)),
                  'dispositions': dict(Counter(c['disposition'] for c in cases)), 'exclusions': len(exclusions),
                  'shape_definitions': len(observed.shapes), 'checks': checks,
                  'contrastive_candidate_cases': {dimension: sum(any(p['dimension'] == dimension for p in c['contrastive_candidates'])
                                                               for c in cases) for dimension in CONTRASTS},
                  'files': {'training_profiles.jsonl': artifact(staging / 'training_profiles.jsonl')}}
        report['build_id'] = fingerprint(report)
        (staging / 'manifest.json').write_bytes(encoded(report))
        # Check both existing destinations before publishing either new artifact.
        if receipt_dir.exists():
            publish(staging, receipt_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            candidate = staging / 'specification.tmp'
            candidate.write_bytes(payload)
            candidate.rename(target)
        if not receipt_dir.exists():
            publish(staging, receipt_dir)
    return document, report


def check_specs(spec_file=SPEC_PATH, *, baseline_dir=BASELINE, convention_dir=CONVENTIONS):
    (inputs, baseline, _, convention, _, _, catalog, _, bindings, _) = metadata_inputs(baseline_dir, convention_dir)
    document, _ = inputs.json({'path': str(spec_file)})
    for pin in document['metadata_input_pins']:
        inputs.verify(pin)
    require(document['convention_audit_id'] == convention['audit_id'], 'case specs reference another convention audit')
    validate_case_specs(document, baseline=baseline, catalog=catalog, bindings=bindings, check_entrypoints=True)
    return document


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec-file', type=Path, default=SPEC_PATH)
    parser.add_argument('--receipt-dir', type=Path, default=RECEIPTS)
    parser.add_argument('--baseline-dir', type=Path, default=BASELINE)
    parser.add_argument('--convention-dir', type=Path, default=CONVENTIONS)
    parser.add_argument('--check', action='store_true', help='validate existing specs and pinned metadata without parsing corpora')
    args = parser.parse_args()
    try:
        if args.check:
            document = check_specs(args.spec_file, baseline_dir=args.baseline_dir, convention_dir=args.convention_dir)
            result = {'bundle_id': document['bundle_id'], 'retained': len(document['cases']),
                      'excluded': len(document['exclusions']), 'check_passed': True}
        else:
            _, result = build_specs(args.spec_file, args.receipt_dir, baseline_dir=args.baseline_dir,
                                    convention_dir=args.convention_dir,
                                    progress=lambda message: print(message, file=sys.stderr, flush=True))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'Case specification build failed: {error}\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
