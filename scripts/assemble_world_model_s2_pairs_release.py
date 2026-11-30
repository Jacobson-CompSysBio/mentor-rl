#!/usr/bin/env python3
"""Allocate, select, and assemble the qualified S2 v2 contrastive candidates."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_world_model_s2_pairs_release import CANDIDATES, OUTPUT, POLICY, bootstrap, progress
from runtime.world_model.s2_allocation_v2 import allocate_quotas, select_balanced
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint
from runtime.world_model.s2_release_assembly_v2 import assemble_release, verify_release


def require(condition, message):
    if not condition:
        raise ValueError(message)


def pair_coverage(bundle, pairs, applicability, minimum, *, deferrals=()):
    """Gate every family/dimension, never equating failed search with absence."""
    from runtime.world_model.s2_contrastive_v2 import DIMENSIONS
    families = {case['family'] for case in bundle['cases']}
    expected = {(family, dimension) for family in families for dimension in DIMENSIONS}
    deferred = {(item['family'], item['dimension']): item for item in deferrals}
    require(len(deferred) == len(deferrals) and set(deferred) <= expected,
            'invalid or repeated authorized contrast deferral')
    for cell, item in deferred.items():
        require(cell == ('S2.4', 'complete_vs_bounded')
                and item.get('authorization') == 'Defer this category and build v2'
                and item.get('deferred_to') == 'next_version'
                and isinstance(item.get('evidence'), dict) and item['evidence'].get('sha256'),
                'contrast deferral lacks the explicit user authorization and pinned evidence')
    declarations = {(item['family'], item['dimension']): item for item in applicability}
    require(len(declarations) == len(applicability) and set(declarations) == expected,
            'applicability must cover each retained family and contrast dimension exactly once')
    identities, counts = set(), Counter()
    for pair in pairs:
        cell = (pair['family'], pair['dimension'])
        require(cell in expected, 'pair belongs to an unknown contrast cell')
        identity = tuple(sorted(pair['model_trace_sha256']))
        require(len(identity) == 2 and identity[0] != identity[1]
                and (cell, identity) not in identities, 'duplicate or identical contrastive pair')
        identities.add((cell, identity))
        counts[cell] += 1
    cells = []
    for cell in sorted(expected):
        declaration = declarations[cell]
        status = declaration['status']
        if cell in deferred:
            require(status in ('applicable', 'unresolved', 'deferred_by_user') and counts[cell] == 0,
                    'authorized deferral must explicitly retain the uncovered contrast cell')
            if status == 'deferred_by_user':
                require(declaration.get('deferral') == deferred[cell], 'published deferral differs from policy')
            underlying = declaration.get('underlying_status', status)
            require(underlying in ('applicable', 'unresolved'), 'deferred contrast lost its underlying applicability')
            cells.append(dict(declaration, status='deferred_by_user', underlying_status=underlying,
                              deferral=deferred[cell], pairs=0, required_pairs=0,
                              required_pairs_next_version=minimum))
            continue
        require(status in ('applicable', 'not_applicable', 'unresolved'), 'unknown applicability status')
        require(isinstance(declaration.get('reason'), str) and declaration['reason'].strip()
                and declaration.get('evidence') is not None, 'applicability lacks explicit supporting evidence')
        require(status != 'unresolved', f'unresolved contrast applicability blocks release: {cell[0]} / {cell[1]}')
        if status == 'applicable':
            require(counts[cell] >= minimum,
                    f'contrast coverage below {minimum}: {cell[0]} / {cell[1]} has {counts[cell]}')
        else:
            require(counts[cell] == 0, 'a realized pair contradicts non-applicability')
        cells.append(dict(declaration, pairs=counts[cell], required_pairs=minimum if status == 'applicable' else 0))
    return {'schema_version': 'mentor-rl-s2-pair-coverage-v2', 'complete': True,
            'minimum_pairs_per_applicable_cell': minimum, 'pair_count': sum(counts.values()),
            'deferred_cell_count': len(deferred),
            'all_semantically_applicable_dimensions_covered': not deferred, 'cells': cells}


def load_family(inputs, directory, baseline, bundle):
    """Read compact descriptors/check offsets; verify every large artifact once."""
    manifest, pin = inputs.json({'path': str(directory / 'manifest.json')})
    family = manifest['family']
    require(manifest['schema_version'] == 'mentor-rl-s2-pairs-candidates-v2'
            and manifest['baseline_id'] == baseline['baseline_id']
            and manifest['case_spec_bundle_id'] == bundle['bundle_id'], 'detached or unexpected family candidate')
    require(manifest['build_id'] == fingerprint({key: value for key, value in manifest.items() if key != 'build_id'}),
            'family candidate manifest identity differs')
    names = {'rows.jsonl', 'row_checks.jsonl', 'candidates.jsonl', 'plans.jsonl', 'pairs.jsonl', 'pair_diagnostics.json'}
    require(set(manifest['files']) == names and {path.name for path in directory.iterdir()} == names | {'manifest.json'},
            'family candidate artifact set differs')
    for name, expected in manifest['files'].items():
        inputs.verify({'path': str(directory / name), 'sha256': expected['sha256']})
        require((directory / name).stat().st_size == expected['bytes'], 'family artifact length differs')
    for dependency in manifest['input_pins']:
        inputs.verify(dependency)
    specs = {case['case_id']: case for case in bundle['cases'] if case['family'] == family}
    candidates, counts, originals, offset = [], Counter(), Counter(), 0
    with (directory / 'candidates.jsonl').open('rb') as descriptors, (directory / 'row_checks.jsonl').open('rb') as checks:
        for line in descriptors:
            descriptor = json.loads(line)
            check_offset = checks.tell()
            raw_check = checks.readline()
            require(bool(raw_check), 'candidate descriptor lacks a row check')
            check = json.loads(raw_check)
            case = descriptor['case_id']
            require(case in specs and descriptor['family'] == family and descriptor['split'] == 'train'
                    and descriptor['disposition'] == specs[case]['disposition'], 'candidate case, family, or split differs')
            require(descriptor['row_id'] == check['row_id'] and case == check['case_id']
                    and descriptor['split_unit'] == check['split_unit'], 'descriptor is detached from its row check')
            identity = check['model_trace_sha256']
            require(descriptor.get('model_trace_sha256', identity) == identity, 'descriptor model identity differs')
            require(type(descriptor['byte_length']) is int and descriptor['byte_length'] > 0
                    and descriptor['byte_offset'] == offset, 'candidate byte ranges are not contiguous')
            require(type(descriptor.get('existing')) is bool, 'candidate lacks original-row classification')
            require(descriptor['existing'] == (check['lineage']['kind'] == 'frozen_family_candidate'),
                    'candidate original-row classification contradicts its lineage')
            require(specs[case]['disposition'] != 'protected' or descriptor['existing'],
                    'new protected candidate is forbidden')
            descriptor.update(model_trace_sha256=identity, family_directory=inputs.name(directory),
                              check_byte_offset=check_offset, check_byte_length=len(raw_check))
            candidates.append(descriptor)
            counts[case] += 1
            originals[case] += int(descriptor['existing'])
            offset += descriptor['byte_length']
        require(not checks.read(1), 'row checks outnumber candidate descriptors')
    require(dict(counts) == manifest['candidate_counts'] and set(counts) == set(specs)
            and all(originals[case] == specs[case]['baseline']['training_rows'] for case in specs),
            'family original coverage or actual candidate counts differ')
    require(offset == manifest['files']['rows.jsonl']['bytes'], 'candidate byte ranges do not cover their artifact')
    pairs = [json.loads(line) for line in (directory / 'pairs.jsonl').read_bytes().splitlines()]
    require(len(pairs) == manifest['pair_count'], 'family pair count differs')
    diagnostics = json.loads((directory / 'pair_diagnostics.json').read_bytes())
    return candidates, pairs, diagnostics, {'family': family, 'build_id': manifest['build_id'], 'manifest': pin}


def _read_candidate(inputs, descriptor, handles):
    directory = descriptor['family_directory']
    if directory not in handles:
        handles[directory] = (inputs.path(Path(directory) / 'rows.jsonl').open('rb'),
                              inputs.path(Path(directory) / 'row_checks.jsonl').open('rb'))
    rows, checks = handles[directory]
    rows.seek(descriptor['byte_offset'])
    raw = rows.read(descriptor['byte_length'])
    checks.seek(descriptor['check_byte_offset'])
    check = json.loads(checks.read(descriptor['check_byte_length']))
    require(hashlib.sha256(raw).hexdigest() == check['output_raw_sha256']
            and check['row_id'] == descriptor['row_id']
            and check['model_trace_sha256'] == descriptor['model_trace_sha256'], 'selected candidate bytes or identity differ')
    return raw, check


def validate_actual_pairs(inputs, pairs, by_id, bundle):
    from runtime.world_model.s2_contrastive_v2 import validate_pair
    handles = {}
    try:
        for receipt in pairs:
            require(receipt['pair_id'] == fingerprint({key: value for key, value in receipt.items() if key != 'pair_id'}),
                    'contrastive pair receipt identity differs')
            require(receipt.get('native_constructor_reexecuted') is True
                    and receipt.get('anchor_source_replayed') is True, 'pair lacks both source-execution checks')
            require(len(receipt['row_ids']) == 2 and all(key in by_id for key in receipt['row_ids']),
                    'pair endpoint is absent from qualified candidates')
            left, right = (by_id[key] for key in receipt['row_ids'])
            require([left['model_trace_sha256'], right['model_trace_sha256']] == receipt['model_trace_sha256'],
                    'pair endpoints have different model-visible identities')
            require(left['disposition'] != 'protected' or left['existing'],
                    'protected pair anchor must be an existing immutable training candidate')
            actual = validate_pair(json.loads(_read_candidate(inputs, left, handles)[0]),
                                   json.loads(_read_candidate(inputs, right, handles)[0]), receipt, bundle)
            require(all(receipt.get(key) == value for key, value in actual.items() if key != 'pair_id'),
                    'actual pair no longer satisfies its recorded contrast')
    finally:
        for streams in handles.values():
            for stream in streams:
                stream.close()


class SentenceRepetition:
    """Aggregate masked current-turn reasoning; store hashes rather than prose."""

    def __init__(self):
        self.counts, self.total = Counter(), 0

    def add(self, row):
        # Historical assistant text can occur before the current user. Both
        # call and final assistant turns carry thinking beside their payload.
        last_user = max((index for index, message in enumerate(row['messages'])
                         if message['role'] == 'user'), default=-1)
        require(last_user >= 0, 'repetition diagnostic requires a current user request')
        for message in row['messages'][last_user + 1:]:
            if message['role'] != 'assistant':
                continue
            text = message.get('thinking', '')
            if not isinstance(text, str):
                continue
            text = re.sub(r'\b(?:ENSG\d+|ev_[A-Za-z0-9_-]+|[a-f0-9]{16,})\b', '<ID>', text)
            text = re.sub(r'(?<![A-Za-z])[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?', '<N>', text)
            for sentence in re.split(r'(?<=[.!?])\s+|\n+', text):
                sentence = ' '.join(sentence.split())
                if sentence:
                    self.counts[hashlib.sha256(sentence.encode()).hexdigest()] += 1
                    self.total += 1

    def report(self):
        repeated = sum(count for count in self.counts.values() if count > 1)
        return {'schema_version': 'mentor-rl-s2-masked-sentence-repetition-v2',
                'scope': 'selected_S2_current_turn_reasoning', 'sentences': self.total,
                'distinct_masked_sentences': len(self.counts), 'repeated_sentence_occurrences': repeated,
                'repeated_occurrence_share': repeated / self.total if self.total else 0,
                'duplicate_occurrences_beyond_first': self.total - len(self.counts),
                'mask': 'ENSG/evidence/long_hex_identifiers_and_numbers',
                'top_masked_sentence_hashes': [{'sha256': key, 'occurrences': count}
                                               for key, count in sorted(self.counts.items(), key=lambda item: (-item[1], item[0]))[:100]]}


def assemble(*, candidate_root=CANDIDATES, output=OUTPUT, family_candidates=None):
    from runtime.world_model.s2_contrastive_v2 import applicability_report
    inputs, policy, baseline, bundle = bootstrap()
    candidate_root, output = inputs.path(candidate_root), inputs.path(output)
    family_candidates = {} if family_candidates is None else dict(family_candidates)
    require(set(family_candidates) <= {f'S2.{number}' for number in range(1, 14)},
            'candidate override names an unknown family')
    inputs.read({'path': str(Path(__file__))})
    for name in ('s2_allocation_v2.py', 's2_contrastive_v2.py', 's2_release_assembly_v2.py'):
        inputs.read({'path': str(ROOT / 'runtime/world_model' / name)})
    candidates, pairs, applicability, family_pins = [], [], [], []
    for number in range(1, 14):
        family = f'S2.{number}'
        directory = inputs.path(family_candidates.get(family, candidate_root / f's2_{number}'))
        rows, family_pairs, diagnostics, pin = load_family(inputs, directory, baseline, bundle)
        require(all(row['family'] == family for row in rows), 'candidate override belongs to another family')
        candidates.extend(rows)
        pairs.extend(family_pairs)
        family_pins.append(pin)
        applicability.extend(applicability_report(bundle, f'S2.{number}', diagnostics))
        progress(f'S2.{number}: authenticated {len(rows)} candidates and {len(family_pairs)} pairs')
    by_id = {row['row_id']: row for row in candidates}
    require(len(by_id) == len(candidates), 'candidate IDs collide across families')
    require(len({row['model_trace_sha256'] for row in candidates}) == len(candidates),
            'candidate model-visible identities collide across families')
    validate_actual_pairs(inputs, pairs, by_id, bundle)
    coverage = pair_coverage(bundle, pairs, applicability,
                             policy['contrastive']['minimum_pairs_per_family_per_applicable_dimension'],
                             deferrals=policy['contrastive'].get('deferred_cells', ()))
    baseline_rows = [row for row in candidates if row['existing']]
    original_ids = {row['row_id'] for row in baseline_rows}
    required_ids = original_ids | {key for pair in pairs for key in pair['row_ids']}
    required_by_case = Counter(by_id[key]['case_id'] for key in required_ids)
    available = Counter(row['case_id'] for row in candidates)
    progress('Allocating sixteen-row quota units within candidate and distinct replay capacities')
    allocation = allocate_quotas(bundle, available_by_case=dict(available), required_by_case=dict(required_by_case),
                                 replay_capacities=baseline['replay_capacity_rows'], baseline_candidates=baseline_rows)
    pair_links = [{'pair_id': pair['pair_id'], 'left_row_id': pair['row_ids'][0], 'right_row_id': pair['row_ids'][1]} for pair in pairs]
    selection = select_balanced(candidates, allocation['quotas'], existing_row_ids=original_ids, pair_links=pair_links)
    sidecars = {'quotas.json': allocation, 'contrastive_coverage.json': coverage,
                'contrastive_pairs.jsonl': b''.join(encoded(pair) for pair in sorted(pairs, key=lambda pair: pair['pair_id'])),
                'branch_distributions.json': selection['branch_distributions'],
                'family_candidates.json': {'schema_version': 'mentor-rl-s2-family-candidate-inputs-v2', 'families': family_pins},
                'selection.json': {key: value for key, value in selection.items() if key not in ('selected', 'selected_row_ids', 'branch_distributions')},
                'selected_candidates.jsonl': b''.join(encoded(row) for row in selection['selected']),
                'sentence_repetition.json': {}}

    def selected_rows():
        handles, repetitions = {}, SentenceRepetition()
        try:
            for descriptor in selection['selected']:
                raw, check = _read_candidate(inputs, descriptor, handles)
                repetitions.add(json.loads(raw))
                yield raw, check
            sidecars['sentence_repetition.json'].update(repetitions.report())
        finally:
            for streams in handles.values():
                for stream in streams:
                    stream.close()

    pins = sorted([{'path': inputs.name(path), 'sha256': digest} for path, digest in inputs.verified.items()], key=lambda pin: pin['path'])
    inputs.assert_unchanged()
    manifest = assemble_release(ROOT, selected_rows=selected_rows(), quotas=allocation['quotas'],
                                output_dir=output, policy_path=POLICY, sidecars=sidecars, input_pins=pins,
                                progress=progress)
    inputs.assert_unchanged()
    return manifest


def verify(output=OUTPUT):
    """Recheck the release plus contrast coverage and actual selected endpoints."""
    result = verify_release(ROOT, output)
    inputs, policy, _, bundle = bootstrap()
    output = inputs.path(output)
    manifest, _ = inputs.json({'path': str(output / 'manifest.json')})
    for name in ('contrastive_pairs.jsonl', 'contrastive_coverage.json', 'selected_candidates.jsonl'):
        inputs.verify({'path': str(output / name), 'sha256': manifest['sidecars'][name]['sha256']})
    pairs = [json.loads(line) for line in (output / 'contrastive_pairs.jsonl').read_bytes().splitlines()]
    coverage = json.loads((output / 'contrastive_coverage.json').read_bytes())
    require(pair_coverage(bundle, pairs, coverage['cells'],
                          policy['contrastive']['minimum_pairs_per_family_per_applicable_dimension'],
                          deferrals=policy['contrastive'].get('deferred_cells', ())) == coverage,
            'published pair coverage does not match actual pair receipts')
    wanted = {key for pair in pairs for key in pair['row_ids']}
    by_id = {}
    with (output / 'selected_candidates.jsonl').open() as stream:
        for line in stream:
            descriptor = json.loads(line)
            if descriptor['row_id'] in wanted:
                require(descriptor['row_id'] not in by_id, 'selected pair endpoint is duplicated')
                by_id[descriptor['row_id']] = descriptor
    require(set(by_id) == wanted, 'a published pair endpoint is absent from selection')
    actual = {}
    with (output / 'row_checks.jsonl').open() as stream:
        for line in stream:
            check = json.loads(line)
            if check['row_id'] in wanted:
                actual[check['row_id']] = check
    require(set(actual) == wanted, 'a published pair endpoint is absent from the corpus')
    handles = {}
    try:
        for key, descriptor in by_id.items():
            _, source_check = _read_candidate(inputs, descriptor, handles)
            require(actual[key]['output_raw_sha256'] == source_check['output_raw_sha256']
                    and actual[key]['model_trace_sha256'] == source_check['model_trace_sha256'],
                    'published pair endpoint differs from its checked source candidate')
    finally:
        for streams in handles.values():
            for stream in streams:
                stream.close()
    validate_actual_pairs(inputs, pairs, by_id, bundle)
    inputs.assert_unchanged()
    return result | {'contrastive_pairs': len(pairs), 'contrastive_coverage_valid': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate-root', type=Path, default=CANDIDATES)
    parser.add_argument('--family-candidate', action='append', default=[], metavar='FAMILY=DIRECTORY',
                        help='use a separately versioned completed candidate for one family')
    parser.add_argument('--output', type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help='rebuild from pinned candidates and require identical immutable output')
    mode.add_argument('--verify', action='store_true', help='verify published hashes, actual contrastive endpoints, and coverage')
    args = parser.parse_args()
    family_candidates = {}
    for value in args.family_candidate:
        family, separator, directory = value.partition('=')
        require(separator and directory and family not in family_candidates, 'invalid or duplicate family candidate override')
        family_candidates[family] = Path(directory)
    if args.verify:
        report = verify(args.output)
    else:
        require(not args.check or args.output.exists(), '--check requires an existing immutable release')
        report = assemble(candidate_root=args.candidate_root, output=args.output, family_candidates=family_candidates)
        report = {key: report[key] for key in ('build_id', 'budget', 'max_tokens', 'data_ready', 'training_ready')}
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
