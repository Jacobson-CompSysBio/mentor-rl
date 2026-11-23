#!/usr/bin/env python3
"""Freeze S2 v1 training identities and the accepted v2 release policy.

Only train.jsonl is parsed. Validation/test files and pinned dependencies are
hashed as opaque bytes. No evaluator, model, tokenizer backend, or job launcher
is loaded. Publication is immutable; reruns must reproduce every receipt byte.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_production_identity import model_trace_sha256


POLICY = ROOT / 'config/world_model_s2_release_v2.json'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline'
SCHEMA = 'mentor-rl-s2-baseline-receipt-v2'


class BaselineError(ValueError):
    """A baseline input or an existing immutable receipt differs."""


def require(condition, message):
    if not condition:
        raise BaselineError(message)


def encoded(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(',', ':'), allow_nan=False) + '\n').encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def case_order(case_id):
    return tuple(map(int, case_id.split('.')[1:]))


class Inputs:
    """Resolve before opening, reject evaluator aliases, and verify pinned bytes."""

    def __init__(self, root):
        self.root = root.resolve()
        self.verified = {}
        self.signatures = {}

    def path(self, value):
        require(isinstance(value, (str, Path)) and str(value), 'empty input path')
        lexical = (self.root / value).absolute()
        path = lexical.resolve()
        protected = self.root / 'data/world_model_v4/eval'
        require(not lexical.is_relative_to(protected)
                and not path.is_relative_to(protected.resolve()), 'protected evaluator path is forbidden')
        return path

    def name(self, path):
        path = path.resolve()
        return path.relative_to(self.root).as_posix() if path.is_relative_to(self.root) else str(path)

    @staticmethod
    def signature(path):
        stat = path.stat()
        return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

    def check_digest(self, path, actual, expected=None, *, before=None):
        signature = self.signature(path)
        require(before is None or signature == before, f'input changed during freeze: {self.name(path)}')
        require(path not in self.signatures or signature == self.signatures[path],
                f'input changed during freeze: {self.name(path)}')
        previous = self.verified.get(path)
        require(previous is None or previous == actual, f'input changed during freeze: {self.name(path)}')
        if expected is not None:
            require(re.fullmatch(r'[0-9a-f]{64}', str(expected)) is not None, 'invalid SHA-256 pin')
            require(actual == expected, f'pinned input changed: {self.name(path)}')
        self.verified[path] = actual
        self.signatures[path] = signature
        return {'path': self.name(path), 'sha256': actual}

    def assert_unchanged(self):
        for path, signature in self.signatures.items():
            require(self.signature(path) == signature, f'input changed during freeze: {self.name(path)}')

    def verify(self, pin):
        path = self.path(pin['path'])
        expected = pin['sha256']
        if path in self.verified:
            return self.check_digest(path, self.verified[path], expected)
        before = self.signature(path)
        hasher = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                hasher.update(block)
        return self.check_digest(path, hasher.hexdigest(), expected, before=before)

    def read(self, pin):
        path = self.path(pin['path'])
        before = self.signature(path)
        data = path.read_bytes()
        reference = self.check_digest(path, digest(data), pin.get('sha256'), before=before)
        return data, reference

    def json(self, pin):
        data, reference = self.read(pin)
        return json.loads(data), reference


def validate_policy(policy):
    require(policy['schema_version'] == 'mentor-rl-s2-release-policy-v2', 'unsupported release policy')
    limits = policy['training']['rows_per_type']
    require(limits == {'protected': 512, 'editable_min': 512, 'editable_max': 1024,
                       'quota_unit': 16, 'contrastive_rows_included': True}, 'unexpected v2 quota policy')
    require(policy['training']['stage_mix_units'] == {'S2': 16, 'S1': 3, 'S0': 1},
            'v2 requires the 80/15/5 stage mix')
    require(policy['training']['combined_training_runs'] == 1, 'v2 requires one combined training run')
    require(policy['training']['max_length'] == 8192 and policy['training']['truncation_allowed'] is False,
            'v2 requires complete untruncated 8k traces')
    require(policy['mutation_policy']['semantic_changes_authorized'] is False,
            'the release policy cannot silently authorize semantic changes')
    require(policy['rewrites']['model'] == 'gpt-oss-120b-bf16'
            and policy['rewrites']['execution'] == 'local'
            and policy['rewrites']['accepted_cache_required'] is True, 'unexpected rewrite policy')
    require(policy['revision_threshold'] == {'numerator': 95, 'denominator': 100},
            'the revision bar must remain 95%')
    require(policy['submission_authorized'] is False, 'baseline freezing cannot authorize job submission')


def classify_types(data, metrics, manifest, expectations):
    """Derive editability from unrounded counts and cross-check the frozen CSV."""
    cases = {}
    for row in csv.DictReader(io.StringIO(data.decode('utf-8'))):
        case = row['case_id']
        require(re.fullmatch(r'S2\.(?:[1-9]|1[0-3])\.[1-9][0-9]*', case) is not None,
                'invalid case ID in type results')
        require(case not in cases, f'duplicate type result: {case}')
        require(row['family'] == case.rsplit('.', 1)[0], f'family mismatch: {case}')
        correct, total = int(row['correct']), int(row['rows'])
        require(total > 0 and 0 <= correct <= total, f'invalid type counts: {case}')
        counts = metrics['cases'][case]
        require((correct, total) == (counts['structured_accuracy_count'], counts['row_count']),
                f'aggregate type counts differ: {case}')
        failing = correct * 100 < total * 95
        require(row['failing'] == str(failing).lower(), f'revision flag differs: {case}')
        require(row['below_proposed_gate'] == str(correct * 100 < total * 93).lower(),
                f'proposed-gate flag differs: {case}')
        cases[case] = {'case_id': case, 'family': row['family'], 'correct': correct,
                       'evaluation_rows': total, 'disposition': 'editable' if failing else 'protected'}
    retained = {entry['case_id']: entry for entry in manifest['case_entries']}
    require(len(retained) == len(manifest['case_entries']), 'duplicate manifest case')
    require(set(cases) == set(retained) == set(metrics['cases']), 'retained case sets differ')
    require(len(cases) == expectations['retained_types'], 'retained type count differs')
    dispositions = Counter(case['disposition'] for case in cases.values())
    require(dict(dispositions) == expectations['types_by_disposition'], 'editable/protected type counts differ')
    require(sorted(manifest['excluded_case_ids'], key=case_order)
            == sorted(expectations['excluded_case_ids'], key=case_order), 'excluded case IDs differ')
    require(not set(cases).intersection(manifest['excluded_case_ids']), 'excluded type has a result')
    for case, entry in retained.items():
        require(cases[case]['evaluation_rows'] == entry['counts']['test'], f'test quota differs: {case}')
    return cases


def stream_training(path, expected, inputs, cases, manifest, staging, progress):
    """Inventory raw byte ranges and the established production model identity."""
    path = inputs.path(path)
    before = inputs.signature(path)
    seen_ids, seen_models = set(), set()
    replay_sources = {'S0': set(), 'S1': set()}
    counts, by_case, by_replay_type = Counter(), Counter(), {'S0': Counter(), 'S1': Counter()}
    case_groups = defaultdict(set)
    case_hashes = {case: hashlib.sha256() for case in cases}
    file_hash, offset, row_count = hashlib.sha256(), 0, 0
    filenames = ('train_inventory.jsonl', 'protected_inventory.jsonl', 'replay_inventory.jsonl')
    with path.open('rb') as source, (staging / filenames[0]).open('wb') as all_rows, \
            (staging / filenames[1]).open('wb') as protected, \
            (staging / filenames[2]).open('wb') as replay:
        for number, line in enumerate(source, 1):
            file_hash.update(line)
            row = json.loads(line)
            meta, row_id = row['metadata'], row['row_id']
            require(isinstance(row_id, str) and row_id and row_id not in seen_ids,
                    f'missing or duplicate training row ID at line {number}')
            seen_ids.add(row_id)
            require(isinstance(meta.get('split_unit'), str) and meta['split_unit'],
                    f'missing split unit at training line {number}')
            stage = meta.get('source_stage') or 'S2'
            require(stage in ('S2', 'S1', 'S0'), f'unknown source stage at training line {number}')
            require(meta.get('split', 'train') == 'train', f'non-training row at line {number}')
            if stage == 'S2':
                case = meta['catalog_case_id']
                require(case in cases, f'unrecognized training case: {case}')
                require(meta['question_family'] == cases[case]['family'], f'training family differs: {case}')
                disposition = cases[case]['disposition']
                by_case[case] += 1
                case_groups[case].add(meta['split_unit'])
            else:
                disposition, case = 'replay', meta['source_trace']
                source_id = meta['source_record_id']
                require(isinstance(source_id, str) and source_id and source_id not in replay_sources[stage],
                        f'duplicate or missing {stage} replay source')
                replay_sources[stage].add(source_id)
                require(meta['production_replay']['source_trace'] == case, 'replay trace identity differs')
                by_replay_type[stage][case] += 1
            model_hash = model_trace_sha256(row)
            require(model_hash not in seen_models, f'duplicate model-visible training trace at line {number}')
            seen_models.add(model_hash)
            raw_hash = digest(line)
            item = {'row_id': row_id, 'case_id': case, 'stage': stage, 'disposition': disposition,
                    'split': 'train', 'split_unit': meta['split_unit'], 'line_number': number,
                    'byte_offset': offset, 'byte_length': len(line),
                    'raw_row_sha256': raw_hash, 'model_trace_sha256': model_hash}
            if stage != 'S2':
                item.update(source_record_id=source_id,
                            source_row_sha256=meta['production_replay']['source_row_sha256'])
            payload = encoded(item)
            all_rows.write(payload)
            if disposition == 'protected':
                protected.write(payload)
            elif disposition == 'replay':
                replay.write(payload)
            else:
                require(disposition == 'editable', 'unknown training disposition')
            if stage == 'S2':
                case_hashes[case].update(bytes.fromhex(raw_hash))
            counts[stage] += 1
            counts[disposition + '_rows'] += 1
            offset += len(line)
            row_count = number
            if number % 50000 == 0:
                progress(f'Inventoried {number:,} training rows')
    inputs.check_digest(path, file_hash.hexdigest(), expected['sha256'], before=before)
    require((offset, row_count) == (expected['bytes'], expected['row_count']), 'training size/count differs')
    require({stage: counts[stage] for stage in ('S2', 'S1', 'S0')}
            == {'S2': manifest['budget']['s2']['train'], **manifest['budget']['replay']}, 'stage row counts differ')
    for entry in manifest['case_entries']:
        case = entry['case_id']
        require(by_case[case] == entry['counts']['train'], f'training quota differs: {case}')
        require(len(case_groups[case]) == entry['source_groups']['train'], f'source group count differs: {case}')
    for receipt in manifest['replay']:
        stage = receipt['stage']
        require(dict(by_replay_type[stage]) == receipt['selection']['selected_by_type'],
                f'{stage} replay inventory differs from original selection')
        require(receipt['selection']['available_rows'] >= counts[stage], f'{stage} replay capacity is too small')
    summaries = [{**cases[case], 'training_rows': by_case[case],
                  'source_groups': len(case_groups[case]),
                  'raw_rows_sha256': case_hashes[case].hexdigest()}
                 for case in sorted(cases, key=case_order)]
    return dict(counts), summaries


def opaque_corpus_file(path, expected, inputs):
    """Count newlines and hash bytes without deserializing held-out examples."""
    path = inputs.path(path)
    before = inputs.signature(path)
    hasher, size, count, last = hashlib.sha256(), 0, 0, b''
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
            size += len(block)
            count += block.count(b'\n')
            last = block[-1:]
    require(not size or last == b'\n', 'corpus file lacks its final newline')
    inputs.check_digest(path, hasher.hexdigest(), expected['sha256'], before=before)
    require((size, count) == (expected['bytes'], expected['row_count']), 'held-out size/count differs')


def artifact(path):
    hasher, size, rows = hashlib.sha256(), 0, 0
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
            size += len(block)
            rows += block.count(b'\n')
    return {'sha256': hasher.hexdigest(), 'bytes': size, 'row_count': rows}


def publish(staging, output):
    if output.exists():
        require(output.is_dir() and {p.name for p in output.iterdir()} == {p.name for p in staging.iterdir()},
                'existing baseline receipt files differ; refusing replacement')
        for path in staging.iterdir():
            target = output / path.name
            require(not target.is_symlink() and target.is_file() and artifact(target) == artifact(path),
                    f'existing immutable baseline differs: {path.name}')
    else:
        staging.rename(output)


def freeze_baseline(policy_path=POLICY, output_dir=OUTPUT, *, repo_root=ROOT, progress=lambda message: None):
    inputs = Inputs(Path(repo_root))
    policy, policy_pin = inputs.json({'path': str(policy_path)})
    validate_policy(policy)
    baseline = policy['baseline']
    manifest, manifest_pin = inputs.json(baseline['manifest'])
    config, config_pin = inputs.json(baseline['training_config'])
    recipe, recipe_pin = inputs.json(baseline['recipe'])
    type_data, type_pin = inputs.read(baseline['type_results'])
    metrics, metrics_pin = inputs.json(baseline['aggregate_metrics'])
    corpus = inputs.path(config['corpus']['root'])
    require(inputs.path(baseline['manifest']['path']) == corpus / 'manifest.json', 'training corpus root differs')
    require(config['corpus']['manifest_sha256'] == manifest_pin['sha256'], 'training manifest pin differs')
    require(manifest['production_id'] == recipe['production_id'] == baseline['production_id'], 'baseline production IDs differ')
    require(manifest['budget'] == baseline['expected_budget'], 'baseline budget differs')
    require(manifest['per_case_quotas'] == recipe['per_retained_case'], 'baseline quotas differ')
    for split in ('train', 'validation'):
        require(config['corpus'][split + '_file'] == split + '.jsonl'
                and config['corpus'][split + '_sha256'] == manifest['files'][split + '.jsonl']['sha256']
                and config['corpus'][split + '_rows'] == manifest['files'][split + '.jsonl']['row_count'],
                f'training config {split} pin differs')
    require(config['corpus']['test_panel_id'] == manifest['panel_id'], 'inner panel identity differs')
    cases = classify_types(type_data, metrics, manifest, baseline['expected_types'])
    output = inputs.path(output_dir)
    require(not output.is_relative_to(corpus) and not corpus.is_relative_to(output),
            'baseline output must be separate from the frozen corpus')
    require(all(not path.is_relative_to(output) for path in inputs.verified), 'output overlaps an input')
    progress(f'Verifying {len(manifest["input_pins"]):,} frozen dependency pins')
    for number, pin in enumerate(manifest['input_pins'], 1):
        inputs.verify(pin)
        if number % 250 == 0:
            progress(f'Verified {number:,} dependency pins')
    source_views = []
    for pin in baseline['source_views']:
        view, view_pin = inputs.json(pin)
        native_pins = [{'path': layer['source_path'], 'sha256': layer['source_sha256']}
                       for layer in view['descriptor']['layers']]
        native_pins += view['descriptor'].get('direction_metadata', [])
        progress(f'Verifying native graph sources for {view["descriptor"]["multiplex_id"]}')
        for native in native_pins:
            inputs.verify(native)
        source_views.append({'manifest': view_pin, 'graph_version': view['graph_version'],
                             'native_source_pins': native_pins})
    tokenizer = recipe['tokenizer']
    for name, value in tokenizer['artifacts'].items():
        inputs.verify({'path': str(Path(tokenizer['path']) / name), 'sha256': value})
    scope, scope_pin = inputs.json(manifest['scope'])
    require(scope['retained_cases'] == len(cases), 'scope retained count differs')
    require({entry['case_id'] for entry in scope['exclusions']} == set(manifest['excluded_case_ids']),
            'scope exclusions differ from corpus')
    catalog = manifest['catalog']
    with inputs.path(catalog['path']).open('rb') as stream:
        approved = stream.read(catalog['approved_prefix_bytes'])
    require(len(approved) == catalog['approved_prefix_bytes']
            and digest(approved) == catalog['approved_prefix_sha256'], 'approved catalog prefix changed')
    catalog_pin = inputs.verify({'path': catalog['path'], 'sha256': baseline['catalog_sha256']})
    for split in ('validation', 'test'):
        progress(f'Hashing opaque {split} corpus')
        opaque_corpus_file(corpus / (split + '.jsonl'), manifest['files'][split + '.jsonl'], inputs)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-baseline-', dir=output.parent) as temporary:
        staging = Path(temporary)
        progress('Streaming training row identities')
        counts, case_summaries = stream_training(corpus / 'train.jsonl', manifest['files']['train.jsonl'],
                                                 inputs, cases, manifest, staging, progress)
        files = {path.name: artifact(path) for path in sorted(staging.iterdir())}
        replay_capacity = {r['stage']: r['selection']['available_rows'] for r in manifest['replay']}
        nominal_s2 = sum(policy['training']['rows_per_type']['editable_max' if c['disposition'] == 'editable'
                                                             else 'protected'] for c in cases.values())
        capacity_s2 = min(nominal_s2, (replay_capacity['S1'] // 3) * 16, replay_capacity['S0'] * 16)
        code_pins = [{'path': str(path.relative_to(ROOT)), 'sha256': digest(path.read_bytes())} for path in (
            Path(__file__).resolve(), ROOT / 'runtime/world_model/s2_production_identity.py',
            ROOT / 'runtime/world_model/s2_audit_identity.py')]
        inputs.assert_unchanged()
        receipt = {'schema_version': SCHEMA, 'release_id': policy['release_id'],
                   'policy': policy_pin, 'baseline_manifest': manifest_pin, 'training_config': config_pin,
                   'recipe': recipe_pin, 'type_results': type_pin, 'aggregate_metrics': metrics_pin,
                   'scope': scope_pin, 'catalog': {**catalog, 'full_file': catalog_pin},
                   'corpus_files': manifest['files'], 'contract_routes': manifest['contract_routes'],
                   'excluded_case_ids': sorted(manifest['excluded_case_ids'], key=case_order),
                   'editable_case_ids': sorted((c for c in cases if cases[c]['disposition'] == 'editable'), key=case_order),
                   'protected_case_ids': sorted((c for c in cases if cases[c]['disposition'] == 'protected'), key=case_order),
                   'counts': counts, 'cases': case_summaries, 'files': files,
                   'historical_dependency_pins': manifest['input_pins'], 'source_views': source_views,
                   'tokenizer': tokenizer, 'parent_checkpoint': config['initialization'],
                   'model': config['model'], 'run_settings': config['run_settings'],
                   'replay': manifest['replay'], 'replay_capacity_rows': replay_capacity,
                   'nominal_maximum_s2_rows': nominal_s2, 'replay_limited_maximum_s2_rows': capacity_s2,
                   'replay_limited_maximum_total_rows': capacity_s2 * 5 // 4,
                   'verified_input_pins': [{'path': inputs.name(p), 'sha256': h}
                                           for p, h in sorted(inputs.verified.items(), key=lambda item: inputs.name(item[0]))],
                   'freezer_code_pins': code_pins,
                   'hash_conventions': {'raw_row_sha256': 'exact JSONL bytes including final newline',
                       'model_trace_sha256': 's2_production_identity: messages/tools, masked historical reasoning, canonical evidence IDs',
                       'case_raw_rows_sha256': 'SHA256 of concatenated binary raw-row digests in baseline file order'},
                   'verification': {'corpus_hashes_verified': True, 'training_rows_parsed': counts['S2'] + counts['S1'] + counts['S0'],
                       'held_out_bodies_parsed': False, 'model_or_checkpoint_weights_rehashed': False,
                       'training_ready': False, 'jobs_submitted': False}}
        receipt['baseline_id'] = digest(encoded(receipt))
        (staging / 'manifest.json').write_bytes(encoded(receipt))
        publish(staging, output)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, default=POLICY)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    args = parser.parse_args()
    try:
        receipt = freeze_baseline(args.policy, args.output_dir,
                                  progress=lambda message: print(message, file=sys.stderr, flush=True))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'Baseline freeze failed: {error}\n')
    print(json.dumps({key: receipt[key] for key in ('baseline_id', 'counts', 'replay_capacity_rows',
                          'replay_limited_maximum_total_rows')}, indent=2))


if __name__ == '__main__':
    main()
