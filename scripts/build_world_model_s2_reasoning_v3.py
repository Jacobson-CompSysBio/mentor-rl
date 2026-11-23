#!/usr/bin/env python3
"""Build/check one complete S2 v3 family candidate from frozen v1 rows."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_case_specs_v2 import load_case_specs, encoded, fingerprint
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_production_adapter import flatten_row
from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row, distribution, LIMITS
from scripts.build_world_model_s2_family_rollout import _preview
from scripts.build_world_model_s2_8_trace_pilot import wire
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

BASELINE = ROOT / 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
def require(condition, message):
    if not condition:
        raise ValueError(message)


def select_inventory(inputs, baseline, family):
    cases = {c['case_id']: c for c in baseline['cases'] if c['family'] == family}
    require(cases, 'unknown retained family')
    path = BASELINE.parent / 'train_inventory.jsonl'
    inputs.verify({'path': str(path), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    with path.open() as source:
        selected = [r for line in source if (r := json.loads(line))['case_id'] in cases]
    by_case = defaultdict(list)
    require(len({r['row_id'] for r in selected}) == len(selected), 'duplicate inventory row')
    require(all(a['byte_offset'] + a['byte_length'] <= b['byte_offset']
                for a, b in zip(selected, selected[1:])), 'inventory ranges overlap or are unordered')
    for r in selected:
        require(r['split'] == 'train' and r['stage'] == 'S2'
                and r['disposition'] == cases[r['case_id']]['disposition'], 'inventory identity changed')
        by_case[r['case_id']].append(r)
    require(set(by_case) == set(cases), 'missing retained type')
    for case, rows in by_case.items():
        require(len(rows) == cases[case]['training_rows'] == 512, 'per-type quota changed')
        require(len({r['split_unit'] for r in rows}) == cases[case]['source_groups'], 'source groups changed')
        digest = hashlib.sha256(b''.join(bytes.fromhex(r['raw_row_sha256']) for r in rows)).hexdigest()
        require(digest == cases[case]['raw_rows_sha256'], 'selected source rows changed')
    return selected


def read_training_row(stream, record, family):
    stream.seek(record['byte_offset'])
    raw = stream.read(record['byte_length'])
    require(raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest() == record['raw_row_sha256'], 'source row hash changed')
    row = json.loads(raw)
    meta = row['metadata']
    require(row['row_id'] == record['row_id'] and meta['catalog_case_id'] == record['case_id']
            and meta['question_family'] == family and meta['split'] == 'train'
            and meta['split_unit'] == record['split_unit'] and 'source_stage' not in meta,
            'source identity, family or split changed')
    require(model_trace_sha256(row) == record['model_trace_sha256'], 'source model trace changed')
    return row


def without_thinking(row):
    result = deepcopy(row)
    for message in result['messages'][3:]:
        if message['role'] == 'assistant':
            message.pop('thinking', None)
    return result


def _rewrite(item):
    record, old = item
    revised, plan = reasoning.adapt_row(old, _context, _bundle, _cache)
    return record, old, revised, plan, measure_row(revised, _tokenizer)


def build(family, *, check=False, workers=2):
    global _context, _bundle, _cache, _tokenizer, reasoning
    require(family in {f'S2.{n}' for n in range(1, 14)}, 'invalid family')
    number = family.split('.')[1]
    reasoning = importlib.import_module(f'runtime.world_model.s2_{number}_reasoning_v3')
    OUTPUT = ROOT / ('data/world_model_v4/diagnostics/s2_v3_' + family.lower().replace('.', '_') + '_reasoning')
    require(workers > 0, 'worker count must be positive')
    if check and not OUTPUT.is_dir():
        raise ValueError('no published candidate to check')
    inputs = Inputs(ROOT)
    bundle = load_case_specs()
    baseline, _ = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline identity changed')
    selected = select_inventory(inputs, baseline, family)
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    inputs.verify({'path': str(train), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    context = reasoning.prepare_context(baseline, bundle)
    source_inputs = context.get('_rollout_inputs', context.get('_pilot_inputs'))
    require(isinstance(source_inputs, Inputs), 'source context lacks verified input pins')
    tokenizer = load_tokenizer(baseline['tokenizer'])
    # Fork the read-only loaded source view; each CPU worker has its own plan cache.
    _context, _bundle, _cache, _tokenizer = context, bundle, {}, tokenizer
    cache, previews, identities = {}, {}, set()
    counts, source_hashes, output_hashes = Counter(), defaultdict(list), defaultdict(list)
    measures = defaultdict(lambda: defaultdict(list))
    all_final_valid = True
    source_bytes = hashlib.sha256()
    nonthinking_before, nonthinking_after = hashlib.sha256(), hashlib.sha256()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    def source_rows():
        with train.open('rb') as source:
            for record in selected:
                yield record, read_training_row(source, record, family)

    with tempfile.TemporaryDirectory(prefix='.' + family.lower().replace('.', '-') + '-v3-', dir=OUTPUT.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool, \
                (staging / 'rows.jsonl').open('wb') as output, (staging / 'row_checks.jsonl').open('wb') as checks:
            for number, (record, old, revised, plan, result) in enumerate(pool.map(_rewrite, source_rows(), chunksize=32), 1):
                cache.setdefault(plan['plan_id'], (plan, [m['thinking'] for m in revised['messages'] if m['role'] == 'assistant']))
                before, after = wire(without_thinking(old)), wire(without_thinking(revised))
                require(before == after, 'non-reasoning fields changed')
                nonthinking_before.update(before)
                nonthinking_after.update(after)
                require(not result['violations'], f"{record['case_id']} {record['row_id']}: {result['violations']}")
                all_final_valid &= result['final_json_valid']
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                case = record['case_id']
                counts[case] += 1
                source_hashes[case].append(bytes.fromhex(record['raw_row_sha256']))
                source_bytes.update(bytes.fromhex(record['raw_row_sha256']))
                raw = wire(revised)
                flatten_row(json.loads(raw), expected_split='train', contract_routes=baseline['contract_routes'])
                output_hash = hashlib.sha256(raw).hexdigest()
                output_hashes[case].append(bytes.fromhex(output_hash))
                measures[case]['training_tokens'].append(result['training_tokens'])
                measures[case]['reasoning_characters_before'].append(sum(len(m.get('thinking', '')) for m in old['messages'][3:]))
                measures[case]['reasoning_characters_after'].append(sum(len(m.get('thinking', '')) for m in revised['messages'][3:]))
                for turn in result['turns']:
                    field = 'call_action_tokens' if turn['kind'] == 'call' else 'final_completion_tokens'
                    measures[case][field].append(turn['action_tokens'] if turn['kind'] == 'call' else turn['completion_tokens'])
                output.write(raw)
                checks.write(encoded({'row_id': record['row_id'], 'case_id': case,
                    'original_disposition': record['disposition'], 'source_raw_sha256': record['raw_row_sha256'],
                    'output_raw_sha256': output_hash, 'nonthinking_sha256': hashlib.sha256(before).hexdigest(),
                    'plan_id': plan['plan_id'], 'native_source_and_predicate_checked': True,
                    'independent_prefix_and_value_checked': True, 'budget': result}))
                previews.setdefault(case, (old, revised))
                if number % 512 == 0:
                    print(f'Validated {number}/{len(selected)} {family} rows.', flush=True)
        require(set(counts) == set(reasoning.CASE_IDS) and set(counts.values()) == {512}, 'family coverage changed')
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in reasoning.CASE_IDS], family + ' v3'))
        with (staging / 'plans.jsonl').open('wb') as output:
            for plan, texts in sorted(cache.values(), key=lambda entry: entry[0]['plan_id']):
                output.write(encoded({'plan': plan, 'reasoning': texts}))
        inputs.assert_unchanged()
        source_inputs.assert_unchanged()
        cases = {c['case_id']: c for c in baseline['cases'] if c['family'] == family}
        code_paths = [Path(__file__), Path(reasoning.__file__),
                      ROOT / 'scripts/audit_world_model_s2_gold_budgets_v3.py']
        manifest = {'schema_version': 'mentor-rl-s2-family-reasoning-v3', 'family': family,
            'baseline_id': baseline['baseline_id'], 'source_corpus': str(train.parent.relative_to(ROOT)),
            'source_train_sha256': baseline['corpus_files']['train.jsonl']['sha256'],
            'tokenizer': baseline['tokenizer'], 'limits': LIMITS, 'rows': len(selected),
            'types_changed': list(reasoning.CASE_IDS), 'originally_protected_types_changed': [c for c in reasoning.CASE_IDS if cases[c]['disposition'] == 'protected'],
            'protected_change_authorization': 'User authorized all protected types on 2026-11-19.',
            'screen_skipped': 'User requested direct reasoning rebuild before overnight training on 2026-11-19.',
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
            'source_input_pins': [{'path': source_inputs.name(p), 'sha256': sha}
                                  for p, sha in sorted(source_inputs.verified.items())],
            'source_row_hash_sequence_sha256': source_bytes.hexdigest(),
            'nonthinking_before_sha256': nonthinking_before.hexdigest(), 'nonthinking_after_sha256': nonthinking_after.hexdigest(),
            'all_final_json_valid': all_final_valid, 'all_gold_budgets_pass': True,
            'native_source_and_predicate_checks_pass': True, 'independent_prefix_and_value_checks_pass': True,
            'execution_plans': len(cache), 'truncation_applied': False,
            'global_changes': {'quotas': False, 'pairs': False, 'system_prompt': False, 'replay': False},
            'full_corpus_assembled': False, 'held_out_bodies_read': False, 'jobs_submitted': False,
            'cases': {c: {'rows_before': cases[c]['training_rows'], 'rows_after': counts[c],
                         'source_row_hashes_sha256': hashlib.sha256(b''.join(source_hashes[c])).hexdigest(),
                         'output_row_hashes_sha256': hashlib.sha256(b''.join(output_hashes[c])).hexdigest(),
                         **{field: distribution(values) for field, values in measures[c].items()}}
                      for c in reasoning.CASE_IDS},
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, OUTPUT)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=[f'S2.{n}' for n in range(1, 14) if n != 4])
    parser.add_argument('--check', action='store_true', help='rebuild and require identical existing artifacts')
    parser.add_argument('--workers', type=int, default=2, help='CPU workers; output order stays fixed')
    args = parser.parse_args()
    report = build(args.family, check=args.check, workers=args.workers)
    print(json.dumps({'build_id': report['build_id'], 'rows': report['rows'], 'family': args.family, 'check': args.check}))
