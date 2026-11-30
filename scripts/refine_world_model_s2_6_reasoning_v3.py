#!/usr/bin/env python3
"""Refine one S2.6 phrase without changing the published v3 candidate or builder."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model import s2_6_reasoning_v3 as reasoning
from scripts.build_world_model_s2_reasoning_v3 import (
    Inputs, artifact, publish, load_case_specs, load_tokenizer, encoded, fingerprint,
    wire, without_thinking, require, select_inventory, read_training_row, measure_row,
    distribution, flatten_row, model_trace_sha256, _preview,
)

BASE = ROOT / 'data/world_model_v4/diagnostics/s2_v3_s2_6_reasoning'
OUTPUT = BASE.with_name(BASE.name + '_refined')
BASE_MANIFEST_SHA256 = '2b0d3255e9f950daa4f28b43a982f0cd60c770469427478a110252db5df26c0e'
OLD = 'Membership is already established for '
NEW = 'Membership classification is already known for '


def refine_row(row):
    revised = deepcopy(row)
    replacements = 0
    for message in revised['messages'][3:]:
        if message['role'] == 'assistant':
            replacements += message['thinking'].count(OLD)
            message['thinking'] = message['thinking'].replace(OLD, NEW)
    return revised, replacements


def _rewrite(item):
    record, old, receipt = item
    revised, replacements = refine_row(old)
    # This validates the corrected row's native trajectory and every visible prefix,
    # and independently reproduces the exact pinned original prose and plan.
    reproduced, plan = reasoning.adapt_row(revised, _context, _bundle, _cache)
    require(wire(reproduced) == wire(old), 'base candidate no longer reproduces')
    require(plan['plan_id'] == receipt['plan_id'], 'execution plan changed')
    entry = {'plan': plan, 'reasoning': [m['thinking'] for m in old['messages'] if m['role'] == 'assistant']}
    require(encoded(entry) == encoded(_plans[plan['plan_id']]), 'pinned plan or prose changed')
    return record, revised, receipt, replacements, measure_row(revised, _tokenizer)


def build(*, check=False, workers=4):
    global _context, _bundle, _cache, _tokenizer, _plans
    require(workers > 0 and (not check or OUTPUT.is_dir()), 'invalid workers or missing refinement to check')
    inputs = Inputs(ROOT)
    base, base_pin = inputs.json({'path': str(BASE / 'manifest.json'), 'sha256': BASE_MANIFEST_SHA256})
    require(base['build_id'] == fingerprint({k: v for k, v in base.items() if k != 'build_id'}), 'base build ID changed')
    pins = [{'path': str((BASE / name).relative_to(ROOT)), 'sha256': item['sha256']}
            for name, item in base['files'].items()]
    for pin in pins + base['source_input_pins']:
        inputs.verify(pin)
    for name, sha in base['code_sha256'].items():
        inputs.verify({'path': name, 'sha256': sha})
    code_pin = {'path': str(Path(__file__).relative_to(ROOT)), 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    inputs.verify(code_pin)
    _bundle = load_case_specs()
    baseline, _ = inputs.json(_bundle['baseline'])
    require(base['baseline_id'] == baseline['baseline_id'] == _bundle['baseline_id'], 'baseline changed')
    selected = select_inventory(inputs, baseline, 'S2.6')
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    inputs.verify({'path': str(train), 'sha256': base['source_train_sha256']})
    _context = reasoning.prepare_context(baseline, _bundle)
    source_inputs = _context['_rollout_inputs']
    require(encoded(base['source_input_pins']) == encoded([
        {'path': source_inputs.name(p), 'sha256': sha} for p, sha in sorted(source_inputs.verified.items())]),
        'native source pins changed')
    _tokenizer, _cache = load_tokenizer(base['tokenizer']), {}
    with (BASE / 'plans.jsonl').open() as stream:
        _plans = {entry['plan']['plan_id']: entry for line in stream if (entry := json.loads(line))}
    require(len(_plans) == base['execution_plans'], 'base plan count differs')
    previews, counts, changed_rows, changed_turns = {}, Counter(), Counter(), Counter()
    output_hashes, source_hashes, measures = defaultdict(list), defaultdict(list), defaultdict(lambda: defaultdict(list))
    nonthinking, source_sequence, identities, seen_plans = hashlib.sha256(), hashlib.sha256(), set(), set()
    first_source = {}
    with train.open('rb') as stream:
        for record in selected:
            if record['case_id'] not in first_source:
                first_source[record['case_id']] = read_training_row(stream, record, 'S2.6')

    def source_rows():
        with (BASE / 'rows.jsonl').open('rb') as rows, (BASE / 'row_checks.jsonl').open() as receipts:
            for record, raw, check_line in zip(selected, rows, receipts, strict=True):
                old, receipt = json.loads(raw), json.loads(check_line)
                require(old['row_id'] == receipt['row_id'] == record['row_id']
                        and old['metadata']['catalog_case_id'] == receipt['case_id'] == record['case_id']
                        and receipt['source_raw_sha256'] == record['raw_row_sha256']
                        and receipt['original_disposition'] == record['disposition']
                        and receipt['output_raw_sha256'] == hashlib.sha256(raw).hexdigest(), 'base row receipt differs')
                before = wire(without_thinking(old))
                require(hashlib.sha256(before).hexdigest() == receipt['nonthinking_sha256'], 'base preservation receipt differs')
                yield record, old, receipt

    with tempfile.TemporaryDirectory(prefix='.s2-6-v3-refined-', dir=OUTPUT.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool, \
                (staging / 'rows.jsonl').open('wb') as rows, (staging / 'row_checks.jsonl').open('wb') as checks:
            for number, (record, revised, receipt, replacements, result) in enumerate(pool.map(_rewrite, source_rows(), chunksize=32), 1):
                case = record['case_id']
                require(result['final_json_valid'] and not result['violations'], f'{case}: {result}')
                raw = wire(revised)
                flatten_row(json.loads(raw), expected_split='train', contract_routes=baseline['contract_routes'])
                unchanged = wire(without_thinking(revised))
                require(hashlib.sha256(unchanged).hexdigest() == receipt['nonthinking_sha256'], 'non-reasoning fields changed')
                nonthinking.update(unchanged)
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                seen_plans.add(receipt['plan_id'])
                counts[case] += 1
                changed_rows[case] += bool(replacements)
                changed_turns[case] += replacements
                source_hash = bytes.fromhex(record['raw_row_sha256'])
                source_hashes[case].append(source_hash)
                source_sequence.update(source_hash)
                sha = hashlib.sha256(raw).hexdigest()
                output_hashes[case].append(bytes.fromhex(sha))
                measures[case]['training_tokens'].append(result['training_tokens'])
                measures[case]['reasoning_characters_after'].append(sum(len(m.get('thinking', '')) for m in revised['messages'][3:]))
                for turn in result['turns']:
                    field, value = ('call_action_tokens', turn['action_tokens']) if turn['kind'] == 'call' else ('final_completion_tokens', turn['completion_tokens'])
                    measures[case][field].append(value)
                rows.write(raw)
                checks.write(encoded({**receipt, 'output_raw_sha256': sha, 'budget': result,
                                      'native_source_and_predicate_checked': True, 'independent_prefix_and_value_checked': True}))
                previews.setdefault(case, (first_source[case], revised))
                if number % 512 == 0:
                    print(f'Validated {number}/{len(selected)} S2.6 refined rows.', flush=True)
        require(set(counts) == set(reasoning.CASE_IDS) and set(counts.values()) == {512}, 'family coverage changed')
        require(seen_plans == set(_plans) and sum(changed_rows.values()) > 0, 'plan coverage or correction is empty')
        require(source_sequence.hexdigest() == base['source_row_hash_sequence_sha256']
                and nonthinking.hexdigest() == base['nonthinking_before_sha256'] == base['nonthinking_after_sha256'], 'v1 preservation hashes differ')
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in reasoning.CASE_IDS], 'S2.6 v3 refined'))
        with (staging / 'plans.jsonl').open('wb') as stream:
            for plan_id in sorted(_plans):
                entry = _plans[plan_id]
                stream.write(encoded({**entry, 'reasoning': [text.replace(OLD, NEW) for text in entry['reasoning']]}))
        manifest = deepcopy(base)
        manifest.pop('build_id')
        manifest.update(all_final_json_valid=True, all_gold_budgets_pass=True,
                        native_source_and_predicate_checks_pass=True, independent_prefix_and_value_checks_pass=True)
        manifest['code_sha256'][code_pin['path']] = code_pin['sha256']
        manifest['source_input_pins'] += [base_pin, *pins]
        manifest['refinement'] = {'source': {**base_pin, 'build_id': base['build_id']},
                                  'replace': {'before': OLD, 'after': NEW},
                                  'changed_rows_by_case': dict(changed_rows), 'changed_turns_by_case': dict(changed_turns)}
        for case, stats in manifest['cases'].items():
            require(stats['source_row_hashes_sha256'] == hashlib.sha256(b''.join(source_hashes[case])).hexdigest(), 'case source rows changed')
            stats['output_row_hashes_sha256'] = hashlib.sha256(b''.join(output_hashes[case])).hexdigest()
            stats.update({field: distribution(values) for field, values in measures[case].items()})
        manifest['files'] = {p.name: artifact(p) for p in sorted(staging.iterdir())}
        inputs.assert_unchanged()
        source_inputs.assert_unchanged()
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, OUTPUT)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='rebuild and require identical published refinement')
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    result = build(check=args.check, workers=args.workers)
    print(json.dumps({'build_id': result['build_id'], 'rows': result['rows'], 'check': args.check}))
