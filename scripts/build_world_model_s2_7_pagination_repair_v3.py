#!/usr/bin/env python3
"""Publish the complete S2.7 v3 family with the authorized 64-row repair.

Every row is regenerated and checked against the native source. The other
14,784 rows must also match the frozen reasoning review byte-for-byte.
"""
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

from runtime.world_model import s2_7_pagination_repair_v3 as repair
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS, distribution, measure_row
from scripts.build_world_model_s2_reasoning_v3 import select_inventory, read_training_row, require
from scripts.build_world_model_s2_family_rollout import _preview
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v3_s2_7_reasoning'
reasoning, wire, without_thinking = repair.reasoning, repair.wire, repair.without_thinking


def _rewrite(item):
    record, old, review_raw = item
    if old['row_id'] in repair.authorized_row_ids():
        revised, plan = repair.repair_row(old, _context, _bundle, _repair_cache)
        common = deepcopy(revised)
        common['messages'][-1]['thinking'] = reasoning.render_turn(plan, len(plan['turns']) - 1)
        common_identity = model_trace_sha256(common)
    else:
        revised, plan = reasoning.adapt_row(old, _context, _bundle, _reasoning_cache)
        require(wire(revised) == review_raw, 'a non-repaired review row changed')
        common_identity = None
    return record, old, revised, plan, measure_row(revised, _tokenizer), common_identity


def build(*, check=False, workers=2):
    global _context, _bundle, _repair_cache, _reasoning_cache, _tokenizer
    require(workers > 0 and (not check or OUTPUT.is_dir()), 'invalid workers or missing candidate to check')
    inputs, bundle = Inputs(ROOT), load_case_specs()
    baseline, baseline_pin = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline identity changed')
    selected = select_inventory(inputs, baseline, 'S2.7')
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    inputs.verify({'path': str(train), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    review, review_pin = inputs.json({'path': str(repair.REVIEW / 'manifest.json')})
    require(review['build_id'] == repair.REVIEW_BUILD_ID
            and fingerprint({k: v for k, v in review.items() if k != 'build_id'}) == repair.REVIEW_BUILD_ID,
            'frozen reasoning review identity changed')
    for name, facts in review['files'].items():
        inputs.verify({'path': str(repair.REVIEW / name), 'sha256': facts['sha256']})
    for name, digest in review['code_sha256'].items():
        inputs.verify({'path': name, 'sha256': digest})
    require(review['rows'] == len(selected) == 14848 and review['review_only'] is True
            and review['budget_violation_counts'] == {'tool_count_limit': 64}, 'unexpected frozen review')
    authorized = repair.authorized_row_ids()
    _context, _bundle = reasoning.prepare_context(baseline, bundle), bundle
    _repair_cache, _reasoning_cache = {}, {}
    _tokenizer = load_tokenizer(baseline['tokenizer'])
    counts, source_hashes, output_hashes = Counter(), defaultdict(list), defaultdict(list)
    measures, previews, plans = defaultdict(lambda: defaultdict(list)), {}, {}
    nonthinking_before, nonthinking_after = hashlib.sha256(), hashlib.sha256()
    source_bytes = hashlib.sha256()
    identities, repaired_ids, preserved_identities, common_repaired_identities = set(), set(), set(), set()
    repair_preview = None
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    def source_rows():
        with train.open('rb') as source, (repair.REVIEW / 'rows.jsonl').open('rb') as rows, \
                (repair.REVIEW / 'row_checks.jsonl').open('rb') as checks:
            for record in selected:
                old = read_training_row(source, record, 'S2.7')
                raw, receipt = rows.readline(), json.loads(checks.readline())
                reviewed = json.loads(raw)
                require(record['row_id'] == reviewed['row_id'] == receipt['row_id']
                        and record['case_id'] == receipt['case_id']
                        and record['raw_row_sha256'] == receipt['source_raw_sha256']
                        and hashlib.sha256(raw).hexdigest() == receipt['output_raw_sha256'], 'review row binding changed')
                require(wire(without_thinking(old)) == wire(without_thinking(reviewed)),
                        'frozen review changed a source trajectory')
                yield record, old, raw
            require(not rows.read(1) and not checks.read(1), 'unexpected extra frozen review rows')

    with tempfile.TemporaryDirectory(prefix='.s2-7-pagination-repair-', dir=OUTPUT.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool, \
                (staging / 'rows.jsonl').open('wb') as rows, (staging / 'row_checks.jsonl').open('wb') as checks:
            for number, (record, old, revised, plan, budget, common_identity) in enumerate(pool.map(_rewrite, source_rows(), chunksize=32), 1):
                before, after = wire(without_thinking(old)), wire(without_thinking(revised))
                repaired = old['row_id'] in authorized
                if repaired:
                    repair.validate_repair_delta(old, revised)
                    repaired_ids.add(old['row_id'])
                    if repair_preview is None:
                        repair_preview = old, revised
                else:
                    require(before == after, 'non-repaired row changed a non-reasoning field')
                nonthinking_before.update(before); nonthinking_after.update(after)
                require(budget['final_json_valid'] and not budget['violations'],
                        f"{record['row_id']} has a gold-budget failure: {budget['violations']}")
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                if repaired:
                    common_repaired_identities.add(common_identity)
                else:
                    preserved_identities.add(identity)
                flatten_row(revised, expected_split='train', contract_routes=baseline['contract_routes'])
                case, raw = record['case_id'], wire(revised)
                counts[case] += 1
                output_hash = hashlib.sha256(raw).hexdigest()
                source_hashes[case].append(bytes.fromhex(record['raw_row_sha256']))
                output_hashes[case].append(bytes.fromhex(output_hash))
                source_bytes.update(bytes.fromhex(record['raw_row_sha256']))
                rows.write(raw)
                receipt = {'row_id': record['row_id'], 'case_id': case, 'original_disposition': record['disposition'],
                    'source_raw_sha256': record['raw_row_sha256'], 'output_raw_sha256': output_hash,
                    'nonthinking_sha256': hashlib.sha256(before).hexdigest(), 'plan_id': plan['plan_id'],
                    'native_source_and_predicate_checked': True, 'independent_prefix_and_value_checked': True,
                    'budget': budget}
                if repaired:
                    receipt.update(pagination_repair=True, output_nonthinking_sha256=hashlib.sha256(after).hexdigest())
                checks.write(encoded(receipt))
                measures[case]['training_tokens'].append(budget['training_tokens'])
                measures[case]['tool_calls'].append(sum(t['kind'] == 'call' for t in budget['turns']))
                for field, row in (('reasoning_characters_before', old), ('reasoning_characters_after', revised)):
                    measures[case][field].append(sum(len(m.get('thinking', '')) for m in row['messages'][3:]))
                for turn in budget['turns']:
                    field = 'call_action_tokens' if turn['kind'] == 'call' else 'final_completion_tokens'
                    measures[case][field].append(turn['action_tokens'] if turn['kind'] == 'call' else turn['completion_tokens'])
                plans.setdefault(plan['plan_id'], (plan, [m['thinking'] for m in revised['messages'] if m['role'] == 'assistant']))
                previews.setdefault(case, (old, revised))
                if number % 512 == 0:
                    print(f'Validated {number}/{len(selected)} S2.7 rows; authorized pagination repair.', flush=True)
        require(set(counts) == set(reasoning.CASE_IDS) and set(counts.values()) == {512}, 'family coverage changed')
        require(repaired_ids == authorized, 'repair set is not the exact authorized 64 rows')
        require(len(common_repaired_identities & preserved_identities) == 64,
                'unexpected original-render collision inventory')
        require(nonthinking_before.hexdigest() == review['nonthinking_before_sha256'], 'source projection changed')
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in reasoning.CASE_IDS] + [repair_preview],
                                                    'S2.7 v3 with authorized pagination repair'))
        with (staging / 'plans.jsonl').open('wb') as output:
            for plan, texts in sorted(plans.values(), key=lambda entry: entry[0]['plan_id']):
                output.write(encoded({'plan': plan, 'reasoning': texts}))
        inputs.assert_unchanged(); _context['_rollout_inputs'].assert_unchanged()
        cases = {c['case_id']: c for c in baseline['cases'] if c['family'] == 'S2.7'}
        source_pins = dict(_context['_rollout_inputs'].verified)
        source_pins.update({p: sha for p, sha in inputs.verified.items() if p.is_relative_to(repair.REVIEW)})
        code = [Path(__file__), Path(repair.__file__), Path(reasoning.__file__),
                ROOT / 'scripts/build_world_model_s2_reasoning_v3.py', ROOT / 'scripts/audit_world_model_s2_gold_budgets_v3.py']
        manifest = {'schema_version': 'mentor-rl-s2-family-reasoning-v3', 'family': 'S2.7',
            'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'], 'source_corpus': str(train.parent.relative_to(ROOT)),
            'source_train_sha256': baseline['corpus_files']['train.jsonl']['sha256'],
            'tokenizer': baseline['tokenizer'], 'limits': LIMITS, 'rows': len(selected), 'types_changed': list(reasoning.CASE_IDS),
            'originally_protected_types_changed': [c for c in reasoning.CASE_IDS if cases[c]['disposition'] == 'protected'],
            'native_source_and_predicate_checks_pass': True, 'independent_prefix_and_value_checks_pass': True,
            'all_final_json_valid': True, 'all_gold_budgets_pass': True, 'truncation_applied': False,
            'training_ready': True, 'assembly_eligible': True, 'execution_plans': len(plans),
            'nonthinking_before_sha256': nonthinking_before.hexdigest(), 'nonthinking_after_sha256': nonthinking_after.hexdigest(),
            'source_row_hash_sequence_sha256': source_bytes.hexdigest(),
            'pagination_repair': {'rows': 64, 'row_ids': sorted(repaired_ids), 'source_review': review_pin,
                'source_review_build_id': repair.REVIEW_BUILD_ID, 'failure_inventory_sha256': repair.FAILURES_SHA256,
                'other_review_rows_preserved_byte_identical': 14784,
                'pre_variation_collisions_with_existing_paged_rows': 64,
                'reasoning_variation': 'Final count explicitly enumerates one per distinct shared member and sums the count operands.',
                'authorization': 'User explicitly authorized removal of injected empty pages from these 64 rows.',
                'change': 'empty_page to paged; empty_page_at 1 to null; regenerate native cursors and supporting provenance'},
            'global_changes': {'quotas': False, 'pairs': False, 'system_prompt': False, 'replay': False},
            'protected_change_authorization': 'User authorized all protected types on 2026-11-19.',
            'screen_skipped': 'User requested direct reasoning rebuild before overnight training on 2026-11-19.',
            'full_corpus_assembled': False, 'held_out_bodies_read': False, 'jobs_submitted': False,
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
            'source_input_pins': [{'path': inputs.name(p), 'sha256': sha}
                                  for p, sha in sorted(source_pins.items())],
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
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    result = build(workers=args.workers, check=args.check)
    print(json.dumps({'build_id': result['build_id'], 'rows': result['rows'],
                      'all_gold_budgets_pass': True, 'pagination_repair_rows': 64, 'check': args.check}))
