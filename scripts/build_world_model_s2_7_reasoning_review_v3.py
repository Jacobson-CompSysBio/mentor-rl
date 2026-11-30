#!/usr/bin/env python3
"""Build an explicitly blocked S2.7 reasoning review; never a training candidate.

The unchanged budget auditor must still report the 64 frozen six-call rows.
All other checks remain mandatory. This does not alter or bypass the common
passing-candidate builder, evaluation limits, or native trajectories.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model import s2_7_reasoning_v3 as reasoning
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS, distribution, measure_row
from scripts.build_world_model_s2_reasoning_v3 import select_inventory, read_training_row, without_thinking, require
from scripts.build_world_model_s2_family_rollout import _preview
from scripts.build_world_model_s2_8_trace_pilot import wire
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v3_s2_7_reasoning_review'


def _rewrite(item):
    record, old = item
    revised, plan = reasoning.adapt_row(old, _context, _bundle, _cache)
    return record, old, revised, plan, measure_row(revised, _tokenizer)


def build(*, check=False, workers=2):
    global _context, _bundle, _cache, _tokenizer
    require(workers > 0 and (not check or OUTPUT.is_dir()), 'invalid workers or missing review to check')
    inputs, bundle = Inputs(ROOT), load_case_specs()
    baseline, baseline_pin = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline identity changed')
    selected = select_inventory(inputs, baseline, 'S2.7')
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    inputs.verify({'path': str(train), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    _context, _bundle, _cache = reasoning.prepare_context(baseline, bundle), bundle, {}
    _tokenizer = load_tokenizer(baseline['tokenizer'])
    counts, violations, affected = Counter(), Counter(), Counter()
    measures, previews, plans = defaultdict(lambda: defaultdict(list)), {}, {}
    failure_preview = None
    nonthinking_before, nonthinking_after = hashlib.sha256(), hashlib.sha256()
    identities = set()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    def source_rows():
        with train.open('rb') as source:
            for record in selected:
                yield record, read_training_row(source, record, 'S2.7')

    with tempfile.TemporaryDirectory(prefix='.s2-7-reasoning-review-', dir=OUTPUT.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool, \
                (staging / 'rows.jsonl').open('wb') as rows, (staging / 'row_checks.jsonl').open('wb') as checks, \
                (staging / 'budget_failures.jsonl').open('wb') as failures:
            for number, (record, old, revised, plan, budget) in enumerate(pool.map(_rewrite, source_rows(), chunksize=32), 1):
                before, after = wire(without_thinking(old)), wire(without_thinking(revised))
                require(before == after, 'review changes a non-reasoning field')
                nonthinking_before.update(before); nonthinking_after.update(after)
                require(budget['final_json_valid'], 'invalid final JSON')
                require(not (set(budget['violations']) - {'tool_count_limit'}),
                        f"{record['row_id']} has an additional budget failure: {budget['violations']}")
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                flatten_row(revised, expected_split='train', contract_routes=baseline['contract_routes'])
                case, raw = record['case_id'], wire(revised)
                counts[case] += 1
                rows.write(raw)
                receipt = {'row_id': record['row_id'], 'case_id': case, 'source_raw_sha256': record['raw_row_sha256'],
                    'output_raw_sha256': hashlib.sha256(raw).hexdigest(), 'nonthinking_sha256': hashlib.sha256(before).hexdigest(),
                    'plan_id': plan['plan_id'], 'native_source_and_predicate_checked': True,
                    'independent_prefix_and_value_checked': True, 'budget': budget, 'training_ready': False}
                checks.write(encoded(receipt))
                calls = sum(t['kind'] == 'call' for t in budget['turns'])
                if budget['violations']:
                    violations.update(budget['violations']); affected[case] += 1
                    if failure_preview is None:
                        failure_preview = (old, revised)
                    failures.write(encoded({'row_id': record['row_id'], 'case_id': case, 'tool_calls': calls,
                        'maximum_tool_calls': LIMITS['maximum_tool_calls'], 'violations': budget['violations'],
                        'unchanged_native_trajectory': True}))
                measures[case]['training_tokens'].append(budget['training_tokens'])
                measures[case]['tool_calls'].append(calls)
                for turn in budget['turns']:
                    field = 'call_action_tokens' if turn['kind'] == 'call' else 'final_completion_tokens'
                    measures[case][field].append(turn['action_tokens'] if turn['kind'] == 'call' else turn['completion_tokens'])
                plans.setdefault(plan['plan_id'], (plan, [m['thinking'] for m in revised['messages'] if m['role'] == 'assistant']))
                previews.setdefault(case, (old, revised))
                if number % 512 == 0:
                    print(f'Reviewed {number}/{len(selected)} S2.7 rows; budget failures retained.', flush=True)
        require(set(counts) == set(reasoning.CASE_IDS) and set(counts.values()) == {512}, 'family coverage changed')
        require(dict(violations) == {'tool_count_limit': 64} and dict(affected) == {'S2.7.13': 64},
                'blocked review differs from the measured native pagination conflict')
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in reasoning.CASE_IDS] + [failure_preview],
                                                    'S2.7 v3 BLOCKED REVIEW'))
        with (staging / 'plans.jsonl').open('wb') as output:
            for plan, texts in sorted(plans.values(), key=lambda entry: entry[0]['plan_id']):
                output.write(encoded({'plan': plan, 'reasoning': texts}))
        inputs.assert_unchanged(); _context['_rollout_inputs'].assert_unchanged()
        code = [Path(__file__), ROOT / 'scripts/build_world_model_s2_reasoning_v3.py', ROOT / 'runtime/world_model/s2_7_reasoning_v3.py',
                ROOT / 'scripts/audit_world_model_s2_gold_budgets_v3.py']
        manifest = {'schema_version': 'mentor-rl-s2-7-reasoning-v3-blocked-review', 'family': 'S2.7',
            'review_only': True, 'training_ready': False, 'assembly_eligible': False, 'all_gold_budgets_pass': False,
            'blocker': '64 unchanged S2.7.13 empty-page trajectories require six calls; fixed maximum is four.',
            'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'], 'source_train_sha256': baseline['corpus_files']['train.jsonl']['sha256'],
            'tokenizer': baseline['tokenizer'], 'limits': LIMITS, 'rows': len(selected), 'types_changed': list(reasoning.CASE_IDS),
            'native_source_and_predicate_checks_pass': True, 'independent_prefix_and_value_checks_pass': True,
            'all_final_json_valid': True, 'all_token_length_limits_pass': True, 'truncation_applied': False,
            'budget_violation_counts': dict(violations), 'affected_case_rows': dict(affected), 'execution_plans': len(plans),
            'nonthinking_before_sha256': nonthinking_before.hexdigest(), 'nonthinking_after_sha256': nonthinking_after.hexdigest(),
            'global_changes': {'quotas': False, 'pairs': False, 'system_prompt': False, 'replay': False},
            'trajectory_repairs_applied': False, 'protected_change_authorization': 'User authorized all protected types on 2026-11-19.',
            'model_screen': 'User waived screens for the direct reasoning rebuild.',
            'held_out_bodies_read': False, 'jobs_submitted': False,
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
            'source_input_pins': [{'path': _context['_rollout_inputs'].name(p), 'sha256': sha}
                                  for p, sha in sorted(_context['_rollout_inputs'].verified.items())],
            'cases': {c: {'rows_before': 512, 'rows_after': counts[c],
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
                      'review_only': True, 'all_gold_budgets_pass': False, 'check': args.check}))
