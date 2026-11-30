#!/usr/bin/env python3
"""Build one S2 family's validation rows with v3-style reasoning.

Reads the pinned S2 validation split (still v1 bytes in the v3 corpus), renders
each row's reasoning with that family's pinned v3 training renderer through the
validation route (`runtime/world_model/s2_validation_reasoning_v3.py`), and
publishes an immutable candidate. Only assistant `thinking` text changes. Test
rows and evaluator files are never opened.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model import s2_validation_reasoning_v3 as route
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_case_specs_v2 import load_case_specs, encoded, fingerprint
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row, distribution, LIMITS
from scripts.build_world_model_s2_reasoning_v3 import wire, without_thinking, _preview
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

V3_CORPUS = 'data/world_model_v4/corpora/s2_production_v3_8k'
V3_CORPUS_MANIFEST_SHA256 = '4bef7b8a1c5a67d8a63ad66d61f9e4e769a93c18b64f87a4ecf9882c56600241'
ROWS_PER_TYPE = 64


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _refine_s2_6(row):
    """Apply the one-phrase S2.6 refinement that the v3 training corpus received."""
    from scripts.refine_world_model_s2_6_reasoning_v3 import refine_row
    return refine_row(row)[0]


# The v3 corpus used these post-render refinements of a family's training candidate.
REFINEMENTS = {'S2.6': (_refine_s2_6, 'scripts/refine_world_model_s2_6_reasoning_v3.py')}


def output_dir(family):
    return ROOT / ('data/world_model_v4/diagnostics/s2_v3_validation_' + family.lower().replace('.', '_') + '_reasoning')


def read_validation_rows(path, family, case_ids, skipped):
    """Yield this family's supported validation rows in file order, checking split and type.

    Unsupported rows are recorded in `skipped[case] = [(raw hash, reason), ...]` and not yielded.
    """
    marker = ('"' + family + '.').encode()
    with path.open('rb') as source:
        for raw in source:
            if marker not in raw:
                continue
            row = json.loads(raw)
            meta = row['metadata']
            if meta.get('question_family') != family:
                continue
            require(meta['split'] == 'validation' and meta['catalog_case_id'] in case_ids,
                    'validation row has an unexpected split or type')
            reason = route.unsupported_reason(row)
            if reason is not None:
                skipped[meta['catalog_case_id']].append((hashlib.sha256(raw).digest(), reason))
                continue
            yield hashlib.sha256(raw).hexdigest(), row


def _rewrite(item):
    source_hash, old = item
    try:
        revised, plan = _adapt(old, _context, _bundle, _cache)
        if _refine is not None:
            revised = _refine(revised)
        return source_hash, old, revised, plan, measure_row(route.training_label(revised), _tokenizer)
    except Exception as error:
        # Some validator errors cannot cross the process boundary; report the row and message instead.
        raise ValueError(f"{old['metadata']['catalog_case_id']} {old['row_id']}: "
                         f'{type(error).__name__}: {error}') from None


def build(family, *, check=False, workers=4):
    global _adapt, _refine, _context, _bundle, _cache, _tokenizer
    require(family in route.ADAPTERS, f'no validation route for {family} yet')
    require(workers > 0, 'worker count must be positive')
    output = output_dir(family)
    require(not check or output.is_dir(), 'no published validation candidate to check')
    reasoning = importlib.import_module(f"runtime.world_model.s2_{family.split('.')[1]}_reasoning_v3")

    inputs = Inputs(ROOT)
    bundle = load_case_specs()
    baseline, _ = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline identity changed')
    corpus, _ = inputs.json({'path': V3_CORPUS + '/manifest.json', 'sha256': V3_CORPUS_MANIFEST_SHA256})
    candidate = corpus['family_candidates'][family]
    inputs.verify({'path': candidate['path'], 'sha256': candidate['sha256']})
    validation_sha256 = corpus['files']['validation.jsonl']['sha256']
    require(validation_sha256 == baseline['corpus_files']['validation.jsonl']['sha256'],
            'v3 validation split is no longer the frozen v1 split')
    validation = inputs.path(V3_CORPUS + '/validation.jsonl')
    inputs.verify({'path': str(validation), 'sha256': validation_sha256})

    context = route.prepare_context(family, baseline, bundle)
    source_inputs = context.get('_rollout_inputs', context.get('_pilot_inputs'))
    require(isinstance(source_inputs, Inputs), 'source context lacks verified input pins')
    refine, refine_path = REFINEMENTS.get(family, (None, None))
    # Fork the read-only loaded source view; each CPU worker has its own plan cache.
    _adapt, _refine, _context, _bundle, _cache = route.ADAPTERS[family], refine, context, bundle, {}
    _tokenizer = load_tokenizer(baseline['tokenizer'])

    counts, identities, plans = Counter(), set(), {}
    source_hashes, output_hashes = defaultdict(list), defaultdict(list)
    measures = defaultdict(lambda: defaultdict(list))
    previews, all_final_valid = {}, True
    nonthinking_before, nonthinking_after = hashlib.sha256(), hashlib.sha256()
    output.parent.mkdir(parents=True, exist_ok=True)
    skipped = defaultdict(list)
    rows = read_validation_rows(validation, family, set(reasoning.CASE_IDS), skipped)
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool, \
                (staging / 'rows.jsonl').open('wb') as rows_out, (staging / 'row_checks.jsonl').open('wb') as checks:
            for number, (source_hash, old, revised, plan, budget) in enumerate(pool.map(_rewrite, rows, chunksize=16), 1):
                case = old['metadata']['catalog_case_id']
                if budget['violations']:
                    # Evaluation limits stay fixed; a row whose v3 reasoning no longer fits is recorded, not truncated.
                    skipped[case].append((bytes.fromhex(source_hash), 'v3 reasoning exceeds the fixed token limits: '
                                          + ', '.join(sorted(budget['violations']))))
                    continue
                before, after = wire(without_thinking(old)), wire(without_thinking(revised))
                require(before == after, 'non-reasoning fields changed')
                nonthinking_before.update(before)
                nonthinking_after.update(after)
                all_final_valid &= budget['final_json_valid']
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                raw = wire(revised)
                flatten_row(json.loads(raw), expected_split='validation', contract_routes=baseline['contract_routes'])
                output_hash = hashlib.sha256(raw).hexdigest()
                counts[case] += 1
                source_hashes[case].append(bytes.fromhex(source_hash))
                output_hashes[case].append(bytes.fromhex(output_hash))
                plans.setdefault(plan['plan_id'], plan)
                measures[case]['training_tokens'].append(budget['training_tokens'])
                measures[case]['reasoning_characters_before'].append(
                    sum(len(m.get('thinking', '')) for m in old['messages'][3:]))
                measures[case]['reasoning_characters_after'].append(
                    sum(len(m.get('thinking', '')) for m in revised['messages'][3:]))
                rows_out.write(raw)
                checks.write(encoded({'row_id': old['row_id'], 'case_id': case,
                    'source_raw_sha256': source_hash, 'output_raw_sha256': output_hash,
                    'nonthinking_sha256': hashlib.sha256(before).hexdigest(), 'plan_id': plan['plan_id'],
                    'budget': budget}))
                previews.setdefault(case, (old, revised))
                if number % 512 == 0:
                    print(f'Validated {number} {family} validation rows.', flush=True)
        require(all(counts[c] + len(skipped[c]) == ROWS_PER_TYPE for c in reasoning.CASE_IDS),
                'validation coverage differs from 64 rows per retained type')
        rendered_types = [c for c in reasoning.CASE_IDS if counts[c]]
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in rendered_types], family + ' v3 validation'))
        with (staging / 'plans.jsonl').open('wb') as plans_out:
            for plan_id in sorted(plans):
                plans_out.write(encoded(plans[plan_id]))
        inputs.assert_unchanged()
        source_inputs.assert_unchanged()
        code_paths = [Path(__file__), Path(route.__file__), Path(reasoning.__file__),
                      ROOT / 'scripts/audit_world_model_s2_gold_budgets_v3.py']
        if refine_path:
            code_paths.append(ROOT / refine_path)
        manifest = {'schema_version': 'mentor-rl-s2-family-validation-reasoning-v3', 'family': family,
            'split': 'validation', 'baseline_id': baseline['baseline_id'],
            'source_validation': {'path': V3_CORPUS + '/validation.jsonl', 'sha256': validation_sha256},
            'v3_corpus_manifest_sha256': V3_CORPUS_MANIFEST_SHA256,
            'training_candidate': candidate, 'refinement': refine_path,
            'tokenizer': baseline['tokenizer'], 'limits': LIMITS, 'rows': sum(counts.values()),
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
            'source_input_pins': [{'path': source_inputs.name(p), 'sha256': sha}
                                  for p, sha in sorted(source_inputs.verified.items())],
            'nonthinking_before_sha256': nonthinking_before.hexdigest(),
            'nonthinking_after_sha256': nonthinking_after.hexdigest(),
            'all_final_json_valid': all_final_valid, 'all_gold_budgets_pass': True,
            'execution_plans': len(plans), 'test_rows_read': False, 'evaluator_files_read': False,
            'rows_not_rendered': {c: {'rows': len(skipped[c]), 'reasons': sorted({r for _, r in skipped[c]}),
                                      'source_row_hashes_sha256': hashlib.sha256(b''.join(h for h, _ in skipped[c])).hexdigest()}
                                  for c in reasoning.CASE_IDS if skipped[c]},
            'cases': {c: {'rows': counts[c],
                          'source_row_hashes_sha256': hashlib.sha256(b''.join(source_hashes[c])).hexdigest(),
                          'output_row_hashes_sha256': hashlib.sha256(b''.join(output_hashes[c])).hexdigest(),
                          **{field: distribution(values) for field, values in measures[c].items()}}
                      for c in rendered_types},
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('family', choices=sorted(route.ADAPTERS))
    parser.add_argument('--check', action='store_true', help='rebuild and require identical existing artifacts')
    parser.add_argument('--workers', type=int, default=4, help='CPU workers; output order stays fixed')
    args = parser.parse_args()
    report = build(args.family, check=args.check, workers=args.workers)
    print(json.dumps({'build_id': report['build_id'], 'rows': report['rows'], 'family': args.family, 'check': args.check}))
