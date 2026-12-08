#!/usr/bin/env python3
"""Build one S2 family's validation rows with v4 reasoning.

Validation reasoning must use the style of the corpus being trained (AGENTS.md),
so each frozen v1 validation row is rendered by the same v4 renderer as the v4
training rows (runtime/world_model/s2_reject_reasoning_v4.family). The v3
validation route supplies the mechanics, unchanged: the renderer runs on a copy
labeled 'train', while the family's native row validator is redirected to check
the real validation row against the validation wording bank and gene group
(runtime/world_model/s2_validation_reasoning_v3.py).

Only assistant reasoning changes; questions, calls, tool results and answers
stay byte-identical, and the v4 data changes (which apply to training rows
only) do not touch validation. Every rendered row must pass the evaluator's
token budgets, the leak check, and the boilerplate cap per type (with the same
exemption as training). Rows the route cannot replay, or whose reasoning no
longer fits the fixed limits, are left out and listed with their reason.
Test rows and evaluator files are never opened.

    python scripts/build_world_model_s2_validation_reasoning_v4.py S2.10 --workers 16
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import hashlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model import s2_reasoning_checks_v4 as reasoning_checks
from runtime.world_model import s2_reject_reasoning_v4 as reject
from runtime.world_model import s2_validation_reasoning_v3 as route
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_reasoning_v4 import BOILERPLATE_EXEMPT
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS, distribution, measure_row
from scripts.build_world_model_s2_8_trace_pilot import wire
from scripts.build_world_model_s2_family_rollout import _preview
from scripts.build_world_model_s2_reasoning_v3 import require, without_thinking
from scripts.build_world_model_s2_reasoning_v4 import BOILERPLATE_CAP
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

DIAGNOSTICS = ROOT / 'data/world_model_v4/diagnostics'
ROWS_PER_TYPE = 64


def output_dir(family):
    return DIAGNOSTICS / f"s2_v4_validation_{family.lower().replace('.', '_')}_reasoning"


def adapt_validation_row(row):
    """The v4 rendering of one validation row, through the v3 route's validator redirection."""
    reasoning = route.family_module(_family)
    where, name = route.NATIVE_VALIDATORS[_family]
    with ExitStack() as stack:
        stack.enter_context(route._replaced(reasoning if where == 'reasoning' else reasoning.execution,
                                            name, route._check_validation_row))
        if _family == 'S2.1':
            stack.enter_context(route._replaced(reasoning.execution, '_patterns', lambda _: route._s2_1_validation_patterns))
        revised, plan = _renderer.adapt_row(route.training_label(row), _context, _bundle, {})
    return route.validation_label(revised), plan


def _render(row):
    """Worker: render one validation row; return (row, budget) or the failure reason."""
    try:
        revised, _ = adapt_validation_row(row)
        return revised, measure_row(route.training_label(revised), _tokenizer)
    except Exception as error:  # noqa: BLE001 - reported with the row, never silently kept
        return None, f'{type(error).__name__}: {str(error)[:160]}'


def build(family, *, workers=8):
    global _family, _renderer, _context, _bundle, _tokenizer
    output = output_dir(family)
    inputs = Inputs(ROOT)
    _bundle = load_case_specs()
    baseline, _ = inputs.json(_bundle['baseline'])
    require(baseline['baseline_id'] == _bundle['baseline_id'], 'baseline identity changed')
    validation = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'validation.jsonl')
    inputs.verify({'path': str(validation), 'sha256': baseline['corpus_files']['validation.jsonl']['sha256']})
    _family, _renderer = family, reject.family(family)
    _context = route.prepare_context(family, baseline, _bundle)
    _tokenizer = load_tokenizer(baseline['tokenizer'])

    rows, left_out = [], defaultdict(list)
    marker = ('"' + family + '.').encode()
    with validation.open('rb') as stream:
        for raw in stream:
            if marker not in raw:
                continue
            row = json.loads(raw)
            if row['metadata'].get('question_family') != family:
                continue
            require(row['metadata']['split'] == 'validation' and row['metadata']['catalog_case_id'] in _renderer.CASE_IDS,
                    'validation row has an unexpected split or type')
            reason = route.unsupported_reason(row)
            if reason:
                left_out[row['metadata']['catalog_case_id']].append({'row_id': row['row_id'], 'reason': reason})
            else:
                rows.append(row)
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        rendered = list(pool.map(_render, rows, chunksize=16))

    counts, constant, characters = Counter(), Counter(), Counter()
    identities, previews, measures = set(), {}, defaultdict(lambda: defaultdict(list))
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=DIAGNOSTICS) as temporary:
        staging = Path(temporary)
        with (staging / 'rows.jsonl').open('wb') as rows_out, (staging / 'row_checks.jsonl').open('wb') as checks:
            for old, (revised, result) in zip(rows, rendered):
                case = old['metadata']['catalog_case_id']
                if revised is None:
                    raise ValueError(f"{case} {old['row_id']}: {result}")
                if result['violations']:
                    left_out[case].append({'row_id': old['row_id'],
                                           'reason': 'v4 reasoning exceeds the fixed token limits: ' + ', '.join(sorted(result['violations']))})
                    continue
                require(wire(without_thinking(old)) == wire(without_thinking(revised)), 'non-reasoning fields changed')
                leaks = reasoning_checks.unseen_values(revised)
                require(not leaks, f"{case} {old['row_id']}: reasoning names values before they are visible: {leaks[:3]}")
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                raw = wire(revised)
                flatten_row(json.loads(raw), expected_split='validation', contract_routes=baseline['contract_routes'])
                c, t = reasoning_checks.constant_characters(revised)
                constant[case] += c
                characters[case] += t
                counts[case] += 1
                measures[case]['training_tokens'].append(result['training_tokens'])
                rows_out.write(raw)
                checks.write(encoded({'row_id': old['row_id'], 'case_id': case,
                                      'output_raw_sha256': hashlib.sha256(raw).hexdigest(), 'budget': result}))
                previews.setdefault(case, (old, revised))
        require(all(counts[c] + len(left_out[c]) == ROWS_PER_TYPE for c in _renderer.CASE_IDS),
                'validation coverage differs from 64 rows per type')
        share = {c: round(constant[c] / characters[c], 4) if characters[c] else 0.0 for c in _renderer.CASE_IDS}
        over = {c: share[c] for c in _renderer.CASE_IDS if share[c] > BOILERPLATE_CAP and c not in BOILERPLATE_EXEMPT}
        require(not over, f'validation types above the {BOILERPLATE_CAP:.0%} constant-sentence cap: {over}')
        (staging / 'left_out.jsonl').write_bytes(b''.join(encoded({'case_id': c, **item})
                                                          for c in sorted(left_out) for item in left_out[c]))
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in _renderer.CASE_IDS if c in previews],
                                                      family + ' v4 validation'))
        inputs.assert_unchanged()
        code = [Path(__file__), ROOT / 'runtime/world_model/s2_validation_reasoning_v3.py',
                ROOT / 'runtime/world_model/s2_reject_reasoning_v4.py', ROOT / 'runtime/world_model/s2_reasoning_v4.py',
                ROOT / 'runtime/world_model/s2_derivations_v4.py', ROOT / 'runtime/world_model/s2_reasoning_checks_v4.py',
                ROOT / 'runtime/world_model/s2_wording_v4.py', ROOT / 'runtime/world_model/s2_10_reasoning_v4.py']
        manifest = {
            'schema_version': 'mentor-rl-s2-family-validation-reasoning-v4', 'family': family,
            'baseline_id': baseline['baseline_id'], 'tokenizer': baseline['tokenizer'], 'limits': LIMITS,
            'source_validation_sha256': baseline['corpus_files']['validation.jsonl']['sha256'],
            'rows': sum(counts.values()), 'rows_left_out': sum(len(v) for v in left_out.values()),
            'leak_check_passed': True, 'boilerplate_cap': BOILERPLATE_CAP,
            'boilerplate_exempt': [c for c in _renderer.CASE_IDS if c in BOILERPLATE_EXEMPT],
            'test_bodies_read': False, 'jobs_submitted': False,
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
            'cases': {c: {'rows': counts[c], 'left_out': len(left_out[c]), 'constant_sentence_share': share[c],
                          **{k: distribution(v) for k, v in measures[c].items()}} for c in _renderer.CASE_IDS},
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('family', choices=[f'S2.{n}' for n in range(1, 14)])
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    report = build(args.family, workers=args.workers)
    print(json.dumps({'build_id': report['build_id'], 'family': args.family, 'rows': report['rows'],
                      'rows_left_out': report['rows_left_out']}))
