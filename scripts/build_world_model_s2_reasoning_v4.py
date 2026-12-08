#!/usr/bin/env python3
"""Build one S2 v4 family candidate: v4 data changes plus v4 reasoning.

Two inputs: the family's v4 training rows (scripts/build_world_model_s2_sources_v4.py,
the frozen v1 rows with order balancing and contrastive pairs in place), and
the exact v3 family candidate the v3 corpus was assembled from (S2.6 used its
refined build, and S2.7's includes the pagination repair).

A row is rendered with the family's v4 renderer if its source row changed or
its type's reasoning changes (CHANGED_CASES, see
runtime/world_model/s2_reject_reasoning_v4.py); every other row is copied byte
for byte from the v3 candidate. Rendered rows are checked so that:

* only reasoning differs from the source row (questions, calls, tool results
  and answers are the source's), and a reasoning-changed row differs from v3;
* the evaluator's gold budgets still hold and each final answer is valid JSON.

Every row, copied or changed, must also pass the leak check, and every changed
type must keep its constant-sentence share at or below BOILERPLATE_CAP (both
in runtime/world_model/s2_reasoning_checks_v4.py).

The manifest records, for every type, how many distinct reasoning templates
(IDs and numbers masked) v3 and v4 have, and the v4 constant-sentence share.

Rerunning against an existing output rebuilds and requires identical files.

    python scripts/build_world_model_s2_reasoning_v4.py S2.10 --workers 16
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

from runtime.world_model import s2_reasoning_checks_v4 as reasoning_checks
from runtime.world_model import s2_reject_reasoning_v4 as reject
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_wording_v4 import masked
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS, distribution, measure_row
from scripts.build_world_model_s2_8_trace_pilot import wire
from scripts.build_world_model_s2_family_rollout import _preview
from scripts.build_world_model_s2_reasoning_v3 import require, select_inventory, without_thinking
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

DIAGNOSTICS = ROOT / 'data/world_model_v4/diagnostics'
BOILERPLATE_CAP = 0.10  # v3 is 0.22 across all types


def family_dir(version, family):
    return DIAGNOSTICS / f"s2_{version}_{family.lower().replace('.', '_')}_reasoning"


def v3_candidate(family):
    """The v3 family candidate the v3 corpus used, as in assemble_world_model_s2_reasoning_v3."""
    directory = family_dir('v3', family)
    return directory.with_name(directory.name + '_refined') if family == 'S2.6' else directory


def reasoning_template(row):
    """A row's reasoning turns with identifiers and numbers masked, as one string."""
    return ' | '.join(masked(m.get('thinking', '')) for m in row['messages'][3:] if m['role'] == 'assistant')


def _render(source):
    """Worker: render one frozen row with v4 and measure it (module globals are set before forking)."""
    revised, _ = reasoning.adapt_row(source, _context, _bundle, _cache)
    return revised, measure_row(revised, _tokenizer)


def build(family, *, workers=2):
    global _context, _bundle, _cache, _tokenizer, reasoning
    reasoning = reject.family(family)
    changed = set(reasoning.CHANGED_CASES)
    require(changed <= set(reasoning.CASE_IDS), 'a changed type is not in the family')
    output, v3_dir = family_dir('v4', family), v3_candidate(family)
    v3_manifest = json.loads((v3_dir / 'manifest.json').read_text())
    require(artifact(v3_dir / 'rows.jsonl') == v3_manifest['files']['rows.jsonl'], 'the v3 candidate rows changed')

    inputs = Inputs(ROOT)
    bundle = load_case_specs()
    baseline, _ = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'] == v3_manifest['baseline_id'], 'baseline identity changed')
    selected = select_inventory(inputs, baseline, family)
    train = inputs.path(Path(baseline['baseline_manifest']['path']).parent / 'train.jsonl')
    inputs.verify({'path': str(train), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    _context, _bundle, _cache = reasoning.prepare_context(baseline, bundle), bundle, {}
    _tokenizer = load_tokenizer(baseline['tokenizer'])

    # The v4 training rows: frozen v1 rows with the data changes in place, same order.
    sources_dir = DIAGNOSTICS / f"s2_v4_sources_{family.lower().replace('.', '_')}"
    sources_manifest = json.loads((sources_dir / 'manifest.json').read_text())
    require(sources_manifest['baseline_id'] == baseline['baseline_id']
            and artifact(sources_dir / 'rows.jsonl') == sources_manifest['files']['rows.jsonl'], 'the v4 sources changed')
    with (sources_dir / 'rows.jsonl').open() as stream:
        source_rows = [json.loads(line) for line in stream]
    source_changes = {json.loads(line)['slot'] for line in (sources_dir / 'changes.jsonl').open()}
    require(len(source_rows) == len(selected), 'the v4 sources have a different row count')
    for index, (record, row) in enumerate(zip(selected, source_rows)):
        require(row['metadata']['catalog_case_id'] == record['case_id']
                and (index in source_changes or row['row_id'] == record['row_id']), 'v4 sources are out of order')

    # Render, in parallel, every row whose source or reasoning changes.
    render = [i for i, record in enumerate(selected) if i in source_changes or record['case_id'] in changed]
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
        rendered = dict(zip(render, pool.map(_render, [source_rows[i] for i in render], chunksize=16)))

    counts, constant, characters = Counter(), Counter(), Counter()
    exempt = set(getattr(reasoning, 'EXEMPT_SENTENCES', ()))
    templates = {'v3': defaultdict(set), 'v4': defaultdict(set)}
    measures = defaultdict(lambda: defaultdict(list))
    identities, previews, all_final_valid = set(), {}, True
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=DIAGNOSTICS) as temporary:
        staging = Path(temporary)
        with (v3_dir / 'rows.jsonl').open('rb') as v3_rows, (staging / 'rows.jsonl').open('wb') as rows_out, \
                (staging / 'row_checks.jsonl').open('wb') as checks:
            for index, record in enumerate(selected):
                case, v3_raw = record['case_id'], v3_rows.readline()
                v3_row = json.loads(v3_raw)
                require(v3_row['row_id'] == record['row_id'], 'the v3 candidate is in a different row order')
                if index in rendered:
                    revised, budget = rendered[index]
                    # A row the data stage left alone keeps v3's non-reasoning fields, which include the
                    # authorized S2.7.13 pagination repair; a rebuilt row keeps its own.
                    source = source_rows[index] if index in source_changes else v3_row
                    require(wire(without_thinking(source)) == wire(without_thinking(revised)), 'non-reasoning fields changed')
                    require(not budget['violations'], f"{case} {revised['row_id']}: {budget['violations']}")
                    all_final_valid &= budget['final_json_valid']
                    raw = wire(revised)
                    require(index in source_changes or raw != v3_raw, f"{case} {record['row_id']}: a changed type kept its v3 reasoning")
                    flatten_row(json.loads(raw), expected_split='train', contract_routes=baseline['contract_routes'])
                    measures[case]['reasoning_characters_v3'].append(sum(len(m.get('thinking', '')) for m in v3_row['messages'][3:]))
                    measures[case]['reasoning_characters_v4'].append(sum(len(m.get('thinking', '')) for m in revised['messages'][3:]))
                    measures[case]['training_tokens'].append(budget['training_tokens'])
                    checks.write(encoded({'row_id': revised['row_id'], 'case_id': case, 'source_changed': index in source_changes,
                                          'output_raw_sha256': hashlib.sha256(raw).hexdigest(), 'budget': budget}))
                    if case in changed:
                        previews.setdefault(case, (v3_row, revised))
                else:
                    revised, raw = v3_row, v3_raw
                identity = model_trace_sha256(revised)
                require(identity not in identities, 'duplicate model-visible trace')
                identities.add(identity)
                leaks = reasoning_checks.unseen_values(revised)
                require(not leaks, f"{case} {record['row_id']}: reasoning names values before they are visible: {leaks[:3]}")
                row_constant, row_characters = reasoning_checks.constant_characters(revised, exempt)
                constant[case] += row_constant
                characters[case] += row_characters
                counts[case] += 1
                templates['v3'][case].add(reasoning_template(v3_row))
                templates['v4'][case].add(reasoning_template(revised))
                rows_out.write(raw)
            require(not v3_rows.readline(), 'the v3 candidate has extra rows')
        require(set(counts) == set(reasoning.CASE_IDS) and set(counts.values()) == {512}, 'family coverage changed')
        share = {c: round(constant[c] / characters[c], 4) if characters[c] else 0.0 for c in reasoning.CASE_IDS}
        from runtime.world_model.s2_reasoning_v4 import BOILERPLATE_EXEMPT
        over = {c: share[c] for c in changed if share[c] > BOILERPLATE_CAP and c not in BOILERPLATE_EXEMPT}
        require(not over, f'changed types above the {BOILERPLATE_CAP:.0%} constant-sentence cap: {over}')
        (staging / 'preview.md').write_bytes(_preview([previews[c] for c in reasoning.CHANGED_CASES], family + ' v3 -> v4'))
        inputs.assert_unchanged()
        code = [Path(__file__), Path(reasoning.__file__), ROOT / 'runtime/world_model/s2_wording_v4.py',
                ROOT / 'runtime/world_model/s2_reasoning_v4.py', ROOT / 'runtime/world_model/s2_reject_reasoning_v4.py',
                ROOT / 'runtime/world_model/s2_reasoning_checks_v4.py',
                ROOT / f"runtime/world_model/s2_{family.split('.')[1]}_reasoning_v3.py",
                ROOT / 'scripts/audit_world_model_s2_gold_budgets_v3.py']
        manifest = {
            'schema_version': 'mentor-rl-s2-family-reasoning-v4', 'family': family,
            'baseline_id': baseline['baseline_id'], 'tokenizer': baseline['tokenizer'], 'limits': LIMITS,
            'v4_sources': {'path': str(sources_dir.relative_to(ROOT)), 'build_id': sources_manifest['build_id'],
                           'rows_changed': sources_manifest['rows_changed']},
            'v3_candidate': {'path': str(v3_dir.relative_to(ROOT)), 'build_id': v3_manifest['build_id'],
                             'rows': v3_manifest['files']['rows.jsonl']},
            'rows': len(selected), 'types_changed': list(reasoning.CHANGED_CASES),
            'unchanged_types_copied_from_v3': True, 'all_final_json_valid': all_final_valid,
            'leak_check_passed': True, 'boilerplate_cap': BOILERPLATE_CAP,
            'boilerplate_exempt': {'types': [c for c in reasoning.CASE_IDS if c in BOILERPLATE_EXEMPT],
                                   'reason': 'family-capability cards name no gene or layer, so every sentence is type-level'},
            'all_gold_budgets_pass': True, 'held_out_bodies_read': False, 'jobs_submitted': False,
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code},
            'cases': {c: {'rows': counts[c], 'reasoning_templates_v3': len(templates['v3'][c]),
                          'reasoning_templates_v4': len(templates['v4'][c]), 'constant_sentence_share': share[c],
                          **{field: distribution(values) for field, values in measures[c].items()}}
                      for c in reasoning.CASE_IDS},
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('family', choices=[f'S2.{n}' for n in range(1, 14)])
    parser.add_argument('--workers', type=int, default=2, help='CPU workers; output order stays fixed')
    args = parser.parse_args()
    report = build(args.family, workers=args.workers)
    print(json.dumps({'build_id': report['build_id'], 'family': args.family,
                      'templates_v3_v4': {c: [report['cases'][c]['reasoning_templates_v3'], report['cases'][c]['reasoning_templates_v4']]
                                          for c in report['types_changed']},
                      'constant_share': {c: report['cases'][c]['constant_sentence_share'] for c in report['types_changed']}}))
