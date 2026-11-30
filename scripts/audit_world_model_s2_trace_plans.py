#!/usr/bin/env python3
"""Independently audit the frozen S2 training-fixture plans and factual renders.

Only the pinned Step 4 fixture bundle is accepted by this CLI. Other authored
training traces use validate_plan with their own explicitly supplied sources.
No production corpus bodies, evaluator artifacts, models, or schedulers open.
"""

import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish
from runtime.world_model.s2_case_specs_v2 import SPEC_PATH, load_case_specs
from runtime.world_model.s2_trace_validation_common_v2 import TraceValidationError, require, digest, encoded, same
from runtime.world_model.s2_trace_validation_v2 import validate_plan, ValidationSource, VERSION


INPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_trace_plans'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_trace_validation'
FIXTURE_BUILD_ID = '012bc640b52df2c66615aa69cdc99ab720131f80ed40cd927253228dc1457c78'
CODE = [Path(__file__), *sorted((ROOT / 'runtime/world_model').glob('s2_trace_validation*_v2.py'))]
ARTIFACTS = {'plans.jsonl', 'rendered_turns.jsonl'}


def safe_directory(inputs, value):
    path = inputs.path(value)
    corpora = (ROOT / 'data/world_model_v4/corpora').resolve()
    require(not path.is_relative_to(corpora), 'AUDIT_PATH', 'corpus paths are not accepted by the fixture audit')
    for name in ('data/world_model_v4/eval_runs', 'dashboard', 'site_data', 'site'):
        require(not path.is_relative_to((ROOT / name).resolve()),
                'AUDIT_PATH', 'evaluator and dashboard artifact paths are forbidden')
    return path


def output_path(inputs, value, source):
    output = safe_directory(inputs, value)
    protected = [source, *(ROOT / ('data/world_model_v4/diagnostics/' + name) for name in
                         ('s2_v2_baseline', 's2_v2_conventions', 's2_v2_case_specs', 's2_v2_trace_plans')),
                 ROOT / 'data/world_model_v4/corpora']
    for path in protected:
        path = path.resolve()
        require(not output.is_relative_to(path) and not path.is_relative_to(output),
                'AUDIT_PATH', 'output overlaps immutable inputs, corpora, or prior receipts')
    require(not any(path.is_relative_to(output) for path in inputs.verified), 'AUDIT_PATH', 'output overlaps pinned input files')
    return output


def _inputs(input_dir, output_dir):
    inputs = Inputs(ROOT)
    source = safe_directory(inputs, input_dir)
    # Guard both sides before reading even the input manifest.
    output = output_path(inputs, output_dir, source)
    manifest, _ = inputs.json({'path': str(source / 'manifest.json')})
    require(manifest.get('build_id') == FIXTURE_BUILD_ID
            and manifest['build_id'] == digest({key: value for key, value in manifest.items() if key != 'build_id'}),
            'AUDIT_INPUT', 'the fixture CLI requires the frozen Step 4 build identity')
    require(set(manifest['files']) == ARTIFACTS and manifest['corpus_bodies_opened'] is False,
            'AUDIT_INPUT', 'unexpected input artifact set or authoring scope')
    for pin in manifest['input_pins']:
        inputs.verify(pin)
    for name, expected in manifest['files'].items():
        path = inputs.path(source / name)
        require(same(artifact(path), expected), 'AUDIT_INPUT_HASH', 'fixture artifact bytes differ: ' + name)
        inputs.verify({'path': str(path), 'sha256': expected['sha256']})
    inputs.read({'path': str(SPEC_PATH)})
    bundle = load_case_specs()
    require(bundle['bundle_id'] == manifest['case_spec_bundle_id'], 'AUDIT_INPUT', 'case-spec binding differs')
    for path in CODE:
        inputs.read({'path': str(path)})
    output = output_path(inputs, output, source)
    return inputs, source, output, manifest, bundle


def _report(input_dir, output_dir):
    inputs, source, output, manifest, bundle = _inputs(input_dir, output_dir)
    renders = {}
    with inputs.path(source / 'rendered_turns.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row['fixture_name'], row['turn_index']
            require(key not in renders, 'AUDIT_RENDER', 'duplicate rendered turn')
            renders[key] = row
    # These are frozen source data definitions. No fixture executor, compiler,
    # policy adapter, arithmetic dispatcher, or renderer is called by the audit.
    from runtime.world_model.s2_trace_fixtures_v2 import source_fixture
    view, registry, _ = source_fixture()
    rows, seen, consumed, families, decisions = [], set(), set(), Counter(), Counter()
    with inputs.path(source / 'plans.jsonl').open() as stream:
        for line in stream:
            item = json.loads(line)
            name, plan = item['fixture_name'], item['plan']
            require(name not in seen, 'AUDIT_PLAN', 'duplicate fixture plan')
            seen.add(name)
            slots = []
            for index in range(len(plan['turns'])):
                key = name, index
                require(key in renders, 'AUDIT_RENDER', 'missing rendered turn')
                row = renders[key]
                require(row['plan_id'] == plan['plan_id'], 'AUDIT_RENDER', 'render refers to another plan')
                slots.append(row['slots'])
                consumed.add(key)
            settings = plan['execution_source']
            explicit_source = ValidationSource(view, registry, transport=settings['transport'], faults=settings['faults'])
            result = validate_plan(plan, bundle=bundle, source=explicit_source, rendered_turns=slots)
            rows.append({'fixture_name': name, 'case_id': plan['case_id'], **result})
            families[plan['task']['family']] += 1
            decisions.update(turn['decision']['kind'] for turn in plan['turns'])
    require(consumed == set(renders) and len(rows) == manifest['example_count']
            and len(renders) == manifest['turn_count'], 'AUDIT_COVERAGE', 'plan/render coverage differs')
    report = {'schema_version': VERSION, 'valid': True, 'failure_count': 0, 'fixture_build_id': manifest['build_id'],
              'case_spec_bundle_id': bundle['bundle_id'], 'baseline_id': bundle['baseline_id'],
              'plan_count': len(rows), 'turn_count': len(renders), 'family_examples': dict(families),
              'turn_decisions': dict(decisions), 'source_verified': True, 'rendered_turns_checked': True,
              'scope': 'frozen_training_fixtures', 'production_qualified': False,
              'corpus_candidate_predicates_checked': False, 'corpus_bodies_opened': False,
              'corpus_rows_modified': 0, 'jobs_submitted': False,
              'python_version': sys.version.split()[0], 'jsonschema_version': importlib.metadata.version('jsonschema'),
              'input_pins': sorted([{'path': inputs.name(path), 'sha256': value} for path, value in inputs.verified.items()],
                                   key=lambda pin: pin['path'])}
    checks = b''.join(encoded(row) for row in rows)
    import hashlib
    report['files'] = {'plan_checks.jsonl': {'sha256': hashlib.sha256(checks).hexdigest(),
                                           'bytes': len(checks), 'row_count': len(rows)}}
    report['audit_id'] = digest(report)
    inputs.assert_unchanged()
    return inputs, output, report, checks


def audit(input_dir=INPUT, output_dir=OUTPUT):
    inputs, output, report, checks = _report(input_dir, output_dir)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-independent-trace-audit-', dir=output.parent) as temporary:
        staging = Path(temporary)
        (staging / 'plan_checks.jsonl').write_bytes(checks)
        (staging / 'manifest.json').write_bytes(encoded(report))
        inputs.assert_unchanged()
        publish(staging, output)
    return report


def check(input_dir=INPUT, output_dir=OUTPUT):
    inputs, output, expected, checks = _report(input_dir, output_dir)
    actual, _ = inputs.json({'path': str(output / 'manifest.json')})
    require(same(actual, expected), 'AUDIT_RECEIPT', 'audit receipt differs from fresh independent validation')
    actual_checks, _ = inputs.read({'path': str(output / 'plan_checks.jsonl')})
    require(actual_checks == checks, 'AUDIT_RECEIPT', 'per-plan checks differ from fresh independent validation')
    require({path.name for path in output.iterdir()} == {'manifest.json', 'plan_checks.jsonl'},
            'AUDIT_RECEIPT', 'unexpected receipt files')
    inputs.assert_unchanged()
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=INPUT)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    try:
        report = check(args.input_dir, args.output_dir) if args.check else audit(args.input_dir, args.output_dir)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'Independent trace audit failed: {error}\n')
    print(json.dumps({key: report[key] for key in ('audit_id', 'valid', 'plan_count', 'turn_count', 'failure_count')}, indent=2))


if __name__ == '__main__':
    main()
