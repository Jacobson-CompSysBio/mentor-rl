#!/usr/bin/env python3
"""Build/check deterministic training-fixture examples of the S2 trace compiler.

No production corpus, evaluator, model, or scheduler is opened. These examples
exercise adapter branches; they are not release-qualified corpus candidates.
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
from runtime.world_model.s2_case_specs_v2 import SPEC_PATH, encoded, fingerprint, load_case_specs
from runtime.world_model.s2_trace_plan_v2 import build_trace_plan, render_turn, validate_trace_plan
from runtime.world_model.s2_trace_fixtures_v2 import fixture_scenarios


OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v2_trace_plans'
CODE = [Path(__file__), *[ROOT / 'runtime/world_model' / name for name in (
    's2_trace_plan_v2.py', 's2_trace_plan_v2.schema.json', 's2_trace_policy_v2.py',
    's2_trace_tools_v2.py', 's2_trace_derivations_v2.py', 's2_trace_fixtures_v2.py')]]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inputs_and_bundle():
    inputs = Inputs(ROOT)
    inputs.read({'path': str(SPEC_PATH)})
    bundle = load_case_specs()
    for pin in bundle['metadata_input_pins']:
        inputs.verify(pin)
    for path in CODE:
        inputs.read({'path': str(path)})
    inputs.assert_unchanged()
    return inputs, bundle


def output_path(inputs, output):
    output = inputs.path(output)
    for protected in ('data/world_model_v4/corpora', 'data/world_model_v4/diagnostics/s2_v2_baseline',
                      'data/world_model_v4/diagnostics/s2_v2_conventions', 'data/world_model_v4/diagnostics/s2_v2_case_specs'):
        source = (ROOT / protected).resolve()
        require(not output.is_relative_to(source) and not source.is_relative_to(output), 'output overlaps immutable baseline artifacts')
    require(not any(path.is_relative_to(output) for path in inputs.verified), 'output overlaps pinned inputs')
    return output


def build(output=OUTPUT):
    inputs, bundle = inputs_and_bundle()
    output = output_path(inputs, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-trace-plans-', dir=output.parent) as temporary:
        staging = Path(temporary)
        examples, renders, summaries = [], [], []
        decisions, operations, families = Counter(), Counter(), Counter()
        for example in fixture_scenarios(bundle):
            require(example['name'] not in {item['fixture_name'] for item in examples}, 'duplicate fixture name')
            plan = build_trace_plan(example['task'], example['executor'], observations=example['observations'], bundle=bundle)
            examples.append({'fixture_name': example['name'], 'plan': plan})
            for index, turn in enumerate(plan['turns']):
                renders.append({'fixture_name': example['name'], 'plan_id': plan['plan_id'],
                                'turn_index': index, 'slots': render_turn(plan, index)})
                decisions[turn['decision']['kind']] += 1
                operations.update(node['operation'] for node in turn['derivations'])
            families[plan['task']['family']] += 1
            summaries.append({'fixture_name': example['name'], 'case_id': plan['case_id'], 'plan_id': plan['plan_id'],
                              'turns': len(plan['turns']), 'calls': len(plan['tool_events']),
                              'terminal_decision': plan['turns'][-1]['decision']})
        (staging / 'plans.jsonl').write_bytes(b''.join(encoded(item) for item in examples))
        (staging / 'rendered_turns.jsonl').write_bytes(b''.join(encoded(item) for item in renders))
        report = {'schema_version': 'mentor-rl-s2-trace-plan-examples-v2', 'case_spec_bundle_id': bundle['bundle_id'],
                  'baseline_id': bundle['baseline_id'], 'convention_audit_id': bundle['convention_audit_id'],
                  'scope': 'complete_training_fixtures_adapter_branches',
                  'production_qualified': False, 'independent_trace_validation': 'pending_step_5',
                  'corpus_candidate_predicates_checked': False, 'corpus_bodies_opened': False,
                  'corpus_rows_modified': 0, 'jobs_submitted': False,
                  'python_version': sys.version.split()[0], 'jsonschema_version': importlib.metadata.version('jsonschema'),
                  'input_pins': sorted([{'path': inputs.name(path), 'sha256': sha} for path, sha in inputs.verified.items()],
                                       key=lambda pin: pin['path']),
                  'family_examples': dict(families), 'turn_decisions': dict(decisions), 'derivation_operations': dict(operations),
                  'example_count': len(examples), 'turn_count': len(renders), 'examples': summaries,
                  'files': {name: artifact(staging / name) for name in ('plans.jsonl', 'rendered_turns.jsonl')}}
        report['build_id'] = fingerprint(report)
        (staging / 'manifest.json').write_bytes(encoded(report))
        inputs.assert_unchanged()
        publish(staging, output)
    return report


def check(output=OUTPUT):
    inputs, bundle = inputs_and_bundle()
    output = output_path(inputs, output)
    report, _ = inputs.json({'path': str(output / 'manifest.json')})
    require(report['build_id'] == fingerprint({key: value for key, value in report.items() if key != 'build_id'}),
            'trace-plan build identity differs')
    require(report['case_spec_bundle_id'] == bundle['bundle_id'], 'trace examples bind another case-spec bundle')
    expected_pins = sorted([{'path': inputs.name(path), 'sha256': sha} for path, sha in inputs.verified.items()
                            if path != output / 'manifest.json'], key=lambda pin: pin['path'])
    require(report['input_pins'] == expected_pins, 'trace-plan input pins differ from current metadata and code')
    require(set(report['files']) == {'plans.jsonl', 'rendered_turns.jsonl'}, 'trace artifacts are missing or unexpected')
    for name, expected in report['files'].items():
        require(name in ('plans.jsonl', 'rendered_turns.jsonl'), 'unexpected example artifact')
        require(artifact(inputs.path(output / name)) == expected, f'trace example artifact differs: {name}')
    # Re-execute original tools on the pinned complete fixtures. This is a
    # producer reproducibility check, not Step 5's independent validation.
    with tempfile.TemporaryDirectory(prefix='s2-trace-check-') as temporary:
        regenerated = Path(temporary) / 'examples'
        expected = build(regenerated)
        require(report == expected, 'trace manifest differs from fresh reference execution')
        for name in report['files']:
            require(artifact(inputs.path(output / name)) == artifact(regenerated / name),
                    f'trace example differs from fresh execution: {name}')
    inputs.assert_unchanged()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=OUTPUT)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    try:
        report = check(args.output_dir) if args.check else build(args.output_dir)
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(1, f'Trace plan build failed: {error}\n')
    print(json.dumps({key: report[key] for key in ('build_id', 'example_count', 'turn_count', 'family_examples', 'turn_decisions')}, indent=2))


if __name__ == '__main__':
    main()
