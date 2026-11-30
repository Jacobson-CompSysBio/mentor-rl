#!/usr/bin/env python3
"""Append source-bound literal pairs to an immutable expanded family2 pool.

The original candidate pool and its source pins remain unchanged. This additive
build authors only new editable S2.2.9 requests against existing protected S2.2.1
anchors, preserving every original candidate byte and all prior pair receipts.
"""

import argparse
from collections import Counter
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.build_world_model_s2_pairs_release import (
    CANDIDATES, bootstrap, candidate_output, progress, require, verify_family, verify_source_split,
)
from scripts.build_world_model_s2_8_trace_pilot import wire, without_thinking
from scripts.freeze_world_model_s2_baseline import artifact, publish
from runtime.world_model import s2_2_trace_rollout_v2 as adapter
from runtime.world_model.s2_allocation_v2 import row_features
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint
from runtime.world_model.s2_contrastive_v2 import (
    rebuild_partner, validate_pair, validate_source_row, applicability_report,
)
from runtime.world_model.s2_production_adapter import tokenize_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_3_tokens import load_tokenizer


COMPLETED = ROOT / 'data/world_model_v4/diagnostics/s2_v2_pairs_completed'


def complete_family(*, base_root=CANDIDATES, output_root=COMPLETED):
    from runtime.world_model.s2_pair_requests_minimal_v2 import apply_request
    output = candidate_output(output_root, 2)
    if output.exists():
        return verify_family(output)
    inputs, policy, baseline, bundle = bootstrap()
    base = inputs.path(base_root) / 's2_2'
    original = verify_family(base)
    require(original['family'] == 'S2.2' and original['baseline_id'] == baseline['baseline_id'],
            'completion requires the authenticated expanded S2.2 pool')
    original, parent_pin = inputs.json({'path': str(base / 'manifest.json')})
    for pin in original['input_pins']:
        inputs.verify(pin)
    for name, pin in original['files'].items():
        inputs.verify({'path': str(base / name), 'sha256': pin['sha256']})
    inputs.read({'path': str(Path(__file__))})
    inputs.read({'path': str(ROOT / 'runtime/world_model/s2_pair_requests_minimal_v2.py')})
    context = adapter.prepare_context(baseline, bundle)
    for path, digest in context['_rollout_inputs'].verified.items():
        inputs.verify({'path': str(path), 'sha256': digest})
    tokenizer = load_tokenizer(baseline['tokenizer'])
    identities, row_ids, template = set(), set(), None
    for line in (base / 'rows.jsonl').open('rb'):
        row = json.loads(line)
        row_ids.add(row['row_id'])
        identities.add(model_trace_sha256(row))
        if template is None and row['metadata']['catalog_case_id'] == 'S2.2.9':
            template = row
    require(template is not None, 'missing native bounded request template')
    pairs = [json.loads(line) for line in (base / 'pairs.jsonl').read_bytes().splitlines()]
    require(not any(pair['dimension'] == 'complete_vs_bounded' for pair in pairs),
            'completion expects an explicitly uncovered bounded category')
    seen_pairs = {tuple(sorted(pair['model_trace_sha256'])) for pair in pairs}
    seen_plans = {json.loads(line)['plan']['plan_id'] for line in (base / 'plans.jsonl').open('rb')}
    required = policy['contrastive']['minimum_pairs_per_family_per_applicable_dimension']
    added, attempted, rejected = 0, 0, Counter()
    counts = Counter(original['candidate_counts'])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-literal-completion-', dir=output.parent) as temporary:
        staging = Path(temporary)
        for name in original['files']:
            shutil.copyfile(base / name, staging / name)
        with (staging / 'rows.jsonl').open('ab') as rows, (staging / 'row_checks.jsonl').open('ab') as checks, \
                (staging / 'candidates.jsonl').open('ab') as descriptors, (staging / 'plans.jsonl').open('ab') as plans:
            for raw_anchor in (base / 'rows.jsonl').open('rb'):
                anchor = json.loads(raw_anchor)
                if anchor['metadata']['catalog_case_id'] != 'S2.2.1':
                    continue
                # This explicit reviewed clause is the additive authoring
                # contract; other frozen request templates remain untouched.
                if 'Find the full set of layers' not in anchor['messages'][2]['content']:
                    continue
                attempted += 1
                source = rebuild_partner(anchor, template, context, selector='mode')
                validate_source_row(anchor, context)
                validate_source_row(source, context)
                proof = verify_source_split(source)
                adapted = adapter.adapt_row(source, context, bundle)
                require(encoded(without_thinking(source)) == encoded(without_thinking(adapted['row'])),
                        'source adaptation changed non-reasoning fields')
                revised, overlay = apply_request(adapted['row'], adapted['plan'], anchor)
                identity = model_trace_sha256(revised)
                if identity in identities or revised['row_id'] in row_ids:
                    rejected['duplicate_candidate'] += 1
                    continue
                tokenized = tokenize_row(revised, tokenizer, expected_split='train',
                                         contract_routes=baseline['contract_routes'])
                pair = validate_pair(anchor, revised,
                    {'dimension': 'complete_vs_bounded', 'selector': 'mode'}, bundle)
                pair.update(native_constructor_reexecuted=True, anchor_source_replayed=True)
                pair['pair_id'] = fingerprint({key: value for key, value in pair.items() if key != 'pair_id'})
                model_pair = tuple(sorted(pair['model_trace_sha256']))
                require(model_pair not in seen_pairs, 'completion repeats a retained model pair')
                raw = wire(revised)
                check = {'row_id': revised['row_id'], 'case_id': 'S2.2.9', 'disposition': 'editable',
                         'output_raw_sha256': hashlib.sha256(raw).hexdigest(), 'model_trace_sha256': identity,
                         'plan_id': adapted['plan']['plan_id'], 'independent_validation': adapted['validation'],
                         'source_predicate_checked': True, 'original_family_validator_passed': False,
                         'source_row_original_family_validator_passed': True,
                         'minimal_request_overlay_validation': overlay, **proof,
                         'supervision_checked': True, 'truncation_applied': False,
                         'revised_tokens': len(tokenized['input_ids']),
                         'assistant_tokens': sum(tokenized['completion_mask']),
                         'lineage': {'kind': 'contrastive_minimal_partner',
                                     'generator_row_sha256': hashlib.sha256(wire(source)).hexdigest()}}
                descriptor = row_features(revised, adapted['plan'])
                descriptor.update(disposition='editable', existing=False, model_trace_sha256=identity,
                                  byte_offset=rows.tell(), byte_length=len(raw))
                rows.write(raw)
                checks.write(encoded(check))
                descriptors.write(encoded(descriptor))
                if adapted['plan']['plan_id'] not in seen_plans:
                    plans.write(encoded({'plan': adapted['plan'], 'independent_validation': adapted['validation']}))
                    seen_plans.add(adapted['plan']['plan_id'])
                identities.add(identity)
                row_ids.add(revised['row_id'])
                seen_pairs.add(model_pair)
                pairs.append(pair)
                counts['S2.2.9'] += 1
                added += 1
                if added % 8 == 0:
                    progress(f'S2.2: {added} source-bound literal bounded pairs qualified')
                if added == required:
                    break
        require(added == required, f'bounded literal completion underfilled: {added}/{required}')
        (staging / 'pairs.jsonl').write_bytes(b''.join(encoded(pair) for pair in pairs))
        diagnostics = json.loads((base / 'pair_diagnostics.json').read_bytes())
        diagnostics['counts'].append({'family': 'S2.2', 'dimension': 'complete_vs_bounded', 'pairs': added})
        diagnostics['counts'].sort(key=lambda item: (item['family'], item['dimension']))
        diagnostics['literal_completion'] = {'attempted': attempted, 'accepted': added,
                                             'rejected': dict(rejected), 'protected_anchor_bytes_changed': False}
        diagnostics['applicability'] = applicability_report(bundle, 'S2.2', diagnostics)
        (staging / 'pair_diagnostics.json').write_bytes(encoded(diagnostics))
        report = deepcopy(original)
        report.pop('build_id')
        report.update(parent_candidate=parent_pin, candidate_counts=dict(counts), pair_count=len(pairs),
                      input_pins=sorted([{'path': inputs.name(path), 'sha256': digest}
                                         for path, digest in inputs.verified.items()], key=lambda item: item['path']),
                      files={name: artifact(staging / name) for name in original['files']})
        report['added_rows']['contrastive_minimal_partner'] = added
        report['build_id'] = fingerprint(report)
        (staging / 'manifest.json').write_bytes(encoded(report))
        inputs.assert_unchanged()
        publish(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-root', type=Path, default=CANDIDATES)
    parser.add_argument('--candidate-root', type=Path, default=COMPLETED)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        output = candidate_output(args.candidate_root, 2)
        expected = verify_family(output)
        with tempfile.TemporaryDirectory(prefix='s2_v2_pairs_check_minimal_', dir=output.parent.parent) as temporary:
            report = complete_family(base_root=args.base_root, output_root=Path(temporary))
            require(report == expected, 'literal completion manifest differs on fresh rebuild')
            for name in report['files']:
                require(artifact(output / name) == artifact(Path(temporary) / 's2_2' / name),
                        'literal completion artifact differs on fresh rebuild: ' + name)
    else:
        report = complete_family(base_root=args.base_root, output_root=args.candidate_root)
    print(json.dumps({key: report[key] for key in ('family', 'build_id', 'candidate_counts', 'pair_count', 'added_rows')}, indent=2))


if __name__ == '__main__':
    main()
