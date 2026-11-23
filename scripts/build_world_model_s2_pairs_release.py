#!/usr/bin/env python3
"""Build source-checked contrastive/expanded S2 candidates and the v2 corpus.

Uses only frozen training rows and native source contexts. Historical release
policies, source generators, validators, and evaluator artifacts stay untouched.
Family builds are resumable immutable artifacts; assembly is a separate phase.
"""

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish
from scripts.build_world_model_s2_8_trace_pilot import wire, without_thinking
from scripts.build_world_model_s2_family_rollout import code_dependencies
from scripts.build_world_model_s2_production_v2 import generator_module
from runtime.world_model.s2_case_specs_v2 import load_case_specs, encoded, fingerprint, case_order, selector_values
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_production_adapter import flatten_row, tokenize_row
from runtime.world_model.s2_3_tokens import load_tokenizer

POLICY = ROOT / 'config/world_model_s2_release_v2_pairs.json'
CANDIDATES = ROOT / 'data/world_model_v4/diagnostics/s2_v2_pairs_candidates'
OUTPUT = ROOT / 'data/world_model_v4/corpora/s2_production_v2_8k'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def progress(message):
    print(message, file=sys.stderr, flush=True)


def candidate_output(output_root, number):
    inputs = Inputs(ROOT)
    parent = inputs.path(output_root)
    diagnostics = (ROOT / 'data/world_model_v4/diagnostics').resolve()
    require(parent.parent == diagnostics and parent.name.startswith('s2_v2_pairs_'),
            'candidate output must be a dedicated s2_v2_pairs_* diagnostics directory')
    output = inputs.path(parent / f's2_{number}')
    require(output.parent == parent, 'candidate output escapes its dedicated destination')
    return output


def verify_source_split(row):
    """Recompute the frozen source assignment independently of declared split."""
    from runtime.world_model.s2_corpus import _pair_group, digest
    from runtime.world_model.s2_3_corpus import gene_group
    meta = row['metadata']
    number, seed = int(meta['question_family'].split('.')[1]), meta['selection_seed']
    if number == 13 and meta.get('category') == 'family_capability':
        unit, split = digest(['S2.13.family', meta['layer_family']]), 'train'
    elif number in (1, 2, 13):
        unit, split = _pair_group(tuple(meta['gene_ids']), seed)
    elif number in (3, 4, 5, 8, 12):
        unit, split = gene_group(meta['gene_id'], seed)
    else:
        if number == 7:
            roles = [(q['gene_id'], q['direction']) for q in meta['queries']]
            genes = [q[0] for q in roles]
        else:
            genes = meta['gene_ids']
        splits = {gene_group(gene, seed)[1] for gene in genes}
        require(not splits or splits == {'train'}, 'new source subjects cross or leave the fixed training split')
        split = 'train'
        if number == 7:
            unit = digest({'seed': seed, 'split': split, 'layer_id': meta['layer_id'], 'queries': sorted(roles)})
        elif number == 11:
            unit = digest({'seed': seed, 'gene_ids': sorted(set(genes))})
        else:
            unit = digest({'seed': seed, 'split': split, 'layer_id': meta['layer_id'], 'gene_ids': sorted(set(genes))})
    require(split == 'train' and meta['split'] == split and meta['split_unit'] == unit,
            'new candidate differs from its original source split/group assignment')
    return {'source_split_verified': True, 'source_split': split, 'split_unit': unit}


def bootstrap():
    inputs = Inputs(ROOT)
    policy, _ = inputs.json({'path': str(POLICY)})
    inputs.verify(policy['supersedes'])
    require(policy['schema_version'] == 'mentor-rl-s2-release-policy-v2-pairs'
            and policy['rewrites']['required_for_current_release'] is False,
            'current build requires the user-amended pair/expansion scope')
    for exception in policy['contrastive'].get('deferred_cells', ()):
        require((exception['family'], exception['dimension']) == ('S2.4', 'complete_vs_bounded')
                and exception['authorization'] == 'Defer this category and build v2'
                and exception['deferred_to'] == 'next_version', 'unauthorized contrast deferral')
        inputs.verify(exception['evidence'])
    bundle = load_case_specs()
    baseline, _ = inputs.json(bundle['baseline'])
    require(baseline['baseline_id'] == bundle['baseline_id'], 'baseline binding differs')
    for pin in bundle['metadata_input_pins']:
        inputs.verify(pin)
    return inputs, policy, baseline, bundle


class Pool:
    """Disk-backed random access without retaining whole family corpora in RAM."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute('CREATE TABLE rows (ordinal INTEGER PRIMARY KEY, id TEXT UNIQUE, identity TEXT UNIQUE, '
                        'case_id TEXT, raw BLOB, receipt TEXT, descriptor TEXT, original INTEGER)')
        self.db.execute('CREATE INDEX cases ON rows(case_id)')

    def add(self, raw, check, descriptor, *, original=False):
        key, identity = descriptor['row_id'], check['model_trace_sha256']
        previous = self.db.execute('SELECT id,case_id,raw,identity FROM rows WHERE id=? OR identity=?', (key, identity)).fetchone()
        if previous:
            require(previous[1] == descriptor['case_id'], 'candidate identity collides across cases')
            if previous[0] == key:
                require(previous[2] == raw and previous[3] == identity,
                        'candidate row ID was reused for changed bytes or model identity')
            return previous[0], False
        self.db.execute('INSERT INTO rows(id,identity,case_id,raw,receipt,descriptor,original) VALUES(?,?,?,?,?,?,?)',
                        (key, identity, descriptor['case_id'], raw, json.dumps(check), json.dumps(descriptor), int(original)))
        return key, True

    def get(self, key):
        result = self.db.execute('SELECT raw,receipt,descriptor FROM rows WHERE id=?', (key,)).fetchone()
        require(result is not None, 'missing retained candidate: ' + key)
        return json.loads(result[0]), json.loads(result[1]), json.loads(result[2])

    def rows(self, *, original_only=False):
        upper = self.db.execute('SELECT MAX(ordinal) FROM rows').fetchone()[0] or 0
        query = 'SELECT raw FROM rows WHERE ordinal<=?' + (' AND original=1' if original_only else '') + ' ORDER BY ordinal'
        for (raw,) in self.db.execute(query, (upper,)):
            yield json.loads(raw)

    def count(self, case):
        return self.db.execute('SELECT COUNT(*) FROM rows WHERE case_id=?', (case,)).fetchone()[0]

    def close(self):
        self.db.close()


def seed_training_only(context, family, pool):
    """Avoid the historical 7–10 seed loader, which also opens held-out rows."""
    if int(family.split('.')[1]) not in (7, 8, 9, 10):
        return
    from runtime.world_model import s2_production_cases_7_10 as producer
    producer.prepare_context(context, family)
    seeds = defaultdict(dict)
    for row in pool.rows(original_only=True):
        producer._add_seed(seeds, row['metadata']['catalog_case_id'], row, context)
    context['_production_seed_pools'][family] = seeds


def load_originals(inputs, baseline, family, directory, pool, staging, *, alternate_templates=None):
    from runtime.world_model.s2_allocation_v2 import row_features, plan_features
    manifest, _ = inputs.json({'path': str(directory / 'manifest.json')})
    require(manifest['full_family_rollout_complete'] and manifest['baseline_id'] == baseline['baseline_id'],
            'family rollout is incomplete or detached')
    require(manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}),
            'family manifest identity differs')
    for name, pin in manifest['files'].items():
        inputs.verify({'path': str(directory / name), 'sha256': pin['sha256']})
    for pin in manifest['input_pins']:
        inputs.verify(pin)
    plans = {}
    with (directory / 'plans.jsonl').open() as stream:
        for line in stream:
            plan = json.loads(line)['plan']
            plans[plan['plan_id']] = plan_features(plan)
    templates, source_count = {}, 0
    template_profiles = defaultdict(set)
    with (directory / 'rows.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            check, row = json.loads(line), json.loads(raw)
            require(hashlib.sha256(raw).hexdigest() == check['output_raw_sha256']
                    and model_trace_sha256(row) == check['model_trace_sha256'], 'actual frozen family row differs')
            meta = row['metadata']
            descriptor = row_features(row, plans.get(check.get('plan_id')))
            descriptor.update(disposition=check['disposition'], existing=True,
                              model_trace_sha256=check['model_trace_sha256'])
            check['lineage'] = {'kind': 'frozen_family_candidate', 'family_build_id': manifest['build_id']}
            _, added = pool.add(raw, check, descriptor, original=True)
            require(added, 'duplicate frozen family candidate')
            templates.setdefault(meta['catalog_case_id'], row)
            if alternate_templates is not None:
                profile = fingerprint({'selectors': selector_values(row), 'directions': meta.get('directions')})
                if profile not in template_profiles[meta['catalog_case_id']]:
                    template_profiles[meta['catalog_case_id']].add(profile)
                    alternate_templates.setdefault(meta['catalog_case_id'], []).append(row)
            source_count += 1
    require(source_count == manifest['training_rows'], 'family candidate coverage differs')
    pool.db.commit()
    progress(f'{family}: loaded {source_count} immutable original candidates')
    return templates, manifest


def build_family(number, *, target_per_case=1024, output_root=CANDIDATES):
    from runtime.world_model.s2_allocation_v2 import row_features
    from runtime.world_model.s2_contrastive_v2 import iter_pairs, validate_pair
    require(number in range(1, 14) and 512 <= target_per_case <= 1024 and target_per_case % 16 == 0,
            'invalid family or candidate-pool target')
    family = f'S2.{number}'
    output = candidate_output(output_root, number)
    if output.exists():
        return verify_family(output)
    inputs, policy, baseline, bundle = bootstrap()
    module = importlib.import_module(f'runtime.world_model.s2_{number}_trace_rollout_v2')
    generator = generator_module(number)
    for path in sorted(set(code_dependencies(module)) | set(code_dependencies(generator))):
        inputs.read({'path': str(path)})
    frozen_pins = {pin['path']: pin for pin in baseline['historical_dependency_pins']}
    for path in getattr(generator, 'INPUT_PATHS', ()):
        require(path in frozen_pins, 'generator resource lacks a frozen baseline pin: ' + path)
        inputs.verify(frozen_pins[path])
    for name in ('s2_contrastive_v2.py', 's2_contrastive_s2_3_v2.py', 's2_contrastive_s2_4_v2.py',
                 's2_contrastive_s2_5_v2.py', 's2_contrastive_s2_7_v2.py',
                 's2_pair_requests_v2.py', 's2_allocation_v2.py'):
        inputs.read({'path': str(ROOT / 'runtime/world_model' / name)})
    inputs.read({'path': str(Path(__file__))})
    output.parent.mkdir(parents=True, exist_ok=True)
    original = ROOT / f'data/world_model_v4/diagnostics/s2_v2_s2_{number}_rollout'
    with tempfile.TemporaryDirectory(prefix=f'.s2-{number}-pairs-', dir=output.parent) as temp:
        staging = Path(temp)
        pool = Pool(staging / 'pool.sqlite')
        alternate_templates = {}
        templates, original_manifest = load_originals(inputs, baseline, family, original, pool, staging,
                                                       alternate_templates=alternate_templates)
        context = module.prepare_context(baseline, bundle)
        context['_contrastive_templates'] = alternate_templates
        for path, digest in context.get('_rollout_inputs', context.get('_pilot_inputs')).verified.items():
            inputs.verify({'path': str(path), 'sha256': digest})
        seed_training_only(context, family, pool)
        tokenizer = load_tokenizer(baseline['tokenizer'])
        rejected, stats, seen_plans = Counter(), Counter(), set()
        plans_out = (staging / 'plans.jsonl').open('wb')

        def add_candidate(row, *, origin, canonical_request=False):
            meta = row['metadata']
            require(meta['split'] == 'train' and meta['question_family'] == family
                    and meta['catalog_case_id'] in module.CASE_IDS
                    and meta['selection_seed'] == context['seed'], 'new row escapes editable training scope or pinned seed')
            split_proof = verify_source_split(row)
            previous = pool.db.execute('SELECT id,raw FROM rows WHERE id=?', (row['row_id'],)).fetchone()
            if previous and not canonical_request:
                require(encoded(without_thinking(json.loads(previous[1]))) == encoded(without_thinking(row)),
                        'generated row reuses an ID for changed fields')
                return previous[0]
            result = module.adapt_row(row, context, bundle)
            revised, plan = result['row'], result['plan']
            require(encoded(without_thinking(row)) == encoded(without_thinking(revised)), 'adapter changed approved semantics')
            overlay = None
            if canonical_request:
                from runtime.world_model.s2_pair_requests_v2 import apply_request
                revised, overlay = apply_request(revised, plan)
            identity = model_trace_sha256(revised)
            previous = pool.db.execute('SELECT id,case_id FROM rows WHERE identity=?', (identity,)).fetchone()
            if previous:
                if previous[1] != meta['catalog_case_id']:
                    rejected['model_identity_used_by_another_case'] += 1
                    return None
                return previous[0]
            try:
                tokenized = tokenize_row(revised, tokenizer, expected_split='train', contract_routes=baseline['contract_routes'])
            except ValueError as error:
                # Only length is a candidate filter; malformed supervision or
                # semantics is a failed build, never silently discarded.
                if str(error) == 'invalid complete production trace length or assistant supervision':
                    from runtime.world_model.s2_3_tokens import tokenize_trace
                    measured = tokenize_trace(revised, tokenizer)
                    ids, mask = measured['input_ids'], measured['completion_mask']
                    if (len(ids) > 8192 and len(mask) == len(ids) and any(mask)
                            and all(type(flag) is int and flag in (0, 1) for flag in mask)
                            and all(type(token) is int and token >= 0 for token in ids)):
                        rejected['overlength'] += 1
                        return None
                raise
            raw = wire(revised)
            check = {'row_id': revised['row_id'], 'case_id': meta['catalog_case_id'], 'disposition': 'editable',
                     'output_raw_sha256': hashlib.sha256(raw).hexdigest(), 'model_trace_sha256': identity,
                     'plan_id': plan['plan_id'], 'independent_validation': result['validation'],
                     'source_predicate_checked': True, 'original_family_validator_passed': not canonical_request,
                     **split_proof,
                     'supervision_checked': True, 'truncation_applied': False,
                     'revised_tokens': len(tokenized['input_ids']), 'assistant_tokens': sum(tokenized['completion_mask']),
                     'lineage': {'kind': origin, 'generator_row_sha256': hashlib.sha256(wire(row)).hexdigest()}}
            if overlay is not None:
                check.update(source_row_original_family_validator_passed=True, request_overlay_validation=overlay)
            descriptor = row_features(revised, plan)
            descriptor.update(disposition='editable', existing=False, model_trace_sha256=identity)
            key, added = pool.add(raw, check, descriptor)
            if added:
                stats[origin] += 1
                if plan['plan_id'] not in seen_plans:
                    plans_out.write(encoded({'plan': plan, 'independent_validation': result['validation']}))
                    seen_plans.add(plan['plan_id'])
            return key

        progress(f'{family}: generating independently checked expansion candidates before pairing')
        for case in sorted(module.CASE_IDS, key=case_order):
            before = pool.count(case)
            if before >= target_per_case:
                continue
            for candidate in generator.production_candidates(case, context, split='train'):
                if pool.count(case) >= target_per_case:
                    break
                add_candidate(candidate, origin='source_expansion')
            progress(f'{case}: {pool.count(case)} available rows ({before} before expansion)')
            pool.db.commit()

        pairs, pair_diagnostics, pair_ids, pair_models = [], {}, set(), set()

        def accept_partner(anchor_id, candidate, proposal):
            canonical = proposal.get('_canonical_request_pair', False)
            if canonical:
                anchor_source = proposal.get('_anchor_candidate')
                if anchor_source is None:
                    anchor_source = pool.get(anchor_id)[0]
                anchor_id = add_candidate(anchor_source, origin='contrastive_anchor', canonical_request=True)
                if anchor_id is None:
                    return False
            key = add_candidate(candidate, origin='contrastive_partner', canonical_request=canonical)
            if key is None:
                return False
            anchor, _, _ = pool.get(anchor_id)
            partner, _, _ = pool.get(key)
            receipt = validate_pair(anchor, partner, proposal, bundle)
            receipt['native_constructor_reexecuted'] = True
            receipt['anchor_source_replayed'] = proposal['anchor_source_replayed']
            receipt['pair_id'] = fingerprint({k: v for k, v in receipt.items() if k != 'pair_id'})
            model_pair = (receipt['family'], receipt['dimension'], tuple(sorted(receipt['model_trace_sha256'])))
            if receipt['pair_id'] not in pair_ids and model_pair not in pair_models:
                pairs.append(receipt)
                pair_ids.add(receipt['pair_id'])
                pair_models.add(model_pair)
                if len(pairs) % 16 == 0:
                    progress(f'{family}: accepted {len(pairs)} pairs through independent source and token checks')
                return True
            return False

        for _ in iter_pairs(pool.rows(), context, bundle,
                templates_by_case=templates, min_pairs=policy['contrastive']['minimum_pairs_per_family_per_applicable_dimension'],
                diagnostics=pair_diagnostics, accept_partner=accept_partner,
                deferred_cells={(item['family'], item['dimension'])
                                for item in policy['contrastive'].get('deferred_cells', ())}):
            pass
        progress(f'{family}: {len(pairs)} source-executed minimal pairs; publishing qualified candidate pool')
        plans_out.close()
        with (staging / 'rows.jsonl').open('wb') as rows, (staging / 'row_checks.jsonl').open('wb') as checks, \
                (staging / 'candidates.jsonl').open('wb') as descriptors:
            for raw, check, descriptor in pool.db.execute('SELECT raw,receipt,descriptor FROM rows ORDER BY ordinal'):
                descriptor = json.loads(descriptor)
                descriptor.update(byte_offset=rows.tell(), byte_length=len(raw))
                rows.write(raw)
                checks.write(encoded(json.loads(check)))
                descriptors.write(encoded(descriptor))
        counts = {case: count for case, count in pool.db.execute('SELECT case_id,COUNT(*) FROM rows GROUP BY case_id')}
        pool.close()
        (staging / 'pool.sqlite').unlink()
        (staging / 'pairs.jsonl').write_bytes(b''.join(encoded(pair) for pair in pairs))
        (staging / 'pair_diagnostics.json').write_bytes(encoded(pair_diagnostics))
        inputs.assert_unchanged()
        names = ('rows.jsonl', 'row_checks.jsonl', 'candidates.jsonl', 'plans.jsonl', 'pairs.jsonl', 'pair_diagnostics.json')
        report = {'schema_version': 'mentor-rl-s2-pairs-candidates-v2', 'family': family,
                  'baseline_id': baseline['baseline_id'], 'case_spec_bundle_id': bundle['bundle_id'],
                  'original_family_build_id': original_manifest['build_id'], 'target_per_case': target_per_case,
                  'candidate_counts': counts, 'pair_count': len(pairs), 'added_rows': dict(stats),
                  'rejections': dict(rejected), 'heldout_bodies_opened': False, 'jobs_submitted': False,
                  'package_versions': {'python': sys.version.split()[0], **{name: importlib.metadata.version(name)
                                       for name in ('transformers', 'tokenizers', 'jinja2', 'jsonschema')}},
                  'files': {name: artifact(staging / name) for name in names},
                  'input_pins': sorted([{'path': inputs.name(path), 'sha256': digest}
                                        for path, digest in inputs.verified.items()], key=lambda p: p['path'])}
        report['build_id'] = fingerprint(report)
        (staging / 'manifest.json').write_bytes(encoded(report))
        inputs.assert_unchanged()
        publish(staging, output)
    return report


def verify_family(output):
    inputs = Inputs(ROOT)
    report, _ = inputs.json({'path': str(output / 'manifest.json')})
    require(report['build_id'] == fingerprint({k: v for k, v in report.items() if k != 'build_id'}),
            'candidate family manifest identity differs')
    for pin in report['input_pins']:
        inputs.verify(pin)
    for name, expected in report['files'].items():
        require(artifact(inputs.path(output / name)) == expected, 'candidate family artifact changed: ' + name)
    inputs.assert_unchanged()
    return report


def check_family(number, *, output_root=CANDIDATES):
    """Reexecute generation/validation and compare every candidate artifact."""
    output = candidate_output(output_root, number)
    expected = verify_family(output)
    with tempfile.TemporaryDirectory(prefix='s2_v2_pairs_check_', dir=output.parent.parent) as temporary:
        regenerated = Path(temporary)
        actual = build_family(number, target_per_case=expected['target_per_case'], output_root=regenerated)
        require(actual == expected, 'candidate manifest differs from fresh source execution')
        for name in expected['files']:
            require(artifact(output / name) == artifact(regenerated / f's2_{number}' / name),
                    'candidate artifact differs from fresh source execution: ' + name)
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--family', type=int)
    parser.add_argument('--target-per-case', type=int, default=1024)
    parser.add_argument('--candidate-root', type=Path, default=CANDIDATES)
    parser.add_argument('--check', action='store_true', help='fresh source rebuild and exact immutable artifact comparison')
    args = parser.parse_args()
    require(args.family is not None, 'select a family')
    report = (check_family(args.family, output_root=args.candidate_root) if args.check else
              build_family(args.family, target_per_case=args.target_per_case, output_root=args.candidate_root))
    print(json.dumps({k: report[k] for k in ('family', 'build_id', 'candidate_counts', 'pair_count', 'added_rows')}, indent=2))


if __name__ == '__main__':
    main()
