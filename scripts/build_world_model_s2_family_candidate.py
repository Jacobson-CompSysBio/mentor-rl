#!/usr/bin/env python3
"""Build one config-selected S2 family candidate with native source replay.

The config pins existing train/validation family rows, a renderer, quotas, and
an optional bounded replacement of training rows by fresh native facts. Held-out
questions and targets are preserved. This produces an ingredient for a later
corpus assembly, never a training submission or a promotion decision.

    python scripts/build_world_model_s2_family_candidate.py --config CONFIG --workers 8
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from runtime.world_model.s2_reasoning_checks_v4 import constant_characters, unseen_values
from scripts.audit_world_model_s2_gold_budgets_v3 import distribution, measure_row
from scripts.build_world_model_s2_reasoning_v3 import without_thinking
from scripts.freeze_world_model_s2_baseline import artifact, publish


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checked_path(value):
    path = (ROOT / value).resolve()
    require(path.is_relative_to(ROOT), 'candidate path escapes the repository')
    require('/eval/' not in str(path) and path.name != 'test.jsonl', 'test bodies are sealed')
    return path


def pinned(reference):
    path = checked_path(reference['path'])
    require(artifact(path)['sha256'] == reference['sha256'], f'input changed: {reference["path"]}')
    return path


def read_rows(path, family, split, quotas):
    rows = [json.loads(line) for line in path.open()]
    counts = Counter(row['metadata']['catalog_case_id'] for row in rows)
    require(counts == Counter(quotas), f'{split} source quotas differ from config')
    require(all(row['metadata']['split'] == split and row['metadata']['question_family'] == family for row in rows),
            'a source row changed family or split')
    return rows


def _render(job):
    original, candidate = job
    failure = None
    for source in ([candidate, original] if candidate is not None else [original]):
        try:
            row, plan = _renderer.adapt_row(source, _context, _bundle, _cache)
            require(without_thinking(row) == without_thinking(source), 'renderer changed a non-reasoning field')
            leaks = unseen_values(row)
            require(not leaks, f'unseen reasoning values: {leaks[:3]}')
            measurement = deepcopy(row)
            measurement['metadata']['split'] = 'train'  # Token counting only; published split is retained.
            budget = measure_row(measurement, _tokenizer)
            require(not budget['violations'], 'gold token budget: ' + ', '.join(budget['violations']))
            return row, budget, plan['plan_id'], candidate is not None and source is candidate, failure
        except (ValueError, KeyError, TypeError, AssertionError) as error:
            if candidate is None or source is original:
                raise
            failure = f'{type(error).__name__}: {error}'
    raise AssertionError('no candidate or source row rendered')


def build(config_path, workers, *, family=None, promotion_config=None):
    global _renderer, _context, _bundle, _cache, _tokenizer
    require(workers > 0, 'worker count must be positive')
    config_path = checked_path(config_path)
    config = json.loads(config_path.read_text())
    if config['schema_version'] == 'mentor-rl-s2-lattice-candidate-config-v1':
        from runtime.world_model.s2_lattice_corpus import build_candidates
        promotion = checked_path(promotion_config) if promotion_config else None
        return build_candidates(config_path, workers, ROOT, only_family=family, promotion_path=promotion)
    require(promotion_config is None, '--promotion-config requires a multi-family lattice config')
    require(family is None, '--family is supported by the multi-family lattice config')
    require(config['schema_version'] == 'mentor-rl-s2-family-candidate-config-v1', 'unsupported candidate config')
    if 'context_lattice' in config:
        require(config['family'] == 'S2.1', 'lattice execution is currently implemented for S2.1')
        from runtime.world_model.s2_edge_corpus import build_lattice_candidate
        return build_lattice_candidate(config_path, workers, ROOT)
    if 'source_foundation' in config:
        module = {'S2.1': 'runtime.world_model.s2_edge_corpus',
                  'S2.4': 'runtime.world_model.s2_full_source_corpus',
                  'S2.7': 'runtime.world_model.s2_shared_neighbor_corpus'}.get(config['family'], 'runtime.world_model.source_family_corpus')
        require(module is not None, 'unsupported full-source family')
        return importlib.import_module(module).build_candidate(config_path, workers, ROOT)
    family = config['family']
    _renderer = importlib.import_module(config['renderer'])
    implementation_paths = {Path(__file__), Path(_renderer.__file__)}
    for name in ('runtime.world_model.s2_4_reasoning_v3', 'runtime.world_model.s2_validation_reasoning_v3',
                 'runtime.world_model.s2_contrastive_v2', 'runtime.world_model.s2_reasoning_checks_v4',
                 'runtime.world_model.s2_3_tokens', 'scripts.audit_world_model_s2_gold_budgets_v3'):
        module = importlib.import_module(name)
        implementation_paths.add(Path(module.__file__))
    implementation_hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in implementation_paths}
    _bundle = load_case_specs(pinned(config['case_specs']))
    baseline_path = pinned(_bundle['baseline'])
    baseline = json.loads(baseline_path.read_text())
    require(set(config['quotas']['train']) == set(config['quotas']['validation']) == set(_renderer.CASE_IDS),
            'config must cover every retained family type')
    sources = {split: pinned(pin) for split, pin in config['sources'].items()}
    rows = {split: read_rows(sources[split], family, split, config['quotas'][split])
            for split in ('train', 'validation')}
    _context = _renderer.prepare_context(baseline, _bundle)
    _cache, _tokenizer = {}, load_tokenizer(baseline['tokenizer'])
    replacements, proposed = {}, Counter()
    protection = config.get('preserve_source_changes')
    protected = {json.loads(line)['new_row_id'] for line in pinned(protection).open()} if protection else set()
    options = config.get('replacements')
    if options:
        for case in _renderer.CASE_IDS:
            if case in options['preserve_cases']:
                continue
            slots = [i for i, row in enumerate(rows['train']) if row['metadata']['catalog_case_id'] == case]
            seen = {_renderer.semantic_key(rows['train'][i]) for i in slots}
            slots = [i for i in slots if rows['train'][i]['row_id'] not in protected]
            slots.sort(key=lambda i: fingerprint([options['seed'], rows['train'][i]['row_id']]))
            limit = min(options['maximum_per_type'], len(slots))
            allowed = set()
            templates = [rows['train'][i] for i, row in enumerate(rows['train'])
                         if row['metadata']['catalog_case_id'] == case]
            if limit == 0:
                continue
            for candidate in _renderer.replacement_candidates(case, _context, options, templates):
                key = _renderer.semantic_key(candidate)
                if key in seen or model_trace_sha256(candidate) in allowed:
                    continue
                # All phrasings for new subject/scope units are eligible; original units stay out.
                allowed.add(model_trace_sha256(candidate))
                replacements[slots[proposed[case]]] = candidate
                proposed[case] += 1
                if proposed[case] == limit:
                    break
            print(f'{case}: proposed {proposed[case]} fresh training rows (cap {limit}).', flush=True)
    output = checked_path(config['output'])
    output.parent.mkdir(parents=True, exist_ok=True)
    summary, preview, rejects = {}, {}, Counter()
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        staging = Path(temporary)
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
            for split in ('train', 'validation'):
                counts, accepted = Counter(), Counter()
                identities, row_ids = set(), set()
                measures = defaultdict(lambda: defaultdict(list))
                source_units, output_units = defaultdict(set), defaultdict(set)
                before_digest, after_digest = hashlib.sha256(), hashlib.sha256()
                jobs = [(row, replacements.get(i) if split == 'train' else None) for i, row in enumerate(rows[split])]
                with (staging / (split + '.jsonl')).open('wb') as destination, \
                        (staging / (split + '_checks.jsonl')).open('wb') as checks:
                    for i, (row, budget, plan_id, replaced, failure) in enumerate(pool.map(_render, jobs, chunksize=16)):
                        old = rows[split][i]
                        case = row['metadata']['catalog_case_id']
                        require(case == old['metadata']['catalog_case_id'], 'replacement changed case quota')
                        require(row['metadata']['split'] == split, 'renderer changed published split')
                        identity = model_trace_sha256(row)
                        require(identity not in identities and row['row_id'] not in row_ids, 'duplicate row or model trace')
                        identities.add(identity)
                        row_ids.add(row['row_id'])
                        flatten_row(row, expected_split=split, contract_routes=baseline['contract_routes'])
                        before = encoded(without_thinking(old))
                        after = encoded(without_thinking(row))
                        before_digest.update(before)
                        after_digest.update(after)
                        if not replaced:
                            require(before == after, 'an unreplaced row changed its question, evidence or target')
                        counts[case] += 1
                        accepted[case] += replaced
                        if failure:
                            rejects[failure] += 1
                        source_units[case].add(_renderer.semantic_key(old))
                        output_units[case].add(_renderer.semantic_key(row))
                        for name in ('training_tokens',):
                            measures[case][name].append(budget[name])
                        measures[case]['reasoning_characters_before'].append(sum(len(m.get('thinking', '')) for m in old['messages']))
                        measures[case]['reasoning_characters_after'].append(sum(len(m.get('thinking', '')) for m in row['messages']))
                        constant, total = constant_characters(row)
                        measures[case]['constant_sentence_share'].append(constant / total if total else 0)
                        raw = encoded(row)
                        destination.write(raw)
                        checks.write(encoded({'row_id': row['row_id'], 'source_row_id': old['row_id'], 'case_id': case,
                            'native_plan_id': plan_id, 'fresh_fact_replacement': replaced,
                            'output_sha256': hashlib.sha256(raw).hexdigest(), 'budget': budget}))
                        key = split + '/' + case
                        if key not in preview or replaced and not preview[key]['fresh_fact_replacement']:
                            preview[key] = {'fresh_fact_replacement': replaced, 'before': old, 'after': row}
                        if (i + 1) % 512 == 0:
                            print(f'{split}: checked {i + 1}/{len(jobs)} rows.', flush=True)
                require(counts == Counter(config['quotas'][split]), 'published case quotas differ')
                if split == 'validation':
                    require(before_digest.hexdigest() == after_digest.hexdigest(), 'validation non-reasoning bytes changed')
                summary[split] = {'rows': sum(counts.values()), 'replacements': sum(accepted.values()),
                    'nonthinking_before_sha256': before_digest.hexdigest(), 'nonthinking_after_sha256': after_digest.hexdigest(),
                    'cases': {case: {'rows': counts[case], 'replacements': accepted[case],
                        'semantic_units_before': len(source_units[case]), 'semantic_units_after': len(output_units[case]),
                        **{name: distribution(values) for name, values in measures[case].items()}}
                        for case in _renderer.CASE_IDS}}
        (staging / 'preview.json').write_bytes(encoded(preview))
        require(all(hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest
                    for path, digest in implementation_hashes.items()), 'implementation changed during the build')
        for key in ('_rollout_inputs', '_pilot_inputs'):
            if key in _context:
                _context[key].assert_unchanged()
        manifest = {'schema_version': 'mentor-rl-s2-family-candidate-v1', 'candidate_id': config['candidate_id'],
            'family': family, 'config': {'path': str(config_path.relative_to(ROOT)), **artifact(config_path)},
            'baseline': _bundle['baseline'], 'tokenizer': baseline['tokenizer'], 'contract_routes': baseline['contract_routes'],
            'splits': summary, 'replacement_fallbacks': dict(rejects),
            'native_candidate_rejections': dict(_context.get('_candidate_rejections', {})),
            'all_native_source_and_prefix_checks_pass': True, 'all_gold_budgets_pass': True, 'no_unseen_reasoning_values': True,
            'validation_questions_calls_evidence_answers_unchanged': True, 'test_bodies_read': False,
            'full_corpus_assembled': False, 'jobs_submitted': False,
            'code_sha256': implementation_hashes,
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        # publish compares every file when the destination already exists.
        publish(staging, output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--family', help='Build one family from a multi-family lattice config')
    parser.add_argument('--promotion-config', help='Production recipe for a separate sealed test build')
    args = parser.parse_args()
    report = build(args.config, args.workers, family=args.family, promotion_config=args.promotion_config)
    if 'build_id' in report:
        report = {'build_id': report['build_id'], 'splits': {
            key: {'rows': value['rows'], 'replacements': value['replacements']} for key, value in report['splits'].items()}}
    else:
        report = {family: {'build_id': item['build_id'], 'rows': {
            split: item[split]['rows'] for split in item if split != 'build_id'}}
            for family, item in report.items()}
    print(json.dumps(report))
