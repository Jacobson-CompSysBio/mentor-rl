#!/usr/bin/env python3
"""Render every selected S4 seed, verify its trace, and publish fixture evaluation.

The seed selection stays immutable. Every split uses the same renderer. Test
trajectories and answer keys are private, and the public generation bundle
contains only questions and isolated tool responses. No external walk runs are
needed because generation receipts pin the source observations.
"""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s4 import contract, traces, verification
from runtime.world_model.s4.seeds import TYPES, strata
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_production_adapter import evaluation_target, tools_sha256
from runtime.world_model.source_foundation import fingerprint, require, write_json
from runtime.world_model.sources import file_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
from scripts.build_context_dendrograms import open_lattice
from scripts.build_world_model_s3_corpus import jsonl
from scripts.build_world_model_s4_seeds import stratum_quota
from scripts.build_world_model_s2_generation_bundle import (
    EVALUATION_CONTRACT, GENERATION_BUNDLE_SCHEMA_VERSION, TOOL_FIXTURE_SCHEMA_VERSION,
    _tool_fixture, _validate_question,
)
from scripts.evaluate_world_model_s2 import (
    PUBLIC_METADATA_KEYS, SCORED_TARGET_KEYS, load_predictions, score_s2_record, stable_sha256,
)


def relative(path):
    return str(path.resolve().relative_to(ROOT))


def artifact(path):
    return {'path': relative(path), 'sha256': file_sha256(path)}


def initialize_worker(config, contexts, layers, tokenizer_pin, limits):
    global WORKER
    os.environ.update(TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      USE_TORCH='0', USE_TF='0', USE_FLAX='0')
    tokenizer = load_tokenizer(tokenizer_pin)
    # measure_row uses the same fixed generation limits as S3. Reject a mismatch
    # instead of silently measuring against another release's limits.
    from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS
    require(LIMITS == limits, 'Reference release differs from the shared generation limits')
    WORKER = config, contexts, layers, tokenizer


def render_one(seed):
    config, contexts, layers, tokenizer = WORKER
    row = traces.render(seed, config, contexts, layers)
    verification.check_row(row, seed, config, contexts, layers)
    measured = measure_row({**row, 'metadata': row['metadata'] | {'split': 'train'}}, tokenizer)
    row['metadata']['training_tokens'] = measured['training_tokens']
    return row, measured


def evaluator(output, config, rows):
    """Use the S3 fixture wire and shared exact scorer with S4 family routes."""
    output.mkdir()
    route = {'contract_version': contract.CONTRACT_VERSION,
             'system_prompt_sha256': rows[0]['metadata']['system_prompt_sha256'], 'tools_sha256': tools_sha256(contract.TOOLS)}
    routes = {case.rsplit('.', 1)[0]: route for case in TYPES}
    questions, answers, fixtures = [], [], []
    for row in rows:
        meta = row['metadata']
        question = {'row_id': row['row_id'], 'messages': row['messages'][:3], 'tools': row['tools'],
                    'metadata': {key: meta[key] for key in sorted(PUBLIC_METADATA_KEYS)}}
        _validate_question(question, routes)
        answer = {'row_id': row['row_id'], 'scoring_metadata': {key: meta[key] for key in ('question_family', 'catalog_case_id')},
                  'target': evaluation_target(row)}
        questions.append(question)
        answers.append(answer)
        fixtures.append(_tool_fixture(answer, question))
    for name, values in [('questions', questions), ('answer_key', answers), ('tool_fixtures', fixtures)]:
        jsonl(output / f'{name}.jsonl', values, mode=0o600 if name == 'answer_key' else 0o640)
    qpin, apin, fpin = (file_sha256(output / f'{name}.jsonl') for name in ('questions', 'answer_key', 'tool_fixtures'))
    ids = stable_sha256([r['row_id'] for r in rows])
    panel_id = fingerprint([qpin, apin])
    info = {'schema_version': 'mentor-rl-s4-evaluator-v1', 'dataset_id': config['corpus_id'],
            'record_count': len(rows), 'record_ids_sha256': ids, 'test_panel_id': panel_id,
            'questions_sha256': qpin, 'answer_key_sha256': apin, 'contract_routes': routes,
            'target_fields': list(SCORED_TARGET_KEYS), 'family_counts': dict(Counter(r['metadata']['question_family'] for r in rows)),
            'scorer': 'scripts.evaluate_world_model_s2.score_s2_record', 'scores_summary_text': False}
    write_json(output / 'evaluator.json', info)
    bundle = {'schema_version': GENERATION_BUNDLE_SCHEMA_VERSION, 'dataset_id': config['corpus_id'],
              'evaluation_contract': EVALUATION_CONTRACT, 'test_panel_id': panel_id, 'record_count': len(rows),
              'record_ids_sha256': ids, 'family_counts': info['family_counts'], 'contract_routes': routes,
              'source_evaluator_manifest_sha256': file_sha256(output / 'evaluator.json'),
              'source_questions_sha256': qpin, 'source_answer_key_sha256': apin,
              'questions_sha256': qpin, 'tool_fixtures_sha256': fpin,
              'tool_fixture_schema_version': TOOL_FIXTURE_SCHEMA_VERSION,
              'maximum_tool_calls': max(len(f['steps']) for f in fixtures), 'native_transcript': True,
              'reads_private_answer_keys': False, 'tool_fixtures_contain_final_targets': False}
    write_json(output / 'manifest.json', bundle | {'bundle_sha256': stable_sha256(bundle)})
    return info


def verify_scoring_controls(row):
    """Prove that prose remains free and wrong structured answers are rejected."""
    meta = row['metadata']
    target = evaluation_target(row)
    question = {'question_family': meta['question_family']}
    answer = {'target': target, 'scoring_metadata': {'catalog_case_id': meta['catalog_case_id']}}
    calls = len(target['expected_tool_calls'])
    prediction = {'row_id': row['row_id'], 'generated_messages': deepcopy(row['messages'][3:]),
                  'stop_reason': 'final', 'tool_call_count': calls, 'executed_tool_call_count': calls}
    prediction['generated_messages'][-1]['content']['summary'] = 'A freely worded summary.'
    require(score_s2_record(question, answer, prediction)['structured_accuracy'], 'Summary wording changed the score')
    prediction['generated_messages'][-1]['content']['result'] = {'incorrect_control': True}
    require(not score_s2_record(question, answer, prediction)['structured_accuracy'], 'The scorer accepted an incorrect result')


def build(args):
    config = json.loads(args.config.read_text())
    source = args.seeds.resolve()
    coverage = json.loads((source / 'coverage.json').read_text())
    plan_path = source.parent / 'plan.json'
    plan = json.loads(plan_path.read_text())
    config_sha = file_sha256(args.config)
    require(plan['config_sha256'] == config_sha, 'Config changed after seed generation')
    reference = json.loads(args.reference_release.read_text())
    reference_path = ROOT / reference['corpus_manifest']['path']
    require(file_sha256(reference_path) == reference['corpus_manifest']['sha256'], 'Reference corpus manifest changed')
    reference_manifest = json.loads(reference_path.read_text())
    tokenizer_manifest = json.loads(args.tokenizer_manifest.read_text())
    tokenizer_pin = tokenizer_manifest['tokenizer']
    lattice = open_lattice(config['lattice'])
    require(file_sha256(ROOT / config['registry']['path']) == config['registry']['sha256'], 'Registry changed')
    require(file_sha256(ROOT / config['registry']['gene_population']['path']) == config['registry']['gene_population']['sha256'], 'Registry population changed')
    require(not args.output.exists(), f'Output already exists {args.output}')
    source_pins = {'config': artifact(args.config), 'selected_coverage': artifact(source / 'coverage.json'),
                   'seed_plan': artifact(plan_path), 'reference_release': artifact(args.reference_release),
                   'reference_manifest': artifact(reference_path), 'tokenizer_manifest': artifact(args.tokenizer_manifest)}
    implementation = {relative(Path(m.__file__)): file_sha256(Path(m.__file__)) for m in (contract, traces, verification)}
    implementation[relative(Path(__file__))] = file_sha256(Path(__file__))
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    split_info, seen_ids, assigned_units, masks = {}, set(), {}, {}
    source_receipts = {}
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as name:
        stage = Path(name)
        stage.chmod(0o700)
        with ProcessPoolExecutor(max_workers=args.workers, initializer=initialize_worker,
                initargs=(config, lattice.contexts, lattice.store.layers, tokenizer_pin, reference_manifest['limits'])) as executor:
            for split in ('train', 'validation', 'test'):
                require(not coverage[split]['short'], f'{split} seed quotas are incomplete')
                seeds_path = source / f'{split}.jsonl'
                source_pins[split] = artifact(seeds_path)
                seeds = [json.loads(line) for line in seeds_path.open()]
                require(len(seeds) == coverage[split]['seeds'], 'Selected seed count differs from coverage')
                require(Counter((s['type'], s['stratum']) for s in seeds) == Counter({(kind, stratum):
                        stratum_quota(kind, split, config['sampling']['quotas']) for kind in TYPES for stratum in strata(kind)}), 'Selected quotas differ')
                print(f'Verifying {split} source receipts and {len(seeds)} seeds', flush=True)
                for seed in seeds:
                    key = split, seed['multiplex_id']
                    if key not in source_receipts:
                        context_dir = source.parent / 'staging' / split / seed['multiplex_id'].replace('/', '_')
                        receipt_path = context_dir / 'receipt.json'
                        receipt = json.loads(receipt_path.read_text())
                        require(receipt['config_sha256'] == config_sha and receipt['plan_sha256'] == file_sha256(plan_path), 'Stale context receipt')
                        require(receipt['seeds_sha256'] == file_sha256(context_dir / 'seeds.jsonl'), 'Stale context seed observations')
                        hashes = {fingerprint(json.loads(line)) for line in (context_dir / 'seeds.jsonl').open()}
                        source_receipts[key] = hashes
                    require(fingerprint(seed) in source_receipts[key], 'Selected seed has no matching native receipt')
                    verification.check_seed(seed, config, lattice, masks)
                    require(assigned_units.setdefault(seed['split_unit'], split) == split, 'Subject leaked across splits')
                rows, failures, maximum = [], Counter(), Counter()
                for index, (row, budget) in enumerate(executor.map(render_one, seeds, chunksize=8), 1):
                    require(row['row_id'] not in seen_ids, 'Repeated row ID')
                    seen_ids.add(row['row_id'])
                    rows.append(row)
                    failures.update(budget['violations'])
                    maximum['training_tokens'] = max(maximum['training_tokens'], budget['training_tokens'])
                    maximum['tool_calls'] = max(maximum['tool_calls'], sum(t['kind'] == 'call' for t in budget['turns']))
                    for turn in budget['turns']:
                        maximum['generation_tokens'] = max(maximum['generation_tokens'], turn['prompt_tokens'] + turn['completion_tokens'])
                        maximum['completion_tokens'] = max(maximum['completion_tokens'], turn['completion_tokens'])
                    if budget['violations']:
                        print(f"Budget issue {row['row_id']} {row['metadata']['catalog_case_id']} {budget['violations']} length {budget['training_tokens']}", flush=True)
                    if index % 1000 == 0:
                        print(f'Rendered {split} {index}/{len(seeds)}', flush=True)
                require(not failures, f'{split} generation budgets failed {dict(failures)}')
                verify_scoring_controls(rows[0])
                info = {'rows': len(rows), 'max_tokens': maximum['training_tokens'], 'maxima': dict(maximum),
                        'distinct_contexts': len({r['metadata']['multiplex_id'] for r in rows}),
                        'distinct_units': len({r['metadata']['split_unit'] for r in rows}),
                        'case_rows': dict(sorted(Counter(r['metadata']['catalog_case_id'] for r in rows).items())),
                        'checks': {'source_receipts': True, 'context_membership': True, 'split_units': True,
                                   'tool_schemas': True, 'visible_prefix': True, 'answer_arithmetic': True,
                                   'full_envelope': True, 'gold_structured_scoring': True, 'generation_budgets': True}}
                if split == 'test':
                    info['evaluator'] = evaluator(stage / 'evaluation', config, rows)
                    path = stage / 'evaluation' / 'trajectories.jsonl'
                else:
                    path = stage / f'{split}.jsonl'
                jsonl(path, rows, mode=0o600 if split == 'test' else 0o640)
                info.update(path=str(path.relative_to(stage)), sha256=file_sha256(path))
                write_json(stage / f'{split}_coverage.json', info)
                split_info[split] = info
                print(f'Completed {split} with maxima {dict(maximum)}', flush=True)
        manifest = {'schema_version': 'mentor-rl-s4-production-corpus-v1', 'corpus_id': config['corpus_id'],
                    'row_schema_version': contract.ROW_SCHEMA, 'tool_contract_version': contract.CONTRACT_VERSION,
                    'source_pins': source_pins, 'implementation': implementation, 'tokenizer': tokenizer_pin,
                    'limits': reference_manifest['limits'], 'lattice': config['lattice'], 'registry': config['registry'],
                    'rules': config['rules'], 'sampling': config['sampling'], 'splits': split_info,
                    'reference_style': 'released S3 v1', 'source_execution': 'Recorded native walk evidence, pinned by context receipts',
                    'coverage_notes': ["S4.7.2 none compares different targets from the same walk. Same-target conflicting observations are absent.",
                                       'Canonical IDs only, following the selected seeds.',
                                       'Outside-universe queries defer with a blocked reason under the shared six-field envelope.'],
                    'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()}
        write_json(stage / 'manifest.json', manifest)
        require(all(file_sha256(ROOT / pin['path']) == pin['sha256'] for pin in source_pins.values()), 'An input changed during rendering')
        stage.rename(output)
    return {'output': relative(output), 'splits': {split: {'rows': info['rows'], 'max_tokens': info['max_tokens']} for split, info in split_info.items()}}


def score(args):
    root = args.evaluation
    evaluator_path = root / 'evaluator.json'
    info = json.loads(evaluator_path.read_text())
    require(info['schema_version'] == 'mentor-rl-s4-evaluator-v1', 'Wrong S4 evaluator version')
    require(file_sha256(root / 'questions.jsonl') == info['questions_sha256'] and
            file_sha256(root / 'answer_key.jsonl') == info['answer_key_sha256'], 'Evaluation files changed')
    questions = {r['row_id']: r for r in map(json.loads, (root / 'questions.jsonl').open())}
    answers = {r['row_id']: r for r in map(json.loads, (root / 'answer_key.jsonl').open())}
    require(questions.keys() == answers.keys() and len(questions) == info['record_count'], 'Incomplete evaluation')
    _, predictions = load_predictions(args.predictions, args.generation_manifest, expected_record_ids=set(questions),
        expected_test_panel_id=info['test_panel_id'], expected_evaluator_manifest_sha256=file_sha256(evaluator_path))
    scores = [score_s2_record(questions[key]['metadata'], answers[key], predictions[key]) for key in questions]
    return {'rows': len(scores), 'structured_accuracy': sum(r['structured_accuracy'] for r in scores) / len(scores)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    assembly = sub.add_parser('build')
    assembly.add_argument('config', type=Path)
    assembly.add_argument('seeds', type=Path)
    assembly.add_argument('output', type=Path)
    assembly.add_argument('--reference-release', type=Path, required=True)
    assembly.add_argument('--tokenizer-manifest', type=Path, required=True)
    assembly.add_argument('--workers', type=int, default=4)
    evaluation = sub.add_parser('score')
    evaluation.add_argument('evaluation', type=Path)
    evaluation.add_argument('predictions', type=Path)
    evaluation.add_argument('generation_manifest', type=Path)
    args = parser.parse_args()
    if args.command == 'build':
        require(args.workers > 0, 'Worker count must be positive')
        report = build(args)
    else:
        report = score(args)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
