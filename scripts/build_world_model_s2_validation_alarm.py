#!/usr/bin/env python3
"""Build a small, fixed S2 validation panel without reading any test data."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_production_adapter import evaluation_target, flatten_row
from runtime.world_model.s2_case_specs_v2 import fingerprint
from runtime.world_model.s2_3_tokens import load_tokenizer
from runtime.world_model.s2_validation_alarm_v3 import (
    PANEL_SCHEMA, SETTINGS, require, safe_path, wire, read_json, sha256_file, stable_sha256,
)
from scripts.build_world_model_s2_generation_bundle import _tool_fixture
from scripts.run_world_model_s2_exact_generation import _new_state, _render_prompt, _generation_prompt_token_count
from scripts.freeze_world_model_s2_baseline import artifact, publish

CORPUS = ROOT / 'data/world_model_v4/corpora/s2_production_v3_8k'
CORPUS_BUILD_ID = 'e3d564e8f2c0f493006dc95a20e1fd5ae0de4415f30716a5a978e854b648efae'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v3_validation_alarm'
REFERENCE = ROOT / 'config/world_model_s2_120b_test_v2_nl_retry1_gate95_512n.json'


def build(output=OUTPUT, rows_per_type=1):
    require(type(rows_per_type) is int and 1 <= rows_per_type <= 64, 'rows per type must be 1..64')
    output = safe_path(output)
    corpus = read_json(CORPUS / 'manifest.json')
    require(corpus['build_id'] == CORPUS_BUILD_ID
            == fingerprint({k: v for k, v in corpus.items() if k != 'build_id'}), 'v3 corpus changed')
    baseline_path = safe_path(ROOT / corpus['baseline']['path'])
    require(sha256_file(baseline_path) == corpus['baseline']['sha256'], 'cohort baseline changed')
    cases = {row['case_id']: row for row in read_json(baseline_path)['cases']}
    source = safe_path(CORPUS / 'validation.jsonl')
    require(sha256_file(source) == corpus['files']['validation.jsonl']['sha256'], 'validation corpus changed')
    reference = read_json(REFERENCE)  # Settings/identities only; never follow its test paths.
    require(all(reference['generation'][key] == value for key, value in SETTINGS.items()), 'reference generation settings differ')
    tokenizer = load_tokenizer(corpus['tokenizer'])
    selected, counts, excluded = defaultdict(list), Counter(), Counter()
    source_hash = hashlib.sha256()
    with source.open('rb') as stream:
        for raw in stream:
            source_hash.update(raw)
            row = json.loads(raw)
            flatten_row(row, expected_split='validation', contract_routes=corpus['contract_routes'])
            case = row['metadata']['catalog_case_id']
            require(case in cases, 'unknown validation case')
            counts[case] += 1
            target = evaluation_target(row)
            if len(target['expected_tool_calls']) > SETTINGS['maximum_tool_calls']:
                excluded[(case, 'tool_count_limit')] += 1
                continue
            key = stable_sha256([SETTINGS['seed'], row['row_id']])
            selected[case].append((key, row, target))
            selected[case].sort(key=lambda item: item[0])
            del selected[case][rows_per_type:]
    require(set(counts) == set(cases) and set(counts.values()) == {64}
            and source_hash.hexdigest() == corpus['files']['validation.jsonl']['sha256'], 'validation coverage/source changed')
    require(all(len(selected[case]) == rows_per_type for case in cases), 'a type lacks enough admissible rows')
    chosen = sorted((item for values in selected.values() for item in values), key=lambda item: item[0])
    cohorts, call_counts, prompt_tokens = Counter(), Counter(), []
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-validation-alarm-', dir=output.parent) as directory:
        staging = Path(directory)
        with (staging / 'questions.jsonl').open('wb') as questions, (staging / 'answers.jsonl').open('wb') as answers, \
                (staging / 'tool_fixtures.jsonl').open('wb') as fixtures:
            for _, row, target in chosen:
                meta = row['metadata']
                case = meta['catalog_case_id']
                question = {'row_id': row['row_id'], 'messages': deepcopy(row['messages'][:3]), 'tools': row['tools'],
                    'metadata': {key: meta[key] for key in ('schema_version', 'tool_contract_version', 'question_family', 'split')}}
                answer = {'row_id': row['row_id'], 'scoring_metadata': {'catalog_case_id': case,
                    'original_cohort': cases[case]['disposition'], 'source_row_sha256': hashlib.sha256(wire(row)).hexdigest()}, 'target': target}
                fixture = _tool_fixture(answer, question)
                prompt = _render_prompt(_new_state(question, fixture), tokenizer=tokenizer, reasoning_effort='low')
                tokens = _generation_prompt_token_count(tokenizer, prompt)
                require(tokens < SETTINGS['max_total_tokens'], 'selected prompt leaves no generation budget')
                prompt_tokens.append(tokens)
                cohorts[cases[case]['disposition']] += 1
                call_counts[len(fixture['steps'])] += 1
                questions.write(wire(question)); answers.write(wire(answer)); fixtures.write(wire(fixture))
        method = reference['methods'][0]
        manifest = {'schema_version': PANEL_SCHEMA, 'split': 'validation', 'rows': len(chosen),
            'types': len(cases), 'rows_per_type': rows_per_type, 'selection': 'lowest SHA256(seed,row_id) per type; fixed before generation',
            'source_corpus': {'path': str(CORPUS.relative_to(ROOT)), 'manifest_sha256': sha256_file(CORPUS / 'manifest.json'),
                'build_id': corpus['build_id'], 'validation_sha256': source_hash.hexdigest()},
            'cohort_baseline': corpus['baseline'], 'cohort_counts': dict(cohorts),
            'excluded_inadmissible_rows': [{'case_id': c, 'reason': reason, 'rows': n} for (c, reason), n in sorted(excluded.items())],
            'tool_call_counts': dict(sorted(call_counts.items())), 'maximum_initial_prompt_tokens': max(prompt_tokens),
            'row_ids_sha256': stable_sha256([row['row_id'] for _, row, _ in chosen]),
            'model': reference['model'], 'tokenizer': corpus['tokenizer'], 'generation_settings': SETTINGS,
            'contract_routes': corpus['contract_routes'],
            'expected_identity': {'corpus_manifest_sha256': sha256_file(CORPUS / 'manifest.json'),
                'train_sha256': corpus['files']['train.jsonl']['sha256'], 'validation_sha256': source_hash.hexdigest(),
                'model_identity_sha256': reference['model']['model_identity_sha256'], 'method_id': method['method_id'],
                'tokenizer_manifest_sha256': method['tokenizer_manifest_sha256'],
                'tokenizer_artifacts_sha256': method['tokenizer_artifacts_sha256']},
            'cadence_steps': 200, 'include_final_snapshot': True, 'test_gate': False,
            'reference_reasoning_used_by_model_or_scorer': False,
            'scoring': 'unchanged score_s2_record; structured fields and exact ordered calls only',
            'builder_sha256': sha256_file(Path(__file__)),
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['panel_id'] = stable_sha256(manifest)
        (staging / 'manifest.json').write_bytes(wire(manifest))
        for path in staging.iterdir(): path.chmod(0o600)
        publish(staging, output)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--rows-per-type', type=int, default=1)
    args = parser.parse_args()
    result = build(args.output, args.rows_per_type)
    print(json.dumps({key: result[key] for key in ('panel_id', 'rows', 'cohort_counts', 'tool_call_counts', 'excluded_inadmissible_rows')}))
