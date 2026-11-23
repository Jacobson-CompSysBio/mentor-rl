#!/usr/bin/env python3
"""Assemble the S2 v3-style validation split from the 13 family validation candidates.

Rows keep the frozen validation order. Rows that a family candidate could not
re-render (listed in its manifest's `rows_not_rendered`) are left out rather than
carried forward with v1 reasoning, and each is listed with its reason. The v3
corpus directory itself is not modified. Test rows and evaluator files are never
opened.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint
from scripts.build_world_model_s2_validation_reasoning_v3 import V3_CORPUS, V3_CORPUS_MANIFEST_SHA256, output_dir
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

FAMILIES = [f'S2.{n}' for n in range(1, 14)]
OUTPUT = ROOT / 'data/world_model_v4/corpora/s2_production_v3_8k_validation_v3'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_candidate(inputs, family, validation_sha256):
    """Return {row_id: raw rendered row} and the candidate's manifest, verifying its files."""
    directory = output_dir(family)
    manifest, pin = inputs.json({'path': str(directory / 'manifest.json')})
    require(manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'})
            and manifest['family'] == family and manifest['split'] == 'validation'
            and manifest['source_validation']['sha256'] == validation_sha256, f'{family} candidate identity changed')
    rows_path = directory / 'rows.jsonl'
    inputs.verify({'path': str(rows_path), 'sha256': manifest['files']['rows.jsonl']['sha256']})
    rendered = {}
    with rows_path.open('rb') as source:
        for raw in source:
            row_id = json.loads(raw)['row_id']
            require(row_id not in rendered, f'{family} candidate repeats a row')
            rendered[row_id] = raw
    require(len(rendered) == manifest['rows'], f'{family} candidate row count changed')
    return rendered, manifest, pin


def assemble(*, check=False):
    require(not check or OUTPUT.is_dir(), 'no assembled validation split to check')
    inputs = Inputs(ROOT)
    corpus, corpus_pin = inputs.json({'path': V3_CORPUS + '/manifest.json', 'sha256': V3_CORPUS_MANIFEST_SHA256})
    validation_sha256 = corpus['files']['validation.jsonl']['sha256']
    source = inputs.path(V3_CORPUS + '/validation.jsonl')
    inputs.verify({'path': str(source), 'sha256': validation_sha256})

    rendered, candidates, excluded_hashes = {}, {}, defaultdict(list)
    for family in FAMILIES:
        rows, manifest, pin = load_candidate(inputs, family, validation_sha256)
        require(not rendered.keys() & rows.keys(), 'two families render the same row')
        rendered.update(rows)
        candidates[family] = {'build_id': manifest['build_id'], 'manifest': pin, 'rows': manifest['rows'],
                              'rows_not_rendered': manifest['rows_not_rendered']}

    excluded, counts = [], defaultdict(int)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.' + OUTPUT.name + '-', dir=OUTPUT.parent) as temporary:
        staging = Path(temporary)
        with source.open('rb') as rows_in, (staging / 'validation.jsonl').open('wb') as rows_out:
            for raw in rows_in:
                row = json.loads(raw)
                meta = row['metadata']
                require(meta['split'] == 'validation', 'source validation row has another split')
                case = meta['catalog_case_id']
                if row['row_id'] in rendered:
                    revised = rendered.pop(row['row_id'])
                    rows_out.write(revised)
                    counts[case] += 1
                else:
                    excluded_hashes[case].append(hashlib.sha256(raw).digest())
                    excluded.append({'row_id': row['row_id'], 'case_id': case})
        require(not rendered, 'a candidate renders a row absent from the validation split')
        # Every left-out row must be exactly a row its family candidate recorded as not rendered.
        recorded = {case: entry for c in candidates.values() for case, entry in c['rows_not_rendered'].items()}
        require(set(excluded_hashes) == set(recorded), 'left-out types differ from the candidates')
        for case, hashes in excluded_hashes.items():
            require(len(hashes) == recorded[case]['rows'] and hashlib.sha256(b''.join(hashes)).hexdigest()
                    == recorded[case]['source_row_hashes_sha256'], f'{case} left-out rows differ from its candidate')
        reasons = {case: entry['reasons'] for case, entry in recorded.items()}
        inputs.assert_unchanged()
        code_paths = [Path(__file__), ROOT / 'scripts/build_world_model_s2_validation_reasoning_v3.py',
                      ROOT / 'runtime/world_model/s2_validation_reasoning_v3.py']
        manifest = {'schema_version': 'mentor-rl-s2-validation-v3-style', 'split': 'validation',
            'reasoning_style': 'v3', 'source_validation': {'path': V3_CORPUS + '/validation.jsonl', 'sha256': validation_sha256},
            'v3_corpus_manifest': corpus_pin, 'family_candidates': candidates,
            'rows': sum(counts.values()), 'source_rows': sum(counts.values()) + len(excluded),
            'rows_per_type': dict(sorted(counts.items())),
            'rows_left_out': len(excluded), 'left_out_reasons': reasons, 'left_out_rows': excluded,
            'code_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths},
            'test_rows_read': False, 'evaluator_files_read': False,
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, OUTPUT)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='reassemble and require identical existing artifacts')
    args = parser.parse_args()
    report = assemble(check=args.check)
    print(json.dumps({'build_id': report['build_id'], 'rows': report['rows'], 'rows_left_out': report['rows_left_out'],
                      'validation_sha256': report['files']['validation.jsonl']['sha256'], 'check': args.check}))
