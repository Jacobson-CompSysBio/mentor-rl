#!/usr/bin/env python3
"""Bind the v3 validation alarm's 394 questions to the S2 v4 training identity.

The alarm scores generated answers to fixed validation prompts; it never uses
reference reasoning. v4 changed only validation reasoning, so its prompts are
v3's. This keeps v3's questions, tool fixtures and answers byte for byte, so the
v3 and v4 alarm curves score the same 394 rows, and rebinds the manifest to the
v4 corpus. Each panel prompt is checked against its v4 validation row; one row
(S2.7) is absent from v4 validation because its reasoning could not be
re-rendered, and is listed. No test data is read.

    python scripts/build_world_model_s2_validation_alarm_v4.py
"""
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_case_specs_v2 import fingerprint
from runtime.world_model.s2_validation_alarm_v3 import load_panel, read_json, require, sha256_file, stable_sha256, wire
from scripts.freeze_world_model_s2_baseline import artifact, publish

V3_PANEL = ROOT / 'data/world_model_v4/diagnostics/s2_v3_validation_alarm'
V3_PANEL_ID = '10c6b24f86abc04aaac154162c0ea3f46b24a041fb3b58533326814042ad3090'
CORPUS = ROOT / 'data/world_model_v4/corpora/s2_production_v4_8k'
CORPUS_BUILD_ID = '0e266f6cb3993623115ef540e9f8b41d492941269b899fd16c699e4639d66ba0'
OUTPUT = ROOT / 'data/world_model_v4/diagnostics/s2_v4_validation_alarm'


def build():
    old, questions, _ = load_panel(V3_PANEL)
    require(old['panel_id'] == V3_PANEL_ID, 'the v3 panel changed')
    corpus = read_json(CORPUS / 'manifest.json')
    require(corpus['build_id'] == CORPUS_BUILD_ID
            == fingerprint({k: v for k, v in corpus.items() if k != 'build_id'}), 'v4 corpus changed')
    require(corpus['contract_routes'] == old['contract_routes'] and corpus['tokenizer'] == old['tokenizer'],
            'v4 routes or tokenizer differ from the panel')
    validation = CORPUS / 'validation.jsonl'
    require(sha256_file(validation) == corpus['files']['validation.jsonl']['sha256'], 'v4 validation changed')

    wanted = {q['row_id']: q for q in questions}
    matched = set()
    with validation.open('rb') as stream:
        for raw in stream:
            row = json.loads(raw)
            question = wanted.get(row['row_id'])
            if question is not None:
                require(row['messages'][:3] == question['messages'] and row['tools'] == question['tools'],
                        f"panel prompt differs from v4 validation: {row['row_id']}")
                matched.add(row['row_id'])
    left_out = {item['row_id']: item for item in corpus['validation_left_out']}
    missing = sorted(set(wanted) - matched)
    require(all(r in left_out for r in missing), 'a panel row is missing from v4 validation without a reason')

    manifest = {k: v for k, v in old.items() if k != 'panel_id'}
    manifest['source_corpus'] = {'path': str(CORPUS.relative_to(ROOT)), 'manifest_sha256': sha256_file(CORPUS / 'manifest.json'),
                                 'build_id': corpus['build_id'], 'validation_sha256': corpus['files']['validation.jsonl']['sha256']}
    manifest['questions_from'] = {'path': str((V3_PANEL / 'manifest.json').relative_to(ROOT)),
                                  'sha256': sha256_file(V3_PANEL / 'manifest.json'), 'panel_id': V3_PANEL_ID,
                                  'prompts_match_v4_validation': len(matched),
                                  'rows_not_in_v4_validation': [{'row_id': r, 'case_id': left_out[r]['case_id'],
                                                                 'reason': left_out[r]['reason']} for r in missing]}
    manifest['expected_identity'] = dict(old['expected_identity'],
                                         corpus_manifest_sha256=manifest['source_corpus']['manifest_sha256'],
                                         train_sha256=corpus['files']['train.jsonl']['sha256'],
                                         validation_sha256=corpus['files']['validation.jsonl']['sha256'])
    manifest['builder_sha256'] = sha256_file(Path(__file__))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.s2-v4-validation-alarm-', dir=OUTPUT.parent) as directory:
        staging = Path(directory)
        for name in ('questions.jsonl', 'answers.jsonl', 'tool_fixtures.jsonl'):
            shutil.copyfile(V3_PANEL / name, staging / name)
        manifest['files'] = {p.name: artifact(p) for p in sorted(staging.iterdir())}
        require(manifest['files'] == old['files'], 'panel files differ from v3')
        manifest['panel_id'] = stable_sha256(manifest)
        (staging / 'manifest.json').write_bytes(wire(manifest))
        for path in staging.iterdir():
            path.chmod(0o600)
        publish(staging, OUTPUT)
    load_panel(OUTPUT)
    return manifest


if __name__ == '__main__':
    report = build()
    print(json.dumps({'panel_id': report['panel_id'], 'rows': report['rows'],
                      'prompts_match_v4_validation': report['questions_from']['prompts_match_v4_validation'],
                      'rows_not_in_v4_validation': len(report['questions_from']['rows_not_in_v4_validation'])}))
