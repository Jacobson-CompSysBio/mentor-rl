#!/usr/bin/env python3
"""Assemble the S2 v4 corpus from the checked v4 family candidates.

train.jsonl follows the frozen v1 training inventory row for row: each S2 slot
takes the next row of its family's v4 candidate (scripts/build_world_model_s2_reasoning_v4.py),
which is either the same row with v4 reasoning or, where the v4 data stage
rebuilt the slot, the rebuilt row; S0 and S1 replay rows are copied byte for
byte. validation.jsonl keeps the frozen validation order with each family's v4
validation rows (scripts/build_world_model_s2_validation_reasoning_v4.py),
omitting only the rows those builds left out, each listed with its reason.
test.jsonl is copied byte for byte and never decoded.

    python scripts/assemble_world_model_s2_v4.py
"""
from collections import Counter
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from runtime.world_model.s2_case_specs_v2 import encoded, fingerprint, load_case_specs
from runtime.world_model.s2_production_adapter import flatten_row
from runtime.world_model.s2_production_identity import model_trace_sha256
from scripts.audit_world_model_s2_gold_budgets_v3 import LIMITS
from scripts.build_world_model_s2_reasoning_v3 import require
from scripts.freeze_world_model_s2_baseline import Inputs, artifact, publish

DIAGNOSTICS = ROOT / 'data/world_model_v4/diagnostics'
OUTPUT = ROOT / 'data/world_model_v4/corpora/s2_production_v4_8k'
V3_CORPUS = ROOT / 'data/world_model_v4/corpora/s2_production_v3_8k'
FAMILIES = [f'S2.{n}' for n in range(1, 14)]


def directory(kind, family):
    return DIAGNOSTICS / f"s2_v4_{kind}{family.lower().replace('.', '_')}{'' if kind == 'sources_' else '_reasoning'}"


def checked(path, schema, **flags):
    """A family manifest, after checking its identity, its rows file and its gate flags."""
    manifest = json.loads((path / 'manifest.json').read_text())
    require(manifest['schema_version'] == schema
            and manifest['build_id'] == fingerprint({k: v for k, v in manifest.items() if k != 'build_id'}),
            f'{path.name}: manifest identity differs')
    require(artifact(path / 'rows.jsonl') == manifest['files']['rows.jsonl'], f'{path.name}: rows changed')
    for flag, value in flags.items():
        require(manifest.get(flag) == value, f'{path.name}: {flag} is not {value}')
    return manifest


def main():
    inputs = Inputs(ROOT)
    bundle = load_case_specs()
    baseline, baseline_pin = inputs.json(bundle['baseline'])
    source = inputs.path(Path(baseline['baseline_manifest']['path']).parent)
    inventory = inputs.path(DIAGNOSTICS / 's2_v2_baseline/train_inventory.jsonl')
    inputs.verify({'path': str(inventory), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    for name in ('train.jsonl', 'validation.jsonl', 'test.jsonl'):
        inputs.verify({'path': str(source / name), 'sha256': baseline['corpus_files'][name]['sha256']})
    v3 = json.loads((V3_CORPUS / 'manifest.json').read_text())

    training, validation, sources = {}, {}, {}
    for family in FAMILIES:
        training[family] = checked(directory('', family), 'mentor-rl-s2-family-reasoning-v4', family=family,
                                   baseline_id=baseline['baseline_id'], leak_check_passed=True, all_final_json_valid=True,
                                   all_gold_budgets_pass=True)
        validation[family] = checked(directory('validation_', family), 'mentor-rl-s2-family-validation-reasoning-v4',
                                     family=family, baseline_id=baseline['baseline_id'], leak_check_passed=True)
        sources[family] = json.loads((directory('sources_', family) / 'manifest.json').read_text())
        require(training[family]['v4_sources']['build_id'] == sources[family]['build_id'], f'{family}: sources differ')

    stages, cases, ids, traces = Counter(), Counter(), set(), set()
    left_out = []
    with tempfile.TemporaryDirectory(prefix='.s2-v4-assembly-', dir=OUTPUT.parent) as temporary, ExitStack() as stack:
        staging = Path(temporary)
        candidates = {f: stack.enter_context((directory('', f) / 'rows.jsonl').open('rb')) for f in FAMILIES}
        old_rows = stack.enter_context((source / 'train.jsonl').open('rb'))
        output = stack.enter_context((staging / 'train.jsonl').open('wb'))
        for number, line in enumerate(inventory.open(), 1):
            record, raw = json.loads(line), old_rows.readline()
            require(hashlib.sha256(raw).hexdigest() == record['raw_row_sha256'], 'frozen training sequence changed')
            stages[record['stage']] += 1
            if record['stage'] == 'S2':
                family = record['case_id'].rsplit('.', 1)[0]
                raw = candidates[family].readline()
                row = json.loads(raw)
                require(row['metadata']['catalog_case_id'] == record['case_id'], 'a v4 family candidate is out of order')
                cases[record['case_id']] += 1
            else:
                require(record['stage'] in ('S0', 'S1'), 'unexpected replay stage')
                row = json.loads(raw)
            flatten_row(row, expected_split='train', contract_routes=baseline['contract_routes'])
            trace = model_trace_sha256(row)
            require(row['row_id'] not in ids and trace not in traces, 'duplicate training identity or model trace')
            ids.add(row['row_id'])
            traces.add(trace)
            output.write(raw)
            if number % 50000 == 0:
                print(f'Assembled {number:,} training rows.', flush=True)
        require(not old_rows.read(1) and all(not s.read(1) for s in candidates.values()), 'rows remain unassembled')
        output.close()   # flush before anything hashes the file
        require(dict(stages) == {'S2': 201728, 'S1': 37824, 'S0': 12608}, 'training or replay budget changed')
        require(set(cases.values()) == {512} and len(cases) == 394, 'type coverage or quota changed')

        # Validation: frozen order, v4 rows, minus each family's listed omissions.
        omitted = {}
        for family in FAMILIES:
            for line in (directory('validation_', family) / 'left_out.jsonl').open():
                item = json.loads(line)
                omitted[item['row_id']] = item
        family_rows = {f: stack.enter_context((directory('validation_', f) / 'rows.jsonl').open('rb')) for f in FAMILIES}
        validation_rows = 0
        with (source / 'validation.jsonl').open('rb') as frozen, (staging / 'validation.jsonl').open('wb') as out:
            for raw in frozen:
                row = json.loads(raw)
                if row['row_id'] in omitted:
                    left_out.append(omitted[row['row_id']])
                    continue
                family = row['metadata']['question_family']
                revised_raw = family_rows[family].readline()
                revised = json.loads(revised_raw)
                require(revised['row_id'] == row['row_id'], 'a v4 validation candidate is out of order')
                trace = model_trace_sha256(revised)
                require(trace not in traces, 'a validation trace repeats a training or validation trace')
                traces.add(trace)
                out.write(revised_raw)
                validation_rows += 1
        require(all(not s.read(1) for s in family_rows.values()), 'validation rows remain unassembled')
        require(len(left_out) == len(omitted), 'a listed validation omission is not in the frozen split')

        # The sealed test split: copied opaquely.
        shutil.copyfile(source / 'test.jsonl', staging / 'test.jsonl')
        require(artifact(staging / 'test.jsonl') == baseline['corpus_files']['test.jsonl'], 'test bytes changed')
        inputs.assert_unchanged()

        changed = Counter()
        for manifest in sources.values():
            changed.update(manifest['rows_changed'])
        manifest = {
            'schema_version': 'mentor-rl-s2-production-v4', 'production_id': OUTPUT.name,
            'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'], 'comparison': 's2_production_v3_8k',
            'retained_cases': len(cases), 'excluded_case_ids': baseline['excluded_case_ids'],
            'per_case_quotas': v3['per_case_quotas'], 'panel_id': v3['panel_id'],
            'contract_routes': baseline['contract_routes'], 'scope': baseline['scope'], 'catalog': baseline['catalog'],
            'tokenizer': baseline['tokenizer'], 'limits': LIMITS,
            'budget': {'train': sum(stages.values()), 'replay': {'S0': stages['S0'], 'S1': stages['S1']},
                       's2': {'train': stages['S2'], 'validation': validation_rows, 'test': 25216},
                       'validation': validation_rows, 'test': 25216},
            'case_training_rows': dict(sorted(cases.items())),
            'data_changes': {'rows_changed': dict(changed), 'validation_and_test_touched': False},
            'reasoning': 'v4 for every S2 training and validation row; replay rows unchanged',
            'validation_left_out': left_out,
            'family_candidates': {f: {'path': str(directory('', f).relative_to(ROOT) / 'manifest.json'),
                                      'sha256': hashlib.sha256((directory('', f) / 'manifest.json').read_bytes()).hexdigest(),
                                      'build_id': training[f]['build_id'], 'sources_build_id': sources[f]['build_id'],
                                      'validation_build_id': validation[f]['build_id']} for f in FAMILIES},
            'test_bodies_decoded': False, 'jobs_submitted': False, 'training_handoff_prepared': False,
            'assembly_code_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
        manifest['build_id'] = fingerprint(manifest)
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        publish(staging, OUTPUT)
    print(json.dumps({'build_id': manifest['build_id'], 'train': manifest['budget']['train'],
                      'validation': validation_rows, 'validation_left_out': len(left_out)}))


if __name__ == '__main__':
    main()
