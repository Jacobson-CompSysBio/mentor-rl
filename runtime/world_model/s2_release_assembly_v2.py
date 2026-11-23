"""Assemble the contrastive S2 release without changing frozen training inputs.

The input iterator supplies selected raw S2 JSONL lines and their hash-bound
validation receipts. Protected rows and every original replay row retain their
exact bytes. Held-out files are copied and hashed without decoding their bodies.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
import copy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile

from scripts.freeze_world_model_s2_baseline import Inputs, artifact, encoded, publish
from .s2_audit_identity import model_trace_sha256 as source_trace_sha256
from .s2_production_adapter import flatten_row
from .s2_production_identity import model_trace_sha256
from .s2_production_replay import adapt_replay_row, load_replay_pool, select_replay_rows

BASELINE = 'data/world_model_v4/diagnostics/s2_v2_baseline/manifest.json'
POLICY = 'config/world_model_s2_release_v2_pairs.json'
REPLAY_LENGTHS = 'data/world_model_v4/diagnostics/s2_production_replay_lengths_v1/report.json'
SCHEMA = 'mentor-rl-s2-production-corpus-v2'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def row_bytes(row):
    """Keep label-significant JSON key ordering, including the four outer fields."""
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def stage_budget(quotas, cases, replay_capacity):
    """Enforce per-type limits and compute the exact integer 80/15/5 mixture."""
    require(set(quotas) == set(cases), 'quota cases differ from the frozen retained cases')
    for case, value in quotas.items():
        require(type(value) is int and value % 16 == 0 and 512 <= value <= 1024,
                f'invalid quota for {case}')
        require(cases[case]['disposition'] != 'protected' or value == 512,
                f'protected quota changed for {case}')
    s2 = sum(quotas.values())
    replay = {'S1': 3 * (s2 // 16), 'S0': s2 // 16}
    require(all(replay[stage] <= replay_capacity[stage] for stage in replay),
            'distinct replay capacity cannot satisfy the exact stage mix')
    return {'retained_cases': len(cases), 's2': {'train': s2, 'validation': len(cases) * 64,
            'test': len(cases) * 64}, 'replay': replay, 'train': s2 + sum(replay.values()),
            'validation': len(cases) * 64, 'test': len(cases) * 64}


def checked_training_row(raw, check, routes, *, frozen=None, protected=False, anchor_inventory=None):
    """Verify actual row identity, contract, and mandatory qualification evidence."""
    require(isinstance(raw, bytes) and raw.endswith(b'\n') and raw.count(b'\n') == 1,
            'a selected row must be one complete raw JSONL line')
    digest = hashlib.sha256(raw).hexdigest()
    row = json.loads(raw)
    require(check.get('row_id') == row['row_id'] and check.get('output_raw_sha256') == digest
            and check.get('model_trace_sha256') == model_trace_sha256(row),
            'selected row differs from its hash-bound validation receipt')
    flatten_row(row, expected_split='train', contract_routes=routes)
    if frozen is not None:
        require(row['metadata']['split_unit'] == frozen['split_unit']
                and row['metadata'].get('catalog_case_id', frozen['case_id']) == frozen['case_id'],
                'a baseline row changed its case or source group')
    if protected:
        require(frozen is not None and digest == frozen['raw_row_sha256']
                and check['model_trace_sha256'] == frozen['model_trace_sha256'],
                'protected row bytes or model identity changed')
        return row, None
    overlay = row['metadata'].get('contrastive_request')
    minimal_overlay = row['metadata'].get('minimal_pair_request')
    require(overlay is None or minimal_overlay is None, 'request overlay contracts cannot be combined')
    if overlay is not None:
        from .s2_pair_requests_v2 import validate_request
        receipt = check.get('request_overlay_validation')
        require(isinstance(receipt, dict) and isinstance(receipt.get('source_row_json'), str)
                and check.get('source_row_original_family_validator_passed') is True
                and check.get('original_family_validator_passed') is False
                and 'minimal_request_overlay_validation' not in check,
                'request overlay lacks explicit source-validation and additive-contract routing')
        source_row = json.loads(receipt['source_row_json'])
        verified = validate_request(row, source_row, receipt['plan_task'])
        require(encoded(verified) == encoded(receipt), 'request overlay validation receipt is detached')
    elif minimal_overlay is not None:
        from .s2_pair_requests_minimal_v2 import validate_request
        receipt = check.get('minimal_request_overlay_validation')
        require(isinstance(receipt, dict) and isinstance(receipt.get('source_row_json'), str)
                and isinstance(receipt.get('anchor_json'), str)
                and check.get('source_row_original_family_validator_passed') is True
                and check.get('original_family_validator_passed') is False
                and 'request_overlay_validation' not in check,
                'minimal request overlay lacks explicit source-validation and additive-contract routing')
        source_row = json.loads(receipt['source_row_json'])
        anchor = json.loads(receipt['anchor_json'])
        anchor_frozen = (anchor_inventory or {}).get(anchor.get('row_id'))
        require(isinstance(anchor_frozen, dict) and anchor_frozen.get('stage') == 'S2'
                and anchor_frozen.get('disposition') == 'protected' and anchor_frozen.get('split') == 'train'
                and anchor_frozen['raw_row_sha256'] == hashlib.sha256(receipt['anchor_json'].encode()).hexdigest()
                and anchor_frozen['model_trace_sha256'] == model_trace_sha256(anchor)
                and anchor_frozen['case_id'] == anchor['metadata'].get('catalog_case_id')
                and anchor_frozen['split_unit'] == anchor['metadata'].get('split_unit'),
                'minimal request anchor differs from the frozen protected training inventory')
        verified = validate_request(row, source_row, receipt['plan_task'], anchor)
        require(encoded(verified) == encoded(receipt), 'minimal request overlay validation receipt is detached')
    else:
        require(check.get('original_family_validator_passed') is True
                and 'request_overlay_validation' not in check
                and 'minimal_request_overlay_validation' not in check,
                'ordinary revised row lacks its original family validator')
    validation = check.get('independent_validation', {})
    require(all(validation.get(key) is True for key in ('valid', 'independent', 'source_verified'))
            and check.get('source_predicate_checked') is True
            and check.get('supervision_checked') is True
            and check.get('truncation_applied') is False,
            'revised row lacks independent source, predicate, family, or supervision checks')
    tokens = check.get('revised_tokens', check.get('tokens'))
    assistant = check.get('assistant_tokens')
    require(type(tokens) is int and type(assistant) is int and 0 < assistant <= tokens <= 8192,
            'revised row lacks fitting complete-wire token evidence')
    return row, tokens


def validate_added_split(row, check, *, protected=False):
    """Require positive source split verification for every additional S2 row."""
    require(not protected and row['metadata'].get('split') == 'train'
            and check.get('source_split_verified') is True and check.get('source_split') == 'train'
            and check.get('split_unit') == row['metadata']['split_unit'],
            'additional row lacks bound original-source training split verification')


def _inventories(inputs, baseline, baseline_path):
    inventory = {}
    path = inputs.path(baseline_path).parent / 'train_inventory.jsonl'
    inputs.verify({'path': str(path), 'sha256': baseline['files']['train_inventory.jsonl']['sha256']})
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            require(record['row_id'] not in inventory and record['split'] == 'train',
                    'invalid frozen training inventory')
            inventory[record['row_id']] = record
    require(len(inventory) == sum(baseline['counts'][stage] for stage in ('S0', 'S1', 'S2')),
            'baseline inventory count differs')
    return inventory


def held_out_model_identities(inputs, baseline):
    """Read only hash/token receipts for the original opaque held-out shards.

    The published baseline pins these reports. Their row entries contain IDs,
    token counts and hashes, never requests, tool observations, or answers.
    No referenced artifact JSONL is opened by this function.
    """
    expected_cases = {item['case_id'] for item in baseline['cases']}
    seen_cells, identities, counts = set(), set(), Counter()
    allowed = {'row_id', 'tokens', 'assistant_tokens', 'model_trace_sha256',
               'split_unit', 'wrapper_index', 'request_template_index'}
    for pin in baseline['historical_dependency_pins']:
        path = Path(pin['path'])
        if path.name != 'report.json' or path.parent.name not in ('validation', 'test'):
            continue
        report, _ = inputs.json(pin)
        case, split = report.get('case_id'), report.get('split')
        require(case in expected_cases and split == path.parent.name,
                'held-out hash receipt is outside the frozen case/split coverage')
        require((case, split) not in seen_cells and report.get('quota') == 64
                and len(report.get('rows', ())) == 64,
                'held-out hash receipt is duplicated or incomplete')
        seen_cells.add((case, split))
        for row in report['rows']:
            require(set(row) <= allowed and {'row_id', 'model_trace_sha256', 'tokens', 'assistant_tokens',
                                            'split_unit'} <= set(row),
                    'held-out report row is not an ordinary identity/token receipt')
            identity = row['model_trace_sha256']
            require(isinstance(identity, str) and len(identity) == 64
                    and set(identity) <= set('0123456789abcdef') and identity not in identities,
                    'held-out model identity is invalid or duplicated')
            identities.add(identity)
            counts[split] += 1
    require(seen_cells == {(case, split) for case in expected_cases for split in ('validation', 'test')},
            'frozen held-out identity receipt coverage is incomplete')
    return identities, {'source': 'baseline-pinned held-out shard identity/token reports only',
        'splits': dict(sorted(counts.items())), 'unique_model_traces': len(identities),
        'model_identities_sha256': hashlib.sha256(encoded(sorted(identities))).hexdigest(),
        'held_out_bodies_parsed': False}


def _replay_lengths(inputs, baseline):
    pins = {pin['path']: pin for pin in baseline['historical_dependency_pins']}
    require(REPLAY_LENGTHS in pins, 'baseline does not pin replay length eligibility')
    report, _ = inputs.json(pins[REPLAY_LENGTHS])
    require(report['max_length'] == 8192 and report['truncation_applied'] is False,
            'replay eligibility uses a different length policy')
    for pin in report['input_pins']:
        inputs.verify(pin)
    return report


def _extend_replay(inputs, baseline, lengths, original, budget, seed):
    """Choose only unused source IDs and model identities from pinned train pools."""
    reports = []
    for stage in ('S1', 'S0'):
        required = budget['replay'][stage] - len(original[stage])
        require(required >= 0, 'the expanded mixture cannot discard original replay')
        source_ids = {item['source_record_id'] for item in original[stage]}
        existing_models = {item['model_trace_sha256'] for item in original[stage]}
        previous = next(item for item in baseline['replay'] if item['stage'] == stage)
        if required == 0:
            reports.append({'stage': stage, 'source_pool': previous['source_pool'],
                'original_rows_preserved': len(source_ids), 'added_rows': 0,
                'selection': {'training_only': True, 'replacement': False, 'selected_rows': 0}})
            continue
        pool, source = load_replay_pool(inputs.root, stage)
        require(source == previous['source_pool'] == lengths['stages'][stage]['source_pool'],
                'replay pool differs from the pinned original selection population')
        inputs.verify({'path': source['source_config'], 'sha256': source['source_config_sha256']})
        for component in source['sources']:
            inputs.verify({'path': component['manifest_path'], 'sha256': component['manifest_sha256']})
            inputs.verify({'path': component['path'], 'sha256': component['sha256']})
        checks = {item['row_id']: item for item in lengths['stages'][stage]['rows']}
        available, seen_models = [], set(existing_models)
        for source_row in pool:
            source_id = source_row['row_id']
            if source_id in source_ids:
                continue
            row = adapt_replay_row(source_row, stage)
            check = checks.get(row['row_id'])
            require(check is not None and check['row_id'] == row['row_id']
                    and check['model_trace_sha256'] == source_trace_sha256(row),
                    'replay source lacks hash-bound complete-wire length evidence')
            if check['tokens'] > 8192:
                continue
            require(0 < check['assistant_tokens'] <= check['tokens'], 'invalid replay supervision evidence')
            identity = model_trace_sha256(row)
            if identity not in seen_models:
                available.append(row)
                seen_models.add(identity)
        del pool
        selected, selection = select_replay_rows(available, required, stage=stage, seed=seed)
        del available
        reports.append({'stage': stage, 'source_pool': source, 'original_rows_preserved': len(source_ids),
                        'added_rows': len(selected), 'selection': selection})
        for row in selected:
            check = checks[row['row_id']]
            yield stage, row, check, reports
    yield None, None, None, reports


def _write_sidecars(inputs, staging, sidecars):
    files = {}
    reserved = {'train.jsonl', 'validation.jsonl', 'test.jsonl', 'manifest.json', 'row_checks.jsonl'}
    for name, value in sorted(sidecars.items()):
        require(Path(name).name == name and name not in reserved, 'sidecar name is reserved or not a basename')
        target = staging / name
        if isinstance(value, Path):
            source = inputs.path(value)
            inputs.read({'path': str(source)}) if source.stat().st_size < 1024 * 1024 else inputs.verify(
                {'path': str(source), 'sha256': artifact(source)['sha256']})
            shutil.copyfile(source, target)
        elif isinstance(value, bytes):
            target.write_bytes(value)
        else:
            target.write_bytes(encoded(value))
        files[name] = artifact(target)
    return files


def assemble_release(root, *, selected_rows: Iterable[tuple[bytes, Mapping]], quotas: Mapping[str, int],
                     output_dir, policy_path=POLICY, sidecars=None, input_pins=(), baseline_path=BASELINE,
                     progress=lambda message: None):
    """Publish one deterministic immutable corpus, or verify an identical rebuild.

    All original S2 IDs must occur in the selection. New rows must belong to an
    editable type and carry an original-source training split verification.
    Sidecar values may be Paths, raw bytes, or JSON-compatible values.
    """
    inputs = Inputs(Path(root))
    baseline, baseline_pin = inputs.json({'path': str(baseline_path)})
    baseline_manifest, _ = inputs.json(baseline['baseline_manifest'])
    policy, policy_pin = inputs.json({'path': str(policy_path)})
    require(policy['release_id'] == 's2_production_v2_8k', 'unexpected revised release identity')
    require(policy['training']['stage_mix_units'] == {'S2': 16, 'S1': 3, 'S0': 1}
            and policy['training']['max_length'] == 8192
            and policy['training']['truncation_allowed'] is False,
            'revised policy changed mix or complete-wire budget')
    for pin in input_pins:
        inputs.verify(pin)
    inputs.read({'path': str(Path(__file__).resolve())})
    cases = {item['case_id']: item for item in baseline['cases']}
    budget = stage_budget(quotas, cases, baseline['replay_capacity_rows'])
    original = _inventories(inputs, baseline, baseline_path)
    baseline_root = inputs.path(baseline['baseline_manifest']['path']).parent
    source_train = baseline_root / 'train.jsonl'
    inputs.verify({'path': str(source_train), 'sha256': baseline['corpus_files']['train.jsonl']['sha256']})
    lengths = _replay_lengths(inputs, baseline)
    held_out, held_out_proof = held_out_model_identities(inputs, baseline)
    original_replay = {stage: [item for item in original.values() if item['stage'] == stage] for stage in ('S1', 'S0')}
    routes = baseline['contract_routes']
    recipe, _ = inputs.json(baseline['recipe'])
    seed = recipe['seed']
    output = inputs.path(output_dir)
    require(output.is_relative_to(inputs.root / 'data/world_model_v4/corpora')
            and output != baseline_root and not output.is_symlink(), 'invalid immutable release destination')
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, per_case, groups, wrappers = Counter(), Counter(), defaultdict(set), defaultdict(Counter)
    seen_ids, seen_models, replay_sources = set(), set(), {'S1': set(), 'S0': set()}
    maximum = baseline_manifest['max_tokens']['train']
    with tempfile.TemporaryDirectory(prefix='s2-release-spool-') as temp, tempfile.TemporaryDirectory(
            prefix='.s2-release-', dir=output.parent) as stage:
        staging = Path(stage)
        db = sqlite3.connect(str(Path(temp) / 'rows.sqlite'))
        db.execute('CREATE TABLE rows (ordering TEXT PRIMARY KEY, raw BLOB, receipt BLOB)')

        def add(row, raw, check, stage_name, disposition, tokens):
            nonlocal maximum
            identity, row_id = model_trace_sha256(row), row['row_id']
            require(row_id not in seen_ids and identity not in seen_models, 'duplicate row or model-visible training trace')
            require(identity not in held_out, 'training candidate duplicates a frozen held-out model trace')
            seen_ids.add(row_id)
            seen_models.add(identity)
            flatten_row(row, expected_split='train', contract_routes=routes)
            if stage_name != 'S2':
                source_id = row['metadata']['source_record_id']
                require(source_id not in replay_sources[stage_name], 'duplicate replay source ID')
                replay_sources[stage_name].add(source_id)
            digest = hashlib.sha256(raw).hexdigest()
            receipt = dict(check) | {'row_id': row_id, 'stage': stage_name, 'disposition': disposition,
                'output_raw_sha256': digest, 'model_trace_sha256': identity,
                'split_unit': row['metadata']['split_unit']}
            if tokens is not None:
                receipt['tokens'] = tokens
                maximum = max(maximum, tokens)
            order = hashlib.sha256(f'{seed}:{identity}'.encode()).hexdigest()
            db.execute('INSERT INTO rows VALUES (?, ?, ?)', (order, raw, encoded(receipt)))
            counts[stage_name] += 1

        progress('Checking selected S2 rows and protected bytes')
        overlay_modules_pinned = set()
        for raw, check in selected_rows:
            row_id = check['row_id']
            frozen = original.get(row_id)
            candidate = json.loads(raw)
            case = candidate['metadata']['catalog_case_id']
            require(case in cases and candidate['metadata'].get('source_stage') is None, 'selected row is not a retained S2 case')
            protected = cases[case]['disposition'] == 'protected'
            for marker, module_name in (('contrastive_request', 's2_pair_requests_v2.py'),
                                        ('minimal_pair_request', 's2_pair_requests_minimal_v2.py')):
                if candidate['metadata'].get(marker) is not None and module_name not in overlay_modules_pinned:
                    inputs.read({'path': str(Path(__file__).with_name(module_name))})
                    if marker == 'minimal_pair_request':
                        inputs.verify({'path': str(inputs.path(baseline_path).parent / 'protected_inventory.jsonl'),
                                       'sha256': baseline['files']['protected_inventory.jsonl']['sha256']})
                    overlay_modules_pinned.add(module_name)
            row, tokens = checked_training_row(raw, check, routes, frozen=frozen, protected=protected,
                                              anchor_inventory=original)
            if frozen is None:
                validate_added_split(row, check, protected=protected)
            else:
                require(frozen['stage'] == 'S2' and frozen['case_id'] == case, 'selected row reuses an unrelated baseline ID')
            add(row, raw, check, 'S2', 'protected' if protected else 'editable', tokens)
            per_case[case] += 1
            require(per_case[case] <= quotas[case], 'a selected case exceeds its quota')
            groups[case].add(row['metadata']['split_unit'])
            wrappers[case][str(row['metadata'].get('wrapper_index'))] += 1
        require(dict(per_case) == dict(quotas), 'selected case counts differ from allocated quotas')
        require({item['row_id'] for item in original.values() if item['stage'] == 'S2'} <= seen_ids,
                'the release discarded an original S2 training row')
        progress('Copying original replay bytes')
        with source_train.open('rb') as stream:
            for stage_name in ('S1', 'S0'):
                check_by_source = {item['row_id']: item for item in lengths['stages'][stage_name]['rows']}
                for frozen in original_replay[stage_name]:
                    stream.seek(frozen['byte_offset'])
                    raw = stream.read(frozen['byte_length'])
                    require(hashlib.sha256(raw).hexdigest() == frozen['raw_row_sha256'], 'original replay bytes changed')
                    row = json.loads(raw)
                    require(model_trace_sha256(row) == frozen['model_trace_sha256'], 'original replay identity changed')
                    check = check_by_source[frozen['row_id']]
                    require(source_trace_sha256(row) == check['model_trace_sha256'], 'original replay length binding changed')
                    add(row, raw, {'original_raw_sha256': frozen['raw_row_sha256'], 'raw_bytes_identical': True,
                                  'source_record_id': frozen['source_record_id'], 'assistant_tokens': check['assistant_tokens']},
                        stage_name, 'original_replay', check['tokens'])
        progress('Extending replay without replacement')
        replay_reports = []
        for stage_name, row, check, replay_reports in _extend_replay(inputs, baseline, lengths, original_replay, budget, seed):
            if stage_name is not None:
                add(row, row_bytes(row), {'source_record_id': row['metadata']['source_record_id'],
                    'source_row_sha256': row['metadata']['production_replay']['source_row_sha256'],
                    'source_length_model_trace_sha256': check['model_trace_sha256'],
                    'assistant_tokens': check['assistant_tokens']}, stage_name, 'additional_replay', check['tokens'])
        require(dict(counts) == {'S2': budget['s2']['train'], **budget['replay']}, 'assembled stage counts differ from exact mix')
        db.commit()
        progress('Writing deterministic mixed training corpus')
        with (staging / 'train.jsonl').open('wb') as train, (staging / 'row_checks.jsonl').open('wb') as checks:
            for raw, receipt in db.execute('SELECT raw, receipt FROM rows ORDER BY ordering'):
                train.write(raw)
                checks.write(receipt)
        db.close()
        files = {'train.jsonl': artifact(staging / 'train.jsonl')}
        for split in ('validation', 'test'):
            name = split + '.jsonl'
            source = baseline_root / name
            inputs.verify({'path': str(source), 'sha256': baseline['corpus_files'][name]['sha256']})
            shutil.copyfile(source, staging / name)
            files[name] = artifact(staging / name)
            require(files[name] == baseline['corpus_files'][name], 'opaque held-out copy differs')
        sidecar_files = _write_sidecars(inputs, staging, sidecars or {})
        sidecar_files['row_checks.jsonl'] = artifact(staging / 'row_checks.jsonl')
        entries = []
        for entry in baseline_manifest['case_entries']:
            revised = copy.deepcopy(entry)
            key = revised['case_id']
            revised['counts']['train'] = per_case[key]
            revised['source_groups']['train'] = len(groups[key])
            revised['wrapper_counts']['train'] = dict(sorted(wrappers[key].items()))
            entries.append(revised)
        manifest = {'schema_version': SCHEMA, 'production_id': policy['release_id'],
            'baseline': baseline_pin, 'baseline_id': baseline['baseline_id'], 'release_policy': policy_pin,
            'catalog': baseline_manifest['catalog'], 'scope': baseline['scope'], 'retained_cases': len(cases),
            'excluded_case_ids': baseline['excluded_case_ids'], 'per_case_quotas': dict(sorted(quotas.items())),
            'budget': budget, 'case_entries': entries, 'contract_routes': routes, 'files': files,
            'sidecars': sidecar_files, 'max_tokens': baseline_manifest['max_tokens'] | {'train': maximum},
            'max_length': 8192, 'truncation_applied': False, 'whole_trace_source_and_supervision_checked': True,
            'duplicate_model_traces': 0, 'unique_training_model_traces': len(seen_models),
            'cross_split_duplicate_model_traces': 0, 'held_out_identity_comparison': held_out_proof,
            'split_separation': 'All added S2 rows carry original-source training split verification; original groups and held-out files unchanged.',
            'replay': replay_reports, 'original_replay_rows_preserved': sum(len(rows) for rows in original_replay.values()),
            'protected_rows_preserved': sum(cases[key]['disposition'] == 'protected' for key in cases) * 512,
            'original_s2_rows_preserved': baseline['counts']['S2'],
            'input_pins': sorted([{'path': inputs.name(path), 'sha256': digest} for path, digest in inputs.verified.items()], key=lambda p: p['path']),
            'case_coverage_ready': True, 'production_export_allowed': True, 'data_ready': True,
            'training_ready': False, 'submission_authorized': False, 'jobs_submitted': False,
            'llm_rewrites_applied': False, 'regression_fitted': False,
            'held_out_bodies_parsed': False, 'ordering': 'SHA256(seed:canonical-model-trace-sha256)',
            'panel_id': baseline_manifest['panel_id'],
            'trainer_interface': ['trace_json', 'metadata_json', 'question_family', 'record_id', 'fact_id', 'prompt_form_id', 'split']}
        manifest['build_id'] = hashlib.sha256(encoded(manifest)).hexdigest()
        (staging / 'manifest.json').write_bytes(encoded(manifest))
        inputs.assert_unchanged()
        publish(staging, output)
    return manifest


def verify_release(root, output_dir):
    """Recheck published hashes and actual row identities without held-out decoding."""
    inputs = Inputs(Path(root))
    directory = inputs.path(output_dir)
    manifest, _ = inputs.json({'path': str(directory / 'manifest.json')})
    require(manifest.get('schema_version') == SCHEMA and manifest['build_id'] == hashlib.sha256(encoded(
        {key: value for key, value in manifest.items() if key != 'build_id'})).hexdigest(), 'release manifest identity differs')
    expected = manifest['files'] | manifest['sidecars']
    require({path.name for path in directory.iterdir()} == set(expected) | {'manifest.json'}, 'release artifact set differs')
    for name, receipt in expected.items():
        path = inputs.path(directory / name)
        require(not (directory / name).is_symlink() and artifact(path) == receipt, 'release artifact changed: ' + name)
    for pin in manifest['input_pins']:
        inputs.verify(pin)
    baseline, _ = inputs.json(manifest['baseline'])
    held_out, held_out_proof = held_out_model_identities(inputs, baseline)
    require(held_out_proof == manifest['held_out_identity_comparison'], 'held-out identity proof differs')
    counts, cases, seen_ids, seen_models = Counter(), Counter(), set(), set()
    with (directory / 'train.jsonl').open('rb') as rows, (directory / 'row_checks.jsonl').open() as checks:
        for raw, line in zip(rows, checks, strict=True):
            row, check = json.loads(raw), json.loads(line)
            identity = model_trace_sha256(row)
            require(hashlib.sha256(raw).hexdigest() == check['output_raw_sha256']
                    and row['row_id'] == check['row_id'] and identity == check['model_trace_sha256'],
                    'release actual row differs from its receipt')
            require(row['row_id'] not in seen_ids and identity not in seen_models, 'release contains duplicate identities')
            require(identity not in held_out, 'release training trace duplicates a held-out trace')
            seen_ids.add(row['row_id'])
            seen_models.add(identity)
            flatten_row(row, expected_split='train', contract_routes=manifest['contract_routes'])
            stage = row['metadata'].get('source_stage', 'S2')
            counts[stage] += 1
            if stage == 'S2':
                cases[row['metadata']['catalog_case_id']] += 1
    require(dict(counts) == {'S2': manifest['budget']['s2']['train'], **manifest['budget']['replay']}
            and dict(cases) == manifest['per_case_quotas'], 'release actual quotas or stage mix differ')
    inputs.assert_unchanged()
    return {'valid': True, 'build_id': manifest['build_id'], 'training_rows': sum(counts.values()),
            'stage_counts': dict(counts), 'held_out_bodies_parsed': False}
