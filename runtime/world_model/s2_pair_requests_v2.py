"""Canonical literal requests for newly generated editable contrastive rows.

This additive format does not change a historical validator. The caller first
executes and independently validates the source trajectory. This module binds
its literal task to a deterministic request, preserving every observation,
reasoning segment, tool call, answer, and existing metadata field exactly.
"""
from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import hashlib
import importlib
import json

from .s2_case_specs_v2 import load_case_specs
from .s2_production_identity import model_trace_sha256

VERSION = 'mentor-rl-s2-pair-request-v2'
LITERAL_FIELDS = {'request', 'options', 'framing', 'workflow_target'}
MARKER_FIELDS = {'schema_version', 'source_row_id', 'source_row_sha256', 'task_sha256'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _hash(value):
    return hashlib.sha256((_json(value) + '\n').encode()).hexdigest()


def row_wire(row):
    """Preserve order-sensitive model and row fields when checking exact bytes."""
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


@lru_cache(maxsize=1)
def _editable_cases():
    return frozenset(case['case_id'] for case in load_case_specs()['cases'] if case['disposition'] == 'editable')


def _check_row(row, *, source):
    require(isinstance(row, dict) and list(row) == ['row_id', 'messages', 'tools', 'metadata'],
            'request overlay requires an ordinary ordered production row')
    meta = row['metadata']
    require(meta.get('catalog_case_id') in _editable_cases() and meta.get('split') == 'train'
            and meta.get('source_stage') is None,
            'request overlays are limited to editable S2 training types')
    require(len(row['messages']) >= 4 and [m['role'] for m in row['messages'][:3]] == ['system', 'harness', 'user']
            and sum(m['role'] == 'user' for m in row['messages']) == 1,
            'request overlay requires one literal source user turn')
    require(isinstance(row['messages'][2]['content'], str), 'request content is not text')
    if source:
        require('contrastive_request' not in meta, 'request overlays cannot be stacked')
    return meta


def _task(plan_or_task):
    require(isinstance(plan_or_task, dict), 'request overlay requires a source task or plan')
    value = plan_or_task.get('task', plan_or_task)
    require(isinstance(value, dict) and LITERAL_FIELDS <= set(value), 'source task omits literal request fields')
    return deepcopy(value)


def literal_task(plan_or_task):
    """Return only visible request/options and the coupled workflow dimension."""
    task = _task(plan_or_task)
    result = {key: deepcopy(task[key]) for key in ('request', 'options', 'framing', 'workflow_target')}
    require(isinstance(result['request'], dict) and isinstance(result['options'], dict),
            'literal request and options must be objects')
    framing, target = result['framing'], result['workflow_target']
    require(framing in ('direct', 'step') and (target is None if framing == 'direct'
            else isinstance(target, str) and bool(target.strip())), 'invalid framing/workflow target')
    _json(result)  # Reject NaN and non-JSON values before rendering or hashing.
    return result


def canonical_user(plan_or_task):
    """A fixed template; only the declared literal JSON values can vary."""
    task = literal_task(plan_or_task)
    return ('Task framing: ' + _json({key: task[key] for key in ('framing', 'workflow_target')})
            + '\nRequest: ' + _json({key: task[key] for key in ('request', 'options')}))


def _bound_task(source_row, plan_or_task):
    meta = _check_row(source_row, source=True)
    task = _task(plan_or_task)
    require(task.get('case_id') == meta['catalog_case_id'] and task.get('family') == meta['question_family']
            and task.get('split') == 'train', 'source plan is detached from row case/family/split')
    number = int(meta['question_family'].split('.')[1])
    adapter = importlib.import_module(f'runtime.world_model.s2_{number}_trace_rollout_v2')
    interpreted = asdict(adapter.literal_task(source_row)[0])
    require(all(key in task and _json(task[key]) == _json(value) for key, value in interpreted.items()),
            'source plan literal task differs from the original row interpretation')
    literal_task(task)
    return task


def _expected(source_row, task):
    source_hash = hashlib.sha256(row_wire(source_row)).hexdigest()
    task_hash = _hash(literal_task(task))
    marker = {'schema_version': VERSION, 'source_row_id': source_row['row_id'],
              'source_row_sha256': source_hash, 'task_sha256': task_hash}
    result = deepcopy(source_row)
    result['messages'][2]['content'] = canonical_user(task)
    result['row_id'] = 's2pairreq_' + _hash([VERSION, source_hash, task_hash])[:32]
    result['metadata']['contrastive_request'] = marker
    return result


def parse_request(actual_row):
    """Independently parse the exact versioned format and verify its task binding."""
    meta = _check_row(actual_row, source=False)
    marker = meta.get('contrastive_request')
    require(isinstance(marker, dict) and set(marker) == MARKER_FIELDS and marker['schema_version'] == VERSION,
            'request overlay metadata version or fields differ')
    require(isinstance(marker['source_row_id'], str) and bool(marker['source_row_id']), 'missing source row identity')
    for field in ('source_row_sha256', 'task_sha256'):
        value = marker[field]
        require(isinstance(value, str) and len(value) == 64 and set(value) <= set('0123456789abcdef'),
                'request overlay hash is invalid')
    parts = actual_row['messages'][2]['content'].split('\n')
    require(len(parts) == 2 and parts[0].startswith('Task framing: ') and parts[1].startswith('Request: '),
            'request overlay differs from the two-line canonical template')
    try:
        frame, request = json.loads(parts[0][len('Task framing: '):]), json.loads(parts[1][len('Request: '):])
    except (ValueError, TypeError) as error:
        raise ValueError('request overlay has invalid literal JSON') from error
    require(isinstance(frame, dict) and set(frame) == {'framing', 'workflow_target'}
            and isinstance(request, dict) and set(request) == {'request', 'options'},
            'request overlay contains missing or unauthorized fields')
    task = literal_task({**request, **frame})
    require(task['framing'] == meta.get('framing'), 'canonical framing differs from row metadata')
    require(actual_row['messages'][2]['content'] == canonical_user(task) and _hash(task) == marker['task_sha256'],
            'request overlay literal task or canonical bytes changed')
    require(actual_row['row_id'] == 's2pairreq_' + _hash([VERSION, marker['source_row_sha256'], marker['task_sha256']])[:32],
            'request overlay row identity is detached from its source/task')
    return task


def validate_request(actual, source_row, plan_task_or_plan):
    """Prove a source-bound literal request and unchanged non-request row bytes.

    The receipt carries its source row and original task so assembly can rerun
    this comparison rather than trusting a boolean producer assertion.
    """
    task = _bound_task(source_row, plan_task_or_plan)
    actual_task = parse_request(actual)
    expected = _expected(source_row, task)
    require(_json(actual_task) == _json(literal_task(task)), 'actual request differs from validated source task')
    require(row_wire(actual) == row_wire(expected),
            'request overlay changed fields beyond user content, deterministic row ID, and declared lineage')
    return {'schema_version': VERSION, 'valid': True, 'independent': True,
            'literal_task_verified': True, 'non_request_fields_unchanged': True,
            'source_row_sha256': hashlib.sha256(row_wire(source_row)).hexdigest(),
            'plan_task_sha256': _hash(task), 'task_sha256': _hash(actual_task),
            'output_raw_sha256': hashlib.sha256(row_wire(actual)).hexdigest(),
            'model_trace_sha256': model_trace_sha256(actual),
            'source_row': deepcopy(source_row), 'source_row_json': row_wire(source_row).decode(), 'plan_task': task}


def apply_request(row, plan):
    """Overlay one already validated editable source row; never mutate its input."""
    task = _bound_task(row, plan)
    result = _expected(row, task)
    return result, validate_request(result, row, task)
