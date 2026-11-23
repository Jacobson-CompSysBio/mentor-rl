"""Independent training trace validation alongside the frozen producer checks.

No Step 4 policy, derivation, compiler, executor, or renderer function is called.
Original source tools and approved family evidence contracts remain the oracle.
"""

from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import re

from jsonschema import Draft202012Validator

from .s2_case_specs_v2 import get_case_spec, load_case_specs
from .s2_trace_validation_common_v2 import (
    TraceValidationError, require, same, digest, encoded, evidence_ids, failure_allowance,
)
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_trace_validation_render_v2 import validate_rendered


VERSION = 'mentor-rl-s2-independent-trace-validation-v2'
SCHEMA_PATH = Path(__file__).with_name('s2_trace_plan_v2.schema.json')
GENE_ID = re.compile(r'ENSG[0-9]{11}\Z')
OPERATIONS = ('layer_edge', 'multiplex_edge', 'layer_neighbors', 'multiplex_neighbors', 'gene_layers',
              'nodes_by_layer', 'shared_neighbors', 'degree', 'induced_subgraph', 'connected_components',
              'path', 'membership_claim', 'edge_claim')


@lru_cache(maxsize=1)
def _schema():
    schema = json.loads(SCHEMA_PATH.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


@lru_cache(maxsize=1)
def _pinned_bundle_id():
    # Verify the frozen metadata root once per process. A caller-supplied bundle
    # may avoid repeated loading, but cannot replace approved case definitions.
    return load_case_specs()['bundle_id']


def _interpretation(task):
    request = task['request']
    return {'operation': task['options'].get('question_kind', OPERATIONS[int(task['family'].split('.')[1]) - 1]),
            'scope': {key: deepcopy(request[key]) for key in
                      ('multiplex_id', 'layer_id', 'layer_scope', 'direction', 'connectivity_kind') if key in request},
            'query_kind': {**{key: deepcopy(request[key]) for key in
                            ('request_kind', 'edge_query', 'mode', 'top_k', 'cursor') if key in request}, **deepcopy(task['options'])},
            'answer_fields': task['answer_fields'], 'framing': task['framing'], 'workflow_target': task['workflow_target']}


def _identities(task, observations):
    request = task['request']
    field = next((key for key in ('genes', 'gene_ids', 'queries', 'gene', 'gene_id') if key in request), None)
    if field is None:
        return []
    values = request[field] if isinstance(request[field], list) else [request[field]]
    output = []
    for value in values:
        literal = value.get('gene_id') if isinstance(value, dict) else value
        matches = []
        if isinstance(literal, str):
            for observation in observations:
                if not observation['operation'].startswith('lookup_human_'):
                    continue
                answer = observation.get('result') or {}
                if (literal in observation['arguments'].values() or literal == answer.get('gene_id')
                        or isinstance(answer.get('gene_symbol'), str)
                        and literal.strip().casefold() == answer['gene_symbol'].casefold()):
                    matches.append(observation)
        gene = next((item['result'].get('gene_id') for item in matches if item['status'] == 'resolved'), None)
        canonical = isinstance(literal, str) and GENE_ID.fullmatch(literal) is not None
        output.append({'literal': literal, 'gene_id': literal if canonical else gene,
                       'state': 'canonical_literal' if canonical else 'resolved' if gene else matches[0]['status'] if matches else 'unresolved',
                       'registry_evidence_ids': list(dict.fromkeys(key for item in matches for key in evidence_ids(item)))})
    return output


def _inventory(records, retained_ids, graph_version):
    output = []
    for record in records:
        observation = record['observation']
        result = observation.get('result') or {}
        collection = result.get('collection') or {}
        graph = observation['provenance']['graph']
        versions = {item.get('graph_version') for item in graph}
        relation = 'unattributed' if not graph else 'matching' if versions == {graph_version} else 'different'
        retained = record['record_id'] in retained_ids
        state = ('failed' if observation['status'] == 'error' else 'complete' if collection.get('complete') is True
                 else 'bounded' if collection.get('mode') == 'top_k' else 'truncated' if collection.get('complete') is False
                 else 'not_declared')
        eligible = observation['status'] != 'error' and (relation == 'matching' or not graph and bool(observation['provenance']['registry']))
        output.append({'record_id': record['record_id'], 'evidence_ids': evidence_ids(observation), 'origin': record['origin'],
                       'operation': observation['operation'], 'status': observation['status'], 'collection_state': state,
                       'selection_mode': collection.get('mode'), 'input_cursor_present': observation['arguments'].get('cursor') is not None,
                       'next_cursor_present': collection.get('next_cursor') is not None,
                       'total_count_known': collection.get('total_count') is not None, 'graph_version_relation': relation,
                       'visible_flags': {key: result[key] for key in ('edge_exists', 'edge_exists_any_layer', 'path_found', 'present')
                                         if key in result and (result[key] is None or isinstance(result[key], bool))},
                       'retained_by_policy': retained, 'used_by_policy': retained and eligible,
                       'arguments': observation['arguments'], 'visible_result': observation.get('result'),
                       'failure': {key: observation[key] for key in ('error_code', 'message') if key in observation}})
    return output


def _missing_members(value):
    if isinstance(value, dict):
        return bool(value.get('missing_gene_ids')) or value.get('present') is False or any(_missing_members(item) for item in value.values())
    return isinstance(value, list) and any(_missing_members(item) for item in value)


def _decision(task, proof, previous, failures):
    call, status, issue = proof['next_call'], proof['status'], proof['issue_code']
    if previous is not None and previous['response']['status'] == 'error':
        response = previous['response']
        if response.get('error_code') == 'SEARCH_INCOMPLETE':
            allowance = None
        else:
            allowance = failure_allowance(response)
        if allowance == 1:
            require(failures == 1 and same(call, previous['call']), 'RETRY_CALL', 'a retry must repeat its failed call exactly once')
            return {'kind': 'retry', 'status': None, 'reason_code': 'VISIBLE_RETRY_ALLOWANCE',
                    'detail': 'The last response grants one retry of the same required call.', 'workflow_target': None}
        return {'kind': 'defer', 'status': 'error', 'reason_code': response['error_code'],
                'detail': 'The required acquisition failed without a remaining retry allowance.', 'workflow_target': None}
    if call is not None:
        return {'kind': 'call', 'status': None, 'reason_code': 'MISSING_REQUIRED_EVIDENCE',
                'detail': 'The family reference policy requires this exact acquisition at the current prefix.', 'workflow_target': None}
    missing = int(task['family'].split('.')[1]) <= 5 and _missing_members(proof['result'])
    if issue or status != 'resolved' or missing:
        reason = issue or ('NO_MULTIPLEX_MEMBERSHIP' if missing else 'UNRESOLVED_PREREQUISITE')
        return {'kind': 'defer', 'status': 'not_found' if missing else status, 'reason_code': reason,
                'detail': 'The visible prerequisite or requested claim remains unresolved: ' + reason + '.', 'workflow_target': None}
    require(proof['result'] is not None, 'DECISION_RESULT', 'completion lacks a justified result')
    workflow = task['framing'] == 'step'
    return {'kind': 'continue' if workflow else 'stop', 'status': status,
            'reason_code': 'WORKFLOW_STEP_COMPLETE' if workflow else 'STANDALONE_REQUEST_COMPLETE',
            'detail': 'The requested workflow step is complete.' if workflow else 'The standalone request is complete.',
            'workflow_target': task['workflow_target'] if workflow else None}


def _validate(plan, bundle, source, rendered_turns):
    require(bundle.get('bundle_id') == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({key: value for key, value in bundle.items() if key != 'bundle_id'}),
            'CASE_BUNDLE', 'case specifications differ from the pinned approved bundle')
    errors = sorted(_schema().iter_errors(plan), key=lambda error: str(error.path))
    require(not errors, 'PLAN_SCHEMA', errors[0].message if errors else '')
    require(plan['plan_id'] == digest({key: value for key, value in plan.items() if key != 'plan_id'}),
            'PLAN_HASH', 'plan identity differs from its contents')
    task = plan['task']
    require(task['case_id'] == plan['case_id'] and task['family'] == plan['case_id'].rsplit('.', 1)[0],
            'CASE_BINDING', 'task and plan name different cases')
    require(task['split'] == 'train', 'TRAINING_ONLY', 'only training fixture traces may be audited')
    target = task['workflow_target']
    require(task['framing'] in ('direct', 'step') and (task['framing'] == 'step') == bool(target)
            and (target is None or isinstance(target, str) and target.strip() == target and bool(target)),
            'WORKFLOW_TARGET', 'workflow framing requires one actual named later step')
    spec = get_case_spec(bundle, plan['case_id'])
    require(plan['case_spec_bundle_id'] == bundle['bundle_id'] and plan['disposition'] == spec['disposition']
            and plan['baseline_case_sha256'] == digest(spec['baseline'])
            and plan['binding_reference_policy'] == spec['execution']['reference_policy']
            and same(task['answer_fields'], spec['result']['root_fields']),
            'CASE_BINDING', 'case specification or protected baseline binding differs')
    replay = SourceReplay(source)
    require(same(replay.public, plan['public_graph']) and same(replay.receipt, plan['execution_source']),
            'SOURCE_BINDING', 'source content, registry, transport, or public graph pin differs')
    records, events = {}, {}
    provenance_ids = {}
    for record in plan['records']:
        key = record['record_id']
        require(key not in records and key == digest(record['observation']), 'RECORD_HASH', 'duplicate or changed evidence record')
        require(record['available_at'] < len(plan['turns']), 'FUTURE_EVIDENCE', 'observation appears after execution ends')
        records[key] = record
        for identity in evidence_ids(record['observation']):
            require(identity not in provenance_ids or same(provenance_ids[identity], record['observation']),
                    'EVIDENCE_ID', 'one evidence ID names different observations')
            provenance_ids[identity] = record['observation']
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'FUTURE_EVIDENCE', 'supplied observation is not visible initially')
            replay.supplied(record['observation'])
    for event in plan['tool_events']:
        index = event['turn_index']
        require(index not in events and index < len(plan['turns']) - 1, 'CALL_TIMELINE', 'duplicate or detached tool event')
        require(event['record_id'] in records, 'CALL_RECORD', 'tool event lacks its observation record')
        record = records[event['record_id']]
        expected = {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}
        require(record['origin'] == 'tool' and record['available_at'] == index + 1 and same(record['observation'], expected),
                'CALL_RECORD', 'tool observation is detached from its response or visible before acquisition')
        events[index] = event
    require(set(events) == set(range(len(plan['turns']) - 1)), 'CALL_TIMELINE', 'calls do not cover each nonterminal turn')
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'CALL_RECORD', 'unacquired tool observation')
    from .s2_trace_validation_semantics_v2 import inspect_prefix
    from .s2_trace_validation_values_v2 import validate_values
    failures = 0
    for index, turn in enumerate(plan['turns']):
        require(turn['index'] == index, 'TURN_ORDER', 'turn indexes are not consecutive', turn=index)
        visible = [record for record in plan['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [record['record_id'] for record in visible],
                'FUTURE_EVIDENCE', 'prefix cites future evidence or omits visible evidence', turn=index)
        observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        proof = inspect_prefix(task, plan['public_graph'], observations)
        require(turn['policy_entrypoint'] == proof['entrypoint'], 'POLICY_BINDING', 'recorded family hook differs from the adjudicated operation', turn=index)
        used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used,
                'EVIDENCE_USAGE', 'evidence retention is not justified by the visible family proof', turn=index)
        require(same(turn['request_interpretation'], _interpretation(task)), 'REQUEST_INTERPRETATION', 'operation, scope, query kind, or framing differs', turn=index)
        require(same(turn['identities'], _identities(task, observations)), 'IDENTITY', 'identity mapping or registry evidence differs', turn=index)
        require(same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version'])),
                'EVIDENCE_INVENTORY', 'evidence scope, values, applicability, or transport state differs', turn=index)
        require(same(turn['result'], proof['result']), 'RESULT', 'result is not justified by the visible approved evidence', turn=index)
        require(same(turn['provenance'], proof['provenance']), 'PROVENANCE', 'result provenance differs from its evidence proof', turn=index)
        for channel in ('registry', 'graph'):
            available = [item for observation in observations for item in observation['provenance'][channel]]
            require(all(any(same(item, candidate) for candidate in available) for item in turn['provenance'][channel]),
                    'PROVENANCE', 'result cites evidence outside this prefix', turn=index)
        previous = events.get(index - 1)
        if index == 0 and proof['next_call'] is not None:
            for record in reversed(visible):
                observation = record['observation']
                call = {'name': observation['operation'], 'arguments': observation['arguments']}
                if observation['status'] == 'error' and same(call, proof['next_call']):
                    previous = {'call': call, 'response': {key: value for key, value in observation.items()
                                                         if key not in ('operation', 'arguments')}}
                    failures = 1
                    break
        expected_decision = _decision(task, proof, previous, failures)
        require(same(turn['decision'], expected_decision), 'DECISION', 'status, completion, retry, or named blocker differs', turn=index)
        required_call = proof['next_call'] if expected_decision['kind'] in ('call', 'retry') else None
        expected_missing = {'next_call': required_call, 'coverage': proof['coverage'],
                            'issue_code': expected_decision['reason_code'] if expected_decision['kind'] == 'defer'
                            and expected_decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], expected_missing), 'REMAINING_WORK', 'remaining evidence requirements differ', turn=index)
        validate_values(task, plan['public_graph'], visible, turn)
        if required_call is not None:
            require(required_call['name'] in bundle['families'][task['family']]['tool_names'],
                    'TOOL_CONTRACT', 'acquisition is outside the pinned family tool interface', turn=index)
            require(index in events and same(events[index]['call'], required_call), 'EXACT_CALL', 'ordered call or arguments differ', turn=index)
            replay.event(events[index])
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1 and index not in events, 'TERMINAL_CALL', 'execution continues after a terminal decision', turn=index)
    terminal = plan['turns'][-1]
    require((terminal['decision']['status'], terminal['decision']['kind'])
            == (spec['completion']['status'], spec['completion']['decision']), 'CASE_COMPLETION', 'case completion rule differs')
    if terminal['result'] is not None:
        require(set(terminal['result']) == set(spec['result']['root_fields']), 'RESULT_VARIANT', 'result has unapproved root fields')
    if rendered_turns is not None:
        validate_rendered(plan, rendered_turns)
    return {'valid': True, 'schema_version': VERSION, 'plan_id': plan['plan_id'],
            'turn_count': len(plan['turns']), 'source_verified': True, 'independent': True,
            'rendered_turns_checked': rendered_turns is not None}


def validate_plan(plan, *, bundle=None, source=None, rendered_turns=None):
    """Reject invalid plans with stable error codes; never repair input traces."""
    try:
        require(source is not None, 'SOURCE_REQUIRED', 'an explicit training source fixture is required')
        return _validate(plan, load_case_specs() if bundle is None else bundle, source, rendered_turns)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        code = str(error).split(':', 1)[0]
        if not re.fullmatch(r'[A-Z][A-Z0-9_]+', code):
            code = 'INVALID_TRACE'
        raise TraceValidationError(code, str(error)) from error
