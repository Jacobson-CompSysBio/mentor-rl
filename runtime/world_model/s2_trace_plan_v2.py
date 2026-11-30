"""Compile deterministic, visible-prefix S2 execution plans and factual text.

Plans are sidecars. This module neither modifies corpus rows nor certifies a
v2 release; independent trace validators are the following implementation step.
"""

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec, load_case_specs, RENDERER_SLOTS, evidence_state
from .s2_trace_derivations_v2 import compute, derivations, pointer, public_graph
from .s2_trace_policy_v2 import decide


VERSION = 'mentor-rl-s2-trace-plan-v2'
SCHEMA_PATH = Path(__file__).with_suffix('.schema.json')


class TracePlanError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise TracePlanError(message)


@dataclass(frozen=True)
class TraceTask:
    case_id: str
    request: dict[str, Any]
    options: dict[str, Any] = field(default_factory=dict)
    framing: str = 'direct'
    workflow_target: str | None = None
    split: str = 'train'


@dataclass(frozen=True)
class EvidenceRecord:
    record_id: str
    available_at: int
    origin: str
    observation: dict


@dataclass(frozen=True)
class TraceTurn:
    index: int
    request_interpretation: dict
    visible_record_ids: list[str]
    used_record_ids: list[str]
    identities: list[dict]
    evidence_inventory: list[dict]
    policy_entrypoint: str
    missing_work: dict
    result: dict | None
    provenance: dict
    derivations: list[dict]
    decision: dict


def _interpretation(task):
    operations = ('layer_edge', 'multiplex_edge', 'layer_neighbors', 'multiplex_neighbors',
                  'gene_layers', 'nodes_by_layer', 'shared_neighbors', 'degree',
                  'induced_subgraph', 'connected_components', 'path', 'membership_claim', 'edge_claim')
    request = task['request']
    return {'operation': task['options'].get('question_kind', operations[int(task['family'].split('.')[1]) - 1]),
            'scope': {key: deepcopy(request[key]) for key in
                      ('multiplex_id', 'layer_id', 'layer_scope', 'direction', 'connectivity_kind') if key in request},
            'query_kind': {**{key: deepcopy(request[key]) for key in
                           ('request_kind', 'edge_query', 'mode', 'top_k', 'cursor') if key in request},
                           **deepcopy(task['options'])},
            'answer_fields': deepcopy(task['answer_fields']), 'framing': task['framing'],
            'workflow_target': task['workflow_target']}


def _evidence_ids(observation):
    return list(dict.fromkeys(record['evidence_id'] for channel in ('registry', 'graph')
                             for record in observation['provenance'].get(channel, []) if 'evidence_id' in record))


def _identity_summary(task, observations):
    from .sources import GENE_ID_PATTERN
    request = task['request']
    if not set(request) & {'genes', 'gene_ids', 'queries', 'gene', 'gene_id'}:
        return []
    values = request.get('genes', request.get('gene_ids', request.get('queries',
             [request.get('gene', request.get('gene_id'))])))
    if not isinstance(values, list):
        values = [values]
    result = []
    for value in values:
        raw = value.get('gene_id') if isinstance(value, dict) else value
        matches = []
        if isinstance(raw, str):
            for observation in observations:
                if not observation['operation'].startswith('lookup_human_'):
                    continue
                source, answer = observation['arguments'], observation.get('result', {})
                if (raw in source.values() or raw == answer.get('gene_id')
                        or isinstance(answer.get('gene_symbol'), str) and raw.strip().casefold() == answer['gene_symbol'].casefold()):
                    matches.append(observation)
        resolved = next((o['result'].get('gene_id') for o in matches if o['status'] == 'resolved'), None)
        canonical = isinstance(raw, str) and GENE_ID_PATTERN.fullmatch(raw) is not None
        result.append({'literal': raw, 'gene_id': raw if canonical else resolved,
                       'state': 'canonical_literal' if canonical else 'resolved' if resolved else
                                matches[0]['status'] if matches else 'unresolved',
                       'registry_evidence_ids': list(dict.fromkeys(identity for item in matches for identity in _evidence_ids(item)))})
    return result


def _outcome(task, step, last_event, consecutive_failures):
    if last_event is not None and last_event['response']['status'] == 'error':
        response = last_event['response']
        from .s2_corpus import _failure
        if response == _failure(1):
            require(consecutive_failures == 1, 'repeated failures cannot renew the retry allowance')
            require(step.next_call == last_event['call'], 'a retry changes the failed call or its arguments')
            return {'kind': 'retry', 'status': None, 'reason_code': 'VISIBLE_RETRY_ALLOWANCE',
                    'detail': 'The last response grants one retry of the same required call.', 'workflow_target': None}
        require(response in (_failure(None), _failure(0)) or response.get('error_code') == 'SEARCH_INCOMPLETE',
                'unsupported terminal transport failure')
        return {'kind': 'defer', 'status': 'error', 'reason_code': response['error_code'],
                'detail': 'The required acquisition failed without a remaining retry allowance.', 'workflow_target': None}
    if step.next_call is not None:
        return {'kind': 'call', 'status': None, 'reason_code': 'MISSING_REQUIRED_EVIDENCE',
                'detail': 'The family reference policy requires this exact acquisition at the current prefix.', 'workflow_target': None}
    missing = False
    if int(task['family'].split('.')[1]) in (1, 2, 3, 4, 5):
        def unavailable(value):
            if isinstance(value, dict):
                return bool(value.get('missing_gene_ids')) or value.get('present') is False or any(unavailable(v) for v in value.values())
            if isinstance(value, list):
                return any(unavailable(v) for v in value)
            return False
        missing = unavailable(step.result)
    if step.issue_code or step.status != 'resolved' or missing:
        reason = step.issue_code or ('NO_MULTIPLEX_MEMBERSHIP' if missing else 'UNRESOLVED_PREREQUISITE')
        return {'kind': 'defer', 'status': 'not_found' if missing else step.status,
                'reason_code': reason,
                'detail': 'The visible prerequisite or requested claim remains unresolved: ' + reason + '.', 'workflow_target': None}
    require(step.result is not None, 'reference policy produced neither a result, a call, nor a blocker')
    if task['framing'] == 'step':
        return {'kind': 'continue', 'status': step.status, 'reason_code': 'WORKFLOW_STEP_COMPLETE',
                'detail': 'The requested workflow step is complete.', 'workflow_target': task['workflow_target']}
    return {'kind': 'stop', 'status': step.status, 'reason_code': 'STANDALONE_REQUEST_COMPLETE',
            'detail': 'The standalone request is complete.', 'workflow_target': None}


def _supplied_failure(step, records):
    if step.next_call is not None:
        for record in reversed(records):
            observation = record['observation']
            call = {'name': observation['operation'], 'arguments': observation['arguments']}
            if record['origin'] == 'supplied' and call == step.next_call and observation['status'] == 'error':
                return {'call': call, 'response': {key: value for key, value in observation.items()
                                                  if key not in ('operation', 'arguments')}}
    return None


def _inventory(records, used, version):
    result = []
    for record in records:
        observation = record['observation']
        state = evidence_state(observation, version)
        retained = record['record_id'] in used
        # Some old policies retain examined stale records in their attribution.
        # Preserve that fact without presenting them as current graph support.
        eligible = (observation['status'] != 'error' and
                    (state['graph_version_relation'] == 'matching'
                     or not observation['provenance']['graph'] and bool(observation['provenance']['registry'])))
        result.append({'record_id': record['record_id'], 'evidence_ids': _evidence_ids(observation),
                       'origin': record['origin'], **state, 'retained_by_policy': retained,
                       'arguments': deepcopy(observation['arguments']),
                       'visible_result': deepcopy(observation.get('result')),
                       'failure': {key: deepcopy(observation[key]) for key in ('error_code', 'message')
                                   if key in observation},
                       'used_by_policy': retained and eligible})
    return result


def build_trace_plan(task: TraceTask, executor, *, observations=(), bundle=None, max_calls=64):
    """Execute a fresh reference trajectory; no target row or answer is accepted."""
    bundle = load_case_specs() if bundle is None else bundle
    spec = get_case_spec(bundle, task.case_id)
    require(task.split == 'train', 'trace authoring accepts training fixtures only')
    require(task.framing in ('direct', 'step'), 'unknown task framing')
    require((task.framing == 'step') == bool(task.workflow_target), 'workflow framing requires a named later step')
    require(task.workflow_target is None or isinstance(task.workflow_target, str) and task.workflow_target.strip() == task.workflow_target,
            'workflow target must be a nonempty trimmed name')
    require(type(max_calls) is int and max_calls >= 0, 'max_calls must be a nonnegative integer')
    task_data = {**deepcopy(asdict(task)), 'family': spec['family'], 'answer_fields': spec['result']['root_fields']}
    encoded(task_data)  # Reject non-JSON/nonfinite inputs before any execution.
    public = executor.public
    tools = set(bundle['families'][spec['family']]['tool_names'])
    records, turns, events, by_evidence = [], [], [], {}

    def append(observation, available_at, origin):
        observation = deepcopy(observation)
        for identity in _evidence_ids(observation):
            require(identity not in by_evidence or by_evidence[identity] == observation, 'one evidence ID names conflicting observations')
            by_evidence[identity] = observation
        record = asdict(EvidenceRecord(fingerprint(observation), available_at, origin, observation))
        if any(item['record_id'] == record['record_id'] for item in records):
            return record['record_id']
        records.append(record)
        return record['record_id']

    for observation in observations:
        executor.verify_observation(deepcopy(observation))
        append(observation, 0, 'supplied')
    consecutive_failures = 0
    while True:
        visible = deepcopy(records)
        successful = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        step = decide(spec['family'], public, task_data['request'], task_data['options'], successful)
        used = []
        for observation in step.used:
            matches = [record['record_id'] for record in visible if record['observation'] == observation]
            require(bool(matches), 'reference policy cited an observation outside the visible prefix')
            if matches[0] not in used:
                used.append(matches[0])
        previous = events[-1] if events else _supplied_failure(step, visible)
        if not events and previous is not None:
            consecutive_failures = 1
        outcome = _outcome(task_data, step, previous, consecutive_failures)
        index = len(turns)
        call = step.next_call if outcome['kind'] in ('call', 'retry') else None
        if call is not None:
            require(call['name'] in tools, f'policy requests an undeclared tool: {call["name"]}')
        missing = {'next_call': deepcopy(call), 'issue_code': step.issue_code, 'coverage': deepcopy(step.coverage)}
        if outcome['kind'] == 'defer' and outcome['status'] == 'error':
            missing['issue_code'] = outcome['reason_code']
        turn = TraceTurn(index, _interpretation(task_data), [r['record_id'] for r in visible], used, _identity_summary(task_data, successful),
            _inventory(visible, used, public.graph_version), step.entrypoint, missing, deepcopy(step.result),
            deepcopy(step.provenance), derivations(task_data, public, visible, step), outcome)
        turns.append(asdict(turn))
        if call is None:
            break
        require(len(events) < max_calls, 'reference execution exceeded max_calls; no terminal plan was fabricated')
        response = deepcopy(executor.execute(deepcopy(call), 'ev_trace_' + fingerprint(
            [task_data, public.to_dict(), index, call])[:32]))
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **response}
        record_id = append(observation, index + 1, 'tool')
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': response, 'record_id': record_id})
        consecutive_failures = consecutive_failures + 1 if response['status'] == 'error' else 0
    document = {'schema_version': VERSION, 'case_spec_bundle_id': bundle['bundle_id'], 'case_id': task.case_id,
        'disposition': spec['disposition'], 'baseline_case_sha256': fingerprint(spec['baseline']),
        'binding_reference_policy': spec['execution']['reference_policy'], 'task': task_data,
        'public_graph': public.to_dict(), 'execution_source': deepcopy(executor.receipt),
        'records': records, 'turns': turns, 'tool_events': events}
    document['plan_id'] = fingerprint(document)
    validate_trace_plan(document, bundle=bundle)
    return document


@lru_cache(maxsize=1)
def _validator():
    from jsonschema import Draft202012Validator
    schema = json.loads(SCHEMA_PATH.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def validate_trace_plan(document, *, bundle=None):
    """Producer-side structure, causality, and executable-operand checks."""
    errors = list(_validator().iter_errors(document))
    require(not errors, 'trace-plan schema: ' + errors[0].message if errors else '')
    require(document['plan_id'] == fingerprint({k: v for k, v in document.items() if k != 'plan_id'}), 'trace-plan identity differs')
    task = document['task']
    require(task['case_id'] == document['case_id'] and task['family'] == document['case_id'].rsplit('.', 1)[0], 'case/family identity differs')
    require(task['split'] == 'train' and (task['framing'] == 'step') == bool(task['workflow_target']), 'invalid split or workflow binding')
    if bundle is not None:
        spec = get_case_spec(bundle, document['case_id'])
        require(document['case_spec_bundle_id'] == bundle['bundle_id'] and document['disposition'] == spec['disposition']
                and document['baseline_case_sha256'] == fingerprint(spec['baseline'])
                and document['binding_reference_policy'] == spec['execution']['reference_policy']
                and task['answer_fields'] == spec['result']['root_fields'], 'case specification binding differs')
        terminal = document['turns'][-1]
        require((terminal['decision']['status'], terminal['decision']['kind'])
                == (spec['completion']['status'], spec['completion']['decision']), 'execution does not match the case completion rule')
        if terminal['result'] is not None:
            require(set(terminal['result']) == set(spec['result']['root_fields']), 'execution result fields differ from the case specification')
    records = {record['record_id']: record for record in document['records']}
    require(len(records) == len(document['records']), 'duplicate evidence record')
    require(all(key == fingerprint(record['observation']) for key, record in records.items()), 'evidence record identity differs')
    require(all(record['available_at'] < len(document['turns']) for record in records.values()), 'evidence appears after the last turn')
    events = {event['turn_index']: event for event in document['tool_events']}
    require(len(events) == len(document['tool_events']), 'duplicate tool event')
    for record in records.values():
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'supplied evidence is not initially visible')
        else:
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'tool evidence lacks its acquisition event')
    public = public_graph(document['public_graph'])
    consecutive_failures = 0
    for index, turn in enumerate(document['turns']):
        require(turn['index'] == index, 'turn order differs')
        require(turn['request_interpretation'] == _interpretation(task), 'request interpretation differs from literal task')
        visible = [record for record in document['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible], 'turn uses future evidence or omits visible evidence')
        successful = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        step = decide(task['family'], public, task['request'], task['options'], successful)
        used = list(dict.fromkeys(fingerprint(o) for o in step.used))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used, 'policy attribution differs or cites future evidence')
        require(turn['identities'] == _identity_summary(task, successful), 'visible identity mappings differ')
        require(turn['evidence_inventory'] == _inventory(visible, used, public.graph_version), 'evidence inventory differs')
        require(turn['result'] == step.result and turn['provenance'] == step.provenance
                and turn['policy_entrypoint'] == step.entrypoint, 'reference policy result or provenance differs')
        for channel in ('registry', 'graph'):
            visible_provenance = [record for observation in successful for record in observation['provenance'][channel]]
            require(all(record in visible_provenance for record in turn['provenance'][channel]),
                    'provenance cites evidence outside the visible context')
        previous = events.get(index - 1) if index else _supplied_failure(step, visible)
        if not index and previous is not None:
            consecutive_failures = 1
        expected = _outcome(task, step, previous, consecutive_failures)
        require(turn['decision'] == expected, 'completion or retry decision differs')
        expected_call = step.next_call if expected['kind'] in ('call', 'retry') else None
        require(turn['missing_work'] == {'next_call': expected_call,
                'issue_code': expected['reason_code'] if expected['kind'] == 'defer' and expected['status'] == 'error' else step.issue_code,
                'coverage': step.coverage}, 'missing-work record differs')
        sources = {'task': task, 'public_graph': document['public_graph'], **{r['record_id']: r['observation'] for r in visible}}
        for node in turn['derivations']:
            require(node['derivation_id'] == fingerprint({k: v for k, v in node.items() if k != 'derivation_id'}), 'derivation identity differs')
            for operand in node['inputs']:
                require(operand['source'] in sources, 'derivation cites future or nonexistent operands')
                require(pointer(sources[operand['source']], operand['pointer']) == operand['value'], 'derivation operand differs from its source')
            output = compute(node['operation'], [item['value'] for item in node['inputs']], node['parameters'])
            require(output == node['output'], 'derivation output differs from its operands')
            if node['output_path'] is not None:
                require(pointer(turn['result'], node['output_path']) == output, 'derivation does not match the planned result')
            sources[node['derivation_id']] = output
        require(turn['derivations'] == derivations(task, public, visible, step), 'required derivation records differ')
        if expected_call is not None:
            if bundle is not None:
                require(expected_call['name'] in bundle['families'][task['family']]['tool_names'],
                        'policy requests an undeclared tool')
            require(index in events and events[index]['call'] == expected_call, 'tool event differs from required call')
            event = events[index]
            require(event['record_id'] in records, 'tool event has no evidence record')
            record = records[event['record_id']]
            require(record['available_at'] == index + 1 and record['origin'] == 'tool'
                    and record['observation'] == {'operation': expected_call['name'], 'arguments': expected_call['arguments'], **event['response']},
                    'response is detached from its call or made visible too early')
            consecutive_failures = consecutive_failures + 1 if event['response']['status'] == 'error' else 0
        else:
            require(index == len(document['turns']) - 1 and index not in events, 'terminal decision is followed by more execution')
    require(len(events) == len(document['turns']) - 1, 'plan is incomplete or contains detached events')
    return document


def render_turn(document, index):
    """Render only this turn's task and visible record/derivation values."""
    validate_trace_plan(document)
    turn, task = document['turns'][index], document['task']
    require(turn['index'] == index, 'turn order differs')
    records = {record['record_id']: record for record in document['records']}
    require(all(key in records and records[key]['available_at'] <= index for key in turn['visible_record_ids']),
            'renderer refuses future evidence')

    def text(value):
        return encoded(value).decode().strip()

    slots = {'request': f"The request interpretation is {text(turn['request_interpretation'])}. "
                        f"The literal request is {text(task['request'])}.",
             'identities': 'Identity bindings at this turn are ' + text(turn['identities']) + '.',
             'evidence_inventory': '', 'missing_work': '', 'derivation': '', 'decision': ''}
    if turn['evidence_inventory']:
        slots['evidence_inventory'] = 'The visible evidence inventory is ' + text(turn['evidence_inventory']) + '.'
    else:
        slots['evidence_inventory'] = 'No supplied or acquired observations are visible at this turn.'
    if turn['missing_work']['next_call'] is not None:
        slots['missing_work'] = 'The required next acquisition is ' + text(turn['missing_work']['next_call']) + '.'
    elif turn['missing_work']['issue_code']:
        slots['missing_work'] = 'The unresolved prerequisite is ' + text(turn['missing_work']['issue_code']) + '.'
    else:
        slots['missing_work'] = 'The family policy has no remaining acquisition for this request.'
    sources = {'task': task, 'public_graph': document['public_graph'],
               **{key: records[key]['observation'] for key in turn['visible_record_ids']}}
    lines = []
    for node in turn['derivations']:
        for operand in node['inputs']:
            require(operand['source'] in sources and pointer(sources[operand['source']], operand['pointer']) == operand['value'],
                    'renderer refuses nonexistent, changed, or future operands')
        require(compute(node['operation'], [i['value'] for i in node['inputs']], node['parameters']) == node['output'],
                'renderer refuses an invalid derivation')
        if node['operation'] == 'reference_policy_execution':
            support_ids = {item['record_id'] for item in turn['evidence_inventory'] if item['used_by_policy']}
            supporting = [{'evidence_ids': _evidence_ids(records[key]['observation']),
                           'operation': records[key]['observation']['operation'],
                           'result': records[key]['observation'].get('result')}
                          for key in turn['used_record_ids'] if key in support_ids]
            if supporting:
                lines.append('The supporting source observations contain ' + text(supporting) + '.')
            else:
                lines.append('The request and registered metadata determine ' + text(node['output']) + '.')
        else:
            lines.append(f"Apply {node['operation']} to {text(node['inputs'])} with {text(node['parameters'])}; the result is {text(node['output'])}.")
        sources[node['derivation_id']] = node['output']
    slots['derivation'] = '\n'.join(lines)
    decision = turn['decision']
    if decision['kind'] == 'continue':
        slots['decision'] = 'Continue to ' + str(decision['workflow_target']) + ': ' + decision['detail']
    else:
        slots['decision'] = decision['kind'].capitalize() + ': ' + decision['detail'] + ' Reason: ' + decision['reason_code'] + '.'
    return {slot: slots[slot] for slot in RENDERER_SLOTS}
