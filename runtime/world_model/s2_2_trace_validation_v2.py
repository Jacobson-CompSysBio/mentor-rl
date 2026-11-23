"""Independent source, prefix, claim-card, and transport checks for S2.2."""

from copy import deepcopy

from .s2_case_specs_v2 import get_case_spec
from .s2_trace_validation_common_v2 import TraceValidationError, require, same, digest, evidence_ids, failure_response
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _interpretation, _identities, _inventory, _decision, _pinned_bundle_id


VERSION = 'mentor-rl-s2-2-trace-rollout-plan-v2'
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    if '_s2_2_independent_source' not in context:
        context['_s2_2_independent_source'] = SourceReplay(ValidationSource(
            context['view'], registry=context['registry']))
    replay = context['_s2_2_independent_source']
    require(replay.source.view is context['view'] and replay.source.registry is context['registry']
            and replay.source.other_views == (), 'S22_SOURCE', 'source cache belongs to another context')
    return replay


def _terminal(task, proof, decision, events, visible):
    if decision['status'] == 'error':
        successful = [deepcopy(record['observation']) for record in visible if record['observation']['status'] != 'error']
        provenance = {'registry': [], 'graph': []}
        for observation in successful:
            for channel in provenance:
                for item in observation['provenance'][channel]:
                    if item not in provenance[channel]:
                        provenance[channel].append(deepcopy(item))
        require(bool(events), 'S22_TERMINAL', 'backend failure lacks an acquisition')
        last = events[-1]
        result = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                  'arguments': deepcopy(last['call']['arguments']), 'partial_results': successful, 'coverage': None}
    else:
        provenance = deepcopy(proof['provenance'])
        if proof['issue_code']:
            literal = {'genes': deepcopy(task['request']['gene_ids']),
                       **{key: deepcopy(value) for key, value in task['request'].items() if key != 'gene_ids'}}
            result = {'issue_code': proof['issue_code'], 'request': literal,
                      'partial_results': deepcopy(proof['used_observations'])}
        else:
            result = deepcopy(proof['result'])
    return {'status': decision['status'], 'provenance': provenance, 'result': result,
            'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}


def _validate(plan, context, bundle):
    fields = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
              'execution_source', 'records', 'tool_events', 'turns', 'terminal', 'acquisition_labels', 'faults',
              'public_layer_inventory_available', 'plan_id'}
    require(isinstance(plan, dict) and set(plan) == fields and plan['schema_version'] == VERSION,
            'S22_SCHEMA', 'family plan has an unknown schema or fields')
    require(plan['plan_id'] == digest({k: v for k, v in plan.items() if k != 'plan_id'}), 'S22_HASH', 'plan identity differs')
    require(bundle['bundle_id'] == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({k: v for k, v in bundle.items() if k != 'bundle_id'}),
            'S22_BUNDLE', 'case definitions differ from pinned approved metadata')
    spec = get_case_spec(bundle, plan['case_id'])
    require(spec['family'] == 'S2.2' and spec['disposition'] == 'editable'
            and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']), 'S22_CASE', 'case or editability binding differs')
    task = plan['task']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and task['case_id'] == plan['case_id'] and task['family'] == 'S2.2' and task['split'] == 'train'
            and set(task['request']) == {'gene_ids', 'multiplex_id', 'layer_scope', 'edge_query', 'mode', 'top_k'}
            and task['options'] == {}
            and task['answer_fields'] == spec['result']['root_fields'] and task['framing'] in ('direct', 'step')
            and task['workflow_target'] == (CONTINUATION_TARGET if task['framing'] == 'step' else None),
            'S22_TASK', 'literal task has undeclared fields or a changed workflow')
    replay = _sources(context)
    require(same(plan['public_graph'], replay.public) and same(plan['execution_source'], replay.receipt),
            'S22_SOURCE', 'full native source or registry receipt differs')
    expected_faults = {'get_edge_layers': [1, False]} if plan['case_id'] == 'S2.2.16' else {}
    require(same(plan['faults'], expected_faults), 'S22_FAULTS', 'transport schedule differs from the reviewed case')
    inventory_available = plan['public_layer_inventory_available']
    require(inventory_available is True,
            'S22_PUBLIC_SCOPE', 'public inventory visibility differs from the reviewed case')
    require(isinstance(plan['turns'], list) and bool(plan['turns'])
            and len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']), 'S22_TIMELINE', 'call/turn coverage differs')
    records, by_evidence = {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'}
                and type(record['available_at']) is int and 0 <= record['available_at'] < len(plan['turns'])
                and record['origin'] in ('supplied', 'tool'), 'S22_RECORD', 'invalid evidence record')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S22_RECORD', 'duplicate or changed evidence record')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in by_evidence or same(by_evidence[identity], observation),
                    'S22_EVIDENCE', 'one evidence ID names different observations')
            by_evidence[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S22_FUTURE', 'supplied evidence is not initially visible')
            replay.supplied(observation)
    events = {}
    for index, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'} and event['turn_index'] == index
                and set(event['call']) == {'name', 'arguments'} and event['record_id'] in records,
                'S22_EVENT', 'invalid ordered tool event')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == index + 1
                and same(record['observation'], {'operation': event['call']['name'],
                         'arguments': event['call']['arguments'], **event['response']}),
                'S22_FUTURE', 'tool evidence is detached or available before its acquisition')
        require(event['call']['name'] == 'get_edge_layers' and event['call']['name'] in bundle['families']['S2.2']['tool_names'],
                'S22_TOOL', 'unapproved current-turn acquisition')
        label = plan['acquisition_labels'][index]
        schedule = expected_faults.get(event['call']['name'], [])
        if index < len(schedule) and schedule[index] is not False:
            expected_failure = failure_response(schedule[index])
            require(label is None and same(event['response'], expected_failure),
                    'S22_FAILURE', 'failure or visible retry allowance differs')
            replay.invoke(event['call'], 'unused_validation_attempt')
        else:
            identities = evidence_ids(event['response'])
            require(identities == ([label] if label is not None else []), 'S22_ACQUISITION', 'original evidence label differs')
            expected = replay.invoke(event['call'], label or 'unused_rejected_specificity_scope')
            require(same(event['response'], expected), 'S22_SOURCE_RESPONSE', 'tool response differs from original source execution')
        events[index] = event
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'S22_EVENT', 'unacquired tool evidence')
    failures, proof, decision, visible = 0, None, None, []
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities',
                   'evidence_inventory', 'policy_entrypoint', 'missing_work', 'result', 'provenance', 'derivations', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and turn['index'] == index, 'S22_TURN', 'turn field set or order differs')
        visible = [r for r in plan['records'] if r['available_at'] <= index]
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible], 'S22_FUTURE', 'prefix omits evidence or cites the future')
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = inspect_prefix(task, plan['public_graph'], observations)
        used = list(dict.fromkeys(digest(o) for o in proof['used_observations']))
        require(turn['used_record_ids'] == used and set(used) <= set(turn['visible_record_ids'])
                and same(turn['request_interpretation'], _interpretation(task))
                and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version']))
                and turn['policy_entrypoint'] == proof['entrypoint'], 'S22_PREFIX', 'request, identities, or evidence use differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']),
                'S22_RESULT', 'claim cards, source meaning, or provenance differs from independent visible evidence')
        decision = _decision(task, proof, events.get(index - 1), failures)
        require(same(turn['decision'], decision), 'S22_DECISION', 'stop/continue/defer or retry reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S22_REQUIREMENTS', 'remaining requirement or exact call differs')
        validate_values(task, plan['public_graph'], visible, turn)
        if call is None:
            require(index == len(plan['turns']) - 1 and index not in events, 'S22_TERMINAL', 'execution continues after completion')
        else:
            require(index in events and same(events[index]['call'], call), 'S22_EXACT_CALL', 'ordered call or arguments differ')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
    require(same(plan['terminal'], _terminal(task, proof, decision, plan['tool_events'], visible)),
            'S22_TERMINAL', 'terminal wrapper, retained partials, or scope rejection differs')
    terminal = plan['terminal']
    require(terminal['status'] == spec['completion']['status']
            and terminal['continuation_decision'] == spec['completion']['decision']
            and set(terminal['result']) == set(spec['result']['root_fields']),
            'S22_COMPLETION', 'case completion or result schema differs')
    return {'valid': True, 'independent': True, 'source_verified': True, 'plan_id': plan['plan_id'],
            'case_id': plan['case_id'], 'turn_count': len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S22_INVALID_PLAN', str(error)) from error
