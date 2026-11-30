"""Independent native edge, reference-order, witness, and retry adjudication."""

from copy import deepcopy

from .s2_2_identity import validate_identity_observations
from .s2_case_specs_v2 import get_case_spec
from .s2_neighbors import NeighborRuntime
from .s2_nodes_by_layer import NodesByLayerRuntime
from .s2_trace_validation_common_v2 import require, same, digest, evidence_ids, failure_response, TraceValidationError
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_trace_validation_semantics_v2 import metadata_graph, _resolve, _provenance
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _interpretation, _identities, _inventory, _decision, _pinned_bundle_id

VERSION = 'mentor-rl-s2-1-trace-rollout-plan-v2'
WORKFLOW = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    if '_s2_1_independent_sources' not in context:
        context['_s2_1_independent_sources'] = {
            'replay': SourceReplay(ValidationSource(context['view'], context['registry'])),
            'neighbors': NeighborRuntime(context['view'], index=context['index'].native_index),
            'nodes': NodesByLayerRuntime(context['view'])}
    return context['_s2_1_independent_sources']


def _observation(observation, context, case, *, supplied):
    require(set(observation) == {'operation', 'arguments', 'status', 'result', 'provenance'}, 'S21_OBSERVATION', 'unexpected successful observation shape')
    name, arguments = observation['operation'], observation['arguments']
    if name == 'lookup_human_gene_symbol':
        require(case == 'S2.1.16', 'S21_REGISTRY', 'unapproved identity acquisition')
        validate_identity_observations([observation], context['registry'])
        return
    attribution = observation['provenance']
    require(set(attribution) == {'registry', 'graph'} and not attribution['registry'] and len(attribution['graph']) == 1,
            'S21_PROVENANCE', 'source observation needs one atomic graph attribution')
    identity = attribution['graph'][0]['evidence_id']
    sources = _sources(context)
    if name == 'get_edge':
        response = context['view'].get_edge(**arguments, evidence_id=identity)
    elif name == 'get_neighbors':
        require(supplied, 'S21_TOOL', 'a neighbor list is supplied context only')
        response = sources['neighbors'].get_neighbors(**arguments, evidence_id=identity)
    elif name == 'get_nodes_by_layer':
        require(supplied, 'S21_TOOL', 'membership context is not a current-turn edge acquisition')
        response = sources['nodes'].get_nodes_by_layer(**arguments, evidence_id=identity)
    else:
        require(False, 'S21_TOOL', 'unsupported native observation')
    require(same(observation, {'operation': name, 'arguments': arguments, **response}), 'S21_SOURCE_RESPONSE', 'observation differs from pinned native source')


def _prefix(task, public, observations):
    from .s2_13_evidence import _records, _ordinary
    from .s2_11_evidence import _inspect
    view = metadata_graph(public)
    result = {'result': None, 'next_call': None, 'used_observations': [], 'provenance': {'registry': [], 'graph': []},
              'status': 'resolved', 'issue_code': None, 'coverage': None, 'entrypoint': 'runtime.world_model.s2_1_production._proof'}
    kind = task['options']['query_kind']
    if kind == 'conflict':
        require(not view.layers[task['request']['layer_id']].directed, 'S21_REPRESENTATION', 'representation conflict lacks undirected metadata')
        result.update(status='invalid_input', issue_code='DIRECTION_UNAVAILABLE', entrypoint='runtime.world_model.s2_1_production._run')
        return result
    request, identities, pending = _resolve(task['request'], observations)
    if pending is not None:
        pending['entrypoint'] = 'visible_identity_resolution'
        return pending
    observations = [o for o in observations if not o['operation'].startswith('lookup_human_') or o in identities]
    records = _records(view, observations)
    directed = view.layers[request['layer_id']].directed
    pairs = [request['gene_ids']]
    if directed and kind != 'edge':
        pairs.append(request['gene_ids'][::-1])
    values, used = [], []
    for pair in pairs:
        arguments = {**request, 'gene_ids': pair}
        facts = _inspect(view, {**arguments, 'direction': 'source_to_target' if directed else 'undirected'}, records)
        ordinary = _ordinary(view, arguments, records, facts)
        matching = [o for o in records if o['operation'] == 'get_edge' and o['arguments'] == arguments]
        supporting = matching or list(facts.used)
        supporting += [o for o in records if o['operation'].startswith('lookup_human_')]
        for observation in records:
            if observation in supporting and observation not in used:
                used.append(observation)
        if ordinary is None:
            result.update(next_call={'name': 'get_edge', 'arguments': arguments}, used_observations=used, provenance=_provenance(used))
            return result
        values.append(ordinary)
        if ordinary['edge_exists'] is None or kind == 'any_direction' and ordinary['edge_exists'] is True or kind == 'both_directions' and ordinary['edge_exists'] is False:
            break
    if kind == 'edge':
        answer = values[0]
    else:
        flags = [row['edge_exists'] for row in values]
        complete = len(values) == len(pairs) and all(flag is not None for flag in flags)
        any_edge = True if True in flags else False if complete else None
        both = False if False in flags else True if complete else None
        classification = None
        if complete:
            classification = ('undirected' if not directed and any_edge else 'neither' if not any_edge else
                              'both' if both else 'forward_only' if flags[0] else 'reverse_only')
        checked = [pair for pair, row in zip(pairs, values) if row['edge_exists'] is not None]
        answer = {'query_kind': kind, 'gene_ids': list(request['gene_ids']), 'multiplex_id': request['multiplex_id'],
                  'layer_id': request['layer_id'], 'directed': directed, 'directionality': classification,
                  'any_edge_exists': any_edge, 'both_directions_exist': both if directed else None,
                  'edge_results': values, 'coverage': {'operation': 'edge_checks', 'requested_pairs': pairs,
                  'checked_pairs': checked, 'unchecked_pairs': [p for p in pairs if p not in checked]}}
    result.update(result=answer, used_observations=used, provenance=_provenance(used))
    return result


def _validate(plan, context, bundle):
    fields = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
              'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'plan_id'}
    require(isinstance(plan, dict) and set(plan) == fields and plan['schema_version'] == VERSION, 'S21_SCHEMA', 'not an S2.1 family rollout plan')
    require(plan['plan_id'] == digest({k: v for k, v in plan.items() if k != 'plan_id'}), 'S21_HASH', 'plan identity differs')
    require(bundle['bundle_id'] == _pinned_bundle_id() == digest({k: v for k, v in bundle.items() if k != 'bundle_id'}), 'S21_BUNDLE', 'case metadata differs')
    spec, task, case = get_case_spec(bundle, plan['case_id']), plan['task'], plan['case_id']
    number = int(case.rsplit('.', 1)[1])
    kind = 'conflict' if number == 28 else 'any_direction' if number == 38 else 'both_directions' if number == 39 else 'directionality' if number >= 31 else 'edge'
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and spec['family'] == task['family'] == 'S2.1' and spec['disposition'] == 'editable' and task['case_id'] == case
            and task['split'] == 'train' and task['options'] == {'query_kind': kind}
            and set(task['request']) == {'multiplex_id', 'layer_id', 'gene_ids'}
            and isinstance(task['request']['gene_ids'], list) and len(task['request']['gene_ids']) == 2
            and len(set(task['request']['gene_ids'])) == 2
            and task['answer_fields'] == spec['result']['root_fields'] and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']), 'S21_TASK', 'literal request or case binding differs')
    require(task['framing'] in spec['completion']['framing'] and task['workflow_target'] == (WORKFLOW if task['framing'] == 'step' else None),
            'S21_WORKFLOW', 'workflow invents an unrequested later scientific operation')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt) and same(plan['public_graph'], sources['replay'].public), 'S21_SOURCE_BINDING', 'native source differs')
    faults = {'get_edge': [None]} if number in (19, 36) else {'get_edge': [1, False]} if number == 41 else {}
    require(same(plan['faults'], faults), 'S21_FAULTS', 'reviewed fault schedule differs')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']), 'S21_TIMELINE', 'execution coverage differs')
    records, ids, events = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'} and type(record['available_at']) is int
                and 0 <= record['available_at'] < len(plan['turns']) and record['origin'] in ('supplied', 'tool'), 'S21_RECORD', 'invalid evidence record')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S21_RECORD', 'changed or duplicate observation')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in ids or same(ids[identity], observation), 'S21_EVIDENCE_ID', 'one ID names conflicting observations')
            ids[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S21_FUTURE_EVIDENCE', 'supplied observation appears late')
            _observation(observation, context, case, supplied=True)
    attempts = {}
    for index, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'} and event['turn_index'] == index
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'}, 'S21_EVENT', 'invalid event')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == index + 1
                and same(record['observation'], {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}),
                'S21_FUTURE_EVIDENCE', 'tool result precedes or is detached from its acquisition')
        name, label = event['call']['name'], plan['acquisition_labels'][index]
        require(name in ('get_edge', 'lookup_human_gene_symbol') and name in bundle['families']['S2.1']['tool_names'], 'S21_TOOL', 'unapproved current acquisition')
        attempt = attempts.get(name, 0)
        attempts[name] = attempt + 1
        allowance = faults[name][attempt] if name in faults and attempt < len(faults[name]) else False
        if allowance is not False:
            require(label is None and same(event['response'], failure_response(allowance)), 'S21_FAILURE', 'retry allowance differs')
            context['view'].get_edge(**event['call']['arguments'], evidence_id='ev_validation_failure')
        else:
            require(isinstance(label, str) and evidence_ids(event['response']) == [label], 'S21_ACQUISITION_ID', 'acquisition evidence label differs')
            _observation(record['observation'], context, case, supplied=False)
        events[index] = event
    for record in records.values():
        if record['origin'] == 'tool':
            require(record['available_at'] - 1 in events and events[record['available_at'] - 1]['record_id'] == record['record_id'], 'S21_EVENT', 'unacquired evidence appears')
    failures = 0
    fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities', 'evidence_inventory',
              'policy_entrypoint', 'missing_work', 'result', 'provenance', 'derivations', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == fields and turn['index'] == index, 'S21_TURN', 'turn order or fields differ')
        visible = [r for r in plan['records'] if r['available_at'] <= index]
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible], 'S21_FUTURE_EVIDENCE', 'visible prefix differs')
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = _prefix(task, plan['public_graph'], observations)
        used = list(dict.fromkeys(digest(o) for o in proof['used_observations']))
        require(turn['used_record_ids'] == used and set(used) <= set(turn['visible_record_ids'])
                and same(turn['request_interpretation'], _interpretation(task)) and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version']))
                and turn['policy_entrypoint'] == proof['entrypoint'], 'S21_PREFIX', 'literal identity/evidence binding differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']), 'S21_RESULT', 'result lacks visible evidence support')
        decision = _decision(task, proof, events.get(index - 1), failures)
        require(same(turn['decision'], decision), 'S21_DECISION', 'call/retry/stop/continue/defer or reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'], 'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S21_REQUIREMENTS', 'remaining work differs')
        validate_values(task, plan['public_graph'], visible, turn)
        if call is not None:
            require(index in events and same(call, events[index]['call']), 'S21_EXACT_CALL', 'exact ordered invocation differs')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1, 'S21_TERMINAL', 'execution continues after terminal outcome')
    if decision['status'] == 'error':
        partials = observations
        request, _, _ = _resolve(task['request'], partials)
        coverage = None
        if kind != 'edge':
            pairs = [request['gene_ids'], request['gene_ids'][::-1]]
            checked = [o['arguments']['gene_ids'] for o in partials if o['operation'] == 'get_edge'
                       and o['arguments']['layer_id'] == request['layer_id'] and o['result']['edge_exists'] is not None]
            coverage = {'operation': 'edge_checks', 'requested_pairs': pairs, 'checked_pairs': [p for p in pairs if p in checked],
                        'unchecked_pairs': [p for p in pairs if p not in checked]}
        last = plan['tool_events'][-1]
        answer = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'], 'arguments': last['call']['arguments'],
                  'partial_results': partials, 'coverage': coverage}
        provenance = _provenance(partials)
    elif proof['issue_code']:
        answer = {'issue_code': proof['issue_code'], 'request': {'genes': task['request']['gene_ids'],
                  'multiplex_id': task['request']['multiplex_id'], 'layer_id': task['request']['layer_id'], 'direction': 'source_to_target'}, 'partial_results': []}
        provenance = proof['provenance']
    else:
        answer, provenance = proof['result'], proof['provenance']
    expected = {'status': decision['status'], 'provenance': provenance, 'result': answer,
                'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}
    require(same(plan['terminal'], expected) and expected['status'] == spec['completion']['status']
            and expected['continuation_decision'] == spec['completion']['decision'] and set(answer) == set(spec['result']['root_fields']),
            'S21_TERMINAL', 'approved result envelope or completion differs')
    return {'valid': True, 'independent': True, 'source_verified': True, 'plan_id': plan['plan_id'], 'case_id': case, 'turn_count': len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S21_INVALID_PLAN', str(error)) from error
