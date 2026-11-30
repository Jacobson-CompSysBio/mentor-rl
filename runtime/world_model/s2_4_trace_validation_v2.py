"""Independent native-source, prefix, derivation, and terminal S2.4 checks."""

from copy import deepcopy

from .s2_2_identity import validate_identity_observations
from .s2_case_specs_v2 import get_case_spec
from .s2_neighbor_layers import NeighborLayersRuntime
from .s2_neighbors import NeighborRuntime
from .s2_trace_validation_common_v2 import require, same, digest, evidence_ids, failure_response, TraceValidationError
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_trace_validation_semantics_v2 import inspect_prefix, metadata_graph
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _interpretation, _identities, _inventory, _decision, _pinned_bundle_id

VERSION = 'mentor-rl-s2-4-trace-rollout-plan-v2'
WORKFLOW = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    key = '_s2_4_independent_sources'
    if key not in context:
        context[key] = {'replay': SourceReplay(ValidationSource(context['view'], context['registry'])), 'runtimes': {}}
    return context[key]


def _native(call, identity, context, transport):
    sources = _sources(context)
    require(call['name'] in ('get_neighbor_layers', 'get_neighbors'), 'S24_TOOL', 'unsupported native source operation')
    key = call['name'], digest(transport)
    if key not in sources['runtimes']:
        cls = NeighborLayersRuntime if call['name'] == 'get_neighbor_layers' else NeighborRuntime
        sources['runtimes'][key] = cls(context['view'], index=context['index'].native_index, **transport)
    return getattr(sources['runtimes'][key], call['name'])(**call['arguments'], evidence_id=identity)


def _observation(observation, context, case, transport, *, supplied):
    require(set(observation) == {'operation', 'arguments', 'status', 'result', 'provenance'}, 'S24_OBSERVATION', 'unexpected source observation fields')
    if observation['operation'].startswith('lookup_human_'):
        require(supplied and case == 'S2.4.4', 'S24_REGISTRY', 'unapproved registry context')
        validate_identity_observations([observation], context['registry'])
        return
    actual = deepcopy(observation)
    attribution = actual['provenance']
    require(set(attribution) == {'registry', 'graph'} and not attribution['registry'] and len(attribution['graph']) == 1,
            'S24_PROVENANCE', 'native context needs one atomic graph record')
    graph = attribution['graph'][0]
    if graph['graph_version'] != context['view'].graph_version:
        require(supplied and case == 'S2.4.24' and graph['graph_version'] == '0' * 64
                and observation['operation'] == 'get_neighbor_layers', 'S24_STALE', 'unknown historical graph source')
        graph['graph_version'] = context['view'].graph_version
    call = {'name': actual['operation'], 'arguments': actual['arguments']}
    # Supplied saved collections are native unpaged observations. The reviewed
    # current call transport affects only newly acquired collections.
    observed_transport = {'page_size': None, 'disclose_total': True, 'overlap': 0, 'empty_page_at': None} if supplied else transport
    expected = {'operation': call['name'], 'arguments': call['arguments'], **_native(call, graph['evidence_id'], context, observed_transport)}
    require(same(actual, expected), 'S24_SOURCE_RESPONSE', 'observation differs from the complete pinned native source')


def _coverage(task, public, observations):
    from .s2_4_evidence import _native_inputs, _native_proof
    from .s2_multiplex import MultiplexRuntime
    view = metadata_graph(public)
    request = deepcopy(task['request'])
    request['gene_id'] = _identities(task, observations)[0]['gene_id']
    selected = MultiplexRuntime(view).resolve_scope(request['layer_scope'])
    inputs = _native_inputs(view, selected, request['direction'])
    runtime = NeighborRuntime.__new__(NeighborRuntime)
    runtime.view = view
    checked, absent = [], set()
    for entry in inputs:
        arguments = {'multiplex_id': request['multiplex_id'], 'gene_id': request['gene_id'], **entry,
                     'mode': 'complete', 'top_k': None, 'cursor': None}
        proof = _native_proof(runtime, arguments, observations)
        if proof.result is not None:
            checked.append(entry)
            if proof.result['not_in_layer_gene_ids']:
                absent.add(entry['layer_id'])
    checked = [entry for entry in inputs if entry in checked or entry['layer_id'] in absent]
    return {'operation': 'neighbor_collections', 'requested_inputs': inputs, 'checked_inputs': checked,
            'unchecked_inputs': [entry for entry in inputs if entry not in checked]}


def _validate(plan, context, bundle):
    fields = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
              'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'transport', 'scope_normalization', 'plan_id'}
    require(isinstance(plan, dict) and set(plan) == fields and plan['schema_version'] == VERSION,
            'S24_SCHEMA', 'not a versioned S2.4 family rollout plan')
    require(plan['plan_id'] == digest({k: v for k, v in plan.items() if k != 'plan_id'}), 'S24_HASH', 'plan identity differs')
    require(bundle['bundle_id'] == _pinned_bundle_id() == digest({k: v for k, v in bundle.items() if k != 'bundle_id'}),
            'S24_BUNDLE', 'case bundle differs from its pinned metadata')
    spec = get_case_spec(bundle, plan['case_id'])
    task, case = plan['task'], plan['case_id']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and spec['family'] == task['family'] == 'S2.4' and spec['disposition'] == 'editable'
            and task['case_id'] == case and task['split'] == 'train' and task['options'] == {'ranking': None}
            and set(task['request']) == {'multiplex_id', 'gene_id', 'layer_scope', 'direction', 'mode', 'top_k', 'cursor'}
            and task['request']['cursor'] is None and task['answer_fields'] == spec['result']['root_fields']
            and plan['case_spec_bundle_id'] == bundle['bundle_id'] and plan['baseline_case_sha256'] == digest(spec['baseline']),
            'S24_TASK', 'literal request, editability, or case binding differs')
    require(task['framing'] in spec['completion']['framing']
            and task['workflow_target'] == (WORKFLOW if task['framing'] == 'step' else None), 'S24_WORKFLOW', 'invented downstream operation')
    from .s2_multiplex import MultiplexRuntime
    scope_runtime = MultiplexRuntime(metadata_graph(plan['public_graph']))
    raw_scope = task['request']['layer_scope']
    canonical_scope = scope_runtime._scope(raw_scope, scope_runtime.resolve_scope(raw_scope))
    normalization = ({'raw_scope': deepcopy(raw_scope), 'canonical_scope': canonical_scope,
                      'rule': 'unique_selected_layer_ids_in_registered_manifest_order'}
                     if not same(raw_scope, canonical_scope) else None)
    require(same(plan['scope_normalization'], normalization), 'S24_SCOPE_NORMALIZATION', 'call scope is not the same registered selection')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt) and same(plan['public_graph'], sources['replay'].public),
            'S24_SOURCE_BINDING', 'native source or registry identity differs')
    transport = {'page_size': 1 if case in ('S2.4.17', 'S2.4.18') else None,
                 'disclose_total': case != 'S2.4.17', 'overlap': 0, 'empty_page_at': None}
    failures = {'S2.4.14': [None], 'S2.4.15': [1, False], 'S2.4.16': [1, 0], 'S2.4.20': [None]}.get(case)
    operation = 'get_neighbors' if case == 'S2.4.20' else 'get_neighbor_layers'
    faults = {operation: failures} if failures is not None else {}
    require(same(plan['transport'], transport) and same(plan['faults'], faults), 'S24_TRANSPORT', 'reviewed transport or retry schedule differs')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']), 'S24_TIMELINE', 'execution coverage differs')
    records, ids, events = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'} and type(record['available_at']) is int
                and 0 <= record['available_at'] < len(plan['turns']) and record['origin'] in ('supplied', 'tool'), 'S24_RECORD', 'invalid evidence record')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S24_RECORD', 'duplicate or changed observation')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in ids or same(ids[identity], observation), 'S24_EVIDENCE_ID', 'evidence ID names conflicting facts')
            ids[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S24_FUTURE_EVIDENCE', 'supplied context appears late')
            _observation(observation, context, case, transport, supplied=True)
    attempts = {}
    for index, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'} and event['turn_index'] == index
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'}, 'S24_EVENT', 'invalid tool event')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == index + 1
                and same(record['observation'], {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}),
                'S24_FUTURE_EVIDENCE', 'tool evidence precedes or is detached from its acquisition')
        name, label = event['call']['name'], plan['acquisition_labels'][index]
        require(name in bundle['families']['S2.4']['tool_names'], 'S24_TOOL', 'unapproved acquisition')
        attempt = attempts.get(name, 0)
        attempts[name] = attempt + 1
        allowance = faults[name][attempt] if name in faults and attempt < len(faults[name]) else False
        if allowance is not False:
            require(label is None and same(event['response'], failure_response(allowance)), 'S24_FAILURE', 'failure/retry allowance differs')
            # Replay the invocation even when its transport is unavailable.
            _native(event['call'], 'ev_validation_failure', context, transport)
        else:
            require(isinstance(label, str) and evidence_ids(event['response']) == [label], 'S24_ACQUISITION_ID', 'original acquisition label differs')
            _observation(record['observation'], context, case, transport, supplied=False)
        events[index] = event
    for record in records.values():
        if record['origin'] == 'tool':
            require(record['available_at'] - 1 in events and events[record['available_at'] - 1]['record_id'] == record['record_id'],
                    'S24_EVENT', 'unacquired observation appears')
    failures_seen = 0
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities', 'evidence_inventory',
                   'policy_entrypoint', 'missing_work', 'result', 'provenance', 'derivations', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and turn['index'] == index, 'S24_TURN', 'turn order or fields differ')
        visible = [r for r in plan['records'] if r['available_at'] <= index]
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible], 'S24_FUTURE_EVIDENCE', 'visible prefix differs')
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = inspect_prefix(task, plan['public_graph'], observations)
        used = list(dict.fromkeys(digest(o) for o in proof['used_observations']))
        require(turn['used_record_ids'] == used and set(used) <= set(turn['visible_record_ids'])
                and same(turn['identities'], _identities(task, observations))
                and same(turn['request_interpretation'], _interpretation(task))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version']))
                and turn['policy_entrypoint'] == proof['entrypoint'], 'S24_PREFIX', 'request/identity/evidence attribution differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']), 'S24_RESULT', 'visible evidence does not support result')
        decision = _decision(task, proof, events.get(index - 1), failures_seen)
        require(same(turn['decision'], decision), 'S24_DECISION', 'decision or reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        if call is not None and normalization is not None and call['name'] == 'get_neighbor_layers' and same(call['arguments']['layer_scope'], raw_scope):
            call = deepcopy(call)
            call['arguments']['layer_scope'] = deepcopy(canonical_scope)
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S24_REQUIREMENTS', 'remaining work differs')
        validate_values(task, plan['public_graph'], visible, turn)
        if call is not None:
            require(index in events and same(call, events[index]['call']), 'S24_EXACT_CALL', 'call, cursor, or ordering differs')
            failures_seen = failures_seen + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1, 'S24_TERMINAL', 'execution continues after completion')
    if decision['status'] == 'error':
        last = plan['tool_events'][-1]
        result = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'], 'arguments': last['call']['arguments'],
                  'partial_results': proof['used_observations'], 'coverage': _coverage(task, plan['public_graph'], proof['used_observations'])}
    elif proof['issue_code']:
        result = {'issue_code': proof['issue_code'], 'request': {'gene': task['request']['gene_id'],
                  **{k: v for k, v in task['request'].items() if k != 'gene_id'}, 'ranking': task['options']['ranking']},
                  'rejected_arguments': None, 'partial_results': []}
    else:
        result = proof['result']
    expected = {'status': decision['status'], 'provenance': proof['provenance'], 'result': result,
                'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}
    require(same(plan['terminal'], expected) and expected['status'] == spec['completion']['status']
            and expected['continuation_decision'] == spec['completion']['decision']
            and set(result) == set(spec['result']['root_fields']), 'S24_TERMINAL', 'terminal wrapper/case completion differs')
    return {'valid': True, 'independent': True, 'source_verified': True, 'plan_id': plan['plan_id'],
            'case_id': case, 'turn_count': len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S24_INVALID_PLAN', str(error)) from error
