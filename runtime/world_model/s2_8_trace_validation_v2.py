"""Independent checks for source-backed S2.8 family rollout plans.

The family checker adds the approved blocked/error envelopes and compact
registry/stale-context conventions to the frozen shared trace checks. It never
imports the rollout compiler or its rendering helpers. Full immutable source
views and native indices are reused; no neighborhood projection is certified as
a complete graph and no stale sentinel is interpreted as a historical source.
"""

from copy import deepcopy

from .s2_case_specs_v2 import get_case_spec
from .s2_2_identity import validate_identity_observations
from .s2_degrees import DegreeRuntime, DEGREE_POLICY_ID, POPULATION_POLICY_ID
from .s2_neighbors import NeighborRuntime
from .s2_trace_validation_common_v2 import (
    TraceValidationError, require, same, digest, evidence_ids, failure_response,
)
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_trace_validation_v2 import (
    _interpretation, _identities, _inventory, _decision, _pinned_bundle_id,
)


VERSION = 'mentor-rl-s2-8-trace-rollout-plan-v2'
LITERAL_FIELDS = {'gene_id', 'multiplex_id', 'layer_scope', 'direction', 'request_kind', 'hub_policy'}
_WORKFLOW_TARGET = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    """Establish one independent source receipt for an immutable native view."""
    key = '_s2_8_validation_sources'
    if key not in context:
        replay = SourceReplay(ValidationSource(context['view'], registry=context['registry']))
        context[key] = {'replay': replay,
                        'degree': DegreeRuntime(context['view'], index=context['_degree_index']),
                        'neighbors': NeighborRuntime(context['view'], index=context['index'].native_index)}
    sources = context[key]
    require(isinstance(sources['replay'], SourceReplay)
            and sources['replay'].source.view is context['view']
            and sources['replay'].source.registry is context['registry'],
            'S28_SOURCE', 'cached source validation belongs to another immutable source view')
    return sources


def _native_response(call, identity, context):
    """Replay source tools with shared complete native indices and original IDs."""
    source = _sources(context)
    operation, arguments = call['name'], deepcopy(call['arguments'])
    view = context['view']
    if operation == 'get_degree':
        return source['degree'].get_degree(**arguments, evidence_id=identity)
    if operation == 'get_neighbors':
        return source['neighbors'].get_neighbors(**arguments, evidence_id=identity)
    if operation == 'degree_distribution':
        require(set(arguments) == {'multiplex_id', 'layer_scope', 'direction', 'degree_policy_id', 'population_policy_id'}
                and arguments['multiplex_id'] == view.multiplex_id
                and arguments['degree_policy_id'] == DEGREE_POLICY_ID
                and arguments['population_policy_id'] == POPULATION_POLICY_ID,
                'S28_DISTRIBUTION', 'histogram metadata differs from the approved population contract')
        selected = source['degree'].resolve_scope(arguments['layer_scope'], arguments['direction'])
        scope = source['degree'].multiplex._scope(arguments['layer_scope'], selected)
        index = context['_degree_index']
        return {'status': 'resolved', 'result': {**arguments, 'layer_scope': scope,
                'resolved_layer_ids': list(selected), 'population_count': len(index.population(selected)),
                'degree_histogram': index.histogram(selected, arguments['direction']), 'complete': True},
                'provenance': {'registry': [], 'graph': [{'multiplex_id': view.multiplex_id,
                    'graph_version': view.graph_version, 'layer_scope': scope, 'evidence_id': identity}]}}
    raise TraceValidationError('S28_TOOL', 'unsupported source observation operation: ' + str(operation))


def _verify_observation(observation, context, case_id, *, supplied):
    require(set(observation) == {'operation', 'arguments', 'status', 'result', 'provenance'},
            'S28_OBSERVATION', 'successful observation has unexpected fields')
    if observation['operation'] == 'lookup_human_gene_symbol':
        require(supplied and case_id == 'S2.8.6', 'S28_REGISTRY', 'registry context is outside the reviewed symbol case')
        validate_identity_observations([observation], context['registry'])
        return
    provenance = observation['provenance']
    require(set(provenance) == {'graph', 'registry'} and not provenance['registry'] and len(provenance['graph']) == 1,
            'S28_PROVENANCE', 'a native graph observation requires its atomic graph attribution')
    graph = provenance['graph'][0]
    require(isinstance(graph.get('evidence_id'), str) and bool(graph['evidence_id'])
            and graph['evidence_id'].strip() == graph['evidence_id'], 'S28_EVIDENCE_ID', 'native acquisition ID is invalid')
    actual = deepcopy(observation)
    if graph['graph_version'] != context['view'].graph_version:
        require(supplied and case_id == 'S2.8.22' and graph['graph_version'] == '0' * 64
                and observation['operation'] == 'get_degree',
                'S28_STALE', 'unregistered stale context is not an approved invalidation sentinel')
        # The frozen reviewed case deliberately invalidates a current native
        # payload's version. Check that payload under its real source while
        # retaining the invalidated original as inapplicable visible evidence.
        actual['provenance']['graph'][0]['graph_version'] = context['view'].graph_version
    call = {'name': observation['operation'], 'arguments': observation['arguments']}
    expected = {'operation': call['name'], 'arguments': call['arguments'],
                **_native_response(call, graph['evidence_id'], context)}
    require(same(actual, expected), 'S28_SOURCE_RESPONSE', 'observation differs from complete native source replay')


def _literal_request(task):
    request = task['request']
    return {'gene': request['gene_id'], **{key: deepcopy(value) for key, value in request.items() if key != 'gene_id'}}


def _terminal(task, proof, decision, events):
    """Construct approved public result variants independently of the producer."""
    used = deepcopy(proof['used_observations'])
    if decision['status'] == 'error':
        require(bool(events), 'S28_ERROR', 'terminal acquisition error lacks its attempted call')
        last = events[-1]
        result = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                  'arguments': deepcopy(last['call']['arguments']), 'partial_results': used, 'coverage': proof['coverage']}
    elif proof['issue_code']:
        result = {'issue_code': proof['issue_code'], 'request': _literal_request(task),
                  'rejected_arguments': None, 'partial_results': used, 'coverage': proof['coverage']}
    else:
        result = deepcopy(proof['result'])
    return {'status': decision['status'], 'provenance': deepcopy(proof['provenance']),
            'result': result, 'continuation_decision': decision['kind'],
            'blocked_reason_required': decision['kind'] == 'defer'}


def _arithmetic(task, public, visible, proof, actual):
    """Check an explicit metadata proof for the one native direction alias.

    The requested task, calls, observations, raw result, and targets remain
    unchanged. The frozen arithmetic checker sees a separately declared proof
    task only after this checker proves that every selected layer is undirected
    and the independently adjudicated results differ solely in direction.
    """
    result = proof['result']
    layer_flags = {layer['layer_id']: layer['directed'] for layer in public['layers']}
    selected = result.get('resolved_layer_ids') if isinstance(result, dict) else None
    use_alias = (task['request']['direction'] == 'incident' and isinstance(selected, list)
                 and all(layer in layer_flags and layer_flags[layer] is False for layer in selected))
    packet = actual['direction_equivalence_proof']
    require((packet is not None) == use_alias, 'S28_DIRECTION_EQUIVALENCE',
            'direction equivalence proof is missing or applies to a directed/unknown scope')
    if not use_alias:
        validate_values(task, public, visible, actual)
        return
    require(isinstance(packet, dict)
            and set(packet) == {'task', 'result', 'provenance', 'used_record_ids', 'evidence_inventory', 'derivations', 'basis'},
            'S28_DIRECTION_EQUIVALENCE', 'direction equivalence packet has undeclared fields')
    require(actual['derivations'] == [], 'S28_DIRECTION_EQUIVALENCE', 'raw-direction derivations cannot bypass their declared alias proof')
    require(len(selected) == len(set(selected)), 'S28_DIRECTION_EQUIVALENCE', 'equivalent scope repeats a selected layer')
    basis = {'requested_direction': 'incident', 'proof_direction': 'undirected',
             'resolved_layer_ids': deepcopy(selected),
             'layer_directed': [{'layer_id': layer, 'directed': False} for layer in selected],
             'rule': 'incident_union_equals_undirected_union_when_all_selected_layers_are_undirected'}
    require(same(packet['basis'], basis), 'S28_DIRECTION_EQUIVALENCE', 'alias basis changes the public layer metadata or mathematical rule')
    canonical_task = deepcopy(task)
    canonical_task['request']['direction'] = 'undirected'
    require(same(packet['task'], canonical_task), 'S28_DIRECTION_EQUIVALENCE', 'equivalence proof changes literal inputs beyond direction')
    observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
    canonical = inspect_prefix(canonical_task, public, observations)
    canonical_result = deepcopy(result)
    canonical_result['direction'] = 'undirected'
    require(canonical['next_call'] is None and canonical['status'] == proof['status']
            and canonical['issue_code'] == proof['issue_code'] and same(canonical['coverage'], proof['coverage'])
            and same(canonical['result'], canonical_result) and same(packet['result'], canonical_result)
            and same(canonical['provenance'], proof['provenance']) and same(packet['provenance'], proof['provenance']),
            'S28_DIRECTION_EQUIVALENCE', 'canonical query is not the same visible statistic and provenance')
    used = list(dict.fromkeys(digest(observation) for observation in canonical['used_observations']))
    raw_used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
    require(used == raw_used == actual['used_record_ids'] == packet['used_record_ids'],
            'S28_DIRECTION_EQUIVALENCE', 'alias proof changes its evidence operands')
    require(same(packet['evidence_inventory'], _inventory(visible, used, public['graph_version'])),
            'S28_DIRECTION_EQUIVALENCE', 'canonical proof relabels or changes visible observations')
    validate_values(canonical_task, public, visible, packet)


def _partial_degree(task, public, visible, main_proof, actual):
    """Require a separate proof for a count known while rank remains unavailable."""
    partial_task = deepcopy(task)
    partial_task['request']['request_kind'] = 'degree_only'
    partial_task['request']['hub_policy'] = None
    successful = [record['observation'] for record in visible if record['observation']['status'] != 'error']
    proof = inspect_prefix(partial_task, public, successful)
    expected = (task['request']['request_kind'] == 'degree_and_hub' and main_proof['result'] is None
                and proof['result'] is not None and proof['next_call'] is None and proof['issue_code'] is None)
    require((actual is not None) == expected, 'S28_PARTIAL_DEGREE', 'known partial count is omitted or unsupported')
    if not expected:
        return
    require(isinstance(actual, dict)
            and set(actual) == {'task', 'result', 'provenance', 'used_record_ids', 'evidence_inventory', 'derivations',
                                'direction_equivalence_proof'},
            'S28_PARTIAL_DEGREE', 'partial count has undeclared factual fields')
    require(same(actual['task'], partial_task) and same(actual['result'], proof['result'])
            and same(actual['provenance'], proof['provenance']),
            'S28_PARTIAL_DEGREE', 'partial degree changes the literal query or its visible evidence proof')
    used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
    require(actual['used_record_ids'] == used and set(used) <= {record['record_id'] for record in visible},
            'S28_PARTIAL_DEGREE', 'partial count cites nonexistent or future evidence')
    require(same(actual['evidence_inventory'], _inventory(visible, used, public['graph_version'])),
            'S28_PARTIAL_DEGREE', 'partial count inventory changes evidence applicability')
    _arithmetic(partial_task, public, visible, proof, actual)


def _validate(plan, context, bundle):
    require(isinstance(plan, dict) and plan.get('schema_version') == VERSION,
            'S28_SCHEMA', 'not a versioned S2.8 rollout plan')
    required = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
                'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'plan_id'}
    require(set(plan) == required, 'S28_SCHEMA', 'rollout plan fields differ from its explicit contract')
    require(plan['plan_id'] == digest({key: value for key, value in plan.items() if key != 'plan_id'}),
            'S28_HASH', 'rollout plan identity differs from its contents')
    require(bundle['bundle_id'] == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({key: value for key, value in bundle.items() if key != 'bundle_id'}),
            'S28_CASE_BUNDLE', 'case metadata is not the pinned approved bundle')
    spec = get_case_spec(bundle, plan['case_id'])
    task = plan['task']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and spec['family'] == 'S2.8' and spec['disposition'] == 'editable'
            and task['case_id'] == plan['case_id'] and task['family'] == 'S2.8'
            and task['split'] == 'train' and task['options'] == {}
            and set(task['request']) == LITERAL_FIELDS
            and task['answer_fields'] == spec['result']['root_fields']
            and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']),
            'S28_CASE_BINDING', 'task, editability, literal request, or case specification binding differs')
    require(task['framing'] in spec['completion']['framing']
            and task['workflow_target'] == (_WORKFLOW_TARGET if task['framing'] == 'step' else None),
            'S28_WORKFLOW', 'workflow binding invents a later operation beyond the literal continuation cue')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt)
            and same(plan['public_graph'], sources['replay'].public),
            'S28_SOURCE_BINDING', 'full native graph or registry receipt differs')
    expected_faults = {'get_degree': [1, 0]} if plan['case_id'] == 'S2.8.26' else {}
    require(same(plan['faults'], expected_faults), 'S28_FAULTS', 'transport failures differ from the reviewed case')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and isinstance(plan['records'], list)
            and isinstance(plan['tool_events'], list) and isinstance(plan['acquisition_labels'], list),
            'S28_SCHEMA', 'execution lists have invalid types')
    records, events, identities = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'}
                and type(record['available_at']) is int and 0 <= record['available_at'] < len(plan['turns'])
                and record['origin'] in ('supplied', 'tool'), 'S28_RECORD', 'evidence record has an invalid shape or availability')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S28_RECORD', 'evidence identity differs or is duplicated')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in identities or same(identities[identity], observation),
                    'S28_EVIDENCE_ID', 'one evidence ID identifies conflicting observations')
            identities[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S28_FUTURE_EVIDENCE', 'supplied evidence is not initially visible')
            _verify_observation(observation, context, plan['case_id'], supplied=True)
    require(len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']),
            'S28_TIMELINE', 'calls or original acquisition labels do not cover the execution')
    for position, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'}
                and type(event['turn_index']) is int and event['turn_index'] == position
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'},
                'S28_EVENT', 'tool event or original call shape differs')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == position + 1
                and same(record['observation'], {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}),
                'S28_FUTURE_EVIDENCE', 'tool observation is detached or visible before acquisition')
        require(event['call']['name'] == 'get_degree'
                and event['call']['name'] in bundle['families']['S2.8']['tool_names'],
                'S28_TOOL_CONTRACT', 'rollout adds an unapproved current-turn acquisition')
        label = plan['acquisition_labels'][position]
        if expected_faults:
            require(position < 2 and label is None and same(event['response'], failure_response(expected_faults['get_degree'][position])),
                    'S28_FAILURE', 'rank acquisition failure or retry allowance differs')
            sources['degree'].validate_arguments(event['call']['arguments'])
        else:
            require(isinstance(label, str) and evidence_ids(event['response']) == [label],
                    'S28_ACQUISITION_ID', 'original acquisition evidence ID is not preserved')
            _verify_observation(record['observation'], context, plan['case_id'], supplied=False)
        events[position] = event
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'S28_EVENT', 'unacquired tool evidence appears in the plan')
    failures, final_proof, final_decision = 0, None, None
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities',
                   'evidence_inventory', 'policy_entrypoint', 'missing_work', 'result', 'provenance',
                   'derivations', 'decision', 'partial_degree_proof', 'direction_equivalence_proof'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and type(turn['index']) is int and turn['index'] == index,
                'S28_TURN', 'turn order or factual field set differs')
        visible = [record for record in plan['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [record['record_id'] for record in visible],
                'S28_FUTURE_EVIDENCE', 'turn omits visible observations or cites future observations')
        observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        proof = inspect_prefix(task, plan['public_graph'], observations)
        used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used,
                'S28_USAGE', 'record attribution differs from its visible proof')
        require(turn['policy_entrypoint'] == proof['entrypoint']
                and same(turn['request_interpretation'], _interpretation(task))
                and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version'])),
                'S28_PREFIX', 'request, identity, scope, or visible evidence inventory differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']),
                'S28_RESULT', 'result or provenance is unsupported at this visible prefix')
        for channel in ('registry', 'graph'):
            available = [item for observation in observations for item in observation['provenance'][channel]]
            require(all(any(same(item, source) for source in available) for item in turn['provenance'][channel]),
                    'S28_PROVENANCE', 'result cites an acquisition outside the visible context')
        previous = events.get(index - 1)
        decision = _decision(task, proof, previous, failures)
        require(same(turn['decision'], decision), 'S28_DECISION', 'completion, blocker, or retry reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['kind'] == 'defer' and decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S28_REQUIREMENTS', 'remaining requirement or exact next call differs')
        _arithmetic(task, plan['public_graph'], visible, proof, turn)
        _partial_degree(task, plan['public_graph'], visible, proof, turn['partial_degree_proof'])
        if call is not None:
            require(index in events and same(events[index]['call'], call), 'S28_EXACT_CALL', 'ordered call or arguments differ')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1 and index not in events, 'S28_TERMINAL', 'execution continues after a terminal decision')
        final_proof, final_decision = proof, decision
    expected = _terminal(task, final_proof, final_decision, plan['tool_events'])
    require(same(plan['terminal'], expected), 'S28_TERMINAL', 'approved terminal result wrapper or retained partial evidence differs')
    terminal = plan['terminal']
    require(terminal['status'] == spec['completion']['status']
            and terminal['continuation_decision'] == spec['completion']['decision']
            and set(terminal['result']) == set(spec['result']['root_fields']),
            'S28_CASE_COMPLETION', 'terminal outcome or result variant differs from the approved case')
    return {'valid': True, 'independent': True, 'source_verified': True, 'plan_id': plan['plan_id'],
            'case_id': plan['case_id'], 'turn_count': len(plan['turns']),
            'partial_degree_proofs': sum(turn['partial_degree_proof'] is not None for turn in plan['turns']),
            'direction_equivalence_proofs': sum(
                int(turn['direction_equivalence_proof'] is not None)
                + int(turn['partial_degree_proof'] is not None
                      and turn['partial_degree_proof']['direction_equivalence_proof'] is not None)
                for turn in plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    """Validate the exact family plan without repairing facts or prior checks."""
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S28_INVALID_PLAN', str(error)) from error
