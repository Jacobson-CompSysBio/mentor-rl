"""Independent checks for source-backed S2.9 family rollout plans.

The family checker adds the approved blocked/error envelopes and compact
registry/stale-context conventions to the frozen shared trace checks. It never
imports the rollout compiler or its rendering helpers. Full immutable source
views and native indices are reused; no neighborhood projection is certified as
a complete graph and no stale sentinel is interpreted as a historical source.
"""

from copy import deepcopy

from .s2_case_specs_v2 import get_case_spec
from .s2_2_identity import validate_identity_observations
from .s2_subgraphs import SubgraphRuntime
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


VERSION = 'mentor-rl-s2-9-trace-rollout-plan-v2'
LITERAL_FIELDS = {'multiplex_id','layer_id','gene_ids','mode','top_k','cursor'}
_WORKFLOW_TARGET = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    key='_s2_9_validation_sources'
    if key not in context:
        context[key]={'replay':SourceReplay(ValidationSource(context['view'],context['registry'])),'subgraphs':{},
                      'neighbors':NeighborRuntime(context['view'],index=context['index'].native_index)}
    source=context[key]
    require(source['replay'].source.view is context['view'] and source['replay'].source.registry is context['registry'],'S29_SOURCE','source cache belongs to another immutable view')
    return source

def _native_response(call, identity, context, transport):
    sources=_sources(context)
    if call['name']=='induce_subgraph':
        key=digest(transport)
        if key not in sources['subgraphs']:
            sources['subgraphs'][key]=SubgraphRuntime(context['view'],index=context['index'],**transport)
        return sources['subgraphs'][key].induce_subgraph(**deepcopy(call['arguments']),evidence_id=identity or 'unused_rejected_subgraph_request')
    if call['name']=='get_neighbors':
        return sources['neighbors'].get_neighbors(**deepcopy(call['arguments']),evidence_id=identity)
    require(call['name'] in ('get_nodes_by_layer','check_multiplex_membership'),'S29_TOOL','unapproved observation operation')
    return sources['replay'].invoke(call,identity)

def _verify_observation(observation, context, case_id, transport, *, supplied):
    require(set(observation) == {'operation', 'arguments', 'status', 'result', 'provenance'},
            'S29_OBSERVATION', 'successful observation has unexpected fields')
    if observation['operation'] == 'lookup_human_gene_symbol':
        require(supplied and case_id == 'S2.9.30', 'S29_REGISTRY', 'registry context is outside the reviewed symbol case')
        validate_identity_observations([observation], context['registry'])
        return
    if case_id=='S2.9.28':
        require(not supplied and observation['operation']=='induce_subgraph' and observation['status']=='not_found','S29_RESOLVER','invalid resolver response')
        expected={'operation':observation['operation'],'arguments':observation['arguments'],**_native_response({'name':observation['operation'],'arguments':observation['arguments']},None,context,transport)}
        require(same(observation,expected),'S29_SOURCE_RESPONSE','resolver response differs from native tool')
        return
    provenance = observation['provenance']
    require(set(provenance) == {'graph', 'registry'} and not provenance['registry'] and len(provenance['graph']) == 1,
            'S29_PROVENANCE', 'a native graph observation requires its atomic graph attribution')
    graph = provenance['graph'][0]
    require(isinstance(graph.get('evidence_id'), str) and bool(graph['evidence_id'])
            and graph['evidence_id'].strip() == graph['evidence_id'], 'S29_EVIDENCE_ID', 'native acquisition ID is invalid')
    actual = deepcopy(observation)
    if graph['graph_version'] != context['view'].graph_version:
        require(supplied and case_id == 'S2.9.25' and graph['graph_version'] == '0' * 64
                and observation['operation'] == 'induce_subgraph',
                'S29_STALE', 'unregistered stale context is not an approved invalidation sentinel')
        # The frozen reviewed case deliberately invalidates a current native
        # payload's version. Check that payload under its real source while
        # retaining the invalidated original as inapplicable visible evidence.
        actual['provenance']['graph'][0]['graph_version'] = context['view'].graph_version
    call = {'name': observation['operation'], 'arguments': observation['arguments']}
    expected = {'operation': call['name'], 'arguments': call['arguments'],
                **_native_response(call, graph['evidence_id'], context, transport)}
    require(same(actual, expected), 'S29_SOURCE_RESPONSE', 'observation differs from complete native source replay')


def _literal_request(task):
    request=deepcopy(task['request']);request['genes']=request.pop('gene_ids');request.update(task['options'])
    return request

def _terminal(task, proof, decision, events):
    """Construct approved public result variants independently of the producer."""
    used = deepcopy(proof['used_observations'])
    if decision['status'] == 'error':
        require(bool(events), 'S29_ERROR', 'terminal acquisition error lacks its attempted call')
        last = events[-1]
        result = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                  'arguments': deepcopy(last['call']['arguments']), 'partial_results': used, 'coverage': proof['coverage']}
    elif proof['issue_code']:
        result = {'issue_code': proof['issue_code'], 'request': _literal_request(task),
                  'rejected_arguments': deepcopy(task['request']) if task['case_id']=='S2.9.28' else None, 'partial_results': used, 'coverage': proof['coverage']}
    else:
        result = deepcopy(proof['result'])
    return {'status': decision['status'], 'provenance': deepcopy(proof['provenance']),
            'result': result, 'continuation_decision': decision['kind'],
            'blocked_reason_required': decision['kind'] == 'defer'}



def _inspect(task,public,observations):
    if task['request']['gene_ids'] is None:
        return {'result':None,'next_call':None,'used_observations':[],'provenance':{'registry':[],'graph':[]},
                'issue_code':'MISSING_GENES','status':'invalid_input','coverage':None,
                'entrypoint':'runtime.world_model.s2_9_corpus.build_diagnostic'}
    if task['case_id']!='S2.9.28':
        return inspect_prefix(task,public,observations)
    call={'name':'induce_subgraph','arguments':deepcopy(task['request'])}
    replies=[item for item in observations if item['operation']=='induce_subgraph' and same(item['arguments'],call['arguments'])]
    require(len(replies)<=1 and (not replies or replies[0]['status']=='not_found'),'S29_RESOLVER','unknown layer resolver has unsupported outcome')
    require(task['request']['layer_id'] not in {item['layer_id'] for item in public['layers']},'S29_RESOLVER','resolver must reject the unregistered literal layer')
    return {'result':None,'next_call':None if replies else call,'used_observations':[],
            'provenance':{'registry':[],'graph':[]},'issue_code':'UNKNOWN_LAYER' if replies else None,
            'status':'not_found' if replies else 'resolved','coverage':None,
            'entrypoint':'runtime.world_model.s2_9_corpus.build_diagnostic'}


def _validate(plan, context, bundle):
    require(isinstance(plan, dict) and plan.get('schema_version') == VERSION,
            'S29_SCHEMA', 'not a versioned S2.9 rollout plan')
    required = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
                'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'transport', 'supplied_record_ids', 'plan_id'}
    require(set(plan) == required, 'S29_SCHEMA', 'rollout plan fields differ from its explicit contract')
    require(plan['plan_id'] == digest({key: value for key, value in plan.items() if key != 'plan_id'}),
            'S29_HASH', 'rollout plan identity differs from its contents')
    require(bundle['bundle_id'] == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({key: value for key, value in bundle.items() if key != 'bundle_id'}),
            'S29_CASE_BUNDLE', 'case metadata is not the pinned approved bundle')
    spec = get_case_spec(bundle, plan['case_id'])
    task = plan['task']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and spec['family'] == 'S2.9' and spec['disposition'] == 'editable'
            and task['case_id'] == plan['case_id'] and task['family'] == 'S2.9'
            and task['split'] == 'train' and set(task['options']) == {'require_all_in_layer'} and type(task['options']['require_all_in_layer']) is bool
            and set(task['request']) == LITERAL_FIELDS
            and task['answer_fields'] == spec['result']['root_fields']
            and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']),
            'S29_CASE_BINDING', 'task, editability, literal request, or case specification binding differs')
    require(task['framing'] in spec['completion']['framing']
            and task['workflow_target'] == (_WORKFLOW_TARGET if task['framing'] == 'step' else None),
            'S29_WORKFLOW', 'workflow binding invents a later operation beyond the literal continuation cue')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt)
            and same(plan['public_graph'], sources['replay'].public),
            'S29_SOURCE_BINDING', 'full native graph or registry receipt differs')
    schedules={'S2.9.18':[None],'S2.9.20':[1,False],'S2.9.21':[1,0],'S2.9.30':[None]}
    expected_faults={'induce_subgraph':schedules[plan['case_id']]} if plan['case_id'] in schedules else {}
    transport=plan['transport']
    require(isinstance(transport,dict) and set(transport)=={'page_size','disclose_total','overlap','empty_page_at'}
            and type(transport['disclose_total']) is bool and type(transport['overlap']) is int and transport['overlap']>=0
            and (transport['page_size'] is None or type(transport['page_size']) is int and transport['page_size']>transport['overlap'])
            and transport['empty_page_at'] in (None,1),'S29_TRANSPORT','invalid frozen transport shape')
    if plan['case_id'] not in ('S2.9.17','S2.9.18'):
        require(same(transport,{'page_size':None,'disclose_total':True,'overlap':0,'empty_page_at':None}),'S29_TRANSPORT','unpaged case changes transport')
    require(same(plan['faults'], expected_faults), 'S29_FAULTS', 'transport failures differ from the reviewed case')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and isinstance(plan['records'], list)
            and isinstance(plan['tool_events'], list) and isinstance(plan['acquisition_labels'], list),
            'S29_SCHEMA', 'execution lists have invalid types')
    records, events, identities = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'}
                and type(record['available_at']) is int and 0 <= record['available_at'] < len(plan['turns'])
                and record['origin'] in ('supplied', 'tool'), 'S29_RECORD', 'evidence record has an invalid shape or availability')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S29_RECORD', 'evidence identity differs or is duplicated')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in identities or same(identities[identity], observation),
                    'S29_EVIDENCE_ID', 'one evidence ID identifies conflicting observations')
            identities[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S29_FUTURE_EVIDENCE', 'supplied evidence is not initially visible')
            _verify_observation(observation, context, plan['case_id'], transport, supplied=True)
    require(len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']),
            'S29_TIMELINE', 'calls or original acquisition labels do not cover the execution')
    for position, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'}
                and type(event['turn_index']) is int and event['turn_index'] == position
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'},
                'S29_EVENT', 'tool event or original call shape differs')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == position + 1
                and same(record['observation'], {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}),
                'S29_FUTURE_EVIDENCE', 'tool observation is detached or visible before acquisition')
        require(event['call']['name'] in ('induce_subgraph','get_nodes_by_layer') and event['call']['name'] in bundle['families']['S2.9']['tool_names'], 'S29_TOOL_CONTRACT','unapproved acquisition')
        label=plan['acquisition_labels'][position]
        schedule=expected_faults.get('induce_subgraph',[])
        if position<len(schedule) and schedule[position] is not False:
            require(label is None and same(event['response'],failure_response(schedule[position])),'S29_FAILURE','failure or retry allowance differs')
            _native_response(event['call'],'ev_validation_failure',context,transport)
        else:
            require((isinstance(label,str) and evidence_ids(event['response'])==[label]) or plan['case_id']=='S2.9.28' and label is None and evidence_ids(event['response'])==[],'S29_ACQUISITION_ID','original acquisition evidence differs')
            _verify_observation(record['observation'],context,plan['case_id'],transport,supplied=False)
        events[position] = event
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'S29_EVENT', 'unacquired tool evidence appears in the plan')
    failures, final_proof, final_decision = 0, None, None
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities',
                   'evidence_inventory', 'policy_entrypoint', 'missing_work', 'result', 'provenance',
                   'derivations', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and type(turn['index']) is int and turn['index'] == index,
                'S29_TURN', 'turn order or factual field set differs')
        visible = [record for record in plan['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [record['record_id'] for record in visible],
                'S29_FUTURE_EVIDENCE', 'turn omits visible observations or cites future observations')
        observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        proof = _inspect(task,plan['public_graph'],observations)
        used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used,
                'S29_USAGE', 'record attribution differs from its visible proof')
        require(turn['policy_entrypoint'] == proof['entrypoint']
                and same(turn['request_interpretation'], _interpretation(task))
                and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version'])),
                'S29_PREFIX', 'request, identity, scope, or visible evidence inventory differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']),
                'S29_RESULT', 'result or provenance is unsupported at this visible prefix')
        for channel in ('registry', 'graph'):
            available = [item for observation in observations for item in observation['provenance'][channel]]
            require(all(any(same(item, source) for source in available) for item in turn['provenance'][channel]),
                    'S29_PROVENANCE', 'result cites an acquisition outside the visible context')
        previous = events.get(index - 1)
        decision = _decision(task, proof, previous, failures)
        require(same(turn['decision'], decision), 'S29_DECISION', 'completion, blocker, or retry reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['kind'] == 'defer' and decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S29_REQUIREMENTS', 'remaining requirement or exact next call differs')
        validate_values(task,plan['public_graph'],visible,turn)
        if call is not None:
            require(index in events and same(events[index]['call'], call), 'S29_EXACT_CALL', 'ordered call or arguments differ')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1 and index not in events, 'S29_TERMINAL', 'execution continues after a terminal decision')
        final_proof, final_decision = proof, decision
    expected = _terminal(task, final_proof, final_decision, plan['tool_events'])
    require(same(plan['terminal'], expected), 'S29_TERMINAL', 'approved terminal result wrapper or retained partial evidence differs')
    terminal = plan['terminal']
    require(terminal['status'] == spec['completion']['status']
            and terminal['continuation_decision'] == spec['completion']['decision']
            and set(terminal['result']) == set(spec['result']['root_fields']),
            'S29_CASE_COMPLETION', 'terminal outcome or result variant differs from the approved case')
    supplied=[record['record_id'] for record in plan['records'] if record['origin']=='supplied']
    require(isinstance(plan['supplied_record_ids'],list) and list(dict.fromkeys(plan['supplied_record_ids']))==supplied,'S29_SUPPLIED','supplied sequence omits, invents, or reorders observations')
    return {'valid':True,'independent':True,'source_verified':True,'plan_id':plan['plan_id'],
            'case_id':plan['case_id'],'turn_count':len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    """Validate the exact family plan without repairing facts or prior checks."""
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S29_INVALID_PLAN', str(error)) from error
