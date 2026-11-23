"""Independent checks for source-backed S2.7 family rollout plans.

The family checker adds the approved blocked/error envelopes and compact
registry/stale-context conventions to the frozen shared trace checks. It never
imports the rollout compiler or its rendering helpers. Full immutable source
views and native indices are reused; no neighborhood projection is certified as
a complete graph and no stale sentinel is interpreted as a historical source.
"""

from copy import deepcopy

from .s2_case_specs_v2 import get_case_spec
from .s2_2_identity import validate_identity_observations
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


VERSION = 'mentor-rl-s2-7-trace-rollout-plan-v2'
LITERAL_FIELDS = {'multiplex_id','layer_id','queries'}
_WORKFLOW_TARGET = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    key='_s2_7_validation_sources'
    if key not in context:
        context[key]={'replay':SourceReplay(ValidationSource(context['view'],context['registry'])),'neighbors':{}}
    result=context[key]
    require(result['replay'].source.view is context['view'] and result['replay'].source.registry is context['registry'], 'S27_SOURCE','source cache belongs to another immutable view')
    return result


def _native_response(call, identity, context, transport):
    sources=_sources(context)
    if call['name']=='get_neighbors':
        key=digest(transport)
        if key not in sources['neighbors']:
            sources['neighbors'][key]=NeighborRuntime(context['view'],index=context['index'].native_index,**transport)
        return sources['neighbors'][key].get_neighbors(**deepcopy(call['arguments']),evidence_id=identity)
    require(call['name']=='check_multiplex_membership','S27_TOOL','unapproved observation operation')
    return sources['replay'].invoke(call,identity)


def _verify_observation(observation, context, case_id, transport, *, supplied):
    require(set(observation) == {'operation', 'arguments', 'status', 'result', 'provenance'},
            'S27_OBSERVATION', 'successful observation has unexpected fields')
    if observation['operation'] == 'lookup_human_gene_symbol':
        require(supplied and case_id == 'S2.7.4', 'S27_REGISTRY', 'registry context is outside the reviewed symbol case')
        validate_identity_observations([observation], context['registry'])
        return
    provenance = observation['provenance']
    require(set(provenance) == {'graph', 'registry'} and not provenance['registry'] and len(provenance['graph']) == 1,
            'S27_PROVENANCE', 'a native graph observation requires its atomic graph attribution')
    graph = provenance['graph'][0]
    require(isinstance(graph.get('evidence_id'), str) and bool(graph['evidence_id'])
            and graph['evidence_id'].strip() == graph['evidence_id'], 'S27_EVIDENCE_ID', 'native acquisition ID is invalid')
    actual = deepcopy(observation)
    if graph['graph_version'] != context['view'].graph_version:
        require(supplied and case_id == 'S2.7.21' and graph['graph_version'] == '0' * 64
                and observation['operation'] == 'get_neighbors',
                'S27_STALE', 'unregistered stale context is not an approved invalidation sentinel')
        # The frozen reviewed case deliberately invalidates a current native
        # payload's version. Check that payload under its real source while
        # retaining the invalidated original as inapplicable visible evidence.
        actual['provenance']['graph'][0]['graph_version'] = context['view'].graph_version
    call = {'name': observation['operation'], 'arguments': observation['arguments']}
    expected = {'operation': call['name'], 'arguments': call['arguments'],
                **_native_response(call, graph['evidence_id'], context, transport)}
    require(same(actual, expected), 'S27_SOURCE_RESPONSE', 'observation differs from complete native source replay')


def _literal_request(task):
    request=task['request']
    return {'genes':[q['gene_id'] for q in request['queries']],'multiplex_id':request['multiplex_id'],
            'layer_id':request['layer_id'],'directions':[q['direction'] for q in request['queries']]}


def _terminal(task, proof, decision, events):
    """Construct approved public result variants independently of the producer."""
    used = deepcopy(proof['used_observations'])
    if decision['status'] == 'error':
        require(bool(events), 'S27_ERROR', 'terminal acquisition error lacks its attempted call')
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



def _union_arithmetic(task,public,visible,proof,turn):
    packet=turn['union_containment_proof'];result=proof['result']
    require(isinstance(packet,dict) and set(packet)=={'task','result','provenance','used_record_ids','evidence_inventory','derivations','basis'}
            and result is not None and turn['derivations']==[] and turn['empty_set_proof'] is None,
            'S27_UNION_PROOF','invalid or competing union proof')
    basis=packet['basis']
    require(isinstance(basis,dict) and set(basis)=={'rule','reduced_role','retained_direction','complete_other_members','visible_retained_members'}
            and basis['rule']=='complete_set_contained_in_visible_subset_of_union'
            and type(basis['reduced_role']) is int and basis['reduced_role'] in (0,1)
            and basis['retained_direction'] in ('in','out'),'S27_UNION_PROOF','invalid declared containment basis')
    index=basis['reduced_role'];query=result['queries'][index];other=result['queries'][1-index]
    require(query['direction']=='both' and any(q['gene_id']==query['gene_id'] for q in result['coverage']['unchecked_queries']),
            'S27_UNION_PROOF','only an unfinished both role can be reduced to a visible oriented subset')
    checked={(q['gene_id'],q['direction']) for q in result['coverage']['checked_queries']}
    needed=('in','out') if other['direction']=='both' else (other['direction'],)
    require(all((other['gene_id'],direction) in checked for direction in needed),'S27_UNION_PROOF','opposite set is not complete')
    canonical=deepcopy(task);canonical['request']['queries'][index]['direction']=basis['retained_direction']
    require(same(packet['task'],canonical),'S27_UNION_PROOF','canonical proof changes other literal inputs')
    observations=[record['observation'] for record in visible if record['observation']['status']!='error']
    measured=inspect_prefix(canonical,public,observations)
    require(measured['next_call'] is None and measured['issue_code'] is None and measured['status']=='resolved'
            and same(packet['result'],measured['result']) and same(packet['provenance'],measured['provenance'])
            and same(packet['provenance'],proof['provenance']), 'S27_UNION_PROOF','canonical intersection is not supported by the same visible acquisitions')
    used=list(dict.fromkeys(digest(o) for o in measured['used_observations']))
    require(packet['used_record_ids']==used==turn['used_record_ids']
            and same(packet['evidence_inventory'],_inventory(visible,used,public['graph_version'])),'S27_UNION_PROOF','canonical operands change evidence')
    require(same(result['shared_neighbors'],packet['result']['shared_neighbors'])
            and same(result['shared_neighbor_count'],packet['result']['shared_neighbor_count'])
            and same(result['collection'],packet['result']['collection']),'S27_UNION_PROOF','canonical proof changes the requested intersection or counts')
    validate_values(canonical,public,visible,packet)
    intersections=[node for node in packet['derivations'] if node['operation']=='set_intersection']
    require(len(intersections)==1,'S27_UNION_PROOF','explicit oriented intersection operands are required')
    operands=intersections[0]['inputs'];complete=operands[1-index]['value'];positive=operands[index]['value']
    require(same(complete,basis['complete_other_members']) and same(positive,basis['visible_retained_members'])
            and same(complete,result['shared_neighbors']) and set(complete)<=set(positive),
            'S27_UNION_PROOF','the complete opposite set is not contained in the visible lower bound of the requested union')


def _arithmetic(task,public,visible,proof,turn):
    if turn['union_containment_proof'] is not None:
        _union_arithmetic(task,public,visible,proof,turn)
        return
    packet=turn['empty_set_proof']
    if packet is None:
        validate_values(task,public,visible,turn)
        return
    require(isinstance(packet,dict) and set(packet)=={'task','result','provenance','used_record_ids','evidence_inventory','derivations','basis'},'S27_EMPTY_PROOF','invalid empty-set proof packet')
    result=proof['result'];basis=packet['basis']
    require(result is not None and result['shared_neighbors']==[] and turn['derivations']==[],'S27_EMPTY_PROOF','empty-set proof used for nonempty or unchecked arithmetic')
    require(isinstance(basis,dict) and set(basis)=={'empty_role_index','empty_query','rule','global_prerequisites'}
            and type(basis['empty_role_index']) is int and basis['empty_role_index'] in (0,1),'S27_EMPTY_PROOF','invalid empty-role basis')
    query=result['queries'][basis['empty_role_index']]
    require(same(basis['empty_query'],query) and basis['rule']=='empty_set_intersection_any_defined_set_is_empty'
            and same(basis['global_prerequisites'],result['input_memberships'])
            and all(item['present_in_multiplex'] is True for item in result['input_memberships']),
            'S27_EMPTY_PROOF','the other predicate is unavailable or the empty role changed')
    canonical=deepcopy(task);canonical['request']['queries']=[deepcopy(query),deepcopy(query)]
    require(same(packet['task'],canonical),'S27_EMPTY_PROOF','canonical empty-set task changes unrelated literal fields')
    observations=[record['observation'] for record in visible if record['observation']['status']!='error']
    measured=inspect_prefix(canonical,public,observations)
    require(measured['next_call'] is None and measured['issue_code'] is None and measured['status']=='resolved'
            and measured['result'] is not None and measured['result']['shared_neighbors']==[]
            and same(packet['result'],measured['result']) and same(packet['provenance'],measured['provenance']),
            'S27_EMPTY_PROOF','the claimed empty operand is not complete and source-supported')
    used=list(dict.fromkeys(digest(o) for o in measured['used_observations']))
    require(packet['used_record_ids']==used and same(packet['evidence_inventory'],_inventory(visible,used,public['graph_version'])),
            'S27_EMPTY_PROOF','empty operand evidence is detached from the visible prefix')
    require(result['shared_neighbor_count']==packet['result']['shared_neighbor_count']==0
            and result['collection']==packet['result']['collection'],'S27_EMPTY_PROOF','empty intersection counts differ from the proved empty operand')
    validate_values(canonical,public,visible,packet)


def _validate(plan, context, bundle):
    require(isinstance(plan, dict) and plan.get('schema_version') == VERSION,
            'S27_SCHEMA', 'not a versioned S2.7 rollout plan')
    required = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
                'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'transport', 'supplied_record_ids', 'plan_id'}
    require(set(plan) == required, 'S27_SCHEMA', 'rollout plan fields differ from its explicit contract')
    require(plan['plan_id'] == digest({key: value for key, value in plan.items() if key != 'plan_id'}),
            'S27_HASH', 'rollout plan identity differs from its contents')
    require(bundle['bundle_id'] == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({key: value for key, value in bundle.items() if key != 'bundle_id'}),
            'S27_CASE_BUNDLE', 'case metadata is not the pinned approved bundle')
    spec = get_case_spec(bundle, plan['case_id'])
    task = plan['task']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and spec['family'] == 'S2.7' and spec['disposition'] == 'editable'
            and task['case_id'] == plan['case_id'] and task['family'] == 'S2.7'
            and task['split'] == 'train' and task['options'] == {}
            and set(task['request']) == LITERAL_FIELDS
            and task['answer_fields'] == spec['result']['root_fields']
            and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']),
            'S27_CASE_BINDING', 'task, editability, literal request, or case specification binding differs')
    require(task['framing'] in spec['completion']['framing']
            and task['workflow_target'] == (_WORKFLOW_TARGET if task['framing'] == 'step' else None),
            'S27_WORKFLOW', 'workflow binding invents a later operation beyond the literal continuation cue')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt)
            and same(plan['public_graph'], sources['replay'].public),
            'S27_SOURCE_BINDING', 'full native graph or registry receipt differs')
    schedules={'S2.7.9':[None],'S2.7.10':[1,False],'S2.7.11':[1,0],'S2.7.14':[None]}
    expected_faults={'get_neighbors':schedules[plan['case_id']]} if plan['case_id'] in schedules else {}
    transport=plan['transport']
    require(isinstance(transport,dict) and set(transport)=={'page_size','disclose_total','overlap','empty_page_at'}
            and type(transport['disclose_total']) is bool and transport['overlap']==0
            and (transport['page_size'] is None or type(transport['page_size']) is int and transport['page_size']>0)
            and transport['empty_page_at'] in (None,1),'S27_TRANSPORT','invalid frozen transport shape')
    if plan['case_id'] not in ('S2.7.13','S2.7.14'):
        require(same(transport,{'page_size':None,'disclose_total':True,'overlap':0,'empty_page_at':None}),'S27_TRANSPORT','unpaged case changes its source transport')
    else:
        require(transport['page_size'] in (1,2),'S27_TRANSPORT','reviewed paging size changed')
    require(same(plan['faults'], expected_faults), 'S27_FAULTS', 'transport failures differ from the reviewed case')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and isinstance(plan['records'], list)
            and isinstance(plan['tool_events'], list) and isinstance(plan['acquisition_labels'], list),
            'S27_SCHEMA', 'execution lists have invalid types')
    records, events, identities = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'}
                and type(record['available_at']) is int and 0 <= record['available_at'] < len(plan['turns'])
                and record['origin'] in ('supplied', 'tool'), 'S27_RECORD', 'evidence record has an invalid shape or availability')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S27_RECORD', 'evidence identity differs or is duplicated')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in identities or same(identities[identity], observation),
                    'S27_EVIDENCE_ID', 'one evidence ID identifies conflicting observations')
            identities[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S27_FUTURE_EVIDENCE', 'supplied evidence is not initially visible')
            _verify_observation(observation, context, plan['case_id'], transport, supplied=True)
    require(len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']),
            'S27_TIMELINE', 'calls or original acquisition labels do not cover the execution')
    for position, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'}
                and type(event['turn_index']) is int and event['turn_index'] == position
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'},
                'S27_EVENT', 'tool event or original call shape differs')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == position + 1
                and same(record['observation'], {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}),
                'S27_FUTURE_EVIDENCE', 'tool observation is detached or visible before acquisition')
        require(event['call']['name']=='get_neighbors' and event['call']['name'] in bundle['families']['S2.7']['tool_names'], 'S27_TOOL_CONTRACT','unapproved acquisition')
        label=plan['acquisition_labels'][position]
        schedule=expected_faults.get('get_neighbors',[])
        if position<len(schedule) and schedule[position] is not False:
            require(label is None and same(event['response'],failure_response(schedule[position])),'S27_FAILURE','failure or retry allowance differs')
            _native_response(event['call'],'ev_validation_failure',context,transport)
        else:
            require(isinstance(label,str) and evidence_ids(event['response'])==[label],'S27_ACQUISITION_ID','original acquisition evidence differs')
            _verify_observation(record['observation'],context,plan['case_id'],transport,supplied=False)
        events[position] = event
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'S27_EVENT', 'unacquired tool evidence appears in the plan')
    failures, final_proof, final_decision = 0, None, None
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities',
                   'evidence_inventory', 'policy_entrypoint', 'missing_work', 'result', 'provenance',
                   'derivations', 'empty_set_proof', 'union_containment_proof', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and type(turn['index']) is int and turn['index'] == index,
                'S27_TURN', 'turn order or factual field set differs')
        visible = [record for record in plan['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [record['record_id'] for record in visible],
                'S27_FUTURE_EVIDENCE', 'turn omits visible observations or cites future observations')
        observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        proof = inspect_prefix(task, plan['public_graph'], observations)
        used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used,
                'S27_USAGE', 'record attribution differs from its visible proof')
        require(turn['policy_entrypoint'] == proof['entrypoint']
                and same(turn['request_interpretation'], _interpretation(task))
                and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version'])),
                'S27_PREFIX', 'request, identity, scope, or visible evidence inventory differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']),
                'S27_RESULT', 'result or provenance is unsupported at this visible prefix')
        for channel in ('registry', 'graph'):
            available = [item for observation in observations for item in observation['provenance'][channel]]
            require(all(any(same(item, source) for source in available) for item in turn['provenance'][channel]),
                    'S27_PROVENANCE', 'result cites an acquisition outside the visible context')
        previous = events.get(index - 1)
        decision = _decision(task, proof, previous, failures)
        require(same(turn['decision'], decision), 'S27_DECISION', 'completion, blocker, or retry reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['kind'] == 'defer' and decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S27_REQUIREMENTS', 'remaining requirement or exact next call differs')
        _arithmetic(task,plan['public_graph'],visible,proof,turn)
        if call is not None:
            require(index in events and same(events[index]['call'], call), 'S27_EXACT_CALL', 'ordered call or arguments differ')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1 and index not in events, 'S27_TERMINAL', 'execution continues after a terminal decision')
        final_proof, final_decision = proof, decision
    expected = _terminal(task, final_proof, final_decision, plan['tool_events'])
    require(same(plan['terminal'], expected), 'S27_TERMINAL', 'approved terminal result wrapper or retained partial evidence differs')
    terminal = plan['terminal']
    require(terminal['status'] == spec['completion']['status']
            and terminal['continuation_decision'] == spec['completion']['decision']
            and set(terminal['result']) == set(spec['result']['root_fields']),
            'S27_CASE_COMPLETION', 'terminal outcome or result variant differs from the approved case')
    supplied=[record['record_id'] for record in plan['records'] if record['origin']=='supplied']
    require(isinstance(plan['supplied_record_ids'],list) and list(dict.fromkeys(plan['supplied_record_ids']))==supplied,'S27_SUPPLIED','supplied sequence omits, invents, or reorders observations')
    return {'valid':True,'independent':True,'source_verified':True,'plan_id':plan['plan_id'],
            'case_id':plan['case_id'],'turn_count':len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    """Validate the exact family plan without repairing facts or prior checks."""
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S27_INVALID_PLAN', str(error)) from error
