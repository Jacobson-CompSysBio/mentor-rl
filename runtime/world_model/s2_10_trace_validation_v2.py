"""Independent checks for source-backed S2.10 family rollout plans.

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


VERSION = 'mentor-rl-s2-10-trace-rollout-plan-v2'
LITERAL_FIELDS = {'multiplex_id','layer_id','gene_ids','connectivity_kind'}
_WORKFLOW_TARGET = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    key='_s2_10_validation_sources'
    if key not in context:
        context[key]={'replay':SourceReplay(ValidationSource(context['view'],context['registry'])),'subgraphs':{},
                      'neighbors':NeighborRuntime(context['view'],index=context['index'].native_index)}
    source=context[key]
    require(source['replay'].source.view is context['view'] and source['replay'].source.registry is context['registry'],'S210_SOURCE','source cache belongs to another immutable view')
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
    require(call['name'] in ('get_nodes_by_layer','check_multiplex_membership','get_edge','lookup_human_gene_symbol'),'S210_TOOL','unapproved observation operation')
    return sources['replay'].invoke(call,identity)

def _verify_observation(observation, context, case_id, transport, *, supplied):
    require(set(observation) == {'operation', 'arguments', 'status', 'result', 'provenance'},
            'S210_OBSERVATION', 'successful observation has unexpected fields')
    if observation['operation']=='lookup_human_gene_symbol':
        if supplied:
            require(case_id=='S2.10.4','S210_REGISTRY','registry context is outside the approved symbol case')
            validate_identity_observations([observation],context['registry'])
        else:
            require(case_id=='S2.10.31' and observation['status']=='not_found','S210_REGISTRY','unsupported acquired identity outcome')
            ids=evidence_ids(observation)
            require(len(ids)==1,'S210_REGISTRY','identity lookup lacks one original attribution')
            expected={'operation':observation['operation'],'arguments':observation['arguments'],
                      **_sources(context)['replay'].invoke({'name':observation['operation'],'arguments':observation['arguments']},ids[0])}
            require(same(observation,expected),'S210_REGISTRY','negative registry identity differs from the pinned complete registry')
        return
    provenance = observation['provenance']
    require(set(provenance) == {'graph', 'registry'} and not provenance['registry'] and len(provenance['graph']) == 1,
            'S210_PROVENANCE', 'a native graph observation requires its atomic graph attribution')
    graph = provenance['graph'][0]
    require(isinstance(graph.get('evidence_id'), str) and bool(graph['evidence_id'])
            and graph['evidence_id'].strip() == graph['evidence_id'], 'S210_EVIDENCE_ID', 'native acquisition ID is invalid')
    actual = deepcopy(observation)
    if graph['graph_version'] != context['view'].graph_version:
        require(supplied and case_id == 'S2.10.32' and graph['graph_version'] == '0' * 64
                and observation['operation'] == 'induce_subgraph',
                'S210_STALE', 'unregistered stale context is not an approved invalidation sentinel')
        # The frozen reviewed case deliberately invalidates a current native
        # payload's version. Check that payload under its real source while
        # retaining the invalidated original as inapplicable visible evidence.
        actual['provenance']['graph'][0]['graph_version'] = context['view'].graph_version
    call = {'name': observation['operation'], 'arguments': observation['arguments']}
    expected = {'operation': call['name'], 'arguments': call['arguments'],
                **_native_response(call, graph['evidence_id'], context, transport)}
    require(same(actual, expected), 'S210_SOURCE_RESPONSE', 'observation differs from complete native source replay')


def _literal_request(task):
    request=deepcopy(task['request']);request['genes']=request.pop('gene_ids');request['require_all_in_layer']=task['options']['require_all_in_layer']
    return request

def _terminal(task, proof, decision, events):
    """Construct approved public result variants independently of the producer."""
    used = deepcopy(proof['used_observations'])
    if decision['status'] == 'error':
        require(bool(events), 'S210_ERROR', 'terminal acquisition error lacks its attempted call')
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



def _inspect(task,public,observations):
    return inspect_prefix(task,public,observations)


def _as_observation(call,response):
    if call['name']=='lookup_human_gene_symbol' and 'result' not in response:
        return {'operation':call['name'],'arguments':deepcopy(call['arguments']),'status':response['status'],
                'provenance':deepcopy(response['provenance']),
                'result':{key:deepcopy(value) for key,value in response.items() if key not in ('status','provenance')}}
    return {'operation':call['name'],'arguments':deepcopy(call['arguments']),**deepcopy(response)}


def _request_interpretation(task):
    result=_interpretation(task)
    result['query_kind']['question_kind']=task['question_kind']
    return result


def _arithmetic(task,public,visible,proof,turn):
    result=proof['result'];packet=turn['projection_proof']
    needs=result is not None and len(result['components'])==1 and bool(result['not_in_layer_gene_ids'] or result['missing_gene_ids'])
    require((packet is not None)==needs,'S210_PROJECTION','projected-domain packet is missing or applies outside excluded-input case')
    if not needs:
        validate_values(task,public,visible,turn)
        return
    require(isinstance(packet,dict) and set(packet)=={'task','result','provenance','used_record_ids','evidence_inventory','derivations','basis'}
            and turn['derivations']==[],'S210_PROJECTION','invalid projected-domain arithmetic packet')
    basis={'rule':'single_component_requires_one_projected_group_and_no_excluded_requested_inputs',
           'original_requested_gene_ids':result['coverage']['requested_gene_ids'],'projected_members':result['layer_gene_ids'],
           'excluded_layer_absent':result['not_in_layer_gene_ids'],'excluded_globally_missing':result['missing_gene_ids']}
    require(same(packet['basis'],basis),'S210_PROJECTION','projection changes original domain or membership exclusions')
    categories=[result[field] for field in ('layer_gene_ids','not_in_layer_gene_ids','missing_gene_ids')]
    require(all(len(values)==len(set(values)) for values in categories)
            and sum(map(len,categories))==len(set().union(*(set(values) for values in categories)))
            and set().union(*(set(values) for values in categories))==set(result['coverage']['requested_gene_ids'])
            and not result['coverage']['unchecked_gene_ids'],'S210_PROJECTION','original input membership partition is incomplete or overlapping')
    canonical=deepcopy(task);canonical['request']['gene_ids']=deepcopy(result['layer_gene_ids'])
    require(same(packet['task'],canonical),'S210_PROJECTION','projected proof changes fields outside its declared selected domain')
    observations=[record['observation'] for record in visible if record['observation']['status']!='error']
    measured=inspect_prefix(canonical,public,observations)
    require(measured['next_call'] is None and measured['issue_code'] is None and measured['status']=='resolved'
            and same(packet['result'],measured['result']) and same(packet['provenance'],measured['provenance']),
            'S210_PROJECTION','projected partition is unsupported by visible evidence')
    used=list(dict.fromkeys(digest(o) for o in measured['used_observations']))
    require(packet['used_record_ids']==used and same(packet['evidence_inventory'],_inventory(visible,used,public['graph_version'])),
            'S210_PROJECTION','projected partition evidence is detached from the actual prefix')
    for field in ('multiplex_id','layer_id','directed','connectivity_kind','layer_gene_ids','layer_gene_count','components','component_count','collection'):
        require(same(result[field],packet['result'][field]),'S210_PROJECTION','projection changes the requested partition or counts: '+field)
    require(not packet['result']['not_in_layer_gene_ids'] and not packet['result']['missing_gene_ids']
            and packet['result']['single_component'] is True and result['single_component'] is False,
            'S210_PROJECTION','all-input Boolean ignores exclusions or alters projected connectedness')
    validate_values(canonical,public,visible,packet)


def _validate(plan, context, bundle):
    require(isinstance(plan, dict) and plan.get('schema_version') == VERSION,
            'S210_SCHEMA', 'not a versioned S2.10 rollout plan')
    required = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
                'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'transport', 'supplied_record_ids', 'plan_id'}
    require(set(plan) == required, 'S210_SCHEMA', 'rollout plan fields differ from its explicit contract')
    require(plan['plan_id'] == digest({key: value for key, value in plan.items() if key != 'plan_id'}),
            'S210_HASH', 'rollout plan identity differs from its contents')
    require(bundle['bundle_id'] == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({key: value for key, value in bundle.items() if key != 'bundle_id'}),
            'S210_CASE_BUNDLE', 'case metadata is not the pinned approved bundle')
    spec = get_case_spec(bundle, plan['case_id'])
    task = plan['task']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields','question_kind'}
            and spec['family'] == 'S2.10' and spec['disposition'] == 'editable'
            and task['case_id'] == plan['case_id'] and task['family'] == 'S2.10'
            and task['split'] == 'train' and set(task['options']) == {'require_all_in_layer','membership_first'} and all(type(task['options'][field]) is bool for field in task['options'])
            and task['question_kind'] in ('partition','single_component') and set(task['request']) == LITERAL_FIELDS
            and task['answer_fields'] == spec['result']['root_fields']
            and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']),
            'S210_CASE_BINDING', 'task, editability, literal request, or case specification binding differs')
    require(task['framing'] in spec['completion']['framing']
            and task['workflow_target'] == (_WORKFLOW_TARGET if task['framing'] == 'step' else None),
            'S210_WORKFLOW', 'workflow binding invents a later operation beyond the literal continuation cue')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt)
            and same(plan['public_graph'], sources['replay'].public),
            'S210_SOURCE_BINDING', 'full native graph or registry receipt differs')
    schedules={'S2.10.26':{'induce_subgraph':[None]},'S2.10.27':{'induce_subgraph':[1,False]},'S2.10.28':{'get_nodes_by_layer':[1,0]}}
    expected_faults=schedules.get(plan['case_id'],{})
    transport=plan['transport']
    require(isinstance(transport,dict) and set(transport)=={'page_size','disclose_total','overlap','empty_page_at'}
            and type(transport['disclose_total']) is bool and type(transport['overlap']) is int and transport['overlap']>=0
            and (transport['page_size'] is None or type(transport['page_size']) is int and transport['page_size']>transport['overlap'])
            and transport['empty_page_at'] in (None,1),'S210_TRANSPORT','invalid frozen transport shape')
    if plan['case_id'] not in ('S2.10.25','S2.10.26'):
        require(same(transport,{'page_size':None,'disclose_total':True,'overlap':0,'empty_page_at':None}),'S210_TRANSPORT','unpaged case changes transport')
    require(same(plan['faults'], expected_faults), 'S210_FAULTS', 'transport failures differ from the reviewed case')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and isinstance(plan['records'], list)
            and isinstance(plan['tool_events'], list) and isinstance(plan['acquisition_labels'], list),
            'S210_SCHEMA', 'execution lists have invalid types')
    records, events, identities = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'}
                and type(record['available_at']) is int and 0 <= record['available_at'] < len(plan['turns'])
                and record['origin'] in ('supplied', 'tool'), 'S210_RECORD', 'evidence record has an invalid shape or availability')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S210_RECORD', 'evidence identity differs or is duplicated')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in identities or same(identities[identity], observation),
                    'S210_EVIDENCE_ID', 'one evidence ID identifies conflicting observations')
            identities[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S210_FUTURE_EVIDENCE', 'supplied evidence is not initially visible')
            _verify_observation(observation, context, plan['case_id'], transport, supplied=True)
    require(len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']),
            'S210_TIMELINE', 'calls or original acquisition labels do not cover the execution')
    for position, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'}
                and type(event['turn_index']) is int and event['turn_index'] == position
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'},
                'S210_EVENT', 'tool event or original call shape differs')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == position + 1
                and same(record['observation'],_as_observation(event['call'],event['response'])),
                'S210_FUTURE_EVIDENCE', 'tool observation is detached or visible before acquisition')
        require(event['call']['name'] in ('induce_subgraph','get_nodes_by_layer','lookup_human_gene_symbol') and event['call']['name'] in bundle['families']['S2.10']['tool_names'], 'S210_TOOL_CONTRACT','unapproved acquisition')
        label=plan['acquisition_labels'][position]
        schedule=expected_faults.get(event['call']['name'],[])
        if position<len(schedule) and schedule[position] is not False:
            require(label is None and same(event['response'],failure_response(schedule[position])),'S210_FAILURE','failure or retry allowance differs')
            _native_response(event['call'],'ev_validation_failure',context,transport)
        else:
            require(isinstance(label,str) and evidence_ids(event['response'])==[label],'S210_ACQUISITION_ID','original acquisition evidence differs')
            _verify_observation(record['observation'],context,plan['case_id'],transport,supplied=False)
        events[position] = event
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'S210_EVENT', 'unacquired tool evidence appears in the plan')
    failures, final_proof, final_decision = 0, None, None
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities',
                   'evidence_inventory', 'policy_entrypoint', 'missing_work', 'result', 'provenance',
                   'derivations', 'projection_proof', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and type(turn['index']) is int and turn['index'] == index,
                'S210_TURN', 'turn order or factual field set differs')
        visible = [record for record in plan['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [record['record_id'] for record in visible],
                'S210_FUTURE_EVIDENCE', 'turn omits visible observations or cites future observations')
        observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        proof = _inspect(task,plan['public_graph'],observations)
        used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used,
                'S210_USAGE', 'record attribution differs from its visible proof')
        require(turn['policy_entrypoint'] == proof['entrypoint']
                and same(turn['request_interpretation'], _request_interpretation(task))
                and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version'])),
                'S210_PREFIX', 'request, identity, scope, or visible evidence inventory differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']),
                'S210_RESULT', 'result or provenance is unsupported at this visible prefix')
        for channel in ('registry', 'graph'):
            available = [item for observation in observations for item in observation['provenance'][channel]]
            require(all(any(same(item, source) for source in available) for item in turn['provenance'][channel]),
                    'S210_PROVENANCE', 'result cites an acquisition outside the visible context')
        previous = events.get(index - 1)
        decision = _decision(task, proof, previous, failures)
        require(same(turn['decision'], decision), 'S210_DECISION', 'completion, blocker, or retry reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['kind'] == 'defer' and decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S210_REQUIREMENTS', 'remaining requirement or exact next call differs')
        _arithmetic(task,plan['public_graph'],visible,proof,turn)
        if call is not None:
            require(index in events and same(events[index]['call'], call), 'S210_EXACT_CALL', 'ordered call or arguments differ')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1 and index not in events, 'S210_TERMINAL', 'execution continues after a terminal decision')
        final_proof, final_decision = proof, decision
    expected = _terminal(task, final_proof, final_decision, plan['tool_events'])
    require(same(plan['terminal'], expected), 'S210_TERMINAL', 'approved terminal result wrapper or retained partial evidence differs')
    terminal = plan['terminal']
    require(terminal['status'] == spec['completion']['status']
            and terminal['continuation_decision'] == spec['completion']['decision']
            and set(terminal['result']) == set(spec['result']['root_fields']),
            'S210_CASE_COMPLETION', 'terminal outcome or result variant differs from the approved case')
    supplied=[record['record_id'] for record in plan['records'] if record['origin']=='supplied']
    require(isinstance(plan['supplied_record_ids'],list) and list(dict.fromkeys(plan['supplied_record_ids']))==supplied,'S210_SUPPLIED','supplied sequence omits, invents, or reorders observations')
    return {'valid':True,'independent':True,'source_verified':True,'plan_id':plan['plan_id'],
            'case_id':plan['case_id'],'turn_count':len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    """Validate the exact family plan without repairing facts or prior checks."""
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S210_INVALID_PLAN', str(error)) from error
