"""Independent checks for source-backed S2.5 family rollout plans.

The family checker adds the approved blocked/error envelopes and compact
registry/stale-context conventions to the frozen shared trace checks. It never
imports the rollout compiler or its rendering helpers. Full immutable source
views and native indices are reused; no neighborhood projection is certified as
a complete graph and no stale sentinel is interpreted as a historical source.
"""

from copy import deepcopy

from .s2_case_specs_v2 import get_case_spec
from .s2_2_identity import validate_identity_observations
from .s2_gene_layers import GeneLayersRuntime
from .s2_trace_validation_common_v2 import (
    TraceValidationError, require, same, digest, evidence_ids, failure_response,
)
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_trace_validation_v2 import (
    _interpretation, _identities, _inventory, _decision, _pinned_bundle_id,
)


VERSION = 'mentor-rl-s2-5-trace-rollout-plan-v2'
LITERAL_FIELDS = {'multiplex_id','gene_id','layer_scope','mode','top_k','cursor'}
_WORKFLOW_TARGET = 'user-requested continuation (later operation unspecified)'


def _sources(context):
    key='_s2_5_validation_sources'
    if key not in context:
        context[key]={'replay':SourceReplay(ValidationSource(context['view'],context['registry'])),'runtimes':{}}
    source=context[key]
    require(source['replay'].source.view is context['view'] and source['replay'].source.registry is context['registry'],'S25_SOURCE','source cache belongs to another immutable view')
    return source

def _native_response(call,identity,context,transport):
    require(call['name']=='get_gene_layers','S25_TOOL','unapproved source observation operation')
    sources=_sources(context);key=digest(transport)
    if key not in sources['runtimes']:sources['runtimes'][key]=GeneLayersRuntime(context['view'],**transport)
    return sources['runtimes'][key].get_gene_layers(**deepcopy(call['arguments']),evidence_id=identity)

def _verify_observation(observation,context,case_id,transport,*,supplied):
    require(set(observation)=={'operation','arguments','status','result','provenance'} and observation['status']=='resolved','S25_OBSERVATION','unexpected source observation shape')
    actual=deepcopy(observation);graph=actual['provenance']['graph']
    require(set(actual['provenance'])=={'registry','graph'} and actual['provenance']['registry']==[] and len(graph)==1,'S25_PROVENANCE','one atomic graph attribution required')
    identity=graph[0]['evidence_id']
    require(isinstance(identity,str) and bool(identity.strip()),'S25_EVIDENCE_ID','invalid acquisition ID')
    if graph[0]['graph_version']!=context['view'].graph_version:
        require(supplied and case_id=='S2.5.23' and graph[0]['graph_version']=='0'*64,'S25_STALE','unapproved stale source version')
        graph[0]['graph_version']=context['view'].graph_version
    call={'name':actual['operation'],'arguments':actual['arguments']}
    expected={'operation':call['name'],'arguments':call['arguments'],**_native_response(call,identity,context,transport)}
    require(same(actual,expected),'S25_SOURCE_RESPONSE','observation differs from complete pinned native source')

def _literal_request(task):
    request=deepcopy(task['request']);request['gene']=request.pop('gene_id');return request

def _terminal(task,proof,decision,events):
    if decision['status']=='error':
        last=events[-1]
        result={'failed_tool':last['call']['name'],'error_code':last['response']['error_code'],
                'arguments':deepcopy(last['call']['arguments']),'partial_results':deepcopy(proof['used_observations']),
                'coverage':deepcopy(proof['coverage'])}
    else:
        require(proof['issue_code'] is None,'S25_TERMINAL','unapproved prerequisite diagnostic')
        result=deepcopy(proof['result'])
    return {'status':decision['status'],'provenance':deepcopy(proof['provenance']),'result':result,
            'continuation_decision':decision['kind'],'blocked_reason_required':decision['kind']=='defer'}

def _inspect(task,public,observations):
    return inspect_prefix(task,public,observations)

def _validate(plan, context, bundle):
    require(isinstance(plan, dict) and plan.get('schema_version') == VERSION,
            'S25_SCHEMA', 'not a versioned S2.5 rollout plan')
    required = {'schema_version', 'case_id', 'case_spec_bundle_id', 'baseline_case_sha256', 'task', 'public_graph',
                'execution_source', 'records', 'turns', 'tool_events', 'terminal', 'acquisition_labels', 'faults', 'transport', 'supplied_record_ids', 'plan_id'}
    require(set(plan) == required, 'S25_SCHEMA', 'rollout plan fields differ from its explicit contract')
    require(plan['plan_id'] == digest({key: value for key, value in plan.items() if key != 'plan_id'}),
            'S25_HASH', 'rollout plan identity differs from its contents')
    require(bundle['bundle_id'] == _pinned_bundle_id()
            and bundle['bundle_id'] == digest({key: value for key, value in bundle.items() if key != 'bundle_id'}),
            'S25_CASE_BUNDLE', 'case metadata is not the pinned approved bundle')
    spec = get_case_spec(bundle, plan['case_id'])
    task = plan['task']
    require(set(task) == {'case_id', 'request', 'options', 'framing', 'workflow_target', 'split', 'family', 'answer_fields'}
            and spec['family'] == 'S2.5' and spec['disposition'] == 'editable'
            and task['case_id'] == plan['case_id'] and task['family'] == 'S2.5'
            and task['split'] == 'train' and task['options']=={}
            and set(task['request']) == LITERAL_FIELDS
            and task['answer_fields'] == spec['result']['root_fields']
            and plan['case_spec_bundle_id'] == bundle['bundle_id']
            and plan['baseline_case_sha256'] == digest(spec['baseline']),
            'S25_CASE_BINDING', 'task, editability, literal request, or case specification binding differs')
    require(task['framing'] in spec['completion']['framing']
            and task['workflow_target'] == (_WORKFLOW_TARGET if task['framing'] == 'step' else None),
            'S25_WORKFLOW', 'workflow binding invents a later operation beyond the literal continuation cue')
    sources = _sources(context)
    require(same(plan['execution_source'], sources['replay'].receipt)
            and same(plan['public_graph'], sources['replay'].public),
            'S25_SOURCE_BINDING', 'full native graph or registry receipt differs')
    schedules={'S2.5.15':[1,False],'S2.5.16':[1,0]}
    expected_faults={'get_gene_layers':schedules[plan['case_id']]} if plan['case_id'] in schedules else {}
    transport=plan['transport']
    expected_transport={'page_size':1 if plan['case_id']=='S2.5.17' else None,
                        'disclose_total':plan['case_id']!='S2.5.17','overlap':0,'empty_page_at':None}
    require(same(transport,expected_transport),'S25_TRANSPORT','approved membership transport differs')
    require(same(plan['faults'], expected_faults), 'S25_FAULTS', 'transport failures differ from the reviewed case')
    require(isinstance(plan['turns'], list) and bool(plan['turns']) and isinstance(plan['records'], list)
            and isinstance(plan['tool_events'], list) and isinstance(plan['acquisition_labels'], list),
            'S25_SCHEMA', 'execution lists have invalid types')
    records, events, identities = {}, {}, {}
    for record in plan['records']:
        require(set(record) == {'record_id', 'available_at', 'origin', 'observation'}
                and type(record['available_at']) is int and 0 <= record['available_at'] < len(plan['turns'])
                and record['origin'] in ('supplied', 'tool'), 'S25_RECORD', 'evidence record has an invalid shape or availability')
        key, observation = record['record_id'], record['observation']
        require(key not in records and key == digest(observation), 'S25_RECORD', 'evidence identity differs or is duplicated')
        records[key] = record
        for identity in evidence_ids(observation):
            require(identity not in identities or same(identities[identity], observation),
                    'S25_EVIDENCE_ID', 'one evidence ID identifies conflicting observations')
            identities[identity] = observation
        if record['origin'] == 'supplied':
            require(record['available_at'] == 0, 'S25_FUTURE_EVIDENCE', 'supplied evidence is not initially visible')
            _verify_observation(observation, context, plan['case_id'], transport, supplied=True)
    require(len(plan['tool_events']) == len(plan['turns']) - 1
            and len(plan['acquisition_labels']) == len(plan['tool_events']),
            'S25_TIMELINE', 'calls or original acquisition labels do not cover the execution')
    for position, event in enumerate(plan['tool_events']):
        require(set(event) == {'turn_index', 'call', 'response', 'record_id'}
                and type(event['turn_index']) is int and event['turn_index'] == position
                and event['record_id'] in records and set(event['call']) == {'name', 'arguments'},
                'S25_EVENT', 'tool event or original call shape differs')
        record = records[event['record_id']]
        require(record['origin'] == 'tool' and record['available_at'] == position + 1
                and same(record['observation'], {'operation': event['call']['name'], 'arguments': event['call']['arguments'], **event['response']}),
                'S25_FUTURE_EVIDENCE', 'tool observation is detached or visible before acquisition')
        require(event['call']['name']=='get_gene_layers' and event['call']['name'] in bundle['families']['S2.5']['tool_names'], 'S25_TOOL_CONTRACT','unapproved acquisition')
        label=plan['acquisition_labels'][position]
        schedule=expected_faults.get('get_gene_layers',[])
        if position<len(schedule) and schedule[position] is not False:
            require(label is None and same(event['response'],failure_response(schedule[position])),'S25_FAILURE','failure or retry allowance differs')
            _native_response(event['call'],'ev_validation_failure',context,transport)
        else:
            require((isinstance(label,str) and evidence_ids(event['response'])==[label]),'S25_ACQUISITION_ID','original acquisition evidence differs')
            _verify_observation(record['observation'],context,plan['case_id'],transport,supplied=False)
        events[position] = event
    for record in records.values():
        if record['origin'] == 'tool':
            event = events.get(record['available_at'] - 1)
            require(event is not None and event['record_id'] == record['record_id'], 'S25_EVENT', 'unacquired tool evidence appears in the plan')
    failures, final_proof, final_decision = 0, None, None
    turn_fields = {'index', 'request_interpretation', 'visible_record_ids', 'used_record_ids', 'identities',
                   'evidence_inventory', 'policy_entrypoint', 'missing_work', 'result', 'provenance',
                   'derivations', 'decision'}
    for index, turn in enumerate(plan['turns']):
        require(set(turn) == turn_fields and type(turn['index']) is int and turn['index'] == index,
                'S25_TURN', 'turn order or factual field set differs')
        visible = [record for record in plan['records'] if record['available_at'] <= index]
        require(turn['visible_record_ids'] == [record['record_id'] for record in visible],
                'S25_FUTURE_EVIDENCE', 'turn omits visible observations or cites future observations')
        observations = [record['observation'] for record in visible if record['observation']['status'] != 'error']
        proof = _inspect(task,plan['public_graph'],observations)
        used = list(dict.fromkeys(digest(observation) for observation in proof['used_observations']))
        require(set(used) <= set(turn['visible_record_ids']) and turn['used_record_ids'] == used,
                'S25_USAGE', 'record attribution differs from its visible proof')
        require(turn['policy_entrypoint'] == proof['entrypoint']
                and same(turn['request_interpretation'], _interpretation(task))
                and same(turn['identities'], _identities(task, observations))
                and same(turn['evidence_inventory'], _inventory(visible, used, plan['public_graph']['graph_version'])),
                'S25_PREFIX', 'request, identity, scope, or visible evidence inventory differs')
        require(same(turn['result'], proof['result']) and same(turn['provenance'], proof['provenance']),
                'S25_RESULT', 'result or provenance is unsupported at this visible prefix')
        for channel in ('registry', 'graph'):
            available = [item for observation in observations for item in observation['provenance'][channel]]
            require(all(any(same(item, source) for source in available) for item in turn['provenance'][channel]),
                    'S25_PROVENANCE', 'result cites an acquisition outside the visible context')
        previous = events.get(index - 1)
        decision = _decision(task, proof, previous, failures)
        require(same(turn['decision'], decision), 'S25_DECISION', 'completion, blocker, or retry reason differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        missing = {'next_call': call, 'coverage': proof['coverage'],
                   'issue_code': decision['reason_code'] if decision['kind'] == 'defer' and decision['status'] == 'error' else proof['issue_code']}
        require(same(turn['missing_work'], missing), 'S25_REQUIREMENTS', 'remaining requirement or exact next call differs')
        validate_values(task,plan['public_graph'],visible,turn)
        if call is not None:
            require(index in events and same(events[index]['call'], call), 'S25_EXACT_CALL', 'ordered call or arguments differ')
            failures = failures + 1 if events[index]['response']['status'] == 'error' else 0
        else:
            require(index == len(plan['turns']) - 1 and index not in events, 'S25_TERMINAL', 'execution continues after a terminal decision')
        final_proof, final_decision = proof, decision
    expected = _terminal(task, final_proof, final_decision, plan['tool_events'])
    require(same(plan['terminal'], expected), 'S25_TERMINAL', 'approved terminal result wrapper or retained partial evidence differs')
    terminal = plan['terminal']
    require(terminal['status'] == spec['completion']['status']
            and terminal['continuation_decision'] == spec['completion']['decision']
            and set(terminal['result']) == set(spec['result']['root_fields']),
            'S25_CASE_COMPLETION', 'terminal outcome or result variant differs from the approved case')
    supplied=[record['record_id'] for record in plan['records'] if record['origin']=='supplied']
    require(isinstance(plan['supplied_record_ids'],list) and list(dict.fromkeys(plan['supplied_record_ids']))==supplied,'S25_SUPPLIED','supplied sequence omits, invents, or reorders observations')
    return {'valid':True,'independent':True,'source_verified':True,'plan_id':plan['plan_id'],
            'case_id':plan['case_id'],'turn_count':len(plan['turns'])}


def validate_rollout_plan(plan, context, bundle):
    """Validate the exact family plan without repairing facts or prior checks."""
    try:
        return _validate(plan, context, bundle)
    except TraceValidationError:
        raise
    except (ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError) as error:
        raise TraceValidationError('S25_INVALID_PLAN', str(error)) from error
