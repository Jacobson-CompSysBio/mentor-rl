"""Fact-bound six-slot rendering of checked S2.7 visible-prefix proofs."""
from copy import deepcopy
import json
from .s2_case_specs_v2 import encoded

SLOTS=('request','identities','evidence_inventory','missing_work','derivation','decision')
PREFIXES=dict(zip(SLOTS,('Request: ','Identity bindings: ','Evidence [IDs,scope,state,current_graph,used,facts]: ','Remaining work: ','Derivation: ','Decision: ')))


def _require(condition,message):
    if not condition: raise ValueError('S2_7_RENDER: '+message)


def _ids(observation):
    return list(dict.fromkeys(item['evidence_id'] for channel in ('registry','graph') for item in observation['provenance'][channel] if 'evidence_id' in item))


def _query(query,task,turn):
    matches=[]
    for index,(raw,binding) in enumerate(zip(task['request']['queries'],turn['identities'])):
        if binding['gene_id']==query['gene_id'] and (raw['direction']==query['direction'] or raw['direction']=='both' and query['direction'] in ('in','out')):
            matches.append(index)
    return {'role':matches[0],'direction':query['direction']} if matches else deepcopy(query)


def _coverage(coverage,task,turn):
    def compact(query):
        value=_query(query,task,turn)
        return [value['role'],value['direction']] if 'role' in value else value
    return {key.replace('_queries','_role_direction'):[compact(query) for query in coverage[key]] for key in ('checked_queries','unchecked_queries')}


def _observed(record,inventory,task,turn):
    observation=record['observation'];result=observation.get('result') or {}
    if observation['operation']=='get_neighbors':
        arguments=observation['arguments'];collection=result.get('collection') or {}
        scope=_query(arguments,task,turn)
        if arguments['layer_id']!=task['request']['layer_id']:scope['layer_id']=arguments['layer_id']
        facts={'returned_count':collection.get('returned_count'),'next_page':collection.get('next_cursor') is not None}
        for key in ('missing_gene_ids','not_in_layer_gene_ids'):
            if result.get(key):facts[key]=deepcopy(result[key])
    else:
        scope={'operation':observation['operation']}
        facts=deepcopy(result)
    if observation['status']=='error':facts={key:observation[key] for key in ('error_code','message') if key in observation}
    return [_ids(observation),scope,inventory['collection_state'],None if inventory['graph_version_relation']=='unattributed' else inventory['graph_version_relation']=='matching',inventory['used_by_policy'],facts]


def _payloads(plan,index):
    task,turn=plan['task'],plan['turns'][index]
    records={record['record_id']:record for record in plan['records'] if record['available_at']<=index}
    _require(turn['visible_record_ids']==list(records),'future or omitted evidence')
    inventory=turn['evidence_inventory']
    _require([item['record_id'] for item in inventory]==list(records),'inventory misses visible records')
    literal=task['request']
    request={'operation':'exact_shared_neighbors','multiplex_layer':[literal['multiplex_id'],literal['layer_id']],
             'roles_gene_direction':[[query['gene_id'],query['direction']] for query in literal['queries']],
             'answer_fields':deepcopy(task['answer_fields'])}
    observed=[_observed(records[item['record_id']],item,task,turn) for item in inventory]
    duplicates=len(plan['supplied_record_ids'])-len(set(plan['supplied_record_ids']))
    if duplicates: observed.append({'identical_supplied_record_repetitions':duplicates})
    steps=[]
    arithmetic=turn.get('empty_set_proof') or turn.get('union_containment_proof') or turn
    if turn.get('empty_set_proof'):
        steps.append({'operation':'empty_set_absorption','basis':deepcopy(arithmetic['basis'])})
    if turn.get('union_containment_proof'):
        steps.append({'operation':'complete_set_contained_in_visible_subset_of_union','basis':deepcopy(arithmetic['basis'])})
    for node in arithmetic['derivations']:
        if node['operation'] in ('set_union','set_intersection'):
            steps.append({'operation':node['operation'],'member_sets':[deepcopy(value['value']) for value in node['inputs']],
                          'members':deepcopy(node['output'])})
    result=turn['result']
    derived={'steps':steps}
    if result is not None:
        derived.update(shared_neighbors=deepcopy(result['shared_neighbors']),
                       counts={'shared_neighbor_count':result['shared_neighbor_count'],
                               'returned_count':result['collection']['returned_count'],
                               'total_count':result['collection']['total_count']},
                       input_memberships=deepcopy(result['input_memberships']),coverage=_coverage(result['coverage'],task,turn))
        if not steps and result['shared_neighbors']==[]:
            derived['empty_set_basis']='An authoritative visible layer-absence proof and both positive global prerequisites settle the intersection.'
    call=turn['missing_work']['next_call']
    acquire=None
    if call is not None:
        arguments=call['arguments']
        acquire={'operation':call['name'],**_query(arguments,task,turn),'mode':arguments['mode'],'cursor':arguments['cursor']}
        if arguments['layer_id']!=literal['layer_id']:acquire['layer_id']=arguments['layer_id']
    missing={'next_call_in_requested_scope':acquire,'issue_code':turn['missing_work']['issue_code']}
    coverage=turn['missing_work']['coverage']
    if coverage is not None: missing.update(_coverage(coverage,task,turn))
    kind=turn['decision']['kind']
    reasons={'call':'Required primitive evidence is missing.','retry':'The visible failure grants one identical retry.',
             'stop':'The complete set answers the standalone request.','continue':'The complete set supplies the requested subsequent step.',
             'defer':turn['decision']['reason_code']}
    decision={'kind':kind,'reason':reasons[kind]}
    if kind=='continue':decision['later_operation']='unspecified'
    identities=[]
    for role,binding in enumerate(turn['identities']):
        value={'role':role,'state':binding['state']}
        if binding['state']!='canonical_literal':value.update(gene_id=binding['gene_id'],registry_evidence_ids=deepcopy(binding['registry_evidence_ids']))
        identities.append(value)
    return dict(zip(SLOTS,(request,identities,observed,missing,derived,decision)))


def render_plan(plan):
    return [{slot:PREFIXES[slot]+json.dumps(value,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'.'
             for slot,value in _payloads(plan,index).items()} for index in range(len(plan['turns']))]


def validate_render_plan(plan,slots):
    _require(isinstance(slots,list) and len(slots)==len(plan['turns']),'turn coverage differs')
    decoder=json.JSONDecoder()
    for index,rendered in enumerate(slots):
        _require(isinstance(rendered,dict) and set(rendered)==set(SLOTS),'six slots required')
        for slot,expected in _payloads(plan,index).items():
            text=rendered[slot]
            _require(isinstance(text,str) and text.startswith(PREFIXES[slot]),'clause prefix differs')
            value,end=decoder.raw_decode(text[len(PREFIXES[slot]):])
            _require(text[len(PREFIXES[slot])+end:]=='.','unchecked prose follows factual clause')
            _require(encoded(value)==encoded(expected),'rendered facts differ: '+slot)
