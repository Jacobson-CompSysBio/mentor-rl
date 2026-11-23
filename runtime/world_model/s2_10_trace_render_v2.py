"""Fact-bound six-slot rendering of checked S2.10 visible-prefix proofs."""
from copy import deepcopy
import json
from .s2_case_specs_v2 import encoded

SLOTS=('request','identities','evidence_inventory','missing_work','derivation','decision')
PREFIXES=dict(zip(SLOTS,('Request: ','Identity bindings: ','Visible evidence: ','Remaining work: ','Derivation: ','Decision: ')))


def _require(condition,message):
    if not condition: raise ValueError('S2_10_RENDER: '+message)


def _ids(observation):
    return list(dict.fromkeys(item['evidence_id'] for channel in ('registry','graph') for item in observation['provenance'][channel] if 'evidence_id' in item))


def _observed(record,inventory):
    observation=record['observation'];result=observation.get('result') or {}
    # The immutable harness/tool message carries the full source payload.
    # Inventory names every acquisition and its applicability; arithmetic below
    # prints all actual member operands before the corresponding counts.
    value={'evidence_ids':_ids(observation),'operation':observation['operation'],
           'status':observation['status'],'state':inventory['collection_state'],
           'version':inventory['graph_version_relation'],'used':inventory['used_by_policy']}
    if result.get('collection') is not None:
        value['collection']={key:deepcopy(result['collection'].get(key)) for key in ('mode','complete','returned_count','total_count')}
        value['input_cursor_present']=observation['arguments'].get('cursor') is not None
        value['next_cursor_present']=result['collection'].get('next_cursor') is not None
    if observation['operation'].startswith('lookup_human_'):
        value['identity']=deepcopy(result)
    if observation['status']=='error':
        value['failure']={key:observation[key] for key in ('error_code','message') if key in observation}
    return value

def _payloads(plan,index):
    task,turn=plan['task'],plan['turns'][index]
    records={record['record_id']:record for record in plan['records'] if record['available_at']<=index}
    _require(turn['visible_record_ids']==list(records),'future or omitted evidence')
    inventory=turn['evidence_inventory']
    _require([item['record_id'] for item in inventory]==list(records),'inventory misses visible records')
    request={'operation':'connected_components','literal_request':deepcopy(task['request']),
             'options':deepcopy(task['options']),'question_kind':task['question_kind'],'answer_fields':deepcopy(task['answer_fields']),'framing':task['framing']}
    observed=[_observed(records[item['record_id']],item) for item in inventory]
    duplicates=len(plan['supplied_record_ids'])-len(set(plan['supplied_record_ids']))
    if duplicates: observed.append({'identical_supplied_record_repetitions':duplicates,'rule':'retain each distinct acquisition once'})
    steps=[]
    counted={}
    arithmetic=turn.get('projection_proof') or turn
    if turn.get('projection_proof'):steps.append({'operation':'project_then_check_original_domain','basis':deepcopy(arithmetic['basis'])})
    for node in arithmetic['derivations']:
        operation=node['operation']
        if operation in ('reference_policy_execution','neighbor_page_chain','unique_gene_ids'):continue
        if operation=='list_length':
            members=deepcopy(node['inputs'][0]['value']);key=encoded(members)
            if key not in counted:
                counted[key]={'operation':'count_visible_members','members':members,'count':node['output'],'answer_fields':[]}
                steps.append(counted[key])
            _require(counted[key]['count']==node['output'],'same members have inconsistent counts')
            counted[key]['answer_fields'].append(node['output_path'])
        elif operation=='visible_component_edges':
            steps.append({'operation':operation,'selected_members':deepcopy(node['inputs'][1]['value']),
                          'restricted_edge_pairs':deepcopy(node['output'])})
        elif operation=='component_partition':
            steps.append({'operation':operation,'members':deepcopy(node['inputs'][0]['value']),
                          'edge_pairs':deepcopy(node['inputs'][1]['value']),'connectivity_kind':node['parameters']['kind'],
                          'components':deepcopy(node['output'])})
        else:_require(False,'unexpected component arithmetic operation')
    result=turn['result']
    derived={'steps':steps}
    if result is not None:
        derived['projected_members']=deepcopy(result['layer_gene_ids'])
        derived['excluded_layer_absent']=deepcopy(result['not_in_layer_gene_ids'])
        derived['excluded_globally_missing']=deepcopy(result['missing_gene_ids'])
        derived['collection']=deepcopy(result['collection'])
        derived['single_component']=result['single_component']
        derived['single_component_rule']='one projected group and no excluded requested inputs'
    elif turn['decision']['kind']=='defer':
        derived['blocker']=turn['decision']['reason_code']
    decision=deepcopy(turn['decision'])
    if decision['kind']=='continue': decision['continuation_scope']='The user requests a subsequent step without naming its scientific operation.'
    return dict(zip(SLOTS,(request,deepcopy(turn['identities']),observed,deepcopy(turn['missing_work']),derived,decision)))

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
