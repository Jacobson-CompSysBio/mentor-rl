"""Compact factual S2.11 reasoning bound to independently checked prefixes."""

from copy import deepcopy
import json

from .s2_case_specs_v2 import encoded


SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
PREFIXES = dict(zip(SLOTS, ('Request: ', 'Identity bindings: ', 'Visible evidence: ', 'Remaining work: ',
                           'Evidence-based claim assessment: ', 'Decision and reason: ')))


def _payloads(plan, index):
    task, turn = plan['task'], plan['turns'][index]
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    if list(records) != turn['visible_record_ids']:
        raise ValueError('S211_RENDER: future or missing evidence')
    inventory = []
    for item in turn['evidence_inventory']:
        observation = records[item['record_id']]['observation']
        inventory.append({'evidence_ids': deepcopy(item['evidence_ids']), 'operation': observation['operation'],
                          'arguments': deepcopy(observation['arguments']), 'status': observation['status'],
                          'graph_version_relation': item['graph_version_relation'],
                          'used_for_current_proof': item['used_by_policy'],
                          **({'observed': deepcopy(observation['result'])} if observation['status'] != 'error' else
                             {'failure': deepcopy(item['failure'])})})
    request = {'operation': task['options']['question_kind'], 'literal_request': deepcopy(task['request']),
               'proposition': deepcopy(task['options']), 'answer_fields': deepcopy(task['answer_fields']),
               'framing': task['framing'], 'public_layer_inventory_available': plan['public_layer_inventory_available']}
    arithmetic = []
    for node in turn['derivations']:
        if node['operation'] == 'path_hop_count':
            arithmetic.append({'operation': 'count_path_edges', 'path_gene_ids': deepcopy(node['inputs'][0]['value']),
                               'rule': 'number of ordered witness vertices minus one', 'hop_count': node['output'],
                               'result_field': node['output_path']})
        elif node['operation'] == 'list_length':
            arithmetic.append({'operation': 'count_explicit_members', 'members': deepcopy(node['inputs'][0]['value']),
                               'count': node['output'], 'result_field': node['output_path']})
    proof = {'derivations': arithmetic, 'supported_result': deepcopy(turn['result'])}
    # Display native observations and path vertices before derived hop counts.
    if turn['result'] is not None:
        proof['rule'] = 'Match endpoints, native direction, layer and graph version. An arbitrary route proves neither shortest length nor the canonical tied witness; a scoped graph negative supplies no biological or universal absence claim.'
    decision = deepcopy(turn['decision'])
    if decision['kind'] == 'continue':
        decision['continuation_scope'] = 'The user requests continuation; a later scientific operation is unspecified.'
    return dict(zip(SLOTS, (request, deepcopy(turn['identities']), inventory,
                           deepcopy(turn['missing_work']), proof, decision)))


def render_plan(plan):
    return [{slot: PREFIXES[slot] + json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '.'
             for slot, value in _payloads(plan, index).items()} for index in range(len(plan['turns']))]


def validate_render_plan(plan, slots):
    if not isinstance(slots, list) or len(slots) != len(plan['turns']):
        raise ValueError('S211_RENDER: turn coverage differs')
    decoder = json.JSONDecoder()
    for index, actual in enumerate(slots):
        expected = _payloads(plan, index)
        if not isinstance(actual, dict) or set(actual) != set(SLOTS):
            raise ValueError('S211_RENDER: six factual slots required')
        for slot in SLOTS:
            clause = actual[slot]
            if not isinstance(clause, str) or not clause.startswith(PREFIXES[slot]):
                raise ValueError('S211_RENDER: factual prefix differs')
            value, end = decoder.raw_decode(clause[len(PREFIXES[slot]):])
            if clause[len(PREFIXES[slot]) + end:] != '.' or encoded(value) != encoded(expected[slot]):
                raise ValueError('S211_RENDER: changed fact or unvalidated prose')
