"""Compact factual S2.12 reasoning bound to independently checked prefixes."""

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
        raise ValueError('S212_RENDER: future or missing evidence')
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
               'framing': task['framing'], 'native_scope_resolver_required': plan['native_scope_resolver_required']}
    counts = [{'operation': 'count_explicit_members', 'members': deepcopy(node['inputs'][0]['value']),
               'count': node['output'], 'result_field': node['output_path']}
              for node in turn['derivations'] if node['operation'] == 'list_length']
    proof = {'derivations': counts, 'supported_result': deepcopy(turn['result'])}
    # List actual members before derived counts and claim cards. A bounded
    # omission supplies no negative classification or biological truth.
    if turn['result'] is not None:
        proof['rule'] = 'Match the singleton, layer, graph version, and complete or bounded coverage. Membership categories do not establish biological expression.'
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
        raise ValueError('S212_RENDER: turn coverage differs')
    decoder = json.JSONDecoder()
    for index, actual in enumerate(slots):
        expected = _payloads(plan, index)
        if not isinstance(actual, dict) or set(actual) != set(SLOTS):
            raise ValueError('S212_RENDER: six factual slots required')
        for slot in SLOTS:
            clause = actual[slot]
            if not isinstance(clause, str) or not clause.startswith(PREFIXES[slot]):
                raise ValueError('S212_RENDER: factual prefix differs')
            value, end = decoder.raw_decode(clause[len(PREFIXES[slot]):])
            if clause[len(PREFIXES[slot]) + end:] != '.' or encoded(value) != encoded(expected[slot]):
                raise ValueError('S212_RENDER: changed fact or unvalidated prose')
