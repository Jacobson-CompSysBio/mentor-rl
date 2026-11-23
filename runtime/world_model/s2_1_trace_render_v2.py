"""Fact-bound edge reasoning with original reference and native endpoint order."""

from copy import deepcopy
import json

from .s2_case_specs_v2 import encoded

SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
PREFIXES = dict(zip(SLOTS, ('Requested edge operation: ', 'Visible identity bindings: ', 'Evidence available before acquisition: ',
                           'Remaining requirement: ', 'Source-supported edge reasoning: ', 'Decision and reason: ')))


def _require(condition, message):
    if not condition:
        raise ValueError('S2_1_RENDER: ' + message)


def _facts(plan, index):
    task, turn = plan['task'], plan['turns'][index]
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    _require(turn['visible_record_ids'] == list(records), 'future evidence or omitted visible evidence')
    request = {'operation': task['options']['query_kind'], 'literal_scope_and_reference_order': deepcopy(task['request']),
               'answer_fields': deepcopy(task['answer_fields']), 'framing': task['framing']}
    if task['options']['query_kind'] == 'conflict':
        request['required_representation'] = 'source_to_target'
    inventory = []
    for item in turn['evidence_inventory']:
        observation = records[item['record_id']]['observation']
        result = observation.get('result') or {}
        if observation['operation'] == 'get_neighbors':
            facts = {'member_weight_pairs': [[row['gene_id'], row['weight']] for row in result['neighbors']],
                     **{k: deepcopy(result[k]) for k in ('collection', 'missing_gene_ids', 'not_in_layer_gene_ids')}}
        else:
            facts = deepcopy(result)
        arguments = {k: deepcopy(v) for k, v in observation['arguments'].items()
                     if v is not None and not (k in ('multiplex_id', 'layer_id') and task['request'].get(k) == v)}
        inventory.append({'evidence_ids': item['evidence_ids'], 'operation': observation['operation'], 'acquisition': arguments,
                          'state': item['collection_state'], 'status': observation['status'], 'version': item['graph_version_relation'],
                          'used_by_current_proof': item['used_by_policy'], 'facts': facts,
                          **({'failure': item['failure']} if item['failure'] else {})})
    result = turn['result']
    proof = {'supporting_evidence_ids': [identity for item in turn['evidence_inventory'] if item['used_by_policy'] for identity in item['evidence_ids']]}
    if result is not None:
        proof['computed_result'] = deepcopy(result)
        if 'edge_results' in result:
            proof['order_convention'] = {'reference_order': result['gene_ids'],
                                        'native_edge_orders': [row['gene_ids'] for row in result['edge_results']],
                                        'rule': 'Preserve user reference order and coverage; undirected native edge endpoints use ascending canonical IDs.'}
        else:
            proof['order_convention'] = {'native_edge_order': result['gene_ids'],
                                        'rule': 'Undirected native endpoints use canonical order; directed endpoints retain source-target order.'}
    if turn['missing_work']['next_call'] is not None:
        proof['remaining_acquisition_is_required'] = True
    decision = deepcopy(turn['decision'])
    if decision['kind'] == 'continue':
        decision['continuation_scope'] = 'The user requests later work without specifying its scientific operation.'
    return dict(zip(SLOTS, (request, deepcopy(turn['identities']), inventory, deepcopy(turn['missing_work']), proof, decision)))


def render_plan(plan):
    return [{slot: PREFIXES[slot] + json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '.'
             for slot, value in _facts(plan, index).items()} for index in range(len(plan['turns']))]


def validate_render_plan(plan, slots):
    _require(isinstance(slots, list) and len(slots) == len(plan['turns']), 'rendered turn count differs')
    decoder = json.JSONDecoder()
    for index, rendered in enumerate(slots):
        expected = _facts(plan, index)
        _require(isinstance(rendered, dict) and set(rendered) == set(SLOTS), 'six factual clauses are required')
        for slot in SLOTS:
            value = rendered[slot]
            _require(isinstance(value, str) and value.startswith(PREFIXES[slot]), 'factual prefix differs')
            text = value[len(PREFIXES[slot]):]
            actual, end = decoder.raw_decode(text)
            _require(text[end:] == '.' and encoded(actual) == encoded(expected[slot]), 'changed facts or extra unvalidated prose')
