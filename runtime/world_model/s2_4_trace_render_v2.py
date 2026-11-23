"""Compact factual clauses for independently validated multiplex neighbor maps."""

from copy import deepcopy
import json

from .s2_case_specs_v2 import encoded

SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
PREFIXES = dict(zip(SLOTS, ('Requested map and scope: ', 'Identity bindings: ', 'Visible evidence before acquisition: ',
                           'Remaining work: ', 'Visible members and computations: ', 'Decision and reason: ')))


def _require(condition, message):
    if not condition:
        raise ValueError('S2_4_RENDER: ' + message)


def _members(values):
    if not isinstance(values, list):
        return deepcopy(values)
    return [deepcopy(value.get('gene_id', value.get('layer_id', value.get('gene_ids', value))))
            if isinstance(value, dict) else deepcopy(value) for value in values]


def _facts(plan, index):
    task, turn = plan['task'], plan['turns'][index]
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    _require(turn['visible_record_ids'] == list(records), 'future evidence or omitted visible evidence')
    request = {'operation': 'multiplex_neighbor_map', 'literal_request': deepcopy(task['request']),
               'ranking': task['options']['ranking'], 'framing': task['framing'],
               'answer_fields': deepcopy(task['answer_fields'])}
    if plan['scope_normalization'] is not None:
        request['acquisition_scope_normalization'] = deepcopy(plan['scope_normalization'])
    observed = []
    for item in turn['evidence_inventory']:
        record = records[item['record_id']]
        observation = record['observation']
        result = observation.get('result') or {}
        facts = {}
        if observation['operation'] == 'get_neighbors':
            facts = {k: deepcopy(result[k]) for k in ('neighbors', 'not_in_layer_gene_ids', 'missing_gene_ids', 'collection') if k in result}
        elif observation['operation'] == 'get_neighbor_layers':
            facts = {k: deepcopy(result[k]) for k in ('neighbors', 'layer_results', 'unique_neighbor_count', 'collection', 'missing_gene_ids', 'coverage') if k in result}
        elif observation['operation'].startswith('lookup_human_'):
            facts = deepcopy(result)
        else:
            _require(False, 'unknown evidence operation')
        arguments = {k: deepcopy(v) for k, v in observation['arguments'].items()
                     if v is not None and not (k in ('multiplex_id', 'gene_id') and task['request'].get(k) == v)}
        observed.append({'evidence_ids': item['evidence_ids'], 'operation': observation['operation'], 'scope': arguments,
                         'status': observation['status'], 'state': item['collection_state'],
                         'version': item['graph_version_relation'], 'used': item['used_by_policy'], 'facts': facts,
                         **({'failure': item['failure']} if item['failure'] else {})})
    steps = []
    for node in turn['derivations']:
        operation = node['operation']
        if operation in ('reference_policy_execution', 'neighbor_page_chain'):
            continue
        if operation == 'list_length':
            steps.append({'operation': 'count_visible_members', 'members': _members(node['inputs'][0]['value']),
                          'value': node['output'], 'result_field': node['output_path']})
        elif operation == 'measured_value':
            operand = node['inputs'][0]
            steps.append({'operation': 'cite_measured_scalar', 'evidence_ids': next(
                item['evidence_ids'] for item in turn['evidence_inventory'] if item['record_id'] == operand['source']),
                          'field': operand['pointer'], 'value': node['output'], 'result_field': node['output_path']})
        elif operation in ('set_union', 'set_intersection'):
            steps.append({'operation': operation, 'member_sets': [deepcopy(x['value']) for x in node['inputs']], 'members': node['output']})
        elif operation == 'unique_gene_ids':
            steps.append({'operation': 'distinct_visible_members', 'members': node['output']})
        else:
            _require(False, 'unsupported derivation operation ' + operation)
    derivation = {'steps': steps}
    if turn['result'] is not None:
        result = turn['result']
        derivation['supported_map'] = {k: deepcopy(result[k]) for k in
                                      ('unique_neighbor_count', 'collection', 'coverage', 'layers_without_gene', 'missing_gene_ids') if k in result}
    decision = deepcopy(turn['decision'])
    if decision['kind'] == 'continue':
        decision['continuation_scope'] = 'The user requests later work without naming its scientific operation.'
    return dict(zip(SLOTS, (request, deepcopy(turn['identities']), observed, deepcopy(turn['missing_work']), derivation, decision)))


def render_plan(plan):
    return [{slot: PREFIXES[slot] + json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '.'
             for slot, value in _facts(plan, index).items()} for index in range(len(plan['turns']))]


def validate_render_plan(plan, rendered):
    _require(isinstance(rendered, list) and len(rendered) == len(plan['turns']), 'rendered turn count differs')
    decoder = json.JSONDecoder()
    for index, slots in enumerate(rendered):
        expected = _facts(plan, index)
        _require(isinstance(slots, dict) and set(slots) == set(SLOTS), 'six factual clauses are required')
        for slot in SLOTS:
            value = slots[slot]
            _require(isinstance(value, str) and value.startswith(PREFIXES[slot]), 'factual prefix differs')
            text = value[len(PREFIXES[slot]):]
            actual, end = decoder.raw_decode(text)
            _require(text[end:] == '.' and encoded(actual) == encoded(expected[slot]), 'changed facts or unvalidated extra prose')
