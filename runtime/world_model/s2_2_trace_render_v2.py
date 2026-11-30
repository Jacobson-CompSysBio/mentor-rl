"""Compact factual S2.2 reasoning bound to independently checked prefixes."""

from copy import deepcopy
import json

from .s2_case_specs_v2 import encoded


SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
PREFIXES = dict(zip(SLOTS, ('Request: ', 'Identity bindings: ', 'Visible evidence: ', 'Remaining work: ',
                           'Visible layer predicates and supporting-layer counts: ', 'Decision and reason: ')))


def _observed(observation):
    result = observation.get('result')
    if observation['operation'] != 'get_edge_layers' or not isinstance(result, dict):
        return deepcopy(result)
    value = {key: deepcopy(result[key]) for key in ('gene_ids', 'layer_scope', 'edge_query', 'mode',
             'edge_exists_any_layer', 'supporting_layer_ids', 'supporting_layer_count', 'missing_gene_ids',
             'coverage', 'collection') if key in result}
    value['native_layer_records'] = [
        {key: deepcopy(row[key]) for key in ('layer_id', 'directed', 'edge_exists', 'edges',
                                           'not_in_layer_gene_ids', 'coverage') if key in row}
        for row in result.get('layer_results') or []]
    return value


def _payloads(plan, index):
    task, turn = plan['task'], plan['turns'][index]
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    if list(records) != turn['visible_record_ids']:
        raise ValueError('S22_RENDER: future or missing evidence')
    inventory = []
    for item in turn['evidence_inventory']:
        observation = records[item['record_id']]['observation']
        inventory.append({'evidence_ids': deepcopy(item['evidence_ids']), 'operation': observation['operation'],
                          'arguments': deepcopy(observation['arguments']), 'status': observation['status'],
                          'graph_version_relation': item['graph_version_relation'],
                          'used_for_current_proof': item['used_by_policy'],
                          **({'observed': _observed(observation)} if observation['status'] != 'error' else
                             {'failure': deepcopy(item['failure'])})})
    request = {'operation': 'multiplex_edge_predicate', 'literal_request': deepcopy(task['request']),
               'answer_fields': deepcopy(task['answer_fields']),
               'framing': task['framing'], 'public_layer_inventory_available': plan['public_layer_inventory_available']}
    arithmetic = []
    for node in turn['derivations']:
        if node['operation'] == 'list_length':
            arithmetic.append({'operation': 'count_explicit_members', 'members': deepcopy(node['inputs'][0]['value']),
                               'count': node['output'], 'result_field': node['output_path']})
        elif node['operation'] == 'supporting_layer_ids':
            if node['output_path'] is None:
                # The following count node shows this exact complete member
                # list; the native predicates were already displayed above.
                continue
            arithmetic.append({'operation': 'select_qualifying_layers_in_manifest_order',
                               'layer_predicates': [{'layer_id': row['layer_id'], 'edge_exists': row['edge_exists']}
                                                    for row in node['inputs'][0]['value']],
                               'mode': task['request']['mode'], 'top_k': task['request']['top_k'],
                               'all_checked': node['parameters'].get('all_checked', False),
                               'supporting_layer_ids': deepcopy(node['output'])})
    supported = None
    if turn['result'] is not None:
        supported = {key: deepcopy(value) for key, value in turn['result'].items() if key != 'layer_results'}
    proof = {'derivations': arithmetic, 'supported_result': supported}
    # Native pairs and weights precede the distinct layer selection and count.
    if turn['result'] is not None:
        proof['rule'] = 'Count distinct qualifying layers in manifest order. Existence requires a positive witness or exhaustive negatives; bounded output does not imply an exhaustive count. Keep the original request scope separate from each acquisition scope.'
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
        raise ValueError('S22_RENDER: turn coverage differs')
    decoder = json.JSONDecoder()
    for index, actual in enumerate(slots):
        expected = _payloads(plan, index)
        if not isinstance(actual, dict) or set(actual) != set(SLOTS):
            raise ValueError('S22_RENDER: six factual slots required')
        for slot in SLOTS:
            clause = actual[slot]
            if not isinstance(clause, str) or not clause.startswith(PREFIXES[slot]):
                raise ValueError('S22_RENDER: factual prefix differs')
            value, end = decoder.raw_decode(clause[len(PREFIXES[slot]):])
            if clause[len(PREFIXES[slot]) + end:] != '.' or encoded(value) != encoded(expected[slot]):
                raise ValueError('S22_RENDER: changed fact or unvalidated prose')
