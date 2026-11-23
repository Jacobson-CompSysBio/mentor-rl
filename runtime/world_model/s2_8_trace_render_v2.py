"""Compact, fact-bound reasoning for the full S2.8 training revision.

The independent family checker validates source/policy/arithmetic first. This
module then binds every rendered factual span to that checked visible prefix;
it does not paraphrase or infer an unspecified later scientific operation.
"""

from copy import deepcopy
import json

from .s2_case_specs_v2 import encoded


SLOTS = ('request', 'identities', 'evidence_inventory', 'missing_work', 'derivation', 'decision')
PREFIXES = {
    'request': 'Request and required statistic: ',
    'identities': 'Literal identity bindings: ',
    'evidence_inventory': 'Visible evidence before acquisition: ',
    'missing_work': 'Remaining requirements at this prefix: ',
    'derivation': 'Visible operands and computed values: ',
    'decision': 'Decision and reason: ',
}


def _require(condition, message):
    if not condition:
        raise ValueError('S2_8_RENDER: ' + message)


def _ids(observation):
    return list(dict.fromkeys(item['evidence_id'] for channel in ('registry', 'graph')
                for item in observation['provenance'][channel] if 'evidence_id' in item))


def _statistic(value):
    fields = ('resolved_layer_ids', 'direction',
              'membership', 'degree', 'rank_support', 'degree_percentile', 'hub_policy', 'hub_like')
    return {key: deepcopy(value[key]) for key in fields if key in value}


def _observed(record, inventory, request):
    observation = record['observation']
    result = observation.get('result') or {}
    facts = {}
    if observation['operation'] == 'get_neighbors':
        collection = result.get('collection') or {}
        facts = {'members': [item['gene_id'] for item in result.get('neighbors', [])],
                 'measured_collection': {key: deepcopy(collection[key]) for key in ('returned_count', 'total_count', 'next_cursor')
                                         if key in collection and collection[key] is not None}}
        for key in ('missing_gene_ids', 'not_in_layer_gene_ids'):
            if key in result:
                facts[key] = deepcopy(result[key])
    elif observation['operation'] in ('degree_distribution', 'get_degree_histogram'):
        facts = {key: deepcopy(result[key]) for key in ('resolved_layer_ids', 'population_count', 'complete') if key in result}
        facts['frequency_rows_source'] = {'evidence_ids': _ids(observation), 'field': '/result/degree_histogram'}
    elif observation['operation'] == 'get_degree':
        facts = _statistic(result)
    elif observation['operation'].startswith('lookup_human_'):
        facts = deepcopy(result)
    else:
        _require(False, 'unsupported degree evidence operation')
    acquisition = {key: deepcopy(value) for key, value in observation['arguments'].items()
                   if value is not None and not (key in ('gene_id', 'multiplex_id') and value == request.get(key))}
    return {'evidence_ids': _ids(observation), 'operation': observation['operation'],
            'acquisition_scope': acquisition, 'status': observation['status'],
            'state': inventory['collection_state'], 'graph_version_relation': inventory['graph_version_relation'],
            'applicable_to_current_proof': inventory['used_by_policy'],
            'facts': facts, **({'failure': {key: observation[key] for key in ('error_code', 'message') if key in observation}}
                              if observation['status'] == 'error' else {})}


def _derivation_facts(proof, records):
    facts = []
    for node in proof.get('derivations', []):
        operation, operands = node['operation'], node['inputs']
        if operation in ('reference_policy_execution', 'neighbor_page_chain'):
            # The inventory already lists each actual source page and members;
            # no full response or policy-bound result is repeated as a proof.
            continue
        if operation == 'unique_gene_ids':
            facts.append({'operation': 'distinct_members', 'members': deepcopy(node['output'])})
        elif operation in ('set_union', 'set_intersection'):
            facts.append({'operation': operation, 'member_sets': [deepcopy(item['value']) for item in operands],
                          'members': deepcopy(node['output'])})
        elif operation == 'list_length':
            facts.append({'operation': 'count_members', 'members': deepcopy(operands[0]['value']),
                          'value': deepcopy(node['output']), 'result_field': node['output_path']})
        elif operation == 'measured_value':
            source = records[operands[0]['source']]['observation']
            facts.append({'operation': 'cite_measurement', 'evidence_ids': _ids(source),
                          'source_field': operands[0]['pointer'], 'value': deepcopy(node['output'])})
        elif operation == 'rank_from_histogram':
            source = records[operands[1]['source']]['observation']
            degree = operands[0]['value']
            histogram = operands[1]['value']
            facts.append({'operation': 'rank_from_visible_frequency_pairs',
                          'degree': deepcopy(degree), 'histogram_evidence_ids': _ids(source),
                          'lower_degree_frequency_pairs': [[row['degree'], row['node_count']] for row in histogram if row['degree'] < degree],
                          'equal_degree_frequency_pairs': [[row['degree'], row['node_count']] for row in histogram if row['degree'] == degree],
                          'population_count_measured_at': '/result/population_count',
                          'rank_support': deepcopy(node['output'])})
        elif operation == 'exact_percentile':
            facts.append({'operation': 'exact_percentile', 'rank_support': deepcopy(operands[0]['value']),
                          'rule': 'N=1:50; otherwise 100*(2*L+E-1)/(2*(N-1)); display six decimal places half-up',
                          'percentile': deepcopy(node['output'])})
        elif operation == 'inclusive_hub_threshold':
            facts.append({'operation': 'compare_exact_percentile_inclusively', 'rank_support': deepcopy(operands[0]['value']),
                          'threshold_percentile': deepcopy(operands[1]['value']), 'hub_like': deepcopy(node['output'])})
        else:
            _require(False, 'unsupported degree derivation operation: ' + operation)
    return facts


def _payloads(plan, index):
    task, turn = plan['task'], plan['turns'][index]
    request = task['request']
    records = {record['record_id']: record for record in plan['records'] if record['available_at'] <= index}
    _require(turn['visible_record_ids'] == list(records), 'prefix omits evidence or includes a future record')
    required = ['degree'] if request['request_kind'] == 'degree_only' else ['degree', 'degree_percentile', 'hub_like']
    interpretation = {'operation': 'distinct_neighbor_degree', 'literal_request': deepcopy(request),
                      'requested_statistic_fields': required, 'framing': task['framing']}
    inventory = turn['evidence_inventory']
    _require([item['record_id'] for item in inventory] == turn['visible_record_ids'], 'inventory does not bind every visible record')
    observed = [_observed(records[item['record_id']], item, request) for item in inventory]
    missing = deepcopy(turn['missing_work'])
    proof = turn
    partial = turn.get('partial_degree_proof')
    if turn['result'] is None and partial is not None and partial.get('result') is not None:
        proof = partial
    arithmetic = proof.get('direction_equivalence_proof') or proof
    steps = []
    if arithmetic is not proof:
        steps.append({'operation': 'equivalent_counting_direction',
                      'literal_direction': proof.get('task', task)['request']['direction'],
                      'proof_direction': arithmetic['task']['request']['direction'],
                      'basis': deepcopy(arithmetic['basis'])})
    steps.extend(_derivation_facts(arithmetic, records))
    derivation = {'steps': steps}
    if proof.get('result') is not None:
        derivation['supported_statistic'] = _statistic(proof['result'])
        derivation['partial_only'] = proof is not turn
    decision = deepcopy(turn['decision'])
    if decision['kind'] == 'continue':
        decision['continuation_scope'] = 'The user requests downstream continuation but does not specify its later scientific operation.'
    return dict(zip(SLOTS, (interpretation, deepcopy(turn['identities']), observed, missing, derivation, decision)))


def render_plan(plan):
    """Render the checked plan with evidence and operands before conclusions."""
    result = []
    for index in range(len(plan['turns'])):
        facts = _payloads(plan, index)
        result.append({slot: PREFIXES[slot] + json.dumps(facts[slot], ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '.'
                       for slot in SLOTS})
    return result


def validate_render_plan(plan, slots):
    """Parse every factual span; no additional prose or future facts can pass."""
    _require(isinstance(slots, list) and len(slots) == len(plan['turns']), 'rendered turn coverage differs')
    decoder = json.JSONDecoder()
    for index, rendered in enumerate(slots):
        expected = _payloads(plan, index)
        _require(isinstance(rendered, dict) and set(rendered) == set(SLOTS), 'six factual slots are required')
        for slot in SLOTS:
            text = rendered[slot]
            _require(isinstance(text, str) and text.startswith(PREFIXES[slot]), 'factual clause prefix differs')
            value, end = decoder.raw_decode(text[len(PREFIXES[slot]):])
            _require(text[len(PREFIXES[slot]) + end:] == '.', 'unvalidated prose follows a factual span')
            _require(encoded(value) == encoded(expected[slot]), 'rendered fact differs from its checked visible source: ' + slot)
    return None
