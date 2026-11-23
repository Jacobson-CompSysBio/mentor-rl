"""Evidence-specific claim reasoning for all 38 retained S2.13 training types."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

from . import s2_13_trace_rollout_v2 as execution
from .s2_13_trace_rollout_v2 import prepare_context, require, VERSION, FAMILY
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask, _identity_summary, _interpretation, _inventory, _outcome
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.13.{n}' for n in range(1, 41) if n not in (18, 21))


def _terminal(task, proof, decision, events, records):
    result = execution._terminal(task, proof, decision, events, records)
    if proof.issue_code == 'UNRESOLVED_IDENTITY':
        # A registry lookup did execute; no graph arguments were rejected.
        result['result']['rejected_arguments'] = None
    return result


def literal_task(row):
    meta = row['metadata']
    require(meta['catalog_case_id'] in CASE_IDS and meta['split'] == 'train'
            and meta['question_family'] == FAMILY, 'retained S2.13 training row required')
    request = deepcopy(meta['request'])
    require(set(request) == execution.LITERAL_FIELDS, 'literal pair request differs')
    options = {k: deepcopy(meta[k]) for k in execution.OPTION_FIELDS}
    if options['question_kind'].startswith('family_'):
        options['layer_family'] = meta['layer_family']
    harness = json.loads(row['messages'][1]['content'])
    return TraceTask(meta['catalog_case_id'], request, options=options, framing=meta['framing'],
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None,
        split='train'), harness['observations'], 'layers' in harness['active_graph']


def compile_plan(task, observations, labels, layer_inventory_available, context, bundle):
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': FAMILY, 'answer_fields': spec['result']['root_fields']}
    executor, records = context['_rollout_executor'], []
    for observation in observations:
        if not any(r['observation'] == observation for r in records):
            records.append({'record_id': fingerprint(observation), 'available_at': 0, 'origin': 'supplied',
                            'observation': deepcopy(observation)})
    public = executor.public
    events, turns, failures = [], [], 0
    faults = {'get_edge': [None]} if task.case_id == 'S2.13.32' else {'get_edge': [1, False]} if task.case_id == 'S2.13.33' else {'get_edge': [1, 0]} if task.case_id == 'S2.13.34' else {}
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = decide(FAMILY, public, data['request'], data['options'], visible)
        if not layer_inventory_available and not events:
            require(task.case_id == 'S2.13.35' and proof.issue_code == 'UNKNOWN_LAYER' and not visible,
                    'unreviewed missing-public-inventory resolver request')
            args = {'multiplex_id': data['request']['multiplex_id'], 'layer_id': data['request']['layer_id'],
                    'gene_ids': deepcopy(data['request']['genes'])}
            proof = replace(proof, next_call={'name': 'get_edge', 'arguments': args}, issue_code=None, status='resolved')
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        turn = {'index': index, 'request_interpretation': _interpretation(data),
                'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
                'identities': _identity_summary(data, visible), 'evidence_inventory': _inventory(records, used, public.graph_version),
                'policy_entrypoint': proof.entrypoint,
                'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                 'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                'derivations': derivations(data, public, records, proof), 'decision': decision}
        turns.append(turn)
        if call is None:
            terminal = _terminal(data, proof, decision, events, records)
            break
        require(len(events) < len(labels), 'source policy requested an undeclared acquisition')
        label = labels[len(events)]
        schedule = faults.get(call['name'], [])
        if len(events) < len(schedule) and schedule[len(events)] is not False:
            from .s2_corpus import _failure
            require(label is None, 'failed acquisition has an evidence label')
            response = _failure(schedule[len(events)])
        else:
            response = executor._execute(call['name'], call['arguments'], label or 'unused_rejected_specificity_scope', context['view'])
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        require(not any(r['record_id'] == record['record_id'] for r in records), 'duplicate acquired observation')
        records.append(record)
        wire_response = ({'status': response['status'], **deepcopy(response['result']),
                          'provenance': deepcopy(response['provenance'])}
                         if call['name'].startswith('lookup_human_') else deepcopy(response))
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': wire_response, 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'source policy did not consume all acquisition labels')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
            'execution_source': deepcopy(executor.receipt), 'records': records, 'tool_events': events, 'turns': turns,
            'terminal': terminal, 'acquisition_labels': deepcopy(labels), 'faults': faults,
            'public_layer_inventory_available': layer_inventory_available}
    plan['plan_id'] = fingerprint(plan)
    return plan


def validate_execution(plan, context, bundle):
    if plan['case_id'] in execution.CASE_IDS:
        from .s2_13_trace_validation_v2 import validate_rollout_plan
        validate_rollout_plan(plan, context, bundle)
        return
    from .s2_13_trace_validation_v2 import _terminal as independent_terminal
    failures = 0
    for index, turn in enumerate(plan['turns']):
        visible = [r for r in plan['records'] if r['available_at'] <= index]
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
        previous = plan['tool_events'][index - 1] if index else None
        decision = _decision(plan['task'], proof, previous, failures)
        require(turn['result'] == proof['result'] and turn['provenance'] == proof['provenance']
                and turn['used_record_ids'] == list(dict.fromkeys(fingerprint(o) for o in proof['used_observations']))
                and turn['decision'] == decision, 'independent protected prefix differs')
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        require(turn['missing_work']['next_call'] == call, 'protected call decision differs')
        validate_values(plan['task'], plan['public_graph'], visible, turn)
        if call is not None:
            event = plan['tool_events'][index]
            require(event['call'] == call, 'protected native call differs')
            failures = failures + 1 if event['response']['status'] == 'error' else 0
    terminal = independent_terminal(plan['task'], proof, decision, plan['tool_events'], visible)
    if proof['issue_code'] == 'UNRESOLVED_IDENTITY':
        require(all(e['call']['name'].startswith('lookup_human_') for e in plan['tool_events']),
                'unresolved identity incorrectly reached a graph tool')
        terminal['result']['rejected_arguments'] = None
    require(plan['terminal'] == terminal,
            'protected terminal envelope differs')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation['provenance'][channel]]


def render_turn(plan, index):
    turn, task = plan['turns'][index], plan['task']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence entered reasoning')
    used = [r['observation'] for r in records if r['record_id'] in turn['used_record_ids']]
    decision, request = turn['decision'], task['request']
    lines = []
    if decision['kind'] == 'retry':
        return 'The edge call failed, and its response grants one retry. Repeat it with unchanged arguments.'
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        ids = [e for r in records if r['observation']['status'] != 'error' for e in evidence_ids(r['observation'])]
        return (f"The {last['call']['name']} call failed with {last['response']['error_code']} and has no retry remaining. "
                f"Retain the earlier evidence {items(ids)}; the missing edge result remains unresolved. Defer.")
    call = turn['missing_work']['next_call']
    if call:
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Evidence {items(item['evidence_ids'])} belongs to another graph version.")
        if call['name'].startswith('lookup_human_'):
            literal = next(iter(call['arguments'].values()))
            lines.append(f"Resolve {literal} with {call['name']} before making a graph claim about this pair.")
        else:
            for identity in turn['identities']:
                if identity['state'] == 'resolved':
                    lines.append(f"{identity['literal']} maps to {identity['gene_id']} in {items(identity['registry_evidence_ids'])}.")
            pair = call['arguments']['gene_ids']
            layer = call['arguments']['layer_id']
            if not plan['public_layer_inventory_available']:
                lines.append('The harness does not expose the layer catalogue; ask the tool to resolve the requested scope.')
            lines.append(f"The current evidence does not establish the requested edge for {items(pair)} in {layer}. "
                         'Call get_edge with that pair and scope.')
        return ' '.join(lines)
    issue = turn['missing_work']['issue_code']
    if issue:
        if issue == 'UNRESOLVED_IDENTITY':
            unresolved = [i['literal'] for i in turn['identities'] if i['gene_id'] is None]
            return f"The registry evidence does not resolve {items(unresolved)} to canonical genes. Defer before querying an edge."
        if issue == 'UNSUPPORTED_TRUTH_SCOPE':
            return 'Recorded graph evidence cannot decide the requested biological truth. Defer for a claim within the graph evidence scope.'
        if issue == 'UNKNOWN_LAYER':
            return f"The requested layer {request['layer_id']} is unregistered. Defer for a valid scope; this is not evidence that the edge is absent."
        if issue == 'DIRECTION_UNAVAILABLE':
            return f"Direction {request['direction']} is unavailable for this layer. Defer for a compatible direction."
        raise ValueError('unhandled native S2.13 diagnostic: ' + issue)
    result = turn['result']
    if result.get('missing_gene_ids'):
        return (f"The current graph evidence marks {items(result['missing_gene_ids'])} outside the multiplex. "
                'Keep edge existence and weight unavailable and defer because graph membership is missing.')
    for observation in used:
        if observation['operation'] == 'get_edge':
            edge = observation['result']
            if edge.get('edge_exists') is None:
                continue
            orientation = ' -> ' if edge['directed'] else ' -- '
            lines.append(f"Evidence {items(evidence_ids(observation))} reports "
                         f"{orientation.join(edge['gene_ids'])} in {edge['layer_id']}: "
                         f"edge_exists={str(edge['edge_exists']).lower()}.")
        elif observation['operation'] == 'shortest_path':
            path = observation['result'].get('path_gene_ids')
            if path:
                lines.append(f"Evidence {items(evidence_ids(observation))} gives path {items(path)}; a route alone does not establish a direct edge.")
    for card in result['claim_cards']:
        subject = card['subject']
        if subject.get('kind') == 'family':
            lines.append(f"The registered {subject['layer_family']} vocabulary supports {items(card['supported_claims'])}. "
                         'This family capability establishes no particular pair observation.')
        elif card.get('claim_vocabulary') == 's1_layer_v1':
            orientation = ' -> ' if subject['directed'] else ' -- '
            pair = orientation.join(subject['gene_ids'])
            supported = card['supported_claims']
            if supported:
                lines.append(f"For {pair} in {subject['layer_id']}, the matching observed edge supports {items(supported)}.")
            else:
                lines.append(f"No matching positive edge supports a biological claim for {pair} in {subject['layer_id']}. "
                             'Evidence for another pair, orientation or context cannot fill that gap.')
        else:
            # Graph truth cards use the frozen three-way vocabulary. They are
            # independently derived from the visible edge/path evidence above.
            claim = card['claim']
            require('statement_true' in card, 'unhandled graph truth card')
            truth = 'unknown' if card['statement_true'] is None else str(card['statement_true']).lower()
            lines.append(f"Within the requested graph scope, {claim} is {truth}.")
        if 'claim_supported' in card:
            lines.append(f"Therefore {card['claim']} is " + ('supported.' if card['claim_supported'] else 'unsupported by this evidence.'))
    lines.append('The requested claim assessment is complete; continue with the later work.'
                 if decision['kind'] == 'continue' else 'The requested claim assessment is complete; stop.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    execution._validate_source_row(row, context)
    task, observations, inventory = literal_task(row)
    labels = execution._acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels, inventory])
    if key not in cache:
        plan = compile_plan(task, observations, labels, inventory, context, bundle)
        validate_execution(plan, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'native trajectory changed')
    final = row['messages'][-1]['content']
    require(all(encoded(plan['terminal'][k]) == encoded(final[k]) for k in
                ('status', 'result', 'provenance', 'continuation_decision'))
            and plan['terminal']['blocked_reason_required'] == bool(final['blocked_reason']),
            'native target changed: ' + task.case_id)
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'assistant coverage differs')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan

