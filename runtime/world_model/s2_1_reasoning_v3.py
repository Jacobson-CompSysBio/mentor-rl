"""Concise S2.1 reasoning from independently checked visible evidence.

The user authorized all 41 retained types, including protected types, for v3.
Historical policy, source validators and editability guards remain unchanged.
"""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_1_trace_rollout_v2 as execution
from .s2_1_production import validate_case_row
from .s2_1_trace_validation_v2 import _prefix, validate_rollout_plan
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_validation_v2 import _decision
from .s2_trace_validation_values_v2 import validate_values

CASE_IDS = tuple(f'S2.1.{n}' for n in range(1, 42))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.1'
            and meta['split'] == 'train', 'v3 S2.1 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected S2.1 prefix')
    core = messages[2]['content'].split('\n', 1)[1]
    matches = [(kind, match.groupdict()) for kind, pattern in execution._patterns()
               if (match := pattern.fullmatch(core))]
    require(len(matches) == 1, 'literal edge request does not match a pinned train template')
    kind, fields = matches[0]
    request = {'multiplex_id': fields['multiplex'], 'layer_id': fields['layer'],
               'gene_ids': [fields['first'], fields['second']]}
    kind = 'edge' if kind in ('directed', 'undirected') else kind
    return TraceTask(meta['catalog_case_id'], request, options={'query_kind': kind},
                     framing=meta['framing'], split='train',
                     workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None), \
        deepcopy(json.loads(messages[1]['content'])['observations'])


def compile_plan(task, observations, labels, context, bundle):
    if task.case_id in execution.CASE_IDS:
        return execution.compile_plan(task, observations, labels, context, bundle)
    # The additional native cases include terminal identity failures and one
    # successful/exhausted retry. Keep their original fault schedules verbatim.
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.1', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied',
                'observation': deepcopy(o)} for o in observations]
    faults = ({'get_edge': [None]} if task.case_id == 'S2.1.15' else
              {'get_edge': [1, False]} if task.case_id == 'S2.1.17' else
              {'get_edge': [1, 0]} if task.case_id == 'S2.1.18' else {})
    events, turns, failures, attempts = [], [], 0, {}
    while True:
        proof = execution._policy(public, data, [r['observation'] for r in records
                                                if r['observation']['status'] != 'error'])
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = execution._outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        turns.append({'index': index, 'request_interpretation': execution._interpretation(data),
                      'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
                      'identities': execution._identity_summary(data, [r['observation'] for r in records
                                                                     if r['observation']['status'] != 'error']),
                      'evidence_inventory': execution._inventory(records, used, public.graph_version),
                      'policy_entrypoint': proof.entrypoint,
                      'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                       'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                      'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                      'derivations': execution._binding(data, public, records, proof.result), 'decision': decision})
        if call is None:
            terminal = execution._terminal(data, proof, decision, events, records)
            break
        require(len(events) < len(labels), 'source policy requested an undeclared acquisition')
        name, label = call['name'], labels[len(events)]
        attempt = attempts.get(name, 0)
        attempts[name] = attempt + 1
        allowance = faults[name][attempt] if name in faults and attempt < len(faults[name]) else False
        response = execution._failure(allowance) if allowance is not False else execution._execute(call, label, context)
        require((label is None) == (response['status'] == 'error'), 'acquisition label/failure mismatch')
        observation = {'operation': name, 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1,
                  'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response),
                       'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'execution omitted original acquisitions')
    plan = {'schema_version': execution.VERSION, 'case_id': task.case_id,
            'case_spec_bundle_id': bundle['bundle_id'], 'baseline_case_sha256': fingerprint(spec['baseline']),
            'task': data, 'public_graph': public.to_dict(),
            'execution_source': deepcopy(context['_rollout_replay'].receipt), 'records': records,
            'turns': turns, 'tool_events': events, 'terminal': terminal,
            'acquisition_labels': deepcopy(labels), 'faults': faults}
    plan['plan_id'] = fingerprint(plan)
    return plan


def validate_row(row, context):
    validate_case_row(row, context['view'], contract=context['contract'],
                      registry=context['registry'], index=context['index'].native_index)


def validate_execution(plan, row, context, bundle):
    validate_row(row, context)
    if plan['case_id'] in execution.CASE_IDS:
        validate_rollout_plan(plan, context, bundle)
    else:
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = _prefix(plan['task'], plan['public_graph'], observations)
            require(encoded(turn['result']) == encoded(proof['result'])
                    and encoded(turn['provenance']) == encoded(proof['provenance'])
                    and turn['missing_work']['coverage'] == proof['coverage']
                    and turn['used_record_ids'] == list(dict.fromkeys(fingerprint(o) for o in proof['used_observations'])),
                    'unsupported prefix result or coverage')
            previous = plan['tool_events'][index - 1] if index else None
            require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'incorrect decision')
            call = proof['next_call'] if turn['decision']['kind'] in ('call', 'retry') else None
            require(call == turn['missing_work']['next_call'], 'incorrect next call')
            validate_values(plan['task'], plan['public_graph'], visible, turn)
            if call is not None:
                event = plan['tool_events'][index]
                require(call == event['call'], 'execution changes required call')
                failures = failures + 1 if event['response']['status'] == 'error' else 0
    target = row['messages'][-1]['content']
    require(all(encoded(plan['terminal'][k]) == encoded(target[k]) for k in
                ('status', 'result', 'provenance', 'continuation_decision'))
            and plan['terminal']['blocked_reason_required'] == bool(target['blocked_reason']), 'target changed')
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'trajectory changed')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def pair_text(pair, directed):
    return (' -> ' if directed else ' -- ').join(pair)


def edge_sentence(edge, attribution=''):
    scope = f"{pair_text(edge['gene_ids'], edge['directed'])} in {edge['layer_id']}"
    if edge['missing_gene_ids']:
        return (f"{attribution}{items(edge['missing_gene_ids'])} is outside the multiplex, so "
                f"{scope} has unknown edge existence and weight.")
    if edge['not_in_layer_gene_ids']:
        return (f"{attribution}{items(edge['not_in_layer_gene_ids'])} is outside {edge['layer_id']}; "
                f"{scope} therefore has edge_exists=false and weight=null.")
    if edge['edge_exists']:
        return f"{attribution}{scope} has edge_exists=true and weight={edge['weight']}."
    return f"{attribution}Both endpoints are in the layer, but {scope} has edge_exists=false and weight=null."


def render_turn(plan, index):
    """Render only the request, registered direction, and this visible prefix."""
    task, turn = plan['task'], plan['turns'][index]
    request, decision = task['request'], turn['decision']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    used = [r['observation'] for r in records if r['record_id'] in turn['used_record_ids']
            and r['observation']['status'] != 'error']
    graph = [o for o in used if not o['operation'].startswith('lookup_human_')]
    directed = next(layer['directed'] for layer in plan['public_graph']['layers']
                    if layer['layer_id'] == request['layer_id'])
    pair = [identity['gene_id'] or identity['literal'] for identity in turn['identities']]
    call = turn['missing_work']['next_call']
    lines = []
    for identity in turn['identities']:
        if identity['state'] == 'resolved' and (index == 0 or any(
                r['available_at'] == index and r['observation']['operation'].startswith('lookup_human_')
                and r['observation'].get('result', {}).get('gene_id') == identity['gene_id'] for r in records)):
            lines.append(f"The registry evidence {items(identity['registry_evidence_ids'])} maps "
                         f"{identity['literal']} to {identity['gene_id']}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The {last['call']['name']} call failed with {last['response']['error_code']}; "
                'the response grants one retry. Repeat the same tool and every argument.')
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        lines.append(f"The {last['call']['name']} call failed with {last['response']['error_code']} "
                     'and has no remaining retry allowance.')
        available = [r['observation'] for r in records if r['observation']['status'] != 'error']
        if available:
            lines.append(f"Retain the partial evidence {items(e for o in available for e in evidence_ids(o))}.")
        lines.append(f"The requested edge check {pair_text(last['call']['arguments']['gene_ids'], directed)} "
                     f"in {request['layer_id']} remains unresolved; defer.")
        return ' '.join(lines)
    if decision['reason_code'] == 'DIRECTION_UNAVAILABLE':
        return (f"Layer {request['layer_id']} is registered as undirected, so it cannot supply "
                f"the requested source-to-target representation for {items(pair)}. "
                'Defer for a compatible representation before making a graph call.')
    if call is not None and call['name'] == 'lookup_human_gene_symbol':
        lines.append(f"{call['arguments']['gene_symbol']} has no visible canonical-ID binding. "
                     'Resolve that symbol with lookup_human_gene_symbol before constructing the edge query.')
        return ' '.join(lines)
    if call is not None:
        arguments = call['arguments']
        if index == 0 and directed and task['options']['query_kind'] == 'directionality' and not graph:
            lines.append('Classifying this directed pair requires checking both ordered orientations.')
        for observation in graph:
            if observation['operation'] == 'get_edge':
                lines.append(edge_sentence(observation['result'], f"Evidence {items(evidence_ids(observation))}: "))
                if directed and observation['arguments']['gene_ids'] == arguments['gene_ids'][::-1]:
                    lines.append('That arrow does not determine the reverse orientation required now.')
        for record in records:
            observation = record['observation']
            if observation['status'] == 'error' or observation['operation'].startswith('lookup_human_'):
                continue
            source = observation['arguments']
            ids = items(evidence_ids(observation))
            if source.get('layer_id') != arguments['layer_id']:
                lines.append(f"Evidence {ids} concerns {source.get('layer_id')}, not the requested {arguments['layer_id']}.")
            elif observation['operation'] == 'get_neighbors':
                result = observation['result']
                if not result['collection']['complete']:
                    lines.append(f"The bounded {source['direction']} list {ids} for {source['gene_id']} "
                                 'omits the other endpoint, but unseen neighbors remain possible.')
                else:
                    lines.append(f"The complete {source['direction']} list {ids} for {source['gene_id']} "
                                 'omits the other endpoint without establishing its layer membership.')
            elif observation['operation'] == 'get_edge' and observation not in graph:
                saved = source['gene_ids']
                if directed and saved == arguments['gene_ids'][::-1]:
                    lines.append(f"Evidence {ids} checks the reverse arrow {pair_text(saved, True)}; "
                                 'it does not establish the requested orientation.')
                elif set(saved) != set(arguments['gene_ids']):
                    lines.append(f"Evidence {ids} checks a different pair, {items(saved)}.")
        need = ('edge result' if any(o['operation'] == 'get_edge' and
                set(o['arguments']['gene_ids']) == set(arguments['gene_ids']) and
                o['arguments']['layer_id'] == arguments['layer_id'] for o in graph)
                else 'endpoint-membership and edge evidence')
        lines.append(f"Use get_edge for {pair_text(arguments['gene_ids'], directed)} in "
                     f"{arguments['layer_id']} to acquire the missing {need}.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    edges = result.get('edge_results', [result])
    for observation in graph:
        if observation['operation'] == 'get_neighbors':
            source, value = observation['arguments'], observation['result']
            members = [entry['gene_id'] for entry in value['neighbors']]
            state = 'complete' if value['collection']['complete'] else 'bounded'
            matches = [entry for entry in value['neighbors'] if entry['gene_id'] in pair]
            if matches:
                witnesses = items(f"{entry['gene_id']} (weight {entry['weight']})" for entry in matches)
                lines.append(f"The {state} {source['direction']} list {items(evidence_ids(observation))} "
                             f"for {source['gene_id']} includes {witnesses}; this directly witnesses the requested edge.")
            else:
                lines.append(f"The complete {source['direction']} list {items(evidence_ids(observation))} "
                             f"for {source['gene_id']} contains {items(members)} and omits the other endpoint.")
        elif observation['operation'] == 'get_nodes_by_layer':
            lines.append(f"Membership evidence {items(evidence_ids(observation))} establishes "
                         f"both endpoints in {request['layer_id']}, making the complete-list omission decisive.")
    direct = [o for o in graph if o['operation'] == 'get_edge']
    for edge in edges:
        supporting = [o for o in direct if o['result']['gene_ids'] == edge['gene_ids']]
        attribution = f"Evidence {items(e for o in supporting for e in evidence_ids(o))}: " if supporting else ''
        lines.append(edge_sentence(edge, attribution))
    if not directed and any(edge['gene_ids'] != pair for edge in edges):
        lines.append(f"Use ascending canonical IDs {items(edges[0]['gene_ids'])} for the undirected edge endpoints.")
    if any(edge['missing_gene_ids'] for edge in edges):
        lines.append('Defer because a required endpoint lacks multiplex membership; do not turn unknown existence into false.')
        return ' '.join(lines)
    if 'edge_results' in result:
        flags = [edge['edge_exists'] for edge in edges]
        complete = len(edges) == (2 if directed else 1) and all(flag is not None for flag in flags)
        any_edge = True if True in flags else False if complete else None
        both = False if False in flags else True if complete else None
        classification = ('undirected' if not directed and any_edge else 'neither' if not any_edge else
                          'both' if both else 'forward_only' if flags[0] else 'reverse_only') if complete else None
        require(result['directionality'] == classification and result['any_edge_exists'] is any_edge
                and result['both_directions_exist'] is (both if directed else None), 'direction aggregation disagrees')
        if complete:
            lines.append(f"Relative to requested order {items(pair)}, the checked result is {classification}.")
            if directed:
                lines.append(f"The orientation flags {items(str(flag).lower() for flag in flags)} give "
                             f"any_edge_exists={str(any_edge).lower()} and both_directions_exist={str(both).lower()}.")
            else:
                lines.append('There is one undirected check; both_directions_exist stays null.')
        else:
            if task['options']['query_kind'] == 'any_direction':
                witness, unresolved = 'One positive orientation proves any_edge_exists=true.', 'both_directions_exist'
            else:
                witness, unresolved = 'One absent orientation proves both_directions_exist=false.', 'any_edge_exists'
            lines.append(witness + ' That settles the requested predicate without checking the reverse; '
                         f'leave directionality and {unresolved} null.')
    lines.append('The requested edge step is complete; continue with the later work requested by the user.'
                 if decision['kind'] == 'continue' else 'The evidence answers this standalone request; stop without another call.')
    require(decision['kind'] in ('continue', 'stop'), 'unsupported terminal decision')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    labels = execution.acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels])
    validate_row(row, context)
    if key not in cache:
        plan = compile_plan(task, observations, labels, context, bundle)
        validate_execution(plan, row, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    validate_row(revised, context)
    return revised, plan
