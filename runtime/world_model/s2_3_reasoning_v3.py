"""Short native-neighbor reasoning for all 25 authorized S2.3 types."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_3_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.3.{n}' for n in range(1, 26))
require = execution.require


def prepare_context(baseline, bundle):
    from .s2_production_case_3_19 import REQUEST_BANK, prepare_context as prepare_extension
    context = execution.prepare_context(baseline, bundle)
    context['_rollout_inputs'].verify(REQUEST_BANK)
    return prepare_extension(context)


def validate_row(row, context):
    from .s2_production_case_3_19 import validate_row as validate_native
    validate_native(row, context)
    classified = dict(row)
    classified['_audit_source'] = context['_features'].for_row(row)
    require(execution.matches(row['metadata']['catalog_case_id'], classified), 'row fails its native S2.3 source predicate')


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.3'
            and meta['split'] == 'train', 'v3 S2.3 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    harness = json.loads(messages[1]['content'])
    request = {'multiplex_id': harness['active_graph']['multiplex_id'], 'gene_id': meta['input_gene'],
               **{k: deepcopy(meta[k]) for k in ('layer_id', 'direction', 'mode', 'top_k')}, 'cursor': None}
    return TraceTask(meta['catalog_case_id'], request, framing=meta['framing'], split='train',
                     workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None), \
        deepcopy(harness['observations'])


def compile_plan(task, observations, labels, context, bundle, transport):
    if task.case_id not in ('S2.3.14', 'S2.3.15', 'S2.3.16'):
        return execution.compile_plan(task, observations, labels, context, bundle, transport=transport)
    # Extend only the versioned v3 route to the original protected page faults.
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.3', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied',
                'observation': deepcopy(o)} for o in observations]
    supplied_ids = [r['record_id'] for r in records]
    records = list({r['record_id']: r for r in records}.values())
    faults = {'get_neighbors': {'S2.3.14': [None], 'S2.3.15': [1, False], 'S2.3.16': [1, 0]}[task.case_id]}
    events, turns, failures = [], [], 0
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = execution._policy(data, public, visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = execution._outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        turns.append({'index': index, 'request_interpretation': execution._interpretation(data),
                      'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
                      'identities': execution._identity_summary(data, visible),
                      'evidence_inventory': execution._inventory(records, used, public.graph_version),
                      'policy_entrypoint': proof.entrypoint,
                      'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                       'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                      'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                      'derivations': execution._arithmetic(data, public, records, proof), 'decision': decision})
        if call is None:
            terminal = execution._terminal(data, proof, decision, events)
            break
        require(call['name'] == 'get_neighbors' and len(events) < len(labels), 'undeclared acquisition')
        label = labels[len(events)]
        schedule = faults['get_neighbors']
        allowance = schedule[len(events)] if len(events) < len(schedule) else False
        if allowance is not False:
            require(label is None, 'failed acquisition has an evidence label')
            response = execution._failure(allowance)
        else:
            require(isinstance(label, str) and label, 'successful acquisition lacks its evidence label')
            response = execution._runtime(context, transport).get_neighbors(**call['arguments'], evidence_id=label)
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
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
            'execution_source': deepcopy(context['_rollout_source_replay'].receipt),
            'records': records, 'turns': turns, 'tool_events': events, 'terminal': terminal,
            'acquisition_labels': deepcopy(labels), 'faults': faults, 'transport': deepcopy(transport),
            'supplied_record_ids': supplied_ids}
    plan['plan_id'] = fingerprint(plan)
    return plan


def validate_execution(plan, row, context, bundle):
    validate_row(row, context)
    if plan['case_id'] in execution.CASE_IDS:
        from .s2_3_trace_validation_v2 import validate_rollout_plan
        validate_rollout_plan(plan, context, bundle)
    else:
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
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


def collection_text(value, request, graph):
    direction, gene = value['direction'], value['gene_id']
    matching = [o for o in graph if o['arguments']['direction'] == direction]
    ids = items(e for o in matching for e in evidence_ids(o))
    if value['missing_gene_ids']:
        return [f"Evidence {ids} places {items(value['missing_gene_ids'])} outside the multiplex; "
                'the neighbor list and collection stay null.']
    rows, collection = value['neighbors'], value['collection']
    names = [r['gene_id'] for r in rows]
    require(len(names) == len(set(names)) and collection['returned_count'] == len(names), 'returned member count disagrees')
    require(rows == sorted(rows, key=lambda r: (-r['weight'], r['gene_id'])), 'native weight/ID order changed')
    lines = []
    if len(matching) > 1:
        for observation in matching:
            members = [r['gene_id'] for r in observation['result']['neighbors']]
            lines.append(f"{items(evidence_ids(observation))} supplies {items(members)}.")
        lines.append('Combine the compatible observations by gene ID, retaining each neighbor once.')
    weighted = items(f"{r['gene_id']} (weight {r['weight']})" for r in rows)
    lines.append(f"The {direction} list for {gene} in {value['layer_id']} from {ids} is {weighted}; "
                 f"counting its distinct members gives returned_count={len(names)}.")
    if direction == 'in' and names:
        lines.append(f"These incoming neighbors are sources of arrows pointing to {gene}.")
    elif direction == 'out' and names:
        lines.append(f"These outgoing neighbors are targets of arrows from {gene}.")
    if gene in names:
        lines.append(f"The self-loop contributes {gene} once to this directional list.")
    if value['not_in_layer_gene_ids']:
        lines.append(f"The gene is outside {value['layer_id']}, so the checked list is empty.")
    elif not names:
        lines.append('The gene is present in the layer; this direction has no neighbors.')
    if collection['complete']:
        require(collection['total_count'] == len(names), 'complete total disagrees with members')
        unknown_pages = matching and all((o['result'].get('collection') or {}).get('total_count') is None for o in matching)
        lines.append((f"No page disclosed a total; exhausting the traversal establishes total_count={len(names)}."
                      if unknown_pages else f"Coverage is complete, so total_count={len(names)}."))
    elif collection['total_count'] is None:
        lines.append('The bounded prefix does not disclose the full total; total_count remains null.')
    else:
        lines.append(f"The tool reports the full total as {collection['total_count']}; the displayed prefix is incomplete.")
    if request['mode'] == 'top_k':
        lines.append(f"Apply K={request['top_k']} in decreasing weight order, breaking equal weights by canonical ID; do not expand the bound for ties.")
    elif len(rows) > 1:
        lines.append('Retain decreasing weight order, with canonical ID as the tie-breaker.')
    return lines


def render_turn(plan, index):
    """Use the visible traversal and requested direction, never later pages."""
    task, turn = plan['task'], plan['turns'][index]
    request, decision = task['request'], turn['decision']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    used = [r['observation'] for r in records if r['record_id'] in turn['used_record_ids']
            and r['observation']['status'] != 'error']
    graph = [o for o in used if o['operation'] == 'get_neighbors']
    call = turn['missing_work']['next_call']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"Registry evidence {items(identity['registry_evidence_ids'])} maps "
                             f"{identity['literal']} to {identity['gene_id']}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The get_neighbors call failed with {last['response']['error_code']} and grants one retry. "
                'Repeat every argument, including the same cursor; retain the earlier successful observations.')
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        lines.append(f"The required get_neighbors call failed with {last['response']['error_code']} "
                     'and has no remaining retry allowance.')
        if graph:
            lines.append(f"Retain the successful evidence {items(e for o in graph for e in evidence_ids(o))}.")
        coverage = turn['missing_work']['coverage']
        if coverage:
            lines.append(f"Directions {items(coverage['checked_directions'])} are complete; "
                         f"{items(coverage['unchecked_directions'])} remain unchecked.")
        else:
            lines.append('The earlier page is only a partial list; the failed page adds no members or completeness evidence.')
        lines.append('Defer because the requested neighbor collection remains incomplete.')
        return ' '.join(lines)
    if decision['reason_code'] == 'DIRECTION_UNAVAILABLE':
        return (f"Layer {request['layer_id']} is undirected, so the requested {request['direction']} "
                'direction is undefined. Defer for a compatible direction before calling a graph tool.')
    if call is not None:
        arguments = call['arguments']
        coverage = turn['missing_work']['coverage']
        if coverage and coverage['checked_directions']:
            lines.append(f"Reuse {items(e for o in graph for e in evidence_ids(o))} for completed directions "
                         f"{items(coverage['checked_directions'])}; {arguments['direction']} still needs its own list.")
        if arguments['cursor'] is not None:
            preceding = [o for o in graph if (o['result'].get('collection') or {}).get('next_cursor') == arguments['cursor']]
            require(bool(preceding), 'next cursor lacks a visible predecessor')
            lines.append(f"Page {items(evidence_ids(preceding[-1]))} has a next_cursor, so the complete "
                         f"{arguments['direction']} list is not finished. Follow that exact cursor with get_neighbors.")
        else:
            for record in records:
                observation = record['observation']
                if observation['operation'] != 'get_neighbors' or observation['status'] == 'error':
                    continue
                source = observation['arguments']
                if source['direction'] != arguments['direction'] and request['direction'] != 'both':
                    lines.append(f"The saved {source['direction']} list {items(evidence_ids(observation))} "
                                 f"does not establish the requested {arguments['direction']} neighbors.")
                elif source['direction'] == arguments['direction'] and (observation['result'].get('collection') or {}).get('complete') is False:
                    lines.append(f"The bounded list {items(evidence_ids(observation))} omits unseen neighbors, "
                                 'so it cannot answer this complete request.')
            need = 'complete list' if arguments['mode'] == 'complete' else f"first {arguments['top_k']} neighbors in native weight/ID order"
            lines.append(f"Use get_neighbors for the {need} of {arguments['gene_id']} in "
                         f"{arguments['layer_id']}, direction {arguments['direction']}.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    values = [result.get('incoming'), result.get('outgoing')] if result['direction'] == 'both' else [result]
    missing = False
    for value in values:
        if value is None:
            continue
        lines.extend(collection_text(value, request, graph))
        missing |= bool(value['missing_gene_ids'])
    if missing:
        lines.append('Defer because multiplex membership is missing; an unavailable list is not an empty list.')
    else:
        if result['direction'] == 'both':
            require(result['coverage']['unchecked_directions'] == [], 'compound request lacks direction coverage')
            lines.append('Both directions are checked; keep their native lists and counts separate.')
        require(decision['kind'] in ('stop', 'continue'), 'unsupported terminal decision')
        lines.append('The requested neighbor step is complete; continue with the later work requested by the user.'
                     if decision['kind'] == 'continue' else 'The evidence answers this standalone request; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    labels, transport = execution._acquisition_labels(row), execution._transport(row)
    key = fingerprint([asdict(task), observations, labels, transport])
    validate_row(row, context)
    if key not in cache:
        plan = compile_plan(task, observations, labels, context, bundle, transport)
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
