"""Evidence-dependent S2.2 reasoning for all retained v1 training types."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_2_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.2.{n}' for n in range(1, 23))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.2'
            and meta['split'] == 'train', 'v3 S2.2 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    harness = json.loads(messages[1]['content'])
    request = {'multiplex_id': harness['active_graph']['multiplex_id'],
               'gene_ids': deepcopy(meta.get('input_genes', meta['gene_ids'])),
               **{k: deepcopy(meta[k]) for k in ('layer_scope', 'edge_query', 'mode', 'top_k')}}
    return TraceTask(meta['catalog_case_id'], request, framing=meta['framing'], split='train',
                     workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None), \
        deepcopy(harness['observations']), 'layers' in harness['active_graph']


def compile_plan(task, observations, labels, inventory, context, bundle):
    if task.case_id not in ('S2.2.15', 'S2.2.17'):
        return execution.compile_plan(task, observations, labels, inventory, context, bundle)
    # The two formerly protected failure cases retain native partial coverage.
    # The historical v2 route did not author these cases or their fault schedules.
    from .s2_corpus import _failure
    from .s2_2_corpus import _proofs, _coverage
    from .s2_multiplex import MultiplexRuntime
    require(inventory, 'retained S2.2 rows require their public layer inventory')
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.2', 'answer_fields': spec['result']['root_fields']}
    executor = context['_rollout_executor']
    public = executor.public
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied',
                'observation': deepcopy(o)} for o in observations]
    faults = {'get_edge_layers': [None] if task.case_id == 'S2.2.15' else [1, 0]}
    events, turns, failures = [], [], 0
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = execution.decide('S2.2', public, data['request'], data['options'], visible)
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
                      'derivations': execution._layer_derivations(data, public, records, proof), 'decision': decision})
        if call is None:
            terminal = execution._terminal(data, proof, decision, events, records)
            runtime = MultiplexRuntime(public)
            rows, _, source_used, provenance = _proofs(runtime, data['request'], visible)
            terminal['result']['partial_results'] = deepcopy(source_used)
            terminal['result']['coverage'] = _coverage(runtime, data['request'], rows)
            terminal['provenance'] = deepcopy(provenance)
            break
        require(len(events) < len(labels), 'source policy requested an undeclared acquisition')
        label = labels[len(events)]
        require(label is None, 'failed acquisition has an evidence label')
        response = _failure(faults['get_edge_layers'][len(events)])
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1,
                  'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response),
                       'record_id': record['record_id']})
        failures += 1
    require(len(events) == len(labels), 'execution omitted original acquisitions')
    plan = {'schema_version': execution.VERSION, 'case_id': task.case_id,
            'case_spec_bundle_id': bundle['bundle_id'], 'baseline_case_sha256': fingerprint(spec['baseline']),
            'task': data, 'public_graph': public.to_dict(), 'execution_source': deepcopy(executor.receipt),
            'records': records, 'tool_events': events, 'turns': turns, 'terminal': terminal,
            'acquisition_labels': deepcopy(labels), 'faults': faults, 'public_layer_inventory_available': inventory}
    plan['plan_id'] = fingerprint(plan)
    return plan


def validate_execution(plan, row, context, bundle):
    execution._validate_source_row(row, context)
    if plan['case_id'] in execution.CASE_IDS:
        from .s2_2_trace_validation_v2 import validate_rollout_plan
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


def scope_text(scope):
    return (items(scope['layer_ids']) if scope['kind'] == 'layers' else
            'all registered ' + scope['layer_family'] + ' layers' if scope['layer_family'] else 'all registered layers')


def render_turn(plan, index):
    """Explain the needed scope and predicate without reading later evidence."""
    from .s2_multiplex import MultiplexRuntime
    from .s2_trace_validation_semantics_v2 import metadata_graph
    task, turn = plan['task'], plan['turns'][index]
    request, decision = task['request'], turn['decision']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    used = [r['observation'] for r in records if r['record_id'] in turn['used_record_ids']
            and r['observation']['status'] != 'error']
    graph = [o for o in used if not o['operation'].startswith('lookup_human_')]
    call = turn['missing_work']['next_call']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"Registry evidence {items(identity['registry_evidence_ids'])} maps "
                             f"{identity['literal']} to {identity['gene_id']}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The get_edge_layers call failed with {last['response']['error_code']} and grants one retry. "
                'Repeat all six arguments unchanged; keep the earlier checked layer evidence.')
    if decision['reason_code'] == 'DIRECTION_UNAVAILABLE':
        undirected = [layer['layer_id'] for layer in plan['public_graph']['layers'] if not layer['directed']]
        return (f"The {request['edge_query']} predicate needs directed layers, but the requested "
                f"{scope_text(request['layer_scope'])} include undirected layers {items(undirected)}. "
                'Defer for a compatible scope or predicate before calling a graph tool.')
    runtime = MultiplexRuntime(metadata_graph(plan['public_graph']))
    selected = list(runtime.resolve_scope(request['layer_scope'], request['edge_query']))
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        remaining = list(runtime.resolve_scope(last['call']['arguments']['layer_scope'], request['edge_query']))
        checked = [layer for layer in selected if layer not in remaining]
        lines.append(f"The required scan failed with {last['response']['error_code']} and has no remaining retry allowance.")
        lines.append(f"Retain {items(e for o in graph for e in evidence_ids(o))} for checked layers {items(checked)}; "
                     f"{items(remaining)} remain unchecked. The failed batch adds no negative observations or total count. Defer.")
        return ' '.join(lines)
    if call is not None:
        arguments = call['arguments']
        remaining = list(runtime.resolve_scope(arguments['layer_scope'], arguments['edge_query']))
        checked = [layer for layer in selected if layer not in remaining]
        if graph:
            lines.append(f"Reuse {items(e for o in graph for e in evidence_ids(o))} for checked layers {items(checked)}.")
            if any((o['result'].get('collection') or {}).get('complete') is False for o in graph):
                lines.append('The saved bounded output does not finish the requested complete layer scan.')
        mode = ('complete supporting-layer list' if arguments['mode'] == 'complete' else
                f"first {arguments['top_k']} qualifying layers in manifest order" if arguments['mode'] == 'top_k'
                else 'existence of a qualifying layer')
        pair = items(arguments['gene_ids'])
        lines.append(f"Use get_edge_layers to check {arguments['edge_query']} for {pair} over "
                     f"{scope_text(arguments['layer_scope'])}, obtaining the {mode}.")
        if arguments['edge_query'] == 'source_to_target':
            lines.append(f"Keep the requested arrow {arguments['gene_ids'][0]} -> {arguments['gene_ids'][1]}.")
        elif arguments['edge_query'] == 'both_directions':
            lines.append('A layer qualifies only when both ordered arrows exist.')
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    ids = items(e for o in graph for e in evidence_ids(o))
    if result['missing_gene_ids']:
        return (f"Evidence {ids} places {items(result['missing_gene_ids'])} outside the multiplex. "
                'Keep edge existence, supporting layers and the count null; defer because the pair lacks required membership.')
    coverage = result['coverage']
    lines.append(f"Evidence {ids} settles {request['edge_query']} in {items(coverage['checked_layer_ids'])}.")
    for layer in result['layer_results']:
        if layer['edges']:
            edges = items((' -> ' if layer['directed'] else ' -- ').join(edge['gene_ids']) +
                          f" (weight {edge['weight']})" for edge in layer['edges'])
            lines.append(f"{layer['layer_id']} records {edges}.")
            if len(layer['edges']) > 1:
                lines.append('These reciprocal arrows retain separate weights but count as one supporting layer.')
            elif request['edge_query'] == 'both_directions' and layer['edge_exists'] is False:
                lines.append('Only one arrow is present; this layer fails the requirement for both directions.')
        elif layer['not_in_layer_gene_ids']:
            lines.append(f"{items(layer['not_in_layer_gene_ids'])} is absent from {layer['layer_id']}, "
                         'so that layer does not qualify.')
        elif layer['edge_exists'] is False:
            lines.append(f"The checked orientations in {layer['layer_id']} do not satisfy {request['edge_query']}.")
    positives = [layer['layer_id'] for layer in result['layer_results'] if layer['edge_exists'] is True]
    displayed = positives[:request['top_k']] if request['mode'] == 'top_k' else positives
    require(result['supporting_layer_ids'] == displayed, 'supporting layers disagree with native predicates')
    lines.append(f"Qualifying layers in manifest order are {items(positives)}.")
    if displayed != positives:
        lines.append(f"Apply K={request['top_k']} to return {items(displayed)}.")
    lines.append(f"Counting the returned distinct layers gives returned_count={len(displayed)}.")
    if result['supporting_layer_count'] is None:
        lines.append(f"Layers {items(coverage['unchecked_layer_ids'])} remain unchecked, so the full supporting-layer count stays null.")
    else:
        require(not coverage['unchecked_layer_ids'] and result['supporting_layer_count'] == len(positives),
                'exact supporting-layer count lacks exhaustive evidence')
        lines.append(f"Every requested layer is checked, so the exact supporting-layer count is {len(positives)}.")
    if result['edge_exists_any_layer']:
        require(bool(positives), 'existence lacks a positive witness')
        lines.append('A qualifying layer witnesses edge_exists_any_layer=true.')
    else:
        require(not positives and not coverage['unchecked_layer_ids'], 'negative existence lacks complete coverage')
        lines.append('Every selected layer is negative, so edge_exists_any_layer=false.')
    collection = result['collection']
    if collection is not None:
        require(collection['returned_count'] == len(displayed), 'returned count disagrees')
        if collection['total_count'] is None:
            lines.append('The bounded output does not disclose the full total; total_count remains null.')
        else:
            require(collection['total_count'] == len(positives), 'collection total disagrees')
    if request['mode'] == 'exists' and coverage['unchecked_layer_ids']:
        lines.append('The positive witness settles this existence request without scanning the remaining layers.')
    elif request['mode'] == 'top_k':
        lines.append(f"The requested bound K={request['top_k']} is satisfied in manifest order.")
    require(decision['kind'] in ('stop', 'continue'), 'unsupported terminal decision')
    lines.append('The requested layer-edge step is complete; continue with the later work requested by the user.'
                 if decision['kind'] == 'continue' else 'The evidence answers this standalone request; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations, inventory = literal_task(row)
    labels = execution._acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels, inventory])
    execution._validate_source_row(row, context)
    if key not in cache:
        plan = compile_plan(task, observations, labels, inventory, context, bundle)
        validate_execution(plan, row, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan
