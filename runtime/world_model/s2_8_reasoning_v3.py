"""Short S2.8 reasoning from visible native evidence, for every retained type.

The user authorized protected-type reasoning changes on 2026-11-19. Historical
authoring guards remain intact; the additional routes retain native validation.
"""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_8_trace_rollout_v2 as execution
from . import s2_8_trace_validation_v2 as validation
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_corpus import _failure
from .s2_degrees import percentile, hub_like
from .s2_trace_plan_v2 import TraceTask, _interpretation, _identity_summary, _inventory, _outcome
from .s2_trace_policy_v2 import decide
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.8.{n}' for n in (*range(1, 29), 31))
VERSION = 'mentor-rl-s2-8-reasoning-plan-v3'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def prepare_context(baseline, bundle):
    context = execution.prepare_context(baseline, bundle)
    context['_rollout_inputs'] = context['_pilot_inputs']
    return context


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.8'
            and meta['split'] == 'train', 'v3 S2.8 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    request = deepcopy(meta['request'])
    require(set(request) == execution.LITERAL_FIELDS, 'literal degree fields changed')
    harness = json.loads(messages[1]['content'])
    arguments = {'gene_id': request.pop('gene'), **request}
    task = TraceTask(meta['catalog_case_id'], arguments, framing=meta['framing'], split='train',
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    return task, deepcopy(harness['observations'])


def _transport_plan(task, observations, labels, context, bundle):
    """Execute protected terminal-failure/recovered-retry schedules explicitly."""
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.8', 'answer_fields': spec['result']['root_fields']}
    public = context['_pilot_executor'].public
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied',
                'observation': deepcopy(o)} for o in observations]
    faults = [None] if task.case_id == 'S2.8.24' else [1]
    events, turns, failures = [], [], 0
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = decide('S2.8', public, data['request'], data['options'], visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        arithmetic, equivalence = execution._arithmetic_proof(data, public, records, proof)
        turns.append({'index': index, 'request_interpretation': _interpretation(data),
            'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
            'identities': _identity_summary(data, visible),
            'evidence_inventory': _inventory(records, used, public.graph_version), 'policy_entrypoint': proof.entrypoint,
            'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                             'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
            'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
            'derivations': arithmetic, 'direction_equivalence_proof': equivalence, 'decision': decision,
            'partial_degree_proof': execution._partial_degree(data, public, records, proof)})
        if call is None:
            terminal = execution._terminal(data, proof, decision, events)
            break
        require(call['name'] == 'get_degree' and index < len(labels), 'undeclared degree acquisition')
        label = labels[index]
        if index < len(faults):
            require(label is None, 'failure has a successful evidence label')
            response = _failure(faults[index])
        else:
            require(task.case_id == 'S2.8.25' and index == 1 and isinstance(label, str), 'retry schedule changed')
            response = context['_rollout_degree_runtime'].get_degree(**call['arguments'], evidence_id=label)
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        identity = fingerprint(observation)
        records.append({'record_id': identity, 'available_at': index + 1, 'origin': 'tool', 'observation': observation})
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': response, 'record_id': identity})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'acquisition count changed')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
        'execution_source': deepcopy(context['_rollout_source_replay'].receipt), 'records': records,
        'turns': turns, 'tool_events': events, 'terminal': terminal, 'acquisition_labels': labels,
        'faults': {'get_degree': faults}}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _diagnostic_plan(task, row, context, bundle):
    """A withheld layer catalogue requires the unchanged native resolver call."""
    active = json.loads(row['messages'][1]['content'])['active_graph']
    require('layers' not in active, 'diagnostic route requires a withheld catalogue')
    spec = get_case_spec(bundle, task.case_id)
    call = {'name': 'get_degree', 'arguments': deepcopy(task.request)}
    response = context['_rollout_degree_runtime'].get_degree(
        **call['arguments'], evidence_id='unused_rejected_degree_request')
    require(response['status'] == 'not_found' and not response['provenance']['graph'], 'unexpected scope diagnostic')
    observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
    record = {'record_id': fingerprint(observation), 'available_at': 1, 'origin': 'tool', 'observation': observation}
    literal = {'gene': task.request['gene_id'], **{k: deepcopy(v) for k, v in task.request.items() if k != 'gene_id'}}
    from .s2_8_corpus import _blocked_result
    terminal = {'status': response['status'], 'provenance': deepcopy(response['provenance']),
        'result': _blocked_result(literal, response['result']['issue_code'], [], call['arguments']),
        'continuation_decision': 'defer', 'blocked_reason_required': True}
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']),
        'task': {**asdict(task), 'family': 'S2.8', 'answer_fields': spec['result']['root_fields']},
        'visible_active_graph': active, 'records': [record],
        'turns': [{'index': 0, 'visible_record_ids': []}, {'index': 1, 'visible_record_ids': [record['record_id']]}],
        'tool_events': [{'turn_index': 0, 'call': call, 'response': response, 'record_id': record['record_id']}],
        'terminal': terminal}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _bounded_total_proof(plan, turn):
    """Bind the exact total of one native list to the corresponding degree."""
    result = turn['result']
    require(result is not None and result['request_kind'] == 'degree_only'
            and result['rank_support'] is None and len(result['resolved_layer_ids']) == 1,
            'authoritative-total degree must cover one native layer without rank')
    layer = result['resolved_layer_ids'][0]
    flags = {item['layer_id']: item['directed'] for item in plan['public_graph']['layers']}
    for record in plan['records']:
        if record['available_at'] > turn['index'] or record['record_id'] not in turn['used_record_ids']:
            continue
        observation = record['observation']
        if observation['operation'] != 'get_neighbors':
            continue
        value, args = observation['result'], observation['arguments']
        collection = value['collection']
        compatible_direction = (args['direction'] == result['direction'] or
                                flags[layer] is False and {args['direction'], result['direction']} <= {'incident', 'undirected'})
        require(args['gene_id'] == result['gene_id'] and args['multiplex_id'] == result['multiplex_id']
                and args['layer_id'] == layer and compatible_direction
                and all(p['graph_version'] == plan['public_graph']['graph_version'] for p in observation['provenance']['graph'])
                and type(collection['total_count']) is int and collection['total_count'] == result['degree']
                and collection['returned_count'] == len(value['neighbors']) <= collection['total_count']
                and not value['missing_gene_ids'] and not value['not_in_layer_gene_ids'],
                'authoritative neighbor total does not prove the requested degree')
        return {'record_id': record['record_id'], 'source_field': '/result/collection/total_count',
                'output_field': '/degree', 'value': collection['total_count'],
                'layer_id': layer, 'gene_id': result['gene_id'], 'direction': result['direction']}
    raise ValueError('degree lacks a visible authoritative total')


def validate_execution(plan, row, context, bundle):
    """Retain native replay and independently inspect every newly editable prefix."""
    execution._validate_source_row(row, context)
    require(plan['plan_id'] == fingerprint({k: v for k, v in plan.items() if k != 'plan_id'}), 'plan identity changed')
    supplied = json.loads(row['messages'][1]['content'])['observations']
    identities = [fingerprint(o) for o in supplied]
    if len(identities) != len(set(identities)):
        require(plan['case_id'] == 'S2.8.10' and plan['supplied_record_ids'] == identities
                and [r['record_id'] for r in plan['records'] if r['origin'] == 'supplied'] == list(dict.fromkeys(identities)),
                'repeated acquisitions are not bound to the literal supplied context')
    if plan['case_id'] in execution.CASE_IDS:
        validation.validate_rollout_plan(plan, context, bundle)
    elif plan['case_id'] == 'S2.8.28':
        require('layers' not in plan['visible_active_graph'] and len(plan['records']) == 1
                and plan['records'][0]['available_at'] == 1, 'scope diagnostic reveals future evidence')
        event = plan['tool_events'][0]
        expected = context['_rollout_degree_runtime'].get_degree(
            **plan['task']['request'], evidence_id='unused_rejected_degree_request')
        require(event['call'] == {'name': 'get_degree', 'arguments': plan['task']['request']}
                and event['response'] == expected, 'scope diagnostic differs from native replay')
    else:
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
            used = list(dict.fromkeys(fingerprint(o) for o in proof['used_observations']))
            require(turn['visible_record_ids'] == [r['record_id'] for r in visible]
                    and turn['used_record_ids'] == used
                    and encoded(turn['result']) == encoded(proof['result'])
                    and encoded(turn['provenance']) == encoded(proof['provenance'])
                    and turn['missing_work']['coverage'] == proof['coverage'], 'unsupported degree prefix')
            previous = plan['tool_events'][index - 1] if index else None
            require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'incorrect degree decision')
            call = proof['next_call'] if turn['decision']['kind'] in ('call', 'retry') else None
            require(call == turn['missing_work']['next_call'], 'incorrect degree acquisition')
            if plan['case_id'] == 'S2.8.12':
                require(turn['authoritative_total_proof'] == _bounded_total_proof(plan, turn),
                        'authoritative total binding changed')
            else:
                validation._arithmetic(plan['task'], plan['public_graph'], visible, proof, turn)
            validation._partial_degree(plan['task'], plan['public_graph'], visible, proof, turn['partial_degree_proof'])
            if call is not None:
                event = plan['tool_events'][index]
                require(call == event['call'], 'required call changed')
                failures = failures + 1 if event['response']['status'] == 'error' else 0
    target = row['messages'][-1]['content']
    require(all(encoded(plan['terminal'][k]) == encoded(target[k]) for k in
                ('status', 'result', 'provenance', 'continuation_decision'))
            and plan['terminal']['blocked_reason_required'] == bool(target['blocked_reason']), 'degree target changed')
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'degree trajectory changed')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def scope_text(request):
    scope = request['layer_scope']
    return (items(scope['layer_ids']) if scope['kind'] == 'layers' else
            f"all {scope['layer_family']} layers" if scope.get('layer_family') else 'all declared layers')


def _statistics(proof, records):
    """Show member operands for derived counts, cite direct measurements compactly."""
    result = proof['result']
    if result is None:
        return []
    arithmetic = proof.get('direction_equivalence_proof') or proof
    nodes = arithmetic['derivations']
    used = [r['observation'] for key, r in records.items() if key in proof['used_record_ids']]
    lines = []
    unions = [node for node in nodes if node['operation'] == 'set_union']
    if unions:
        for observation in used:
            if observation['operation'] != 'get_neighbors':
                continue
            value, args = observation['result'], observation['arguments']
            members = [n['gene_id'] for n in value['neighbors']]
            require(len(members) == value['collection']['returned_count'], 'neighbor member count changed')
            lines.append(f"{items(evidence_ids(observation))} lists {items(members)} for {args['layer_id']}/{args['direction']}.")
        union = unions[-1]
        members = sorted(set().union(*(set(i['value']) for i in union['inputs'])))
        require(members == union['output'] and len(members) == result['degree'], 'union members disagree with degree')
        lines.append(f"The complete lists give the distinct union {items(members)}, so degree={len(members)}.")
    else:
        measurements = [n for n in nodes if n['operation'] == 'measured_value' and n['output_path'] == '/degree']
        if measurements:
            node = measurements[0]
            observation = records[node['inputs'][0]['source']]['observation']
            require(node['output'] == result['degree'], 'measured degree changed')
            lines.append(f"{items(evidence_ids(observation))} reports degree={result['degree']} for "
                         f"{result['gene_id']} over {items(result['resolved_layer_ids'])}, direction {result['direction']}.")
        elif type(result['degree']) is int:
            totals = [o for o in used if o['operation'] == 'get_neighbors'
                      and o['result']['collection']['total_count'] == result['degree']]
            if totals:
                observation = totals[0]
                members = [n['gene_id'] for n in observation['result']['neighbors']]
                lines.append(f"{items(evidence_ids(observation))} displays {items(members)} and explicitly reports "
                             f"total_count={result['degree']}; use that exact total as the degree.")
            elif not result['resolved_layer_ids']:
                require(result['degree'] == 0, 'empty scope has nonzero degree')
                lines.append('The family resolves to no layers: the neighbor union is [], so degree=0.')
            else:
                require(result['degree'] == 0 and result['membership']['present_in_scope'] is False,
                        'degree lacks a visible count or measurement')
                lines.append(f"{items(e for o in used for e in evidence_ids(o))} establishes absence from the selected layers; "
                             'their neighbor union is [], so degree=0.')
    rank = result.get('rank_support')
    if rank is not None:
        lower, equal, population = (rank[k] for k in ('lower_degree_count', 'equal_degree_count', 'population_count'))
        histogram = next((n for n in nodes if n['operation'] == 'rank_from_histogram'), None)
        if histogram:
            degree, rows = histogram['inputs'][0]['value'], histogram['inputs'][1]['value']
            below = [[r['degree'], r['node_count']] for r in rows if r['degree'] < degree]
            tied = [[r['degree'], r['node_count']] for r in rows if r['degree'] == degree]
            require(sum(v[1] for v in below) == lower and sum(v[1] for v in tied) == equal
                    and sum(r['node_count'] for r in rows) == population, 'histogram rank counts changed')
            source = records[histogram['inputs'][1]['source']]['observation']
            require(source['result']['population_count'] == population, 'measured histogram population changed')
            lines.append(f"The complete histogram {items(evidence_ids(source))} has lower-degree frequency pairs "
                         f"{items(below)} and equal-degree pairs {items(tied)}; summing these gives "
                         f"L={lower}, E={equal}. The histogram reports population N={population}.")
        else:
            node = next(n for n in nodes if n['operation'] == 'measured_value' and n['output_path'] == '/rank_support')
            source = records[node['inputs'][0]['source']]['observation']
            require(node['output'] == rank, 'rank measurement changed')
            lines.append(f"The exact rank support in {items(evidence_ids(source))} is L={lower}, E={equal}, N={population}.")
        threshold = result['hub_policy']['threshold_percentile']
        require(percentile(rank) == result['degree_percentile'] and hub_like(rank, threshold) == result['hub_like'],
                'percentile or exact threshold changed')
        if population == 1:
            lines.append(f"For N=1 the percentile is 50; 50 {'>=' if result['hub_like'] else '<'} {threshold}, "
                         f"so hub_like={str(result['hub_like']).lower()}.")
        else:
            numerator, denominator = 100 * (2 * lower + equal - 1), 2 * (population - 1)
            lines.append(f"The percentile is 100*(2*{lower}+{equal}-1)/(2*({population}-1))="
                         f"{numerator}/{denominator}, displayed as {result['degree_percentile']:.6f}. "
                         f"Compare exactly: {numerator} {'>=' if result['hub_like'] else '<'} "
                         f"{threshold}*{denominator}={threshold * denominator}; "
                         f"hub_like={str(result['hub_like']).lower()}.")
    return lines


def render_turn(plan, index):
    turn, request = plan['turns'][index], plan['task']['request']
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    require(turn['visible_record_ids'] == list(records), 'future evidence in degree prefix')
    if plan['case_id'] == 'S2.8.28':
        if index == 0:
            return (f"The visible context has no layer catalogue to resolve {scope_text(request)}. "
                    'Call get_degree with the requested scope to resolve it.')
        response = next(iter(records.values()))['observation']
        return (f"get_degree reports {response['result']['issue_code']} for {scope_text(request)}. "
                'Retain the rejected arguments and defer for a valid layer; no degree or hub statistic was measured.')
    decision, call = turn['decision'], turn['missing_work']['next_call']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"The registry maps {identity['literal']} to {identity['gene_id']} "
                             f"in {items(identity['registry_evidence_ids'])}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"get_degree failed with {last['response']['error_code']}; its response permits one retry. "
                'Repeat the same call with unchanged arguments.')
    proof = turn if turn['result'] is not None else turn['partial_degree_proof']
    if proof:
        lines.extend(_statistics(proof, records))
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        lines.append(f"get_degree failed with {last['response']['error_code']} and has no remaining retry allowance. "
                     'Defer because the requested statistic is still incomplete.')
        return ' '.join(lines)
    if turn['missing_work']['issue_code'] == 'DIRECTION_UNAVAILABLE':
        return (f"Direction {request['direction']} is unavailable for {scope_text(request)}. "
                'Defer for a compatible direction before calling get_degree.')
    issue = turn['missing_work']['issue_code']
    if issue in ('NO_MULTIPLEX_MEMBERSHIP', 'EMPTY_REFERENCE_POPULATION', 'OUTSIDE_REFERENCE_POPULATION'):
        ids = items(e for key, record in records.items() if key in turn['used_record_ids']
                    for e in evidence_ids(record['observation']))
        if issue == 'NO_MULTIPLEX_MEMBERSHIP':
            lines.append(f"{ids} marks {request['gene_id']} outside the multiplex. "
                         'Its degree and rank are unavailable; defer rather than report a measured zero.')
        elif issue == 'EMPTY_REFERENCE_POPULATION':
            lines.append(f"{ids} resolves {scope_text(request)} to no layers. The reference population is empty, "
                         'so no percentile or hub label exists. Retain the known degree and defer the hub evaluation.')
        else:
            lines.append(f"{ids} places {request['gene_id']} outside the selected layer population. "
                         'Retain degree=0, but defer because a percentile and hub label require population membership.')
        return ' '.join(lines)
    if call is not None:
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
        if proof:
            lines.append('The degree is known, but these observations do not supply its population rank.')
        else:
            for record in records.values():
                observation = record['observation']
                value = observation.get('result') or {}
                if observation['operation'] == 'get_neighbors' and value['collection']['total_count'] is None:
                    members = [n['gene_id'] for n in value['neighbors']]
                    lines.append(f"{items(evidence_ids(observation))} lists only {items(members)} with an unknown full total; "
                                 'that prefix does not determine the exact degree.')
            directional = [r['observation'] for r in records.values() if r['observation']['operation'] == 'get_degree'
                           and r['observation'].get('result') and r['observation']['arguments']['direction'] in ('in', 'out')]
            if request['direction'] == 'incident' and {o['arguments']['direction'] for o in directional} == {'in', 'out'}:
                for observation in directional:
                    lines.append(f"{items(evidence_ids(observation))} reports {observation['arguments']['direction']} "
                                 f"degree={observation['result']['degree']}.")
                lines.append('These are directional totals, not the required distinct incident union; acquire that union directly.')
        args = call['arguments']
        need = 'degree and exact population rank' if args['request_kind'] == 'degree_and_hub' else 'exact degree'
        lines.append(f"Use get_degree for the {need} of {args['gene_id']} over {scope_text(args)}, direction {args['direction']}.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, f"terminal degree lacks a result: {plan['case_id']} {decision}")
    membership = result['membership']
    if membership['present_in_multiplex'] is False:
        ids = items(e for key, record in records.items() if key in turn['used_record_ids']
                    for e in evidence_ids(record['observation']))
        lines.append(f"{ids} marks {result['gene_id']} outside the multiplex. "
                     'Its degree and rank are unavailable; defer rather than report a measured zero.')
    elif decision['kind'] == 'defer':
        lines.append('The selected scope has no population membership for this gene, so its percentile and hub label '
                     'are unavailable. Retain the known degree and defer the hub evaluation.')
    elif decision['kind'] == 'continue':
        lines.append('The requested degree step is complete; continue with the later work requested by the user.')
    else:
        require(decision['kind'] == 'stop', 'unsupported degree completion')
        lines.append('This supplies the requested statistic; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    execution._validate_source_row(row, context)
    labels = [] if task.case_id == 'S2.8.28' else execution._acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels])
    if key not in cache:
        identities = [fingerprint(o) for o in observations]
        unique = list({fingerprint(o): o for o in observations}.values())
        require(len(unique) == len(observations) or task.case_id == 'S2.8.10',
                'unexpected duplicate acquisition outside matching-context case')
        if task.case_id == 'S2.8.28':
            plan = _diagnostic_plan(task, row, context, bundle)
        elif task.case_id in ('S2.8.24', 'S2.8.25'):
            plan = _transport_plan(task, observations, labels, context, bundle)
        else:
            plan = execution.compile_plan(task, unique, labels, context, bundle)
        if len(unique) != len(observations):
            plan['schema_version'] = VERSION
            plan['supplied_record_ids'] = identities
            plan['plan_id'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_id'})
        if task.case_id == 'S2.8.12':
            plan['schema_version'] = VERSION
            for turn in plan['turns']:
                turn['authoritative_total_proof'] = _bounded_total_proof(plan, turn)
            plan['plan_id'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_id'})
        validate_execution(plan, row, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'degree assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan
