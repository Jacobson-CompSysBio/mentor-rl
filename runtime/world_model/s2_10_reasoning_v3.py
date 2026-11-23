"""Visible-evidence component reasoning for every retained S2.10 type.

Protected-type reasoning changes were authorized by the user on 2026-11-19.
Native targets and historical authoring guards remain unchanged.
"""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_10_trace_rollout_v2 as execution
from . import s2_10_trace_validation_v2 as validation
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_components import components
from .s2_corpus import _failure
from .s2_multiplex import SelectionError
from .s2_trace_plan_v2 import _identity_summary, _inventory, _outcome
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.10.{n}' for n in range(1, 35))
VERSION = 'mentor-rl-s2-10-reasoning-plan-v3'
prepare_context = execution.prepare_context


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    meta = row['metadata']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.10'
            and meta['split'] == 'train', 'v3 S2.10 accepts retained training types only')
    require([m['role'] for m in row['messages'][:3]] == ['system', 'harness', 'user'], 'unexpected component prefix')
    harness = json.loads(row['messages'][1]['content'])
    request = deepcopy(meta['request'])
    require(set(request) == {'genes', 'multiplex_id', 'layer_id', 'connectivity_kind', 'require_all_in_layer'},
            'literal component fields changed')
    options = {'require_all_in_layer': request.pop('require_all_in_layer'),
               'membership_first': harness.get('acquisition_policy') == 'membership_first'}
    request['gene_ids'] = request.pop('genes')
    task = execution.ComponentTask(meta['catalog_case_id'], request, options=options,
        question_kind=meta['question_kind'], framing=meta['framing'], split='train',
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    return task, deepcopy(harness['observations'])


def _transport_plan(task, observations, labels, context, bundle, transport):
    """The protected symbol-context case has one terminal graph failure."""
    require(task.case_id == 'S2.10.34' and labels == [None], 'unexpected protected transport route')
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.10', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied', 'observation': deepcopy(o)}
               for o in dict((fingerprint(o), o) for o in observations).values()]
    turns, events = [], []
    for index in range(2):
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = execution._policy(data, public, visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, index)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        nodes, projection = execution._projection_proof(data, public, records, proof,
                                                        execution._arithmetic(data, public, records, proof))
        turns.append({'index': index, 'request_interpretation': execution._request_interpretation(data),
            'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
            'identities': _identity_summary(data, visible), 'evidence_inventory': _inventory(records, used, public.graph_version),
            'policy_entrypoint': proof.entrypoint, 'missing_work': {'next_call': deepcopy(call),
                'coverage': deepcopy(proof.coverage), 'issue_code': decision['reason_code'] if index else proof.issue_code},
            'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
            'derivations': nodes, 'projection_proof': projection, 'decision': decision})
        if index:
            require(call is None and decision['status'] == 'error', 'terminal failure unexpectedly continued')
            break
        require(call is not None and call['name'] == 'induce_subgraph', 'required graph acquisition changed')
        response = _failure(None)
        observation = execution._as_observation(call, response)
        identity = fingerprint(observation)
        records.append({'record_id': identity, 'available_at': 1, 'origin': 'tool', 'observation': observation})
        events.append({'turn_index': 0, 'call': deepcopy(call), 'response': response, 'record_id': identity})
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
        'execution_source': deepcopy(context['_rollout_source_replay'].receipt), 'records': records,
        'turns': turns, 'tool_events': events, 'terminal': execution._terminal(data, proof, decision, events),
        'acquisition_labels': labels, 'faults': {'induce_subgraph': [None]}, 'transport': deepcopy(transport),
        'supplied_record_ids': [fingerprint(o) for o in observations]}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _diagnostic_plan(task, row, context, bundle, transport):
    active = json.loads(row['messages'][1]['content'])['active_graph']
    require('layers' not in active, 'scope resolver requires a withheld layer catalogue')
    spec = get_case_spec(bundle, task.case_id)
    args = {k: deepcopy(task.request[k]) for k in ('multiplex_id', 'layer_id', 'gene_ids')}
    args.update(mode='complete', top_k=None, cursor=None)
    call = {'name': 'induce_subgraph', 'arguments': args}
    response = execution._runtime(context, transport).induce_subgraph(**args, evidence_id='unused_rejected_component_scope')
    require(response['status'] == 'not_found' and not response['provenance']['graph'], 'unexpected component diagnostic')
    observation = execution._as_observation(call, response)
    identity = fingerprint(observation)
    literal = deepcopy(task.request)
    literal['genes'] = literal.pop('gene_ids')
    literal['require_all_in_layer'] = task.options['require_all_in_layer']
    from .s2_10_corpus import _blocked
    terminal = {'status': response['status'], 'provenance': deepcopy(response['provenance']),
        'result': _blocked(literal, response['result']['issue_code'], [], None, args),
        'continuation_decision': 'defer', 'blocked_reason_required': True}
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']),
        'task': {**asdict(task), 'family': 'S2.10', 'answer_fields': spec['result']['root_fields']},
        'visible_active_graph': active, 'transport': deepcopy(transport),
        'records': [{'record_id': identity, 'available_at': 1, 'origin': 'tool', 'observation': observation}],
        'turns': [{'index': 0, 'visible_record_ids': []}, {'index': 1, 'visible_record_ids': [identity]}],
        'tool_events': [{'turn_index': 0, 'call': call, 'response': response, 'record_id': identity}], 'terminal': terminal}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _missing_input(context, request, transport):
    require(request['gene_ids'] is None, 'missing-list diagnostic requires literal null')
    args = {k: request[k] for k in ('multiplex_id', 'layer_id', 'gene_ids')}
    args.update(mode='complete', top_k=None, cursor=None)
    try:
        execution._runtime(context, transport).validate_arguments(args)
    except SelectionError as error:
        require(error.issue_code == 'MISSING_GENES', 'native missing-list diagnostic changed')
        return {'status': error.status, 'issue_code': error.issue_code}
    raise ValueError('native validator accepted a missing list')


def _missing_input_plan(task, context, bundle, transport):
    diagnostic = _missing_input(context, task.request, transport)
    literal = deepcopy(task.request)
    literal['genes'] = literal.pop('gene_ids')
    literal['require_all_in_layer'] = task.options['require_all_in_layer']
    from .s2_10_corpus import _blocked
    spec = get_case_spec(bundle, task.case_id)
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']),
        'task': {**asdict(task), 'family': 'S2.10', 'answer_fields': spec['result']['root_fields']},
        'transport': deepcopy(transport), 'native_prerequisite_diagnostic': diagnostic,
        'records': [], 'turns': [{'index': 0, 'visible_record_ids': []}], 'tool_events': [],
        'terminal': {'status': diagnostic['status'], 'provenance': {'registry': [], 'graph': []},
            'result': _blocked(literal, diagnostic['issue_code'], [], None),
            'continuation_decision': 'defer', 'blocked_reason_required': True}}
    plan['plan_id'] = fingerprint(plan)
    return plan


def validate_execution(plan, row, context, bundle):
    execution._validate_source_row(row, context)
    require(plan['plan_id'] == fingerprint({k: v for k, v in plan.items() if k != 'plan_id'}), 'component plan identity changed')
    if plan['case_id'] in execution.CASE_IDS:
        validation.validate_rollout_plan(plan, context, bundle)
    elif plan['case_id'] == 'S2.10.30':
        require(plan['native_prerequisite_diagnostic'] == _missing_input(context, plan['task']['request'], plan['transport'])
                and not plan['records'] and not plan['tool_events'], 'local missing-list diagnostic changed')
    elif plan['case_id'] == 'S2.10.29':
        event = plan['tool_events'][0]
        args = {k: plan['task']['request'][k] for k in ('multiplex_id', 'layer_id', 'gene_ids')}
        args.update(mode='complete', top_k=None, cursor=None)
        expected = execution._runtime(context, plan['transport']).induce_subgraph(
            **args, evidence_id='unused_rejected_component_scope')
        require('layers' not in plan['visible_active_graph'] and len(plan['records']) == 1
                and plan['records'][0]['available_at'] == 1 and event['call'] == {'name': 'induce_subgraph', 'arguments': args}
                and event['response'] == expected, 'component scope diagnostic differs from visible native replay')
    else:
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
            require(turn['visible_record_ids'] == [r['record_id'] for r in visible]
                    and turn['used_record_ids'] == list(dict.fromkeys(fingerprint(o) for o in proof['used_observations']))
                    and encoded(turn['result']) == encoded(proof['result'])
                    and encoded(turn['provenance']) == encoded(proof['provenance'])
                    and turn['missing_work']['coverage'] == proof['coverage'], 'unsupported component prefix')
            previous = plan['tool_events'][index - 1] if index else None
            require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'incorrect component decision')
            call = proof['next_call'] if turn['decision']['kind'] in ('call', 'retry') else None
            require(call == turn['missing_work']['next_call'], 'incorrect component acquisition')
            validation._arithmetic(plan['task'], plan['public_graph'], visible, proof, turn)
            if call is not None:
                event = plan['tool_events'][index]
                require(event['call'] == call, 'required component call changed')
                failures = failures + 1 if event['response']['status'] == 'error' else 0
    target = row['messages'][-1]['content']
    require(all(encoded(plan['terminal'][k]) == encoded(target[k]) for k in
                ('status', 'result', 'provenance', 'continuation_decision'))
            and plan['terminal']['blocked_reason_required'] == bool(target['blocked_reason']),
            f"component target changed: {plan['case_id']} " + str({k: plan['terminal'][k] for k in
                ('status', 'result', 'provenance', 'continuation_decision') if encoded(plan['terminal'][k]) != encoded(target[k])}))
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'component trajectory changed')


def items(values):
    return '[' + ', '.join(items(v) if isinstance(v, list) else str(v) for v in values) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def _edge_pairs(observation):
    value, args = observation.get('result') or {}, observation['arguments']
    if observation['operation'] == 'get_edge':
        return [value['gene_ids']] if value.get('edge_exists') is True else []
    if observation['operation'] == 'induce_subgraph':
        return [e['gene_ids'] for e in value.get('edges', [])]
    if observation['operation'] == 'get_neighbors':
        return [[n['gene_id'], args['gene_id']] if args['direction'] == 'in' else [args['gene_id'], n['gene_id']]
                for n in value.get('neighbors', [])]
    return []


def render_turn(plan, index):
    turn, request = plan['turns'][index], plan['task']['request']
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    require(turn['visible_record_ids'] == list(records), 'future component evidence')
    if plan['case_id'] == 'S2.10.30':
        return 'The gene list is missing. Defer for the selected genes; null does not specify an empty component set.'
    if plan['case_id'] == 'S2.10.29':
        if index == 0:
            return (f"The layer catalogue is withheld, so {request['layer_id']} has not been resolved. "
                    'Call induce_subgraph for the requested layer and genes to resolve that scope.')
        observation = next(iter(records.values()))['observation']
        return (f"induce_subgraph reports {observation['result']['issue_code']} for {request['layer_id']}. "
                'Retain the rejected arguments and defer for a valid layer; no component partition was established.')
    used = [r['observation'] for key, r in records.items() if key in turn['used_record_ids']]
    decision, call = turn['decision'], turn['missing_work']['next_call']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"{items(identity['registry_evidence_ids'])} maps {identity['literal']} to {identity['gene_id']}.")
    if decision['kind'] == 'retry':
        event = plan['tool_events'][index - 1]
        return (f"{event['call']['name']} failed with {event['response']['error_code']}; its response permits one retry. "
                'Repeat the same call with unchanged arguments.')
    if decision['status'] == 'error':
        event = plan['tool_events'][index - 1]
        coverage = turn['missing_work']['coverage'] or {}
        lines.append(f"{event['call']['name']} failed with {event['response']['error_code']} and has no remaining retry allowance.")
        if used:
            lines.append(f"Retain evidence {items(e for o in used for e in evidence_ids(o))}.")
        if coverage.get('unchecked_gene_ids'):
            lines.append(f"Membership remains unchecked for {items(coverage['unchecked_gene_ids'])}.")
        lines.append('Defer because the requested component partition remains unresolved.')
        return ' '.join(lines)
    issue = turn['missing_work']['issue_code']
    if issue:
        if issue == 'CONNECTIVITY_KIND_REQUIRED':
            return f"The directed layer {request['layer_id']} needs a weak or strong connectivity rule. Defer for that choice."
        if issue == 'CONNECTIVITY_KIND_UNAVAILABLE':
            return f"Connectivity kind {request['connectivity_kind']} is unavailable for {request['layer_id']}. Defer for a compatible kind."
        if issue == 'MISSING_GENES':
            return 'The gene list is missing. Defer for the selected genes; null does not specify an empty component set.'
        if issue == 'MEMBERSHIP_PRECONDITION_UNSATISFIED':
            selected = {i['gene_id'] for i in turn['identities'] if i['gene_id'] is not None}
            excluded = sorted({gene for o in used for field in ('not_in_layer_gene_ids', 'missing_gene_ids')
                               for gene in (o.get('result') or {}).get(field, []) if gene in selected})
            require(excluded, 'failed all-members gate lacks visible excluded inputs')
            lines.append(f"Evidence {items(e for o in used for e in evidence_ids(o))} excludes {items(excluded)} "
                         'from the requested layer. This fails the explicit all-members requirement; defer before the later workflow step.')
        elif issue == 'UNRESOLVED_IDENTITY':
            unresolved = [i['literal'] for i in turn['identities'] if i['gene_id'] is None]
            lines.append(f"The registry has not resolved {items(unresolved)} to the required canonical input set. "
                         'Defer for identity resolution; an unresolved symbol is not an excluded graph node.')
        else:
            raise ValueError('unhandled component prerequisite: ' + issue)
        return ' '.join(lines)
    if call is not None:
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
        for record in records.values():
            observation = record['observation']
            if observation['operation'] == 'induce_subgraph' and observation['arguments']['layer_id'] != request['layer_id']:
                lines.append(f"{items(evidence_ids(observation))} describes {observation['arguments']['layer_id']}; "
                             f"the required partition is in {request['layer_id']}.")
        args = call['arguments']
        if call['name'].startswith('lookup_human_'):
            lines.append(f"Resolve {args['gene_symbol']} in the registry before selecting canonical graph nodes.")
        elif call['name'] == 'get_nodes_by_layer':
            lines.append(f"Use get_nodes_by_layer to establish membership of {items(args['gene_ids'])} in {args['layer_id']} "
                         'before deciding the component partition.')
        else:
            graph = [o for o in used if o['operation'] == 'induce_subgraph']
            if args.get('cursor') is not None:
                latest = graph[-1]
                lines.append(f"{items(evidence_ids(latest))} supplies edge pairs {items(_edge_pairs(latest))} and a next cursor. "
                             'Those edges do not yet settle the partition; follow the cursor.')
            elif graph:
                lines.append(f"The visible subgraph {items(e for o in graph for e in evidence_ids(o))} does not settle "
                             f"the {request['connectivity_kind']} partition for the selected inputs.")
            lines.append(f"Acquire the complete induced graph on {items(args['gene_ids'])} in {args['layer_id']} with induce_subgraph.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'component result is unavailable')
    arithmetic = turn['projection_proof'] or turn
    node = next(n for n in arithmetic['derivations'] if n['operation'] == 'component_partition')
    members, edges = [i['value'] for i in node['inputs']]
    groups = components(members, edges, result['connectivity_kind'])
    require(groups == node['output'] == result['components'] and members == result['layer_gene_ids'],
            'component members or edge partition changed')
    require(len(members) == result['layer_gene_count'] and len(groups) == result['component_count']
            == result['collection']['returned_count'] == result['collection']['total_count'], 'component counts changed')
    if used:
        lines.append(f"Evidence {items(e for o in used for e in evidence_ids(o))} establishes selected layer members {items(members)}.")
    else:
        require(not members, 'nonempty component membership lacks evidence')
        lines.append('The explicit input is [], so the selected layer members are [].')
    lines.append(f"This gives layer_gene_count={len(members)}.")
    discarded = sorted({tuple(pair) for o in used for pair in _edge_pairs(o) if not set(pair) <= set(members)})
    if discarded:
        lines.append(f"Discard edge pairs {items([list(p) for p in discarded])}: an endpoint is outside the selected layer members.")
    lines.append(f"The retained native edge pairs are {items(edges)}. "
                 f"Using {result['connectivity_kind']} connectivity gives components {items(groups)}, "
                 f"so component_count={len(groups)}.")
    bounded = any((o.get('result', {}).get('collection') or {}).get('complete') is False for o in used)
    if bounded and len(groups) == 1:
        lines.append('The visible edges already connect this entire member set under the requested rule; additional edges cannot split its component.')
    if result['not_in_layer_gene_ids']:
        lines.append(f"Exclude layer-absent inputs {items(result['not_in_layer_gene_ids'])}.")
    if result['missing_gene_ids']:
        lines.append(f"Exclude multiplex-missing inputs {items(result['missing_gene_ids'])}.")
    single = len(groups) == 1 and not result['not_in_layer_gene_ids'] and not result['missing_gene_ids']
    require(result['single_component'] == single, 'all-input component Boolean changed')
    lines.append(f"There {'is' if len(groups) == 1 else 'is not'} one projected group "
                 f"and {'some' if result['not_in_layer_gene_ids'] or result['missing_gene_ids'] else 'no'} requested inputs are excluded; "
                 f"single_component={str(single).lower()}.")
    lines.append('The requested component step is complete; continue with the later work requested by the user.'
                 if decision['kind'] == 'continue' else 'The partition satisfies this standalone request; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    execution._validate_source_row(row, context)
    labels, transport = execution._acquisition_labels(row), execution._transport(row)
    key = fingerprint([asdict(task), observations, labels, transport])
    if key not in cache:
        if task.case_id == 'S2.10.29':
            plan = _diagnostic_plan(task, row, context, bundle, transport)
        elif task.case_id == 'S2.10.30':
            plan = _missing_input_plan(task, context, bundle, transport)
        elif task.case_id == 'S2.10.34':
            plan = _transport_plan(task, observations, labels, context, bundle, transport)
        else:
            plan = execution.compile_plan(task, observations, labels, context, bundle, transport=transport)
        validate_execution(plan, row, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'component assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan
