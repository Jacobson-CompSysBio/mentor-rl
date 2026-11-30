"""Short singleton membership and claim reasoning for all retained S2.12 types."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_12_trace_rollout_v2 as execution
from . import s2_12_trace_validation_v2 as validation
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_corpus import _failure
from .s2_trace_plan_v2 import TraceTask, _identity_summary, _interpretation, _inventory, _outcome
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision
from .s2_trace_tools_v2 import FixtureExecutor

CASE_IDS = tuple(f'S2.12.{n}' for n in range(1, 37))
VERSION = 'mentor-rl-s2-12-reasoning-plan-v3'
prepare_context = execution.prepare_context


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    meta = row['metadata']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.12'
            and meta['split'] == 'train', 'v3 S2.12 accepts retained training types only')
    require([m['role'] for m in row['messages'][:3]] == ['system', 'harness', 'user'], 'unexpected membership prefix')
    harness = json.loads(row['messages'][1]['content'])
    request = deepcopy(meta['request'])
    require(set(request) == execution.LITERAL_FIELDS, 'literal singleton fields changed')
    task = TraceTask(meta['catalog_case_id'], request,
        options={key: deepcopy(meta[key]) for key in execution.OPTION_FIELDS}, framing=meta['framing'], split='train',
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    return task, deepcopy(harness['observations']), request['multiplex_id'] != harness['active_graph']['multiplex_id']


def _transport_plan(task, observations, labels, context, bundle):
    """Keep registry evidence and exact unchecked membership after failure."""
    schedule = [None] if task.case_id == 'S2.12.29' else [1, 0]
    require(task.case_id in ('S2.12.29', 'S2.12.31') and labels == [None] * len(schedule),
            'unexpected protected membership failure schedule')
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.12', 'answer_fields': spec['result']['root_fields']}
    executor = context['_rollout_executor']
    public = executor.public
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied', 'observation': deepcopy(o)}
               for o in dict((fingerprint(o), o) for o in observations).values()]
    events, turns = [], []
    for index in range(len(schedule) + 1):
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = decide('S2.12', public, data['request'], data['options'], visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, index)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        turns.append({'index': index, 'request_interpretation': _interpretation(data),
            'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
            'identities': _identity_summary(data, visible), 'evidence_inventory': _inventory(records, used, public.graph_version),
            'policy_entrypoint': proof.entrypoint, 'missing_work': {'next_call': deepcopy(call),
                'coverage': deepcopy(proof.coverage), 'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
            'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
            'derivations': derivations(data, public, records, proof), 'decision': decision})
        if index == len(schedule):
            require(call is None and decision['status'] == 'error', 'exhausted membership failure unexpectedly continued')
            break
        require(call is not None and call['name'] == 'get_nodes_by_layer', 'required membership call changed')
        response = _failure(schedule[index])
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        identity = fingerprint(observation)
        records.append({'record_id': identity, 'available_at': index + 1, 'origin': 'tool', 'observation': observation})
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': response, 'record_id': identity})
    terminal = execution._terminal(data, proof, decision, events, records)
    terminal['result']['coverage'] = deepcopy(proof.coverage)
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
        'execution_source': deepcopy(executor.receipt), 'records': records, 'tool_events': events, 'turns': turns,
        'terminal': terminal, 'acquisition_labels': labels, 'faults': {'get_nodes_by_layer': schedule},
        'native_scope_resolver_required': False}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _diagnostic_plan(task, row, context, bundle):
    active = json.loads(row['messages'][1]['content'])['active_graph']
    require('layers' not in active, 'layer resolver requires a withheld catalogue')
    args = {'multiplex_id': task.request['multiplex_id'], 'layer_id': task.request['layer_id'],
            'gene_ids': deepcopy(task.request['genes'])}
    call = {'name': 'get_nodes_by_layer', 'arguments': args}
    response = context['_rollout_executor']._execute(call['name'], args, 'unused_rejected_specificity_scope', context['view'])
    require(response['status'] == 'not_found' and not response['provenance']['graph'], 'unexpected layer resolver diagnostic')
    observation = {'operation': call['name'], 'arguments': args, **deepcopy(response)}
    identity = fingerprint(observation)
    spec = get_case_spec(bundle, task.case_id)
    terminal = {'status': response['status'], 'provenance': deepcopy(response['provenance']),
        'result': {'issue_code': response['result']['issue_code'], 'request': deepcopy(task.request),
                   'rejected_arguments': deepcopy(args), 'partial_results': []},
        'continuation_decision': 'defer', 'blocked_reason_required': True}
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']),
        'task': {**asdict(task), 'family': 'S2.12', 'answer_fields': spec['result']['root_fields']},
        'visible_active_graph': active, 'records': [{'record_id': identity, 'available_at': 1, 'origin': 'tool', 'observation': observation}],
        'turns': [{'index': 0, 'visible_record_ids': []}, {'index': 1, 'visible_record_ids': [identity]}],
        'tool_events': [{'turn_index': 0, 'call': call, 'response': response, 'record_id': identity}], 'terminal': terminal}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _ambiguous_identity_plan(task, observations, labels, context, bundle):
    """Retain chromosome/biotype details from the pinned native S1 lookup."""
    from .s2_12_corpus import _identity_output
    require(not observations and len(labels) == 1 and isinstance(labels[0], str), 'unexpected ambiguous identity trajectory')
    raw = task.request['genes'][0]
    response = _identity_output(context['registry'], context['contract']['registry_index'],
                                'lookup_human_gene_symbol', raw, labels[0])
    details = {gene: [value['chromosome'], value['biotype']]
               for gene, value in response['candidate_details'].items()}
    executors = context.setdefault('_v3_identity_executors', {})
    key = fingerprint(details)
    if key not in executors:
        executors[key] = FixtureExecutor(context['view'], registry=context['registry'], registry_details=details,
                                         other_views=(context['old_view'],))
    source = {**context, '_rollout_executor': executors[key]}
    plan = execution.compile_plan(task, observations, labels, False, source, bundle)
    require(plan['tool_events'][0]['response'] == response, 'candidate detail acquisition differs from native lookup')
    return plan


def validate_execution(plan, row, context, bundle):
    execution._validate_source_row(row, context)
    require(plan['plan_id'] == fingerprint({k: v for k, v in plan.items() if k != 'plan_id'}), 'membership plan identity changed')
    if plan['case_id'] in execution.CASE_IDS:
        validation.validate_rollout_plan(plan, context, bundle)
    elif plan['case_id'] == 'S2.12.26':
        request = plan['task']['request']
        args = {'multiplex_id': request['multiplex_id'], 'layer_id': request['layer_id'], 'gene_ids': request['genes']}
        event = plan['tool_events'][0]
        expected = context['_rollout_executor']._execute('get_nodes_by_layer', args, 'unused_rejected_specificity_scope', context['view'])
        require('layers' not in plan['visible_active_graph'] and len(plan['records']) == 1
                and plan['records'][0]['available_at'] == 1
                and event['call'] == {'name': 'get_nodes_by_layer', 'arguments': args} and event['response'] == expected,
                'layer resolution differs from visible native execution')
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
                    and turn['missing_work']['coverage'] == proof['coverage'], 'unsupported singleton prefix')
            previous = plan['tool_events'][index - 1] if index else None
            require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'incorrect singleton decision')
            call = proof['next_call'] if turn['decision']['kind'] in ('call', 'retry') else None
            require(call == turn['missing_work']['next_call'], 'incorrect singleton acquisition')
            validate_values(plan['task'], plan['public_graph'], visible, turn)
            if call is not None:
                event = plan['tool_events'][index]
                require(call == event['call'], 'required singleton call changed')
                failures = failures + 1 if event['response']['status'] == 'error' else 0
        if plan['case_id'] in ('S2.12.29', 'S2.12.31'):
            require(plan['terminal']['result']['coverage'] == proof['coverage'], 'failure membership coverage changed')
        if plan['case_id'] in ('S2.12.27', 'S2.12.28'):
            require(proof['issue_code'] == 'UNRESOLVED_IDENTITY'
                    and all(e['call']['name'].startswith('lookup_human_') for e in plan['tool_events'])
                    and plan['terminal']['result']['rejected_arguments'] is None,
                    'unresolved identity is not a rejected native graph request')
        if plan['case_id'] == 'S2.12.28':
            from .s2_12_corpus import _identity_output
            event = plan['tool_events'][0]
            expected = _identity_output(context['registry'], context['contract']['registry_index'],
                event['call']['name'], event['call']['arguments']['gene_symbol'], plan['acquisition_labels'][0])
            require(event['response'] == expected, 'ambiguous candidates differ from authoritative registry details')
    target = row['messages'][-1]['content']
    require(all(encoded(plan['terminal'][k]) == encoded(target[k]) for k in
                ('status', 'result', 'provenance', 'continuation_decision'))
            and plan['terminal']['blocked_reason_required'] == bool(target['blocked_reason']),
            f"singleton target changed: {plan['case_id']} " + str({k: plan['terminal'][k] for k in
                ('status', 'result', 'provenance', 'continuation_decision') if encoded(plan['terminal'][k]) != encoded(target[k])}))
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'singleton trajectory changed')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def _claim_reason(claim, supported, gene, layer):
    if claim == 'gene_not_expressed_in_context':
        require(supported is False, 'graph membership unexpectedly proves expression absence')
        return 'Graph membership does not measure biological expression, so the non-expression claim is not established.'
    if claim == 'absence_holds_in_other_versions':
        require(supported is False, 'current graph unexpectedly proves future absence')
        return 'This evidence describes the active graph version; it does not establish absence in other versions.'
    if claim == 'absence_holds_in_other_layers':
        return f"The observations {'establish' if supported else 'do not establish'} the requested absence beyond {layer}."
    if claim == 'gene_not_node_in_layer':
        return f"The evidence {'supports' if supported else 'does not support'} classifying {gene} as a multiplex member absent from {layer}."
    if claim == 'gene_not_node_in_multiplex':
        return f"The evidence {'supports' if supported else 'does not support'} classifying {gene} as absent from the multiplex."
    raise ValueError('unhandled requested membership claim: ' + str(claim))


def render_turn(plan, index):
    turn, task = plan['turns'][index], plan['task']
    request, options = task['request'], task['options']
    records = {r['record_id']: r for r in plan['records'] if r['available_at'] <= index}
    require(turn['visible_record_ids'] == list(records), 'future singleton evidence')
    if plan['case_id'] == 'S2.12.26':
        if index == 0:
            return (f"The visible layer catalogue is withheld. Resolve {request['layer_id']} with get_nodes_by_layer "
                    'before treating it as a valid membership scope.')
        observation = next(iter(records.values()))['observation']
        return (f"get_nodes_by_layer reports {observation['result']['issue_code']} for {request['layer_id']}. "
                'Defer for a valid layer; this diagnostic is not a negative gene classification.')
    used = [r['observation'] for key, r in records.items() if key in turn['used_record_ids']]
    ids = items(e for o in used for e in evidence_ids(o))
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
            lines.append(f"Retain the resolved identity evidence {ids}.")
        if coverage.get('unchecked_gene_ids'):
            lines.append(f"Membership remains unchecked for {items(coverage['unchecked_gene_ids'])}.")
        lines.append('Defer; backend failure establishes no membership category or graph-absence claim.')
        return ' '.join(lines)
    issue = turn['missing_work']['issue_code']
    if issue:
        if issue == 'UNRESOLVED_IDENTITY':
            for observation in used:
                if observation['operation'].startswith('lookup_human_'):
                    value = observation['result']
                    if 'candidate_gene_ids' in value:
                        lines.append(f"{items(evidence_ids(observation))} gives candidates {items(value['candidate_gene_ids'])} "
                                     f"for {observation['arguments'].get('gene_symbol', observation['arguments'].get('gene_id'))}.")
                    else:
                        lines.append(f"The registry evidence {items(evidence_ids(observation))} does not resolve the requested identity.")
            lines.append('Defer for an authoritative identity or the requested user choice; no graph absence follows from an unresolved symbol.')
        elif issue == 'UNSUPPORTED_TRUTH_SCOPE':
            if options['truth_scope'] == 'expression':
                lines.append('The requested truth statement concerns biological expression, which graph membership cannot decide. Defer this unsupported truth scope.')
            else:
                lines.append(f"The requested truth scope {options['truth_scope']} concerns {items(options['truth_layer_ids'] or [])}; "
                             f"the available classification in {request['layer_id']} does not establish that statement. Defer this unsupported truth scope.")
        elif issue == 'MEMBERSHIP_PRECONDITION_UNSATISFIED':
            canonical = {i['gene_id'] for i in turn['identities'] if i['gene_id'] is not None}
            excluded = sorted({gene for o in used for field in ('not_in_layer_gene_ids', 'missing_gene_ids')
                               for gene in (o.get('result') or {}).get(field, []) if gene in canonical})
            require(excluded, 'failed singleton membership gate lacks an excluded input')
            lines.append(f"Evidence {ids} excludes {items(excluded)} from the required {options['require_membership']} membership. "
                         'Retain the classification and defer before the later workflow step.')
        elif issue == 'UNKNOWN_MULTIPLEX':
            lines.append(f"The resolver reports UNKNOWN_MULTIPLEX for {request['multiplex_id']}. "
                         'Defer for a valid graph; no membership or calibration evidence was acquired.')
        else:
            raise ValueError('unhandled singleton prerequisite: ' + issue)
        return ' '.join(lines)
    if call is not None:
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
        for record in records.values():
            observation = record['observation']
            value = observation.get('result') or {}
            if observation['operation'] == 'get_gene_layers':
                collection = value.get('collection') or {}
                if collection.get('complete') is False and request['layer_id'] not in value.get('layer_ids', []):
                    lines.append(f"{items(evidence_ids(observation))} displays only {items(value.get('layer_ids', []))}; "
                                 f"omission from that bounded list does not classify membership in {request['layer_id']}.")
                elif collection.get('complete') and value.get('present') is not False:
                    lines.append(f"The containing-layer evidence {items(evidence_ids(observation))} covers its selected family, "
                                 f"but does not classify {request['layer_id']}.")
            elif observation['operation'] == 'get_nodes_by_layer' and observation['arguments']['layer_id'] != request['layer_id']:
                lines.append(f"{items(evidence_ids(observation))} classifies {observation['arguments']['layer_id']}; "
                             f"membership in {request['layer_id']} still needs evidence.")
        args = call['arguments']
        if call['name'].startswith('lookup_human_'):
            literal = args.get('gene_symbol', args.get('gene_id'))
            lines.append(f"Resolve the literal identity {literal} with {call['name']} before classifying graph membership.")
        else:
            lines.append(f"Use get_nodes_by_layer to classify {items(args['gene_ids'])} in {args['layer_id']} "
                         f"of {args['multiplex_id']}.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'singleton terminal lacks a supported result')
    if 'layer_gene_ids' in result:
        present = result['layer_gene_ids']
        require(len(present) == result['layer_gene_count'] == result['collection']['returned_count']
                == result['collection']['total_count'], 'membership list and counts disagree')
        lines.append(f"Evidence {ids} gives layer members {items(present)}, so layer_gene_count={len(present)}.")
        if result['not_in_layer_gene_ids']:
            lines.append(f"{items(result['not_in_layer_gene_ids'])} belongs to the multiplex but is absent from {request['layer_id']}.")
        if result['missing_gene_ids']:
            lines.append(f"{items(result['missing_gene_ids'])} is absent from the multiplex; retain the missing-gene category.")
        for observation in used:
            value = observation.get('result') or {}
            if observation['operation'] == 'get_neighbors' and not value.get('neighbors') and present:
                lines.append('The empty neighbor list still records the queried node as a layer member.')
            if observation['operation'] == 'induce_subgraph' and not value.get('edges') and present:
                lines.append('The selected graph has no edges, but its node membership is explicit.')
            if observation['operation'] == 'get_gene_layers' and request['layer_id'] in value.get('layer_ids', []):
                lines.append(f"The containing-layer list explicitly includes {request['layer_id']}; that positive establishes membership even if the list is bounded.")
            elif (observation['operation'] == 'get_gene_layers' and value.get('present') is not False
                  and (value.get('collection') or {}).get('complete') is True and result['not_in_layer_gene_ids']):
                lines.append(f"The complete containing-layer list {items(value['layer_ids'])} covers the requested layer "
                             f"{request['layer_id']} and omits it, establishing the scoped absence.")
    else:
        lines.append(f"Assess the requested claim from the current evidence {ids}.")
        if options['question_kind'] == 'claim_support':
            lines.append('This support-only question does not require a new membership classification.')
        for observation in used:
            value = observation.get('result') or {}
            if (observation['operation'] == 'get_gene_layers' and (value.get('collection') or {}).get('complete') is False
                    and request['layer_id'] not in value.get('layer_ids', [])):
                lines.append(f"The bounded list displays {items(value['layer_ids'])}; its omission of {request['layer_id']} "
                             'does not prove layer absence.')
    for card in result['claim_cards']:
        claim = card.get('claim')
        if claim is not None:
            lines.append(_claim_reason(claim, card['claim_supported'], card['subject']['gene_id'], card['subject']['layer_id']))
            lines.append(f"claim_supported={str(card['claim_supported']).lower()}.")
        if 'statement_true' in card:
            value = card['statement_true']
            if options['truth_scope'] == 'all_layers' and value is False:
                lines.append('A recorded positive membership is a counterexample to absence from every layer.')
            lines.append(f"For the explicitly scoped statement, statement_true={json.dumps(value)}.")
    lines.append('The requested membership step is complete; continue with the later work requested by the user.'
                 if decision['kind'] == 'continue' else 'This resolves the requested classification or claim assessment; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations, resolver = literal_task(row)
    execution._validate_source_row(row, context)
    labels = execution._acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels, resolver])
    if key not in cache:
        if task.case_id == 'S2.12.26':
            plan = _diagnostic_plan(task, row, context, bundle)
        elif task.case_id == 'S2.12.28':
            plan = _ambiguous_identity_plan(task, observations, labels, context, bundle)
        elif task.case_id in ('S2.12.29', 'S2.12.31'):
            plan = _transport_plan(task, observations, labels, context, bundle)
        else:
            plan = execution.compile_plan(task, observations, labels, resolver, context, bundle)
        if task.case_id in ('S2.12.27', 'S2.12.28'):
            # The native identity diagnostic retains lookup results without
            # labeling a successful registry invocation as rejected graph args.
            plan['schema_version'] = VERSION
            plan['terminal']['result']['rejected_arguments'] = None
            plan['plan_id'] = fingerprint({k: v for k, v in plan.items() if k != 'plan_id'})
        validate_execution(plan, row, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'singleton assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan
