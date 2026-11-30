"""Concise path proofs and claim calibration for every retained S2.11 type."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_11_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_policy_v2 import PolicyStep
from .s2_trace_derivations_v2 import public_graph
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision, _inventory
from .s2_11_trace_validation_v2 import validate_rollout_plan
from .s2_11_evidence import _inspect as path_facts, _search

CASE_IDS = tuple(f'S2.11.{n}' for n in range(1, 37))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.11'
            and meta['split'] == 'train', 'v3 S2.11 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    harness = json.loads(messages[1]['content'])
    request = deepcopy(meta['request'])
    request['gene_ids'] = request.pop('genes')
    options = {k: deepcopy(meta[k]) for k in execution.OPTION_FIELDS}
    task = TraceTask(meta['catalog_case_id'], request, options=options, framing=meta['framing'], split='train',
                     workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    return task, deepcopy(harness['observations']), 'layers' in harness['active_graph']


def compile_protected_plan(task, observations, labels, inventory_available, context, bundle):
    """Native routes for the withheld scope and two protected failure schedules."""
    require(task.case_id in ('S2.11.23', 'S2.11.26', 'S2.11.27'), 'unexpected protected route')
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.11', 'answer_fields': spec['result']['root_fields']}
    executor = context['_rollout_executor']
    public = executor.public
    records = list({fingerprint(o): {'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied',
                                    'observation': deepcopy(o)} for o in observations}.values())
    faults = {'shortest_path': [None]} if task.case_id == 'S2.11.26' else {'shortest_path': [1, False]} if task.case_id == 'S2.11.27' else {}
    events, turns, failures = [], [], 0
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        if task.case_id == 'S2.11.23' and not events:
            require(not inventory_available and not observations, 'withheld scope requires an empty literal context')
            proof = PolicyStep(None, {'name': 'shortest_path', 'arguments': deepcopy(data['request'])}, (),
                               {'registry': [], 'graph': []}, entrypoint='runtime.world_model.s2_11_corpus.build_diagnostic')
        else:
            proof = execution.decide('S2.11', public, data['request'], data['options'], visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = execution._outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        turns.append({'index': index, 'request_interpretation': execution._interpretation(data),
            'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
            'identities': execution._identity_summary(data, visible),
            'evidence_inventory': execution._inventory(records, used, public.graph_version), 'policy_entrypoint': proof.entrypoint,
            'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                             'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
            'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
            'derivations': execution.derivations(data, public, records, proof), 'decision': decision})
        if call is None:
            terminal = execution._terminal(data, proof, decision, events, records)
            break
        require(len(events) < len(labels), 'undeclared acquisition')
        label, schedule = labels[len(events)], faults.get(call['name'], [])
        if len(events) < len(schedule) and schedule[len(events)] is not False:
            from .s2_corpus import _failure
            require(label is None, 'failure cannot carry an acquisition ID')
            response = _failure(schedule[len(events)])
        else:
            response = executor._execute(call['name'], call['arguments'], label or 'unused_rejected_path_scope', context['view'])
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response), 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'unused acquisition labels')
    plan = {'schema_version': execution.VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
        'execution_source': deepcopy(executor.receipt), 'records': records, 'tool_events': events, 'turns': turns,
        'terminal': terminal, 'acquisition_labels': deepcopy(labels), 'faults': faults,
        'public_layer_inventory_available': inventory_available}
    plan['plan_id'] = fingerprint(plan)
    return plan


def validate_execution(plan, row, context, bundle):
    if plan['case_id'] in execution.CASE_IDS:
        validate_rollout_plan(plan, context, bundle)
    else:
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
            if plan['case_id'] == 'S2.11.23' and index == 0:
                require(not plan['public_layer_inventory_available'] and not visible, 'scope resolver has invented evidence')
                proof = {**proof, 'result': None, 'next_call': {'name': 'shortest_path', 'arguments': deepcopy(plan['task']['request'])},
                         'used_observations': [], 'provenance': {'registry': [], 'graph': []},
                         'issue_code': None, 'status': 'resolved', 'coverage': None}
            used = list(dict.fromkeys(fingerprint(o) for o in proof['used_observations']))
            require(turn['visible_record_ids'] == [r['record_id'] for r in visible]
                    and turn['used_record_ids'] == used
                    and encoded(turn['evidence_inventory']) == encoded(_inventory(visible, used, plan['public_graph']['graph_version']))
                    and encoded(turn['result']) == encoded(proof['result'])
                    and encoded(turn['provenance']) == encoded(proof['provenance'])
                    and turn['missing_work']['coverage'] == proof['coverage'], 'unsupported visible prefix')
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
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']], 'trajectory changed')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def path_text(path, hops):
    require(hops == len(path) - 1, 'hop count disagrees with path vertices')
    noun = 'vertex' if len(path) == 1 else 'vertices'
    return f"{items(path)} has {len(path)} ordered {noun}, so its hop count is {len(path)} - 1 = {hops}"


def render_turn(plan, index):
    turn, task = plan['turns'][index], plan['task']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    inventory = {i['record_id']: i for i in turn['evidence_inventory']}
    used = [r['observation'] for r in records if inventory[r['record_id']]['used_by_policy']]
    graph = [o for o in used if not o['operation'].startswith('lookup_human_')]
    decision, request = turn['decision'], task['request']
    call = turn['missing_work']['next_call']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"The registry maps {identity['literal']} to {identity['gene_id']} in {items(identity['registry_evidence_ids'])}.")
    if decision['kind'] == 'retry':
        return 'The failed search response permits one retry. Repeat shortest_path with the same endpoints, layer and direction.'
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        lines.append(f"The search failed with {last['response']['error_code']} and has no remaining retry allowance.")
        successful = [r['observation'] for r in records if r['observation']['status'] != 'error']
        if successful:
            lines.append(f"Retain {items(e for o in successful for e in evidence_ids(o))} as partial evidence.")
        lines.append('Defer: an incomplete or failed search does not prove that no path exists.')
        return ' '.join(lines)
    reason = decision['reason_code']
    if reason == 'INVALID_PAIR':
        return f"The endpoint positions are {items(request['gene_ids'] or [])}. A path request requires exactly two positions; defer for a valid pair."
    if reason == 'AMBIGUOUS_PATH_DIRECTION':
        return (f"The directed layer {request['layer_id']} needs a source-to-target orientation, but the request leaves direction unspecified. "
                'Defer for that orientation; canonical ID order cannot choose it.')
    if reason == 'UNKNOWN_LAYER':
        return f"The scope resolver rejected {request['layer_id']} as unregistered. Defer for a valid layer; no path or absence claim was established."
    if reason == 'UNSUPPORTED_TRUTH_SCOPE':
        return (f"Evidence {items(e for o in used for e in evidence_ids(o))} is confined to {request['layer_id']}. "
                'A local negative cannot establish absence in every layer. Defer because the requested universal statement remains unresolved.')
    if call is not None:
        args = call['arguments']
        if not plan['public_layer_inventory_available']:
            return f"The layer catalogue is withheld. Ask shortest_path to resolve the explicit scope {args['layer_id']} for the requested ordered endpoints."
        for record in records:
            item, observation = inventory[record['record_id']], record['observation']
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
            elif observation['operation'] == 'shortest_path' and observation['status'] != 'error':
                old = observation['arguments']
                if old['layer_id'] != args['layer_id']:
                    lines.append(f"The saved path in {old['layer_id']} does not determine the requested path in {args['layer_id']}.")
                elif old['gene_ids'] != args['gene_ids']:
                    lines.append('The saved path has a different endpoint order; directed reachability cannot be reversed without evidence.')
        facts = path_facts(public_graph(plan['public_graph']), args, [r['observation'] for r in records if r['observation']['status'] != 'error'])
        route, _ = _search(facts.arcs, *args['gene_ids'])
        if route:
            lines.append(f"The visible route {path_text(route, len(route) - 1)}. It does not certify the globally shortest canonical witness.")
        elif any(o['operation'] == 'induce_subgraph' for o in graph):
            lines.append('Disconnection inside the selected subgraph does not exclude a route through other layer nodes.')
        elif any(o['operation'] == 'get_edge' and o['result'].get('edge_exists') is False for o in graph):
            lines.append('The checked missing edge does not exclude an indirect route.')
        lines.append(f"Call shortest_path for {items(args['gene_ids'])} in {args['layer_id']}, direction {args['direction']}, to settle the exact requested path.")
        return ' '.join(lines)

    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    ids = items(e for o in used for e in evidence_ids(o))
    if result.get('missing_gene_ids'):
        return (f"Evidence {ids} marks {items(result['missing_gene_ids'])} absent from the multiplex. "
                'Path membership prerequisites fail; keep path_found, path_gene_ids and hop_count unavailable and defer.')
    if 'path_found' in result:
        if result['path_found']:
            lines.append(f"Evidence {ids} establishes the canonical shortest path in {result['layer_id']}: "
                         f"{path_text(result['path_gene_ids'], result['hop_count'])}.")
            if result['hop_count'] == 0:
                lines.append('The repeated endpoint is a layer member, so the empty traversal suffices; a self-loop does not change this distance.')
        elif result['not_in_layer_gene_ids']:
            lines.append(f"Evidence {ids} puts {items(result['not_in_layer_gene_ids'])} outside {result['layer_id']} while retaining multiplex membership. "
                         'The layer has no path for this pair; use an empty witness and null hop count.')
        elif any(o['operation'] == 'get_neighbors' for o in graph) and not any(o['operation'] == 'shortest_path' for o in graph):
            args = {k: result[k] for k in ('multiplex_id', 'layer_id', 'gene_ids', 'direction')}
            facts = path_facts(public_graph(plan['public_graph']), args, used)
            _, reached = _search(facts.arcs, *result['gene_ids'])
            direction = 'out' if result['directed'] else 'undirected'
            reverse = not all((result['layer_id'], g, direction) in facts.full_native for g in reached)
            if reverse:
                _, reached = _search({(b, a) for a, b in facts.arcs}, result['gene_ids'][1])
                direction = 'in' if result['directed'] else 'undirected'
            for gene in sorted(reached):
                neighbors = facts.full_native[result['layer_id'], gene, direction]
                lines.append(f"The complete {gene}/{direction} list is {items(sorted(neighbors))}.")
            excluded = result['gene_ids'][0 if reverse else 1]
            require(excluded not in reached, 'closed reachable domain includes the opposite endpoint')
            lines.append(f"Evidence {ids} closes the {'reverse ' if reverse else ''}reachable set {items(sorted(reached))}, excluding {excluded}. "
                         'No full-layer path exists for the requested direction; the witness is [] and hop_count is null.')
        else:
            lines.append(f"The complete search in {ids} found no path for {items(result['gene_ids'])} in {result['layer_id']}, direction {result['direction']}. "
                         'Use path_found=false, path_gene_ids=[] and hop_count=null; this is a scoped graph negative.')
    else:
        for observation in graph:
            value = observation['result']
            if observation['operation'] == 'shortest_path' and value.get('path_found'):
                lines.append(f"In {items(evidence_ids(observation))}, layer {value['layer_id']}, the path {path_text(value['path_gene_ids'], value['hop_count'])}.")
            elif observation['operation'] == 'get_edge':
                lines.append(f"Evidence {items(evidence_ids(observation))} records edge_exists={str(value['edge_exists']).lower()} for {items(value['gene_ids'])} in {value['layer_id']}.")
    cards = result.get('claim_cards', [])
    for card in cards:
        if 'claim' in card:
            lines.append(f"For the requested claim {card['claim']}, claim_supported={str(card['claim_supported']).lower()}.")
            if not card['claim_supported']:
                if card['claim'] == 'no_interaction_in_biology':
                    lines.append('A scoped graph negative does not establish biological noninteraction.')
                elif card['claim'] == 'absence_holds_in_other_layers' and task['options']['truth_scope'] != 'all_layers':
                    lines.append('Evidence confined to this layer does not establish absence in other layers.')
                elif card['claim'] == 'no_edge_recorded_in_scope':
                    if result.get('hop_count') == 0:
                        lines.append('The zero-hop membership proof does not assess whether a self-loop is recorded.')
                    elif result.get('hop_count') == 1:
                        lines.append('The one-hop path witnesses a direct edge.')
                    else:
                        lines.append('An indirect route does not determine whether the endpoints also have a direct edge.')
                elif card['claim'] == 'no_path_recorded_in_scope':
                    lines.append('The visible path contradicts scoped path absence.')
            if 'statement_true' in card:
                if task['options']['truth_scope'] == 'all_layers' and not card['statement_true']:
                    lines.append('A visible path in one layer refutes absence in every layer.')
                lines.append(f"The statement in its requested truth scope is {'true' if card['statement_true'] else 'false'}.")
        elif card['supported_claims']:
            lines.append(f"For {items(card['subject']['gene_ids'])}, the supported graph claims are {items(card['supported_claims'])}.")
    if cards and task['options']['claim'] is None:
        lines.append('These observations do not establish biological noninteraction or transfer absence to other layers or graph versions.')
    if decision['kind'] == 'continue':
        lines.append('This completes the requested path or claim step; continue with the later work requested by the user.')
    else:
        require(decision['kind'] == 'stop', 'unsupported terminal decision')
        lines.append('The standalone request is answered; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations, inventory_available = literal_task(row)
    labels = execution._acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels, inventory_available])
    execution._validate_source_row(row, context)
    if key not in cache:
        compiler = compile_protected_plan if task.case_id in ('S2.11.23', 'S2.11.26', 'S2.11.27') else execution.compile_plan
        plan = compiler(task, observations, labels, inventory_available, context, bundle)
        validate_execution(plan, row, context, bundle)
        cache[key] = (plan, [render_turn(plan, i) for i in range(len(plan['turns']))])
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan
