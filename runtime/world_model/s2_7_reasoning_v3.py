"""Short S2.7 reasoning over independently checked native set proofs.

All retained types, including formerly protected types, are user-authorized.
Historical execution, source validation, and editability guards stay unchanged.
"""
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_7_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_v2 import _decision, _inventory
from .s2_7_trace_validation_v2 import _arithmetic, validate_rollout_plan

CASE_IDS = tuple(f'S2.7.{n}' for n in range(1, 30))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.7'
            and meta['split'] == 'train', 'v3 S2.7 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    harness = json.loads(messages[1]['content'])
    layer = meta['layer_id']
    if meta['variant'] == 'unknown_layer':
        require('TFs:missing_context' in messages[2]['content'], 'unknown layer is not a literal input')
        layer = 'TFs:missing_context'
    require(len(meta['input_genes']) == len(meta['directions']) == 2, 'two query roles required')
    request = {'multiplex_id': harness['active_graph']['multiplex_id'], 'layer_id': layer,
               'queries': [{'gene_id': g, 'direction': d}
                           for g, d in zip(meta['input_genes'], meta['directions'])]}
    task = TraceTask(meta['catalog_case_id'], request, framing=meta['framing'], split='train',
                    workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    return task, deepcopy(harness['observations'])


def validate_execution(plan, row, context, bundle):
    if plan['case_id'] in execution.CASE_IDS:
        validate_rollout_plan(plan, context, bundle)
    else:
        # The old checker intentionally rejects protected types. Native row
        # replay plus the same independent prefix/arithmetic checks cover them.
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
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
            _arithmetic(plan['task'], plan['public_graph'], visible, proof, turn)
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


def role(query):
    return f"{query['gene_id']}/{query['direction']}"


def members(observation):
    return sorted({r['gene_id'] for r in observation['result']['neighbors']})


def render_turn(plan, index):
    turn, task = plan['turns'][index], plan['task']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    inventory = {i['record_id']: i for i in turn['evidence_inventory']}
    used = [r['observation'] for r in records if inventory[r['record_id']]['used_by_policy']]
    graph = [o for o in used if o['operation'] == 'get_neighbors']
    decision, request = turn['decision'], task['request']
    call, coverage = turn['missing_work']['next_call'], turn['missing_work']['coverage']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"The registry maps {identity['literal']} to {identity['gene_id']} "
                             f"in {items(identity['registry_evidence_ids'])}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The lookup for {role(last['call']['arguments'])} failed with {last['response']['error_code']}; "
                'the response permits one retry. Repeat the same call with unchanged arguments.')
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        lines.append(f"The lookup for {role(last['call']['arguments'])} failed with {last['response']['error_code']} "
                     'and has no remaining retry allowance.')
        if used:
            lines.append(f"Retain {items(e for o in used for e in evidence_ids(o))} as partial evidence; "
                         f"{items(role(q) for q in coverage['unchecked_queries'])} remain unresolved.")
        lines.append('Defer because these observations do not determine the exact intersection.')
        return ' '.join(lines)
    if decision['reason_code'] == 'UNKNOWN_LAYER':
        return (f"Layer {request['layer_id']} is not registered in the active multiplex. "
                'Defer for a registered layer; no neighbor lookup or intersection is defined for this scope.')
    if decision['reason_code'] == 'NO_MULTIPLEX_MEMBERSHIP':
        for observation in used:
            result = observation.get('result') or {}
            absent = result.get('missing_gene_ids', result.get('absent_gene_ids', []))
            if absent:
                lines.append(f"{items(evidence_ids(observation))} marks {items(absent)} absent from the multiplex.")
        lines.append('Both input genes must belong to the multiplex before their intersection is defined.')
        if any(o['result'].get('neighbors') == [] for o in graph):
            lines.append('The empty opposite list cannot meet that prerequisite.')
        lines.append('Leave the intersection unavailable and defer.')
        return ' '.join(lines)
    if call is not None:
        args = call['arguments']
        if index == 0 and any(q['direction'] == 'both' for q in request['queries']):
            lines.append('For each both-direction role, combine incoming and outgoing neighbors before intersecting the two role sets.')
        if index == 0 and request['queries'][0] == request['queries'][1]:
            lines.append('The two query roles are identical, so one complete acquisition can supply both sets.')
        for record in records:
            item, observation = inventory[record['record_id']], record['observation']
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
            elif observation['operation'] == 'get_neighbors' and not item['used_by_policy']:
                old = observation['arguments']
                if old['gene_id'] == args['gene_id'] and old['layer_id'] == args['layer_id'] and old['direction'] != args['direction']:
                    lines.append(f"The saved {old['direction']} list in {items(item['evidence_ids'])} "
                                 f"cannot supply the requested {args['direction']} list for {args['gene_id']}.")
        if coverage and coverage['checked_queries']:
            checked = {role(q) for q in coverage['checked_queries']}
            checked_observations = [o for o in graph if role(o['arguments']) in checked]
            lines.append(f"Reuse the checked sets {items(role(q) for q in coverage['checked_queries'])} "
                         f"from {items(e for o in checked_observations for e in evidence_ids(o))}.")
        bounded = [r['observation'] for r in records if inventory[r['record_id']]['graph_version_relation'] == 'matching'
                   and r['observation']['operation'] == 'get_neighbors'
                   and r['observation']['arguments']['gene_id'] == args['gene_id']
                   and r['observation']['arguments']['direction'] == args['direction']
                   and r['observation']['arguments']['layer_id'] == args['layer_id']
                   and (r['observation'].get('result') or {}).get('collection', {})
                   and not r['observation']['result']['collection']['complete']]
        if args['cursor'] is not None:
            page = bounded[-1]
            lines.append(f"Page {items(evidence_ids(page))} contains {items(members(page))} and has a next cursor. "
                         f"Follow it for {role(args)} in {args['layer_id']} before treating that list as complete.")
        else:
            if bounded:
                lines.append(f"The bounded list {items(evidence_ids(bounded[-1]))} contains only {items(members(bounded[-1]))}; "
                             'unseen entries could change the intersection.')
            lines.append(f"Retrieve the complete {role(args)} neighbor list in {args['layer_id']} with get_neighbors; "
                         'the visible evidence does not yet settle the requested intersection.')
        return ' '.join(lines)

    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    groups = defaultdict(list)
    for observation in graph:
        if observation['result'].get('neighbors') is not None:
            groups[role(observation['arguments'])].append(observation)
    for name, observations in groups.items():
        page_sets = [members(o) for o in observations]
        ids = items(e for o in observations for e in evidence_ids(o))
        if len(observations) > 1:
            combined = sorted(set().union(*map(set, page_sets)))
            lines.append(f"For {name}, pages {ids} contain {' and '.join(items(s) for s in page_sets)}; "
                         f"merge by gene ID to obtain {items(combined)}.")
        else:
            state = 'complete' if observations[0]['result']['collection']['complete'] else 'bounded'
            lines.append(f"The {state} {name} list in {ids} is {items(page_sets[0])}.")
    arithmetic = turn['empty_set_proof'] or turn['union_containment_proof'] or turn
    for node in arithmetic['derivations']:
        if node['operation'] == 'set_union' and len(node['inputs']) > 1:
            operands = [i['value'] for i in node['inputs']]
            require(node['output'] == sorted(set().union(*map(set, operands))), 'union differs from members')
            lines.append(f"Combine the role's visible sets {' and '.join(items(s) for s in operands)} "
                         f"into {items(node['output'])}.")
    shared = result['shared_neighbors']
    if turn['empty_set_proof']:
        query = turn['empty_set_proof']['basis']['empty_query']
        ids = items(e for o in used for e in evidence_ids(o))
        lines.append(f"Evidence {ids} establishes both genes' multiplex membership. The complete {role(query)} set is []; "
                     '[] intersected with any defined opposite set is [], so that other list need not be acquired.')
    elif any(m['present_in_layer'] is False for m in result['input_memberships']):
        absent = [m['gene_id'] for m in result['input_memberships'] if m['present_in_layer'] is False]
        require(all(m['present_in_multiplex'] for m in result['input_memberships']) and shared == [], 'invalid layer absence')
        lines.append(f"Both genes belong to the multiplex, but {items(absent)} are absent from {request['layer_id']}. "
                     'Their layer-neighbor set is []; intersecting it with the other defined set gives [].')
    else:
        intersection = next(n for n in arithmetic['derivations'] if n['operation'] == 'set_intersection')
        operands = [i['value'] for i in intersection['inputs']]
        require(shared == intersection['output'] == sorted(set(operands[0]).intersection(*map(set, operands[1:]))),
                'intersection differs from members')
        if result['coverage']['unchecked_queries']:
            lines.append('The complete role set is contained in the other role\'s visible neighbors. '
                         'Unseen neighbors cannot add anything outside that complete set, so this already determines the exact intersection.')
        lines.append(f"Intersect {items(operands[0])} with {items(operands[1])}: {items(shared)}.")
        endpoints = sorted(set(shared) & {q['gene_id'] for q in result['queries']})
        if endpoints:
            lines.append(f"Keep {items(endpoints)} in the intersection: these query endpoints occur in both native neighbor sets.")
    count = len(shared)
    require(shared == sorted(set(shared)) and result['shared_neighbor_count'] == count
            and result['collection']['returned_count'] == result['collection']['total_count'] == count
            and result['collection']['complete'], 'complete intersection counts disagree with members')
    lines.append(f"The distinct shared set has {count} members, so shared_neighbor_count, returned_count and total_count are {count}.")
    if decision['kind'] == 'continue':
        lines.append('This completes the requested intersection step; continue with the later work requested by the user.')
    else:
        require(decision['kind'] == 'stop', 'unsupported terminal decision')
        lines.append('This answers the standalone request; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    labels, transport = execution._acquisition_labels(row), execution._transport(row)
    key = fingerprint([asdict(task), observations, labels, transport])
    execution._validate_source_row(row, context)
    if key not in cache:
        plan = execution.compile_plan(task, observations, labels, context, bundle, transport=transport)
        execution._bind_plan(plan, task, observations, labels, bundle, transport)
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
