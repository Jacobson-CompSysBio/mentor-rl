"""Short S2.9 reasoning with native projection and visible-prefix checks."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_9_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_validation_v2 import _decision, _inventory
from .s2_trace_validation_values_v2 import validate_values
from .s2_9_trace_validation_v2 import _inspect, validate_rollout_plan

CASE_IDS = tuple(f'S2.9.{n}' for n in range(1, 31))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.9'
            and meta['split'] == 'train', 'v3 S2.9 accepts retained training types only')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    harness = json.loads(messages[1]['content'])
    request = deepcopy(meta['request'])
    options = {'require_all_in_layer': request.pop('require_all_in_layer')}
    request['gene_ids'] = request.pop('genes')
    if meta['catalog_case_id'] == 'S2.9.28':
        require('layers' not in harness['active_graph'], 'resolver case must withhold the layer catalogue')
    return TraceTask(meta['catalog_case_id'], request, options=options, framing=meta['framing'], split='train',
                     workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None), deepcopy(harness['observations'])


def compile_identity_plan(task, observations, labels, context, bundle, transport):
    """The protected unresolved-symbol case has one native registry acquisition.

    The historical editable-only compiler excludes registry calls. This new
    route derives its call and diagnostic from the same literal-prefix policy.
    """
    require(task.case_id == 'S2.9.19' and not observations and len(labels) == 1, 'unexpected identity trajectory')
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.9', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records, events, turns = [], [], []
    for index in range(2):
        visible = [r['observation'] for r in records]
        proof = execution._policy(data, public, visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = execution._outcome(data, proof, events[-1] if events else None, 0)
        call = proof.next_call if decision['kind'] == 'call' else None
        turns.append({'index': index, 'request_interpretation': execution._interpretation(data),
            'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
            'identities': execution._identity_summary(data, visible),
            'evidence_inventory': execution._inventory(records, used, public.graph_version),
            'policy_entrypoint': proof.entrypoint,
            'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage), 'issue_code': proof.issue_code},
            'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
            'derivations': execution._arithmetic(data, public, records, proof), 'decision': decision})
        if index == 0:
            require(call is not None and call['name'] == 'lookup_human_gene_symbol', 'identity requires its literal symbol lookup')
            response = context['_rollout_source_replay'].invoke(call, labels[0])
            observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
            record = {'record_id': fingerprint(observation), 'available_at': 1, 'origin': 'tool', 'observation': observation}
            records.append(record)
            # The native registry wire is flat; prefix observations wrap its
            # payload in result, exactly as the original corpus validator does.
            wire_response = {k: deepcopy(response[k]) for k in ('status', 'provenance')}
            wire_response.update(deepcopy(response['result']))
            events.append({'turn_index': 0, 'call': deepcopy(call), 'response': wire_response, 'record_id': record['record_id']})
        else:
            require(call is None and proof.issue_code == 'UNRESOLVED_IDENTITY', 'registry did not establish the frozen diagnostic')
    plan = {'schema_version': execution.VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
        'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
        'execution_source': deepcopy(context['_rollout_source_replay'].receipt), 'records': records,
        'turns': turns, 'tool_events': events, 'terminal': execution._terminal(data, proof, decision, events),
        'acquisition_labels': deepcopy(labels), 'faults': {}, 'transport': deepcopy(transport), 'supplied_record_ids': []}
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
            proof = _inspect(plan['task'], plan['public_graph'], observations)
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
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'trajectory changed')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def edges_text(edges, directed):
    separator = ' -> ' if directed else ' -- '
    return items(f"{separator.join(e['gene_ids'])} (weight {e['weight']})" for e in edges)


def render_turn(plan, index):
    turn, task = plan['turns'][index], plan['task']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    inventory = {i['record_id']: i for i in turn['evidence_inventory']}
    used = [r['observation'] for r in records if inventory[r['record_id']]['used_by_policy']]
    graph = [o for o in used if not o['operation'].startswith('lookup_human_')]
    induced = [o for o in graph if o['operation'] == 'induce_subgraph']
    decision, request = turn['decision'], task['request']
    call, coverage = turn['missing_work']['next_call'], turn['missing_work']['coverage']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"The registry maps {identity['literal']} to {identity['gene_id']} in {items(identity['registry_evidence_ids'])}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The {last['call']['name']} call failed with {last['response']['error_code']}; "
                'the response permits one retry. Repeat the call with unchanged arguments.')
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        lines.append(f"The {last['call']['name']} call failed with {last['response']['error_code']} and has no remaining retry allowance.")
        if used:
            lines.append(f"Retain {items(e for o in used for e in evidence_ids(o))} as partial evidence.")
        if coverage and not coverage['unchecked_gene_ids']:
            lines.append('Input membership is classified, but the remaining edges are still unknown.')
        lines.append('Defer because the requested induced graph is incomplete.')
        return ' '.join(lines)
    reason = decision['reason_code']
    if reason == 'MISSING_GENES':
        return 'No input gene list was supplied. Defer for that list; a missing list does not mean the user requested an empty graph.'
    if reason == 'UNKNOWN_LAYER':
        return (f"The scope resolver rejected {request['layer_id']} as an unknown layer. "
                'Defer for a registered layer; the response does not establish a membership partition or an induced graph.')
    if reason == 'UNRESOLVED_IDENTITY':
        identities = [i for i in turn['identities'] if i['gene_id'] is None]
        return ' '.join(f"The registry lookup {items(i['registry_evidence_ids'])} does not resolve {i['literal']}." for i in identities) + \
            ' Defer for a supported identifier; unresolved identity does not establish graph absence.'
    if reason == 'MEMBERSHIP_PRECONDITION_UNSATISFIED':
        absent = sorted({g for o in graph for field in ('missing_gene_ids', 'not_in_layer_gene_ids')
                         for g in (o.get('result') or {}).get(field, [])})
        return (f"Evidence {items(e for o in graph for e in evidence_ids(o))} excludes {items(absent)} from the requested layer. "
                'The user requires every input to be a layer member. Defer because that condition fails; do not continue with a smaller projection.')
    if call is not None:
        args = call['arguments']
        if call['name'] == 'lookup_human_gene_symbol':
            return f"Resolve the literal symbol {args['gene_symbol']} with the registry before selecting canonical inputs for the graph."
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
        if call['name'] == 'get_nodes_by_layer':
            lines.append(f"Check the requested genes' membership in {args['layer_id']} with get_nodes_by_layer before enforcing the user's all-members condition.")
        elif args.get('cursor') is not None:
            page = next(o for o in reversed(induced) if o['result']['collection']['next_cursor'] == args['cursor'])
            lines.append(f"Page {items(evidence_ids(page))} contains {edges_text(page['result']['edges'], page['result']['directed'])} "
                         'and has a next cursor. Follow it with induce_subgraph because the requested edge set is not complete.')
        else:
            if len(args['gene_ids']) != len(set(args['gene_ids'])):
                lines.append('Repeated input IDs identify the same selected node; they must not duplicate nodes or edges.')
            if coverage and coverage['checked_gene_ids']:
                lines.append(f"Reuse {items(e for o in graph for e in evidence_ids(o))} for the classified inputs.")
            bounded = [o for o in induced if not o['result']['collection']['complete']]
            if bounded and args['mode'] == 'complete':
                lines.append('The saved bounded edge list does not establish the complete induced graph.')
            elif len(induced) > 1:
                lines.append('The saved graphs cover separate input subsets; edges crossing those subsets remain unmeasured.')
            elif graph:
                lines.append('The saved observations do not cover all requested memberships and possible internal edges.')
            need = 'complete induced graph' if args['mode'] == 'complete' else f"first {args['top_k']} edges in canonical native-key order"
            lines.append(f"Use induce_subgraph for the requested input set in {args['layer_id']} to obtain the {need}.")
        return ' '.join(lines)

    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    members, edges, collection = result['layer_gene_ids'], result['edges'], result['collection']
    require(members == sorted(set(members)) and result['layer_gene_count'] == len(members), 'node count disagrees with members')
    require(result['edge_count'] == collection['returned_count'] == len(edges), 'edge count disagrees with members')
    if request['gene_ids'] == []:
        lines.append('The user supplied an explicit empty input set, so no graph acquisition is needed.')
    elif induced and any(set(o['arguments']['gene_ids']) > set(result['coverage']['requested_gene_ids']) for o in induced):
        lines.append(f"Restrict the complete saved graph {items(e for o in induced for e in evidence_ids(o))} to the requested genes; keep only edges with both endpoints selected.")
    else:
        lines.append(f"Use {items(e for o in used for e in evidence_ids(o))} for the requested projection in {result['layer_id']}.")
    lines.append(f"The layer-member set is {items(members)}, giving layer_gene_count={len(members)}.")
    if result['not_in_layer_gene_ids']:
        lines.append(f"Exclude {items(result['not_in_layer_gene_ids'])}: they exist in the multiplex but not this layer.")
    if result['missing_gene_ids']:
        lines.append(f"Exclude {items(result['missing_gene_ids'])}: they are absent from the multiplex.")
    neighbors = [o for o in graph if o['operation'] == 'get_neighbors']
    if not induced and neighbors:
        if len(members) == 1 and edges:
            require(len(edges) == 1 and edges[0]['gene_ids'] == [members[0], members[0]], 'singleton has an external edge')
            lines.append('The only possible internal edge is the selected gene\'s self-loop. Its visible positive record settles this singleton graph even if the neighbor list is bounded.')
        elif all((o['result'].get('collection') or {}).get('complete') for o in neighbors):
            directions = {o['arguments']['direction'] for o in neighbors}
            source = 'complete outgoing lists' if directions == {'out'} else 'complete neighbor lists'
            lines.append(f"Restrict the {source} to the selected node set; they settle every possible internal edge.")
    if len(induced) > 1 and any(o['arguments']['cursor'] is not None for o in induced):
        for observation in induced:
            lines.append(f"Page {items(evidence_ids(observation))} contributes {edges_text(observation['result']['edges'], result['directed'])}.")
        lines.append('Merge the pages by native edge key, counting each edge once.')
    lines.append(f"The {'directed arcs' if result['directed'] else 'undirected edges'} are {edges_text(edges, result['directed'])}; "
                 f"edge_count and returned_count are {len(edges)}.")
    if collection['complete']:
        require(collection['total_count'] == len(edges), 'complete total disagrees with edges')
        lines.append(f"The edge domain is settled, so total_count={len(edges)}.")
        isolated = sorted(set(members) - {g for e in edges for g in e['gene_ids']})
        if isolated:
            lines.append(f"Keep selected isolates {items(isolated)} as nodes even though no induced edge touches them.")
    elif collection['total_count'] is None:
        lines.append('This answers the requested bounded preview; the full edge total is undisclosed, so total_count stays null.')
    else:
        lines.append(f"The tool reports total_count={collection['total_count']} for the full edge set; the displayed prefix has only {len(edges)} edges.")
    if decision['kind'] == 'continue':
        lines.append('The requested projection step is complete; continue with the later work requested by the user.')
    else:
        require(decision['kind'] == 'stop', 'unsupported terminal decision')
        lines.append('This satisfies the standalone request; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    labels, transport = execution._acquisition_labels(row), execution._transport(row)
    key = fingerprint([asdict(task), observations, labels, transport])
    execution._validate_source_row(row, context)
    if key not in cache:
        plan = (compile_identity_plan(task, observations, labels, context, bundle, transport) if task.case_id == 'S2.9.19'
                else execution.compile_plan(task, observations, labels, context, bundle, transport=transport))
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
