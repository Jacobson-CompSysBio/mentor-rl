"""Check fresh native traces against visible evidence before rendering reasoning.

This route builds each plan with its actual split. It neither relabels compiled
plans nor changes historical constructors, evidence collectors, or evaluators.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import json

from .s2_case_specs_v2 import fingerprint as trace_hash, get_case_spec
from .s2_trace_plan_v2 import _interpretation, _identity_summary, _inventory
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_v2 import _decision
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_derivations_v2 import derivations, public_graph
from .s2_trace_policy_v2 import PolicyStep
from .source_foundation import require


def _resolver_plan(row, task, data, bundle, receipt):
    """Check literal resolver requests without assuming a withheld catalogue.

    The frozen singleton multiplex resolver is also an explicit execution
    diagnostic. Its native validator remains authoritative for registration;
    these checks independently constrain the visible call and rejected result.
    """
    family=data['family'];request=deepcopy(data['request'])
    if family=='S2.8':name,args='get_degree',request
    elif family in ('S2.9','S2.10'):
        name='induce_subgraph';args={k:request[k] for k in ('multiplex_id','layer_id','gene_ids')}
        args.update(mode='complete',top_k=None,cursor=None)
    elif family=='S2.11':name,args='shortest_path',request
    elif family=='S2.12':
        name='get_nodes_by_layer';args={k:request[k] for k in ('multiplex_id','layer_id')};args['gene_ids']=request['genes']
    elif family=='S2.13':
        name='get_edge';args={k:request[k] for k in ('multiplex_id','layer_id')};args['gene_ids']=request['genes']
    else:raise ValueError('unsupported explicit scope resolver')
    messages=row['messages'][3:];call={'name':name,'arguments':args}
    require(len(messages)==3 and messages[0].get('tool_call')==call and messages[1]['role']=='tool'
        and messages[1]['name']==name,'resolver changed the literal acquisition')
    response=messages[1]['content'];terminal=messages[2]['content']
    issue='UNKNOWN_MULTIPLEX' if task.case_id=='S2.12.35' else 'UNKNOWN_LAYER'
    require(response['status']=='not_found' and response['provenance']=={'registry':[],'graph':[]}
        and response['result']['issue_code']==issue,'resolver produced unsupported graph evidence')
    result=terminal['result']
    require(terminal['status']=='not_found' and terminal['continuation_decision']=='defer'
        and terminal['provenance']=={'registry':[],'graph':[]} and result['issue_code']==issue
        and result['rejected_arguments']==args and result['partial_results']==[]
        and result['request']==row['metadata']['request'],'resolver terminal lost its literal rejection')
    observation={'operation':name,'arguments':deepcopy(args),**deepcopy(response)};key=trace_hash(observation)
    plan={'schema_version':'mentor-rl-full-source-prefix-plan-v1','case_id':task.case_id,
        'case_spec_bundle_id':bundle['bundle_id'],'task':data,'execution_source':deepcopy(receipt),
        'records':[{'record_id':key,'available_at':1,'origin':'tool','observation':observation}],
        'tool_events':[{'turn_index':0,'call':call,'response':deepcopy(response),'record_id':key}],
        'turns':[{'index':0,'visible_record_ids':[]},{'index':1,'visible_record_ids':[key]}],
        'supplied_record_ids':[],'terminal':deepcopy(terminal),'explicit_scope_resolver':True}
    plan['plan_id']=trace_hash(plan);return plan


def plan_from_row(row, renderer, bundle, receipt):
    parsed = deepcopy(row)
    parsed['metadata']['split'] = 'train'
    literal = renderer.literal_task(parsed)
    task = replace(literal[0], split=row['metadata']['split'])
    data = asdict(task)
    data.update(family=row['metadata']['question_family'],
                answer_fields=get_case_spec(bundle, task.case_id)['result']['root_fields'])
    harness = json.loads(row['messages'][1]['content'])
    active = harness['active_graph']
    if task.case_id in ('S2.8.28','S2.9.28','S2.10.29','S2.11.23','S2.12.26','S2.12.35','S2.13.35'):
        require(not harness['observations'],'scope resolver must begin without supplied evidence')
        if task.case_id!='S2.12.35':require('layers' not in active,'layer resolver must withhold its catalogue')
        return _resolver_plan(row,task,data,bundle,receipt)
    public = {k: deepcopy(active[k]) for k in ('multiplex_id', 'graph_version')}
    public['layers'] = [{k: r[k] for k in ('layer_id', 'directed')} for r in active.get('layers', [])]
    records, supplied, seen = [], [], set()
    for observation in harness['observations']:
        key = trace_hash(observation); supplied.append(key)
        if key not in seen:
            records.append({'record_id': key, 'available_at': 0, 'origin': 'supplied',
                            'observation': deepcopy(observation)})
            seen.add(key)
    turns, events, previous, failures = [], [], None, 0
    assistants = [m for m in row['messages'][3:] if m['role'] == 'assistant']
    for i, message in enumerate(assistants):
        visible = [r for r in records if r['available_at'] <= i]
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = inspect_prefix(data, public, observations)
        decision = _decision(data, proof, previous, failures)
        if data['family']=='S2.5' and isinstance(proof['result'],dict) and proof['result'].get('present') is False:
            require(proof['next_call'] is None and proof['issue_code'] is None
                and proof['result']['collection']['complete'] is True
                and proof['result']['layer_ids']==[] and proof['result']['layer_count']==0,
                'global absence lacks complete membership classification')
            decision={'kind':'continue' if task.framing=='step' else 'stop','status':'resolved',
                'reason_code':'WORKFLOW_STEP_COMPLETE' if task.framing=='step' else 'STANDALONE_REQUEST_COMPLETE',
                'detail':'The requested membership classification is complete.','workflow_target':task.workflow_target}
        call = proof['next_call'] if decision['kind'] in ('call', 'retry') else None
        used = list(dict.fromkeys(trace_hash(o) for o in proof['used_observations']))
        step = PolicyStep(proof['result'], proof['next_call'], tuple(proof['used_observations']),
            proof['provenance'], proof.get('issue_code'), proof['status'], proof.get('coverage'), proof.get('entrypoint'))
        pg = public_graph(public)
        extra = {}
        if data['family'] == 'S2.2':
            nodes = renderer.execution._layer_derivations(data, pg, visible, step)
        elif data['family'] == 'S2.8':
            nodes, extra['direction_equivalence_proof'] = renderer.execution._arithmetic_proof(data, pg, visible, step)
            extra['partial_degree_proof'] = renderer.execution._partial_degree(data, pg, visible, step)
        else:
            nodes = derivations(data, pg, visible, step)
        if data['family'] == 'S2.10':
            nodes, extra['projection_proof'] = renderer.execution._projection_proof(data, pg, visible, step, nodes)
        turn = {'index': i, 'request_interpretation': _interpretation(data),
            'visible_record_ids': [r['record_id'] for r in visible], 'used_record_ids': used,
            'identities': _identity_summary(data, observations),
            'evidence_inventory': _inventory(visible, used, public.get('graph_version')),
            'policy_entrypoint': proof.get('entrypoint'), 'missing_work': {
                'next_call': deepcopy(call), 'coverage': deepcopy(proof.get('coverage')),
                'issue_code': proof.get('issue_code')},
            'result': deepcopy(proof['result']), 'provenance': deepcopy(proof['provenance']),
            'derivations': nodes, 'decision': decision, **extra}
        if data['family'] == 'S2.8':
            if task.case_id == 'S2.8.12':
                turn['authoritative_total_proof'] = renderer._bounded_total_proof(
                    {'task': data, 'public_graph': public, 'records': records}, turn)
            else:
                from .s2_8_trace_validation_v2 import _arithmetic, _partial_degree
                _arithmetic(data, public, visible, proof, turn)
                _partial_degree(data, public, visible, proof, turn['partial_degree_proof'])
        elif data['family'] == 'S2.10':
            from .s2_10_trace_validation_v2 import _arithmetic
            _arithmetic(data, public, visible, proof, turn)
        else:
            validate_values(data, public, visible, turn)
        turns.append(turn)
        if 'tool_call' in message:
            require(message['tool_call'] == call, 'native call differs from independent visible-prefix decision')
            offset = next(j for j, m in enumerate(row['messages']) if m is message)
            response_message = row['messages'][offset + 1]
            require(response_message['role'] == 'tool' and response_message['name'] == call['name'],
                    'native acquisition lacks its matching response')
            response = deepcopy(response_message['content'])
            observed=response
            if call['name'].startswith('lookup_human_') and 'result' not in response:
                observed={'status':response['status'],'provenance':deepcopy(response['provenance']),
                          'result':{k:deepcopy(v) for k,v in response.items() if k not in ('status','provenance')}}
            observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **observed}
            key = trace_hash(observation)
            records.append({'record_id': key, 'available_at': i + 1, 'origin': 'tool', 'observation': observation})
            previous = {'turn_index': i, 'call': deepcopy(call), 'response': response, 'record_id': key}
            events.append(previous)
            failures = failures + 1 if response['status'] == 'error' else 0
        else:
            answer = message['content']
            require(call is None, 'native final omits an independently required acquisition')
            require(answer['status'] == decision['status'] and answer['continuation_decision'] == decision['kind'],
                    'native final differs from visible evidence or workflow scope')
            if proof['result'] is not None:
                require(answer['result'] == proof['result'] and answer['provenance'] == proof['provenance'],
                        'native final result is not established by visible evidence')
    plan = {'schema_version': 'mentor-rl-full-source-prefix-plan-v1', 'case_id': task.case_id,
        'case_spec_bundle_id': bundle['bundle_id'], 'task': data, 'public_graph': public,
        'execution_source': deepcopy(receipt), 'records': records, 'turns': turns,
        'public_layer_inventory_available': 'layers' in active,
        'tool_events': events, 'supplied_record_ids': supplied, 'terminal': deepcopy(assistants[-1]['content'])}
    plan['plan_id'] = trace_hash(plan)
    return plan


def _compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':'))


_ACQUIRE = {
    'get_edge': 'check the requested pair',
    'get_edge_layers': 'check the scoped layer predicates',
    'get_neighbors': 'retrieve the requested neighbor list',
    'get_neighbor_layers': 'retrieve neighbors with their layer support',
    'get_gene_layers': 'check the gene’s layer memberships',
    'get_nodes_by_layer': 'classify the requested genes by membership',
    'get_degree': 'obtain the degree and any requested rank support',
    'induce_subgraph': 'retrieve edges among the requested members',
    'connected_components': 'partition the requested induced graph',
    'shortest_path': 'check reachability in the requested layer',
}


def render_react_turn(plan, index, render_family):
    """Teach the next evidence decision from the verified visible prefix."""
    turn = plan['turns'][index]
    decision = turn['decision']['kind']
    call = turn['missing_work']['next_call']
    if call:
        name, args = call['name'], call['arguments']
        if decision == 'retry':
            return (f"The previous {name} attempt failed and permits a retry. "
                    "Repeat that call with the same arguments and retain earlier evidence.")
        if args.get('cursor') is not None:
            return (f"The visible collection is incomplete. Continue {name} with its cursor "
                    "and keep the original subjects, scope, and direction.")
        if name.startswith('lookup_human_'):
            return "Resolve the literal identifier before using it as a graph subject."
        action = _ACQUIRE.get(name, 'check the remaining requested evidence')
        layer = args.get('layer_id')
        subject = args.get('gene_id')
        direction = args.get('direction')
        detail = f" ({direction})" if direction in ('in', 'out', 'undirected', 'incident') else ''
        if subject:
            detail += f" for {subject}"
        if layer:
            detail += f" on {layer}"
        different = any(item['graph_version_relation'] == 'different'
                        for item in turn.get('evidence_inventory', []))
        if different:
            prefix = "Use the active graph version to "
        else:
            prefix = "Keep the matching evidence and " if turn['used_record_ids'] else ""
        return (prefix + action).capitalize() + detail + "."

    family = plan['task']['family']
    result = turn['result'] if isinstance(turn['result'], dict) else {}
    handoff = {'stop': 'The standalone request is complete.',
               'continue': 'Carry this scoped evidence into the requested next step.',
               'defer': 'Defer until the missing prerequisite can be resolved.'}.get(decision, '')
    if decision == 'defer' and any(record['available_at'] <= index and record['observation']['status'] == 'error'
                                   for record in plan['records']):
        return ("The acquisition failed and the visible response gives no usable retry. "
                "Keep any verified partial evidence and defer the unresolved work.")
    if family == 'S2.1' and decision in ('stop', 'continue'):
        if 'directionality' in result:
            return ("Use only the checked orientations in the reported reference order. "
                    "Leave untested orientations unknown. " + handoff)
        return "Use the matching edge observation for existence, weight, and endpoint membership. " + handoff
    if family == 'S2.7' and result.get('shared_neighbors') == [] and turn.get('empty_set_proof'):
        return ("One requested role has a verified empty set. Its intersection is empty once "
                "both subjects are known to belong to the multiplex. " + handoff)
    if family in ('S2.9', 'S2.10') and decision in ('stop', 'continue'):
        if family == 'S2.9' and isinstance(result.get('edges'), list):
            return ("Keep the edges whose endpoints both belong to the requested layer-member set. "
                    "Preserve native weights and the observed collection state. " + handoff)
        if family == 'S2.10' and isinstance(result.get('components'), list):
            groups = result['components']
            if all(isinstance(group, list) for group in groups):
                sizes = sorted(map(len, groups))
                kind = plan['task']['request'].get('connectivity_kind', 'requested')
                return (f"Use {kind} connectivity within the requested induced graph, retaining isolates. "
                        f"The component sizes are {sizes}. " + handoff)
    if family == 'S2.8' and result.get('degree') is not None:
        rank, policy = result.get('rank_support'), result.get('hub_policy')
        if isinstance(rank, dict) and isinstance(policy, dict):
            below = rank['lower_degree_count']
            tied = rank['equal_degree_count']
            size = rank['population_count']
            threshold = policy['threshold_percentile']
            expression = (f"Use the singleton percentile of 50" if size == 1 else
                          f"Use the tie-adjusted percentile 100 × (2 × {below} + {tied} − 1) / (2 × ({size} − 1))")
            return (f"The checked degree is {result['degree']}. {expression} and compare it "
                    f"inclusively with {threshold} in the requested reference population. " + handoff)
        derivation = worked_derivation(plan, index)
        if derivation:
            return derivation + ' ' + handoff
    if family == 'S2.11' and result.get('path_found') is True:
        route = result['path_gene_ids']
        return (f"The verified route has {len(route)} vertices, so it has {len(route) - 1} hops. "
                "Preserve its endpoint order and layer direction. " + handoff)
    if family == 'S2.11' and result.get('path_found') is False:
        text = ("A requested endpoint is outside this layer, so it cannot have a layer path."
                if result.get('not_in_layer_gene_ids') else
                "The scoped reachability proof found no path in the requested direction.")
        return text + ' ' + handoff
    return render_family()


def worked_derivation(plan, index):
    """Give short explicit computations only when the visible inputs support them."""
    turn = plan['turns'][index]
    if turn['missing_work']['next_call'] is not None or not isinstance(turn['result'], dict): return ''
    result, request = turn['result'], plan['task']['request']
    family = plan['task']['family']
    visible = [r['observation'] for r in plan['records'] if r['available_at'] <= index
               and r['record_id'] in turn['used_record_ids'] and r['observation']['status'] != 'error']
    if family == 'S2.8' and result.get('degree') is not None:
        sets = [set(n['gene_id'] for n in o['result']['neighbors']) for o in visible
            if o['operation'] == 'get_neighbors' and o['result'].get('neighbors') is not None
            and o['result']['collection']['complete']]
        union = set().union(*sets) if sets else set()
        if sets and len(union) == result['degree'] and len(union) <= 24:
            return ('Distinct-neighbor union: ' + ' union '.join(_compact(sorted(s)) for s in sets)
                    + ' = ' + _compact(sorted(union)) + f"; degree={len(union)}.")
    if family == 'S2.9' and isinstance(result.get('edges'), list):
        return ('Keep only edges with both endpoints in the requested set '
                + _compact(request.get('gene_ids')) + '; the ordered emitted pairs and native weights are '
                + _compact(result['edges']) + '. Collection state=' + _compact(result.get('collection')) + '.')
    if family == 'S2.10' and isinstance(result.get('components'), list):
        groups = result['components']
        if groups and isinstance(groups[0], dict): return ''
        nodes = sorted({g for group in groups for g in group})
        if len(nodes) > 24: return ''
        edges = [e for o in visible if o['operation'] == 'induce_subgraph'
                 for e in (o['result'].get('edges') or []) if set(e['gene_ids']) <= set(nodes)]
        if edges:
            from .s2_components import components
            computed = components(nodes, edges, request['connectivity_kind'])
            require(computed == groups, 'component derivation differs from visible induced edges')
            return (f"For {request['layer_id']}, start with vertices {_compact(nodes)} and retain induced edges "
                    + _compact([e['gene_ids'] for e in edges]) + '. Applying '
                    + request['connectivity_kind'] + ' connectivity gives canonical components '
                    + _compact(computed) + f"; component_count={len(computed)}, sizes="
                    + _compact(sorted(map(len, computed))) + '.')
    return ''


def render_row(row, renderer, plan):
    revised = deepcopy(row)
    fallback = 0
    lattice = 'lattice_context' in plan.get('execution_source', {})
    for i, message in enumerate(m for m in revised['messages'][3:] if m['role'] == 'assistant'):
        if plan.get('explicit_scope_resolver'):
            message['thinking']=('Ask '+plan['tool_events'][0]['call']['name']+' to resolve the literal requested scope.'
                if i==0 else 'The resolver rejected the requested scope with '+plan['terminal']['result']['issue_code']
                +'. Preserve its exact rejected arguments and defer; no graph observation was acquired.')
            continue
        try:
            text = (render_react_turn(plan, i, lambda: renderer.render_turn(plan, i))
                    if lattice else renderer.render_turn(plan, i))
        except (ValueError, KeyError, TypeError, AttributeError):
            fallback += 1
            turn, request = plan['turns'][i], plan['task']['request']
            call = turn['missing_work']['next_call']
            if call:
                text = f"For the literal request {_compact(request)}, the visible evidence requires {_compact(call)}."
            else:
                text = (f"For the literal request {_compact(request)}, the checked evidence establishes "
                        + _compact(turn['result']) + '; continuation=' + turn['decision']['kind'] + '.')
        derivation = '' if lattice else worked_derivation(plan, i)
        if derivation: text = derivation + ' ' + text
        message['thinking'] = text.replace('Membership is already established for ',
                                           'Membership classification is already known for ')
    return revised, fallback
