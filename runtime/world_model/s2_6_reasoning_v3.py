"""Short membership-partition reasoning for every retained S2.6 training type."""
from copy import deepcopy
from dataclasses import asdict, replace
import json

from . import s2_6_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask, _interpretation, _identity_summary, _inventory, _outcome
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.6.{n}' for n in range(1, 26))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta = row['metadata']
    require(meta['catalog_case_id'] in CASE_IDS and meta['split'] == 'train'
            and meta['question_family'] == 'S2.6', 'retained S2.6 training row required')
    harness = json.loads(row['messages'][1]['content'])
    layer = meta['layer_id']
    if meta['catalog_case_id'] == 'S2.6.18':
        require('TFs:missing_context' in row['messages'][2]['content'], 'unknown layer is not visible')
        layer = 'TFs:missing_context'
    return TraceTask(meta['catalog_case_id'], {
        'multiplex_id': harness['active_graph']['multiplex_id'], 'layer_id': layer,
        'gene_ids': deepcopy(meta['input_genes'])}, options={'batch_limit': meta['batch_limit']},
        framing=meta['framing'], workflow_target=execution.CONTINUATION_TARGET
        if meta['framing'] == 'step' else None, split='train'), harness['observations']


def compile_plan(task, observations, row, context, bundle):
    """Adjudicate each prefix of a separately source-replayed native trajectory."""
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.6', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records, turns, events = [], [], []

    def append(observation, at, origin):
        key = fingerprint(observation)
        if key not in {r['record_id'] for r in records}:
            records.append({'record_id': key, 'available_at': at, 'origin': origin,
                            'observation': deepcopy(observation)})
        return key

    for observation in observations:
        append(observation, 0, 'supplied')
    failures = 0
    assistants = [i for i, m in enumerate(row['messages']) if m['role'] == 'assistant']
    for number, position in enumerate(assistants):
        successful = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = execution._policy(data, public, successful)
        independent = inspect_prefix(data, public.to_dict(), successful)
        if data['request']['gene_ids'] is None:
            # Native S2.6 distinguishes an absent list from an invalid member.
            require(proof.status == independent['status'] == 'invalid_input'
                    and proof.next_call is None and independent['next_call'] is None,
                    'missing-list diagnostic unexpectedly acquired evidence')
            proof = replace(proof, issue_code='MISSING_GENES')
            independent['issue_code'] = 'MISSING_GENES'
        previous = events[-1] if events else None
        decision = _outcome(data, proof, previous, failures)
        require(encoded(proof.result) == encoded(independent['result'])
                and encoded(proof.provenance) == encoded(independent['provenance'])
                and proof.coverage == independent['coverage']
                and proof.next_call == independent['next_call']
                and list(proof.used) == independent['used_observations']
                and decision == _decision(data, independent, previous, failures),
                'independent prefix proof differs')
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        require(call == row['messages'][position].get('tool_call'), 'required call differs from native trajectory')
        turn = {'index': number, 'request_interpretation': _interpretation(data),
                'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
                'identities': _identity_summary(data, successful),
                'evidence_inventory': _inventory(records, used, public.graph_version),
                'policy_entrypoint': proof.entrypoint,
                'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                 'issue_code': proof.issue_code},
                'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                'derivations': execution._arithmetic(data, public, records, proof), 'decision': decision}
        validate_values(data, public.to_dict(), records, turn)
        turns.append(turn)
        if call is not None:
            response = deepcopy(row['messages'][position + 1]['content'])
            key = append({'operation': call['name'], 'arguments': deepcopy(call['arguments']), **response},
                         number + 1, 'tool')
            events.append({'turn_index': number, 'call': deepcopy(call), 'response': response, 'record_id': key})
            failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(turns) - 1, 'native trajectory lacks a terminal prefix')
    terminal = execution._terminal(data, proof, decision, events)
    if decision['status'] == 'error':
        last = events[-1]
        terminal['result'] = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                              'arguments': deepcopy(last['call']['arguments']),
                              'partial_results': list(deepcopy(proof.used)), 'coverage': deepcopy(proof.coverage)}
    plan = {'schema_version': 'mentor-rl-s2-6-reasoning-plan-v3', 'case_id': task.case_id,
            'task': data, 'case_spec_bundle_id': bundle['bundle_id'], 'public_graph': public.to_dict(),
            'execution_source': deepcopy(context['_rollout_source_replay'].receipt),
            'records': records, 'turns': turns, 'tool_events': events, 'terminal': terminal}
    plan['plan_id'] = fingerprint(plan)
    return plan


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def render_turn(plan, index):
    turn, task = plan['turns'][index], plan['task']
    visible = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in visible], 'future evidence entered reasoning')
    decision, request = turn['decision'], task['request']
    coverage = turn['missing_work']['coverage']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved' and identity['literal'] != identity['gene_id']:
                lines.append(f"{identity['literal']} maps to {identity['gene_id']} in "
                             f"{items(identity['registry_evidence_ids'])}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The membership call failed with {last['response']['error_code']}; its response permits "
                'one retry. Repeat the same call and gene list.')
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        return (f"The membership call failed with {last['response']['error_code']} and has no retry remaining. "
                f"Keep the checked classifications for {items(coverage['checked_gene_ids'])}; "
                f"{items(coverage['unchecked_gene_ids'])} remain unresolved. Defer.")
    if turn['missing_work']['issue_code']:
        if request['gene_ids'] is None:
            return 'The supplied gene list is null, so there is no specified set to classify. Defer for an explicit list.'
        return f"Layer {request['layer_id']} is not declared in the active graph. Defer for a valid layer."
    if decision['kind'] == 'call':
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append('The saved classification belongs to another graph version and cannot resolve this request.')
                break
        if coverage['checked_gene_ids']:
            lines.append(f"Membership is already established for {items(coverage['checked_gene_ids'])}.")
        call = turn['missing_work']['next_call']
        lines.append(f"Classify the unresolved genes {items(call['arguments']['gene_ids'])} "
                     f"in {request['layer_id']} with get_nodes_by_layer.")
        return ' '.join(lines)
    result = turn['result']
    used = [r['observation'] for r in visible if r['record_id'] in turn['used_record_ids']]
    ids = [p['evidence_id'] for o in used for p in o['provenance']['graph']]
    if ids:
        lines.append(f"The current evidence {items(ids)} classifies every requested gene.")
    else:
        lines.append('The supplied list is empty, so no membership lookup is needed.')
    if isinstance(request['gene_ids'], list) and len(request['gene_ids']) != len(set(request['gene_ids'])):
        lines.append(f"Repeated inputs count once: {items(dict.fromkeys(request['gene_ids']))}.")
    members = result['layer_gene_ids']
    require(len(members) == result['layer_gene_count'], 'partition count differs from listed members')
    lines.append(f"In {request['layer_id']}: {items(members)}, giving {result['layer_gene_count']} distinct genes.")
    lines.append(f"Present elsewhere but absent from this layer: {items(result['not_in_layer_gene_ids'])}. "
                 f"Absent from the multiplex: {items(result['missing_gene_ids'])}.")
    lines.append('The partition is complete; continue to the requested next step.'
                 if decision['kind'] == 'continue' else 'The partition is complete; return it and stop.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    execution._validate_source_row(row, context)
    task, observations = literal_task(row)
    trajectory = [m['tool_call'] if 'tool_call' in m else m['content']
                  for m in row['messages'][3:] if m['role'] == 'tool' or 'tool_call' in m]
    key = fingerprint([asdict(task), observations, trajectory])
    if key not in cache:
        if task.case_id in execution.CASE_IDS:
            from .s2_6_trace_validation_v2 import validate_rollout_plan
            plan = execution.compile_plan(task, observations, execution._acquisition_labels(row), context, bundle,
                                          transport=execution._transport(row))
            validate_rollout_plan(plan, context, bundle)
        else:
            plan = compile_plan(task, observations, row, context, bundle)
        cache[key] = plan, [render_turn(plan, i) for i in range(len(plan['turns']))]
    plan, texts = cache[key]
    final = row['messages'][-1]['content']
    require(all(encoded(plan['terminal'][k]) == encoded(final[k]) for k in
                ('status', 'result', 'provenance', 'continuation_decision'))
            and plan['terminal']['blocked_reason_required'] == bool(final['blocked_reason']), 'terminal target changed')
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'reasoning does not cover every assistant prefix')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    execution._validate_source_row(revised, context)
    return revised, plan
