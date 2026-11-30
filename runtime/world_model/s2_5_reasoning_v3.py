"""Short containing-layer reasoning for every retained S2.5 training type."""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_5_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask, _interpretation, _identity_summary, _inventory, _outcome
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.5.{n}' for n in range(1, 26))
prepare_context = execution.prepare_context
require = execution.require


def literal_task(row):
    meta = row['metadata']
    require(meta['catalog_case_id'] in CASE_IDS and meta['split'] == 'train'
            and meta['question_family'] == 'S2.5', 'retained S2.5 training row required')
    harness = json.loads(row['messages'][1]['content'])
    request = {'multiplex_id': harness['active_graph']['multiplex_id'], 'gene_id': meta['input_gene'],
               **{k: deepcopy(meta[k]) for k in ('layer_scope', 'mode', 'top_k')}, 'cursor': None}
    return TraceTask(meta['catalog_case_id'], request, framing=meta['framing'],
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None,
        split='train'), harness['observations']



def compile_plan(task, observations, row, context, bundle):
    """Adjudicate each prefix of a separately source-replayed native trajectory."""
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.5', 'answer_fields': spec['result']['root_fields']}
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
        previous = events[-1] if events else None
        decision = _outcome(data, proof, previous, failures)
        independent = inspect_prefix(data, public.to_dict(), successful)
        independent_decision = _decision(data, independent, previous, failures)
        # S2.5 asks for a membership classification. Proven global absence is
        # itself a resolved classification in the frozen native contract.
        if proof.result is not None and proof.result.get('present') is False:
            require(proof.next_call is None and proof.issue_code is None
                    and independent['result']['collection']['complete'] is True
                    and independent['result']['layer_ids'] == []
                    and independent['result']['layer_count'] == 0,
                    'absence lacks a complete native membership proof')
            decision = {'kind': 'continue' if task.framing == 'step' else 'stop', 'status': 'resolved',
                        'reason_code': 'WORKFLOW_STEP_COMPLETE' if task.framing == 'step' else 'STANDALONE_REQUEST_COMPLETE',
                        'detail': 'The requested membership classification is complete.',
                        'workflow_target': task.workflow_target}
            independent_decision = deepcopy(decision)
        require(encoded(proof.result) == encoded(independent['result'])
                and encoded(proof.provenance) == encoded(independent['provenance'])
                and proof.coverage == independent['coverage']
                and proof.next_call == independent['next_call']
                and list(proof.used) == independent['used_observations']
                and decision == independent_decision,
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
    if proof.issue_code:
        literal = deepcopy(data['request']); literal['gene'] = literal.pop('gene_id')
        terminal = {'status': decision['status'], 'provenance': deepcopy(proof.provenance),
                    'result': {'issue_code': proof.issue_code, 'request': literal,
                               'rejected_arguments': None, 'partial_results': list(deepcopy(proof.used))},
                    'continuation_decision': decision['kind'], 'blocked_reason_required': True}
    else:
        terminal = execution._terminal(data, proof, decision, events)
    if decision['status'] == 'error':
        last = events[-1]
        terminal['result'] = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                              'arguments': deepcopy(last['call']['arguments']),
                              'partial_results': list(deepcopy(proof.used)), 'coverage': deepcopy(proof.coverage)}
    plan = {'schema_version': 'mentor-rl-s2-5-reasoning-plan-v3', 'case_id': task.case_id,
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
    used = [r['observation'] for r in visible if r['record_id'] in turn['used_record_ids']]
    decision, request = turn['decision'], task['request']
    coverage = turn['missing_work']['coverage'] or {}
    ids = [p['evidence_id'] for o in used for p in o['provenance']['graph']]
    lines = []
    gene = turn['identities'][0]['gene_id'] or request['gene_id']
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"{identity['literal']} maps to {identity['gene_id']} in {items(identity['registry_evidence_ids'])}.")
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        return (f"The membership call failed with {last['response']['error_code']}; its response permits one retry. "
                'Repeat the same call with unchanged arguments.')
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        return (f"The membership call failed with {last['response']['error_code']} and has no retry remaining. "
                f"Keep the checked evidence {items(ids)}; the requested containing-layer list is still incomplete. Defer.")
    if turn['missing_work']['issue_code']:
        return (f"The requested scope {items(request['layer_scope']['layer_ids'])} contains an unregistered layer. "
                'That does not establish gene absence. Defer for a valid layer selection.')
    if decision['kind'] == 'call':
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
        call = turn['missing_work']['next_call']
        if call['arguments']['cursor'] is not None:
            pages = [o for o in used if o['operation'] == 'get_gene_layers']
            for page in pages:
                lines.append(f"The visible page lists {items(page['result']['layer_ids'])}.")
            lines.append('Follow the returned cursor to finish the requested layer list.')
        else:
            if ids:
                lines.append(f"Reuse {items(ids)} for checked layers {items(coverage.get('checked_layer_ids', []))}.")
            scope = call['arguments']['layer_scope']
            selected = items(scope['layer_ids']) if scope['kind'] == 'layers' else ('all declared layers' if scope['layer_family'] is None else scope['layer_family'] + ' layers')
            requested = 'complete containing-layer list' if request['mode'] == 'complete' else f"first {request['top_k']} containing layers in registered order"
            lines.append(f"The available evidence does not establish the {requested} for {gene}. "
                         f"Query get_gene_layers over {selected}.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'terminal result missing')
    if result['present'] is False:
        return (f"Evidence {items(ids)} reports that {gene} is absent from the multiplex. "
                'The containing-layer list is [], so its count is 0. This resolves the membership classification; '
                + ('continue to the requested later step.' if decision['kind'] == 'continue' else 'return it and stop.'))
    members, collection = result['layer_ids'], result['collection']
    require(len(members) == collection['returned_count'], 'membership returned count differs')
    pages = [o for o in used if o['operation'] == 'get_gene_layers']
    if len(pages) > 1:
        for page in pages:
            lines.append(f"The membership page lists {items(page['result']['layer_ids'])}.")
        lines.append(f"Merge distinct containing layers in registered order: {items(members)}, giving {len(members)} returned layers.")
    else:
        lines.append(f"Evidence {items(ids)} gives containing layers {items(members)} for {gene}; returned_count is {len(members)}.")
    if collection['complete']:
        require(result['layer_count'] == collection['total_count'] == len(members), 'complete total differs')
        lines.append(f"Coverage is complete, so the containing-layer total is {len(members)}.")
    elif collection['total_count'] is None:
        lines.append('The bounded list does not disclose a full total; keep layer_count and total_count null.')
    else:
        lines.append(f"The tool reports the full total as {collection['total_count']}; do not infer it from the displayed prefix.")
    lines.append('This membership step is complete; continue with the requested later work.'
                 if decision['kind'] == 'continue' else 'This satisfies the request; stop.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    execution._validate_source_row(row, context)
    task, observations = literal_task(row)
    trajectory = [m['tool_call'] if 'tool_call' in m else m['content']
                  for m in row['messages'][3:] if m['role'] == 'tool' or 'tool_call' in m]
    key = fingerprint([asdict(task), observations, trajectory])
    if key not in cache:
        if task.case_id in execution.CASE_IDS:
            from .s2_5_trace_validation_v2 import validate_rollout_plan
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
