"""Source-backed reasoning revisions for the thirteen editable S2.8 types.

This additive family adapter retains approved diagnostic and exhausted-retry
result variants that differ from a successful degree result. Targets are only
compared after execution; policies receive literal requests and visible evidence.
"""

from copy import deepcopy
from dataclasses import asdict
import json

from .s2_8_trace_pilot_v2 import prepare_context as prepare_pilot_context
from .s2_audit_cases_7_10 import matches
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_production_context_7_10 import validate_row as validate_production_row
from .s2_trace_plan_v2 import (
    TraceTask, _interpretation, _identity_summary, _inventory, _outcome,
)
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource
from .s2_corpus import _failure


VERSION = 'mentor-rl-s2-8-trace-rollout-plan-v2'
CASE_IDS = tuple(f'S2.8.{number}' for number in (2, 6, 7, 9, 11, 16, 19, 20, 21, 22, 26, 27, 31))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'
LITERAL_FIELDS = {'gene', 'multiplex_id', 'layer_scope', 'direction', 'request_kind', 'hub_policy'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    """Extract only literal request fields and supplied observation records."""
    require(isinstance(row, dict) and set(row) == {'row_id', 'messages', 'tools', 'metadata'},
            'rollout requires an ordinary four-field production row')
    metadata, messages = row['metadata'], row['messages']
    case = metadata.get('catalog_case_id')
    require(case in CASE_IDS and metadata.get('question_family') == 'S2.8', 'rollout case is not an editable S2.8 type')
    require(metadata.get('split') == 'train', 'rollout authoring accepts training rows only')
    require(len(messages) >= 4 and [item['role'] for item in messages[:3]] == ['system', 'harness', 'user']
            and messages[-1]['role'] == 'assistant' and 'content' in messages[-1], 'unexpected production trajectory')
    request = deepcopy(metadata['request'])
    require(set(request) == LITERAL_FIELDS, 'literal degree request has missing or extra fields')
    framing = metadata.get('framing')
    require(framing in ('direct', 'step'), 'unknown degree request framing')
    harness = json.loads(messages[1]['content'])
    require(set(harness) == {'active_graph', 'observations'} and isinstance(harness['observations'], list),
            'degree rollout requires its supplied harness context')
    arguments = {'gene_id': request.pop('gene'), **request}
    return (TraceTask(case, arguments, framing=framing,
                      workflow_target=CONTINUATION_TARGET if framing == 'step' else None, split='train'),
            deepcopy(harness['observations']))


def prepare_context(baseline, bundle):
    """Reuse the complete native view and original row validators, never seeds."""
    editable = tuple(case['case_id'] for case in bundle['cases']
                     if case['family'] == 'S2.8' and case['disposition'] == 'editable')
    require(set(editable) == set(CASE_IDS), 'editable family scope differs from the frozen revision policy')
    context = prepare_pilot_context(baseline, bundle)
    from .s2_degrees import DegreeRuntime
    native = DegreeRuntime(context['view'], index=context['_degree_index'])
    context['_rollout_degree_runtime'] = native
    source = SourceReplay(ValidationSource(context['view'], context['registry']))
    source.runtimes[(context['view'].graph_version, 'get_degree')] = native
    context['_rollout_source_replay'] = source
    context['_rollout_plan_cache'] = {}
    context['rollout_stats'] = {'rows_adapted': 0, 'producer_compilations': 0, 'independent_validations': 0,
                                'cache_hits': 0, 'row_validations': 0}
    return context


def _validate_source_row(row, context):
    validate_production_row(row, context)
    classified = dict(row)
    classified['_audit_source'] = context['_features'].for_row(row)
    require(matches(row['metadata']['catalog_case_id'], classified), 'row fails its approved S2.8 source predicate')
    context['rollout_stats']['row_validations'] += 1


def _acquisition_labels(row):
    """Read acquisition names only; response facts never enter the policy."""
    labels = []
    for message in row['messages'][3:]:
        if message['role'] != 'tool':
            continue
        response = message['content']
        if response['status'] == 'error':
            labels.append(None)
            continue
        identities = [record['evidence_id'] for channel in ('registry', 'graph')
                      for record in response['provenance'][channel]]
        require(len(identities) == 1, 'a successful degree acquisition requires one original evidence label')
        labels.append(identities[0])
    return labels


def _arithmetic_proof(task, public, records, proof):
    """Declare the approved undirected/incident arithmetic equivalence.

    Frozen shared arithmetic expects a normalized direction on measured-value
    proofs. Keep the real request/result and every observation untouched, and
    prove the equivalent undirected calculation as an explicit extra packet.
    The independent family checker must establish the equivalence before using
    the original strict arithmetic validator on that packet.
    """
    result = proof.result
    equivalent = (result is not None and task['request']['direction'] == 'incident'
                  and all(public.layers[layer].directed is False for layer in result['resolved_layer_ids']))
    if not equivalent:
        return derivations(task, public, records, proof), None
    canonical_task = deepcopy(task)
    canonical_task['request']['direction'] = 'undirected'
    successful = [record['observation'] for record in records if record['observation']['status'] != 'error']
    canonical = decide('S2.8', public, canonical_task['request'], canonical_task['options'], successful)
    require(canonical.result is not None and canonical.next_call is None and not canonical.issue_code,
            'equivalent undirected arithmetic is not complete at this visible prefix')
    expected_result = deepcopy(result)
    expected_result['direction'] = 'undirected'
    require(encoded(canonical.result) == encoded(expected_result)
            and encoded(canonical.provenance) == encoded(proof.provenance)
            and encoded(canonical.used) == encoded(proof.used),
            'incident/undirected equivalence changes a statistic, query scope, or supporting observation')
    used = list(dict.fromkeys(fingerprint(observation) for observation in canonical.used))
    packet = {'task': canonical_task, 'result': deepcopy(canonical.result), 'provenance': deepcopy(canonical.provenance),
              'used_record_ids': used, 'evidence_inventory': _inventory(records, used, public.graph_version),
              'derivations': derivations(canonical_task, public, records, canonical),
              'basis': {'requested_direction': 'incident', 'proof_direction': 'undirected',
                        'resolved_layer_ids': list(result['resolved_layer_ids']),
                        'layer_directed': [{'layer_id': layer, 'directed': public.layers[layer].directed}
                                           for layer in result['resolved_layer_ids']],
                        'rule': 'incident_union_equals_undirected_union_when_all_selected_layers_are_undirected'}}
    return [], packet


def _partial_degree(task, public, records, main):
    if task['request']['request_kind'] != 'degree_and_hub' or main.result is not None:
        return None
    partial_task = deepcopy(task)
    partial_task['request'].update(request_kind='degree_only', hub_policy=None)
    visible = [record['observation'] for record in records if record['observation']['status'] != 'error']
    proof = decide('S2.8', public, partial_task['request'], partial_task['options'], visible)
    if proof.next_call is not None or proof.issue_code or proof.result is None:
        return None
    used = list(dict.fromkeys(fingerprint(observation) for observation in proof.used))
    arithmetic, equivalence = _arithmetic_proof(partial_task, public, records, proof)
    return {'task': partial_task, 'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
            'used_record_ids': used, 'evidence_inventory': _inventory(records, used, public.graph_version),
            'derivations': arithmetic, 'direction_equivalence_proof': equivalence}


def _terminal(task, proof, decision, events):
    literal = {'gene': task['request']['gene_id'], **{key: deepcopy(task['request'][key]) for key in
               ('multiplex_id', 'layer_scope', 'direction', 'request_kind', 'hub_policy')}}
    used = list(deepcopy(proof.used))
    if decision['status'] == 'error':
        failure = events[-1]
        result = {'failed_tool': failure['call']['name'], 'error_code': failure['response']['error_code'],
                  'arguments': deepcopy(failure['call']['arguments']), 'partial_results': used, 'coverage': None}
    elif proof.issue_code:
        result = {'issue_code': proof.issue_code, 'request': literal, 'rejected_arguments': None,
                  'partial_results': used, 'coverage': None}
    else:
        result = deepcopy(proof.result)
    return {'status': decision['status'], 'provenance': deepcopy(proof.provenance), 'result': result,
            'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}


def compile_plan(task, observations, labels, context, bundle):
    """Execute the source-blind reference policy with original acquisition IDs."""
    spec = get_case_spec(bundle, task.case_id)
    task_data = {**asdict(task), 'family': 'S2.8', 'answer_fields': spec['result']['root_fields']}
    public = context['_pilot_executor'].public
    records = [{'record_id': fingerprint(observation), 'available_at': 0, 'origin': 'supplied',
                'observation': deepcopy(observation)} for observation in observations]
    require(len({record['record_id'] for record in records}) == len(records), 'duplicate supplied observation records')
    events, turns, failures = [], [], 0
    faults = {'get_degree': [1, 0]} if task.case_id == 'S2.8.26' else {}
    while True:
        visible = [record['observation'] for record in records if record['observation']['status'] != 'error']
        proof = decide('S2.8', public, task_data['request'], task_data['options'], visible)
        used = list(dict.fromkeys(fingerprint(observation) for observation in proof.used))
        decision = _outcome(task_data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        arithmetic, equivalence = _arithmetic_proof(task_data, public, records, proof)
        turn = {'index': index, 'request_interpretation': _interpretation(task_data),
                'visible_record_ids': [record['record_id'] for record in records], 'used_record_ids': used,
                'identities': _identity_summary(task_data, visible),
                'evidence_inventory': _inventory(records, used, public.graph_version), 'policy_entrypoint': proof.entrypoint,
                'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                 'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                'derivations': arithmetic, 'direction_equivalence_proof': equivalence, 'decision': decision,
                'partial_degree_proof': _partial_degree(task_data, public, records, proof)}
        turns.append(turn)
        if call is None:
            terminal = _terminal(task_data, proof, decision, events)
            break
        require(call['name'] == 'get_degree' and len(events) < len(labels), 'source policy requested an undeclared or unlabelled acquisition')
        identity = labels[len(events)]
        if task.case_id == 'S2.8.26':
            require(len(events) < 2 and identity is None, 'exhausted-rank transport schedule changed')
            response = _failure(faults['get_degree'][len(events)])
        else:
            require(isinstance(identity, str) and bool(identity.strip()), 'successful acquisition lacks its original evidence label')
            response = context['_rollout_degree_runtime'].get_degree(**call['arguments'], evidence_id=identity)
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response), 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'source execution did not consume the declared acquisition labels')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': task_data,
            'public_graph': public.to_dict(), 'execution_source': deepcopy(context['_rollout_source_replay'].receipt),
            'records': records, 'turns': turns, 'tool_events': events, 'terminal': terminal,
            'acquisition_labels': deepcopy(labels), 'faults': faults}
    plan['plan_id'] = fingerprint(plan)
    return plan


def _bind_plan(plan, task, observations, labels, bundle):
    spec = get_case_spec(bundle, task.case_id)
    expected = {**asdict(task), 'family': 'S2.8', 'answer_fields': spec['result']['root_fields']}
    require(encoded(plan['task']) == encoded(expected), 'cached rollout task differs from this literal request')
    supplied = [record['observation'] for record in plan['records'] if record['origin'] == 'supplied']
    require(encoded(supplied) == encoded(observations) and plan['acquisition_labels'] == labels,
            'cached rollout context or acquisition labels differ from this row')


def adapt_row(row, context, bundle, *, plan=None):
    """Render every current assistant segment, preserving the entire trajectory."""
    from .s2_8_trace_validation_v2 import validate_rollout_plan
    from .s2_8_trace_render_v2 import render_plan, validate_render_plan
    task, observations = literal_task(row)
    spec = get_case_spec(bundle, task.case_id)
    require(spec['disposition'] == 'editable', 'protected types cannot enter rollout authoring')
    _validate_source_row(row, context)
    labels = _acquisition_labels(row)
    key = fingerprint({'task': asdict(task), 'observations': observations, 'acquisition_labels': labels})
    cache, stats = context['_rollout_plan_cache'], context['rollout_stats']
    if key not in cache:
        if plan is None:
            plan = compile_plan(task, observations, labels, context, bundle)
            stats['producer_compilations'] += 1
        _bind_plan(plan, task, observations, labels, bundle)
        validation = validate_rollout_plan(plan, context, bundle)
        slots = render_plan(plan)
        validate_render_plan(plan, slots)
        stats['independent_validations'] += 1
        cache[key] = deepcopy({'plan': plan, 'slots': slots, 'validation': validation})
    else:
        stats['cache_hits'] += 1
        if plan is not None:
            require(encoded(plan) == encoded(cache[key]['plan']), 'caller plan differs from the independently validated cache')
    cached = cache[key]
    _bind_plan(cached['plan'], task, observations, labels, bundle)
    terminal = cached['plan']['terminal']
    target = row['messages'][-1]['content']
    require(all(encoded(terminal[field]) == encoded(target[field]) for field in
                ('status', 'provenance', 'result', 'continuation_decision'))
            and terminal['blocked_reason_required'] == bool(target['blocked_reason']),
            'source execution changes an approved terminal target or blocker requirement')
    assistants = [index for index, message in enumerate(row['messages']) if message['role'] == 'assistant']
    require(len(assistants) == len(cached['slots']), 'rendered prefixes do not match current assistant segments')
    for event, index in zip(cached['plan']['tool_events'], assistants):
        require(encoded(row['messages'][index]['tool_call']) == encoded(event['call'])
                and encoded(row['messages'][index + 1]['content']) == encoded(event['response']),
                'source execution changes an original call or response')
    revised = deepcopy(row)
    for index, slots in zip(assistants, cached['slots']):
        require(isinstance(slots, dict) and all(isinstance(value, str) for value in slots.values()), 'renderer slots must be factual prose strings')
        revised['messages'][index]['thinking'] = '\n'.join(value for value in slots.values() if value)
        require(revised['messages'][index]['thinking'].strip(), 'renderer produced empty reasoning')
    preserved = deepcopy(revised)
    for index in assistants:
        preserved['messages'][index]['thinking'] = row['messages'][index]['thinking']
    require(encoded(preserved) == encoded(row), 'rollout changed a field outside current assistant thinking')
    _validate_source_row(revised, context)
    stats['rows_adapted'] += 1
    return {'row': revised, **deepcopy(cached)}
