"""Source-executed S2.4 training reasoning; frozen targets stay untouched."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import load_registry_context
from .s2_4_case_repairs import load_build_contract
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_corpus import _failure
from .s2_production_cases_4_6 import prepare_context as prepare_production, validate_row
from .s2_sources import load_source_view
from .s2_subgraphs import SubgraphIndex
from .s2_trace_plan_v2 import TraceTask, _interpretation, _identity_summary, _inventory, _outcome
from .s2_trace_policy_v2 import PublicGraph, decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'mentor-rl-s2-4-trace-rollout-plan-v2'
CASE_IDS = tuple(f'S2.4.{n}' for n in (1, 2, 3, 4, 7, 10, 11, 12, 14, 15, 16, 17, 18, 19, 20, 21, 24))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(set(row) == {'row_id', 'messages', 'tools', 'metadata'}
            and meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.4'
            and meta['split'] == 'train', 'only editable frozen S2.4 training rows are accepted')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected S2.4 prefix')
    harness = json.loads(messages[1]['content'])
    request = {'multiplex_id': harness['active_graph']['multiplex_id'], 'gene_id': meta['input_gene'],
               **{k: deepcopy(meta[k]) for k in ('layer_scope', 'direction', 'mode', 'top_k')}, 'cursor': None}
    framing = meta['framing']
    require(framing in ('direct', 'step'), 'unknown request framing')
    return TraceTask(meta['catalog_case_id'], request, options={'ranking': meta['ranking']}, framing=framing,
                     workflow_target=CONTINUATION_TARGET if framing == 'step' else None, split='train'), deepcopy(harness['observations'])


def prepare_context(baseline, bundle):
    from scripts.freeze_world_model_s2_baseline import Inputs
    inputs = Inputs(ROOT)
    require({c['case_id'] for c in bundle['cases'] if c['family'] == 'S2.4' and c['disposition'] == 'editable'} == set(CASE_IDS),
            'S2.4 frozen editability differs')
    pins = {p['path']: p for p in bundle['metadata_input_pins']}
    inputs.verify(pins['runtime/world_model/s2_4_v1.json'])
    contract = load_build_contract()
    for key in ('source_manifest', 'prompt_bank', 'registry_index', 'request_bank', 'repair_request_bank'):
        inputs.verify(contract[key])
    source = next(s for s in baseline['source_views'] if s['manifest']['path'] == contract['source_manifest']['path'])
    require(source['manifest']['sha256'] == contract['source_manifest']['sha256'], 'source binding differs')
    for pin in source['native_source_pins']:
        inputs.verify(pin)
    view = load_source_view(inputs.path(contract['source_manifest']['path']))
    require(view.graph_version == source['graph_version'], 'source graph differs')
    recipe, _ = inputs.json(baseline['recipe'])
    context = {'view': view, 'index': SubgraphIndex(view), 'contract': contract,
               'bank': load_s2_prompt_banks(contract['prompt_bank']),
               'registry': load_registry_context(contract['registry_index']), 'seed': recipe['seed']}
    prepare_production(context, 'S2.4')
    context['_rollout_inputs'] = inputs
    context['_rollout_replay'] = SourceReplay(ValidationSource(view, context['registry']))
    context['_rollout_public'] = PublicGraph.from_view(view)
    context['_rollout_runtimes'] = {}
    context['_rollout_cache'] = {}
    context['rollout_stats'] = dict(rows_adapted=0, producer_compilations=0, independent_validations=0, cache_hits=0, row_validations=0)
    inputs.assert_unchanged()
    return context


def _schedule(case):
    operation = 'get_neighbors' if case == 'S2.4.20' else 'get_neighbor_layers'
    failures = {'S2.4.14': [None], 'S2.4.15': [1, False], 'S2.4.16': [1, 0], 'S2.4.20': [None]}.get(case)
    return {operation: failures} if failures is not None else {}


def _transport(case):
    return {'page_size': 1 if case in ('S2.4.17', 'S2.4.18') else None,
            'disclose_total': case != 'S2.4.17', 'overlap': 0, 'empty_page_at': None}


def _native_response(call, label, context, transport):
    from .s2_neighbor_layers import NeighborLayersRuntime
    from .s2_neighbors import NeighborRuntime
    key = call['name'], fingerprint(transport)
    if key not in context['_rollout_runtimes']:
        cls = NeighborLayersRuntime if call['name'] == 'get_neighbor_layers' else NeighborRuntime
        context['_rollout_runtimes'][key] = cls(context['view'], index=context['index'].native_index, **transport)
    return getattr(context['_rollout_runtimes'][key], call['name'])(**call['arguments'], evidence_id=label)


def _terminal(task, proof, decision, events, public):
    if decision['status'] == 'error':
        # The approved repaired cases report atomic native coverage even when
        # the remaining acquisition batches a whole missing layer.
        from .s2_4_case_repairs import _native_coverage
        from .s2_trace_derivations_v2 import public_graph
        from .s2_trace_policy_v2 import _identities
        canonical, _, _ = _identities(task['request'], list(proof.used))
        coverage = _native_coverage(public_graph(public), canonical, list(proof.used))
        last = events[-1]
        result = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                  'arguments': deepcopy(last['call']['arguments']), 'partial_results': deepcopy(list(proof.used)), 'coverage': coverage}
    elif proof.issue_code:
        result = {'issue_code': proof.issue_code,
                  'request': {'gene': task['request']['gene_id'], **{k: deepcopy(v) for k, v in task['request'].items() if k != 'gene_id'},
                              'ranking': task['options']['ranking']}, 'rejected_arguments': None, 'partial_results': []}
    else:
        result = deepcopy(proof.result)
    return {'status': decision['status'], 'provenance': deepcopy(proof.provenance), 'result': result,
            'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}


def compile_plan(task, observations, labels, context, bundle):
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.4', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    from .s2_multiplex import MultiplexRuntime
    raw_scope = data['request']['layer_scope']
    normalized_scope = MultiplexRuntime(public)._scope(raw_scope, MultiplexRuntime(public).resolve_scope(raw_scope))
    normalization = ({'raw_scope': deepcopy(raw_scope), 'canonical_scope': normalized_scope,
                      'rule': 'unique_selected_layer_ids_in_registered_manifest_order'}
                     if encoded(raw_scope) != encoded(normalized_scope) else None)
    records = []
    for observation in observations:
        record = {'record_id': fingerprint(observation), 'available_at': 0, 'origin': 'supplied', 'observation': deepcopy(observation)}
        if record['record_id'] not in {r['record_id'] for r in records}:
            records.append(record)
    events, turns, failures = [], [], 0
    faults, transport = _schedule(task.case_id), _transport(task.case_id)
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = decide('S2.4', public, data['request'], data['options'], visible)
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        if call is not None and normalization is not None and call['name'] == 'get_neighbor_layers' and call['arguments']['layer_scope'] == raw_scope:
            call = deepcopy(call)
            call['arguments']['layer_scope'] = deepcopy(normalized_scope)
        index = len(turns)
        turns.append({'index': index, 'request_interpretation': _interpretation(data),
                      'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
                      'identities': _identity_summary(data, visible), 'evidence_inventory': _inventory(records, used, public.graph_version),
                      'policy_entrypoint': proof.entrypoint,
                      'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                       'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                      'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                      'derivations': derivations(data, public, records, proof), 'decision': decision})
        if call is None:
            terminal = _terminal(data, proof, decision, events, public.to_dict())
            break
        require(len(events) < len(labels) and call['name'] in ('get_neighbor_layers', 'get_neighbors'), 'undeclared source acquisition')
        label = labels[len(events)]
        allowance = faults.get(call['name'], [])[len(events)] if len(events) < len(faults.get(call['name'], [])) else False
        response = _failure(allowance) if allowance is not False else _native_response(call, label, context, transport)
        require((label is None) == (response['status'] == 'error'), 'source acquisition label/failure mismatch')
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response), 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'source execution omitted original acquisitions')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
            'execution_source': deepcopy(context['_rollout_replay'].receipt), 'records': records, 'turns': turns,
            'tool_events': events, 'terminal': terminal, 'acquisition_labels': deepcopy(labels), 'faults': faults, 'transport': transport,
            'scope_normalization': normalization}
    plan['plan_id'] = fingerprint(plan)
    return plan


def acquisition_labels(row):
    labels = []
    for message in row['messages'][3:]:
        if message['role'] == 'tool':
            response = message['content']
            ids = [r['evidence_id'] for channel in ('registry', 'graph') for r in response['provenance'][channel]]
            require(response['status'] == 'error' or len(ids) == 1, 'native acquisition attribution differs')
            labels.append(None if response['status'] == 'error' else ids[0])
    return labels


def adapt_row(row, context, bundle, *, plan=None):
    from .s2_4_trace_validation_v2 import validate_rollout_plan
    from .s2_4_trace_render_v2 import render_plan, validate_render_plan
    task, observations = literal_task(row)
    validate_row(row, context)
    stats = context['rollout_stats']
    stats['row_validations'] += 1
    labels = acquisition_labels(row)
    key = fingerprint({'task': asdict(task), 'observations': observations, 'labels': labels})
    cache = context['_rollout_cache']
    if key not in cache:
        if plan is None:
            plan = compile_plan(task, observations, labels, context, bundle)
            stats['producer_compilations'] += 1
        expected = {**asdict(task), 'family': 'S2.4', 'answer_fields': get_case_spec(bundle, task.case_id)['result']['root_fields']}
        require(encoded(plan['task']) == encoded(expected) and plan['acquisition_labels'] == labels,
                'supplied plan changes the literal request or labels')
        require(encoded([r['observation'] for r in plan['records'] if r['origin'] == 'supplied']) ==
                encoded(list({fingerprint(o): o for o in observations}.values())), 'supplied context differs')
        validation = validate_rollout_plan(plan, context, bundle)
        slots = render_plan(plan)
        validate_render_plan(plan, slots)
        stats['independent_validations'] += 1
        cache[key] = deepcopy({'plan': plan, 'slots': slots, 'validation': validation})
    else:
        stats['cache_hits'] += 1
        require(plan is None or encoded(plan) == encoded(cache[key]['plan']), 'supplied plan differs from validated cache')
    cached = cache[key]
    terminal, target = cached['plan']['terminal'], row['messages'][-1]['content']
    require(all(encoded(terminal[k]) == encoded(target[k]) for k in ('status', 'provenance', 'result', 'continuation_decision'))
            and terminal['blocked_reason_required'] == bool(target['blocked_reason']), 'source execution changes the approved target')
    assistants = [i for i, m in enumerate(row['messages']) if m['role'] == 'assistant']
    require(len(assistants) == len(cached['slots']), 'current assistant prefix count differs')
    for event, index in zip(cached['plan']['tool_events'], assistants):
        require(encoded(event['call']) == encoded(row['messages'][index]['tool_call'])
                and encoded(event['response']) == encoded(row['messages'][index + 1]['content']), 'source call or response differs')
    revised = deepcopy(row)
    for index, slots in zip(assistants, cached['slots']):
        revised['messages'][index]['thinking'] = '\n'.join(slots.values())
    preserved = deepcopy(revised)
    for index in assistants:
        preserved['messages'][index]['thinking'] = row['messages'][index]['thinking']
    require(encoded(preserved) == encoded(row), 'non-thinking row fields changed')
    validate_row(revised, context)
    stats['row_validations'] += 1
    stats['rows_adapted'] += 1
    return {'row': revised, **deepcopy(cached)}
