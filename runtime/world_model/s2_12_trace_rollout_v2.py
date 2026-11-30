"""Source-executed S2.12 family candidates; only assistant reasoning changes."""

from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path

from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask, _identity_summary, _interpretation, _inventory, _outcome
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import derivations
from .s2_trace_tools_v2 import FixtureExecutor


ROOT = Path(__file__).resolve().parents[2]
VERSION = 'mentor-rl-s2-12-trace-rollout-plan-v2'
FAMILY = 'S2.12'
CASE_IDS = tuple(f'S2.12.{n}' for n in (3, 4, 7, 8, 9, 13, 14, 16, 17, 21, 23, 24, 25, 30, 32, 33, 34, 35, 36))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'
LITERAL_FIELDS = {'genes', 'multiplex_id', 'layer_id'}
OPTION_FIELDS = ('question_kind', 'claim', 'truth_scope', 'truth_layer_ids', 'truth_family', 'statement', 'require_membership')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    require(set(row) == {'row_id', 'messages', 'tools', 'metadata'}, 'ordinary four-field training row required')
    meta, messages = row['metadata'], row['messages']
    require(meta.get('question_family') == FAMILY and meta.get('catalog_case_id') in CASE_IDS
            and meta.get('split') == 'train', 'only editable S2.12 training types may be revised')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user']
            and messages[-1]['role'] == 'assistant', 'unexpected training trajectory')
    request = deepcopy(meta['request'])
    require(set(request) == LITERAL_FIELDS, 'literal singleton request fields differ')
    options = {key: deepcopy(meta[key]) for key in OPTION_FIELDS}
    framing = meta['framing']
    require(framing in ('direct', 'step'), 'unknown request framing')
    harness = json.loads(messages[1]['content'])
    require(set(harness) == {'active_graph', 'observations'} and isinstance(harness['observations'], list),
            'explicit source harness required')
    task = TraceTask(meta['catalog_case_id'], request, options=options, framing=framing,
                     workflow_target=CONTINUATION_TARGET if framing == 'step' else None, split='train')
    resolver_required = request['multiplex_id'] != harness['active_graph']['multiplex_id']
    return task, deepcopy(harness['observations']), resolver_required


def prepare_context(baseline, bundle):
    from scripts.freeze_world_model_s2_baseline import Inputs
    from .s2_12_corpus import load_build_contract
    from .s2_12_sources import load_source_view as load_pen_view
    from .s2_sources import load_source_view
    from .s2_2_identity import load_registry_context
    from .s1_prompt_banks import load_s2_prompt_banks
    from .s2_subgraphs import SubgraphIndex
    from .s2_production_12_identity import prepare_context as prepare_production
    inputs = Inputs(ROOT)
    require({c['case_id'] for c in bundle['cases'] if c['family'] == FAMILY and c['disposition'] == 'editable'}
            == set(CASE_IDS), 'S2.12 editability differs from pinned policy')
    pins = {pin['path']: pin for pin in bundle['metadata_input_pins']}
    contract_path = 'runtime/world_model/s2_12_v1.json'
    inputs.verify(pins[contract_path])
    contract = load_build_contract(ROOT / contract_path)
    views = []
    for field, loader in (('source_manifest', load_pen_view), ('previous_source_manifest', load_source_view)):
        pin = contract[field]
        inputs.verify(pin)
        frozen = next(source for source in baseline['source_views'] if source['manifest'] == pin)
        for native in frozen['native_source_pins']:
            inputs.verify(native)
        view = loader(inputs.path(pin['path']))
        require(view.graph_version == frozen['graph_version'], 'native source version differs')
        views.append(view)
    for field in ('prompt_bank', 'registry_index', 'request_bank'):
        inputs.verify(contract[field])
    recipe, _ = inputs.json(baseline['recipe'])
    context = {'view': views[0], 'old_view': views[1], 'index': SubgraphIndex(views[0]),
               'contract': contract, 'bank': load_s2_prompt_banks(contract['prompt_bank']),
               'registry': load_registry_context(contract['registry_index']), 'seed': recipe['seed']}
    prepared = prepare_production(context, FAMILY)
    inputs.verify(prepared['contract']['production_request_bank'])
    context['_rollout_executor'] = FixtureExecutor(views[0], registry=context['registry'], other_views=(views[1],))
    context['_rollout_inputs'] = inputs
    context['_rollout_plan_cache'] = {}
    context['rollout_stats'] = {'rows_adapted': 0, 'producer_compilations': 0, 'independent_validations': 0,
                                'cache_hits': 0, 'row_validations': 0}
    inputs.assert_unchanged()
    return context


def _validate_source_row(row, context):
    from .s2_production_12_identity import validate_row
    validate_row(row, context)
    context['rollout_stats']['row_validations'] += 1


def _acquisition_labels(row):
    labels = []
    for message in row['messages'][3:]:
        if message['role'] != 'tool':
            continue
        response = message['content']
        identities = [p['evidence_id'] for channel in ('registry', 'graph')
                      for p in response.get('provenance', {}).get(channel, [])]
        require(len(identities) <= 1, 'atomic acquisition has multiple evidence IDs')
        labels.append(identities[0] if identities else None)
    return labels


def _terminal(task, proof, decision, events, visible):
    if decision['status'] == 'error':
        from .s2_3_corpus import _provenance
        used = [deepcopy(r['observation']) for r in visible if r['observation']['status'] != 'error']
        last = events[-1]
        return {'status': 'error', 'provenance': _provenance(used),
                'result': {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'],
                           'arguments': deepcopy(last['call']['arguments']), 'partial_results': used, 'coverage': None},
                'continuation_decision': 'defer', 'blocked_reason_required': True}
    if proof.issue_code:
        rejected = events[-1]['call']['arguments'] if events and not events[-1]['response']['provenance']['graph'] else None
        result = {'issue_code': proof.issue_code, 'request': deepcopy(task['request']),
                  'rejected_arguments': deepcopy(rejected), 'partial_results': list(deepcopy(proof.used))}
    else:
        result = deepcopy(proof.result)
    return {'status': decision['status'], 'provenance': deepcopy(proof.provenance), 'result': result,
            'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}


def compile_plan(task, observations, labels, resolver_required, context, bundle):
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': FAMILY, 'answer_fields': spec['result']['root_fields']}
    executor, records = context['_rollout_executor'], []
    for observation in observations:
        if not any(r['observation'] == observation for r in records):
            records.append({'record_id': fingerprint(observation), 'available_at': 0, 'origin': 'supplied',
                            'observation': deepcopy(observation)})
    public = executor.public
    events, turns, failures = [], [], 0
    faults = {'get_nodes_by_layer': [1, False]} if task.case_id == 'S2.12.30' else {}
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = decide(FAMILY, public, data['request'], data['options'], visible)
        if resolver_required and not events:
            require(task.case_id == 'S2.12.35' and proof.issue_code == 'UNKNOWN_MULTIPLEX' and not visible,
                    'unreviewed external-multiplex resolver request')
            args = {'multiplex_id': data['request']['multiplex_id'], 'layer_id': data['request']['layer_id'],
                    'gene_ids': deepcopy(data['request']['genes'])}
            proof = replace(proof, next_call={'name': 'get_nodes_by_layer', 'arguments': args}, issue_code=None, status='resolved')
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        turn = {'index': index, 'request_interpretation': _interpretation(data),
                'visible_record_ids': [r['record_id'] for r in records], 'used_record_ids': used,
                'identities': _identity_summary(data, visible), 'evidence_inventory': _inventory(records, used, public.graph_version),
                'policy_entrypoint': proof.entrypoint,
                'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                 'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                'derivations': derivations(data, public, records, proof), 'decision': decision}
        turns.append(turn)
        if call is None:
            terminal = _terminal(data, proof, decision, events, records)
            break
        require(len(events) < len(labels), 'source policy requested an undeclared acquisition')
        label = labels[len(events)]
        schedule = faults.get(call['name'], [])
        if len(events) < len(schedule) and schedule[len(events)] is not False:
            from .s2_corpus import _failure
            require(label is None, 'failed acquisition has an evidence label')
            response = _failure(schedule[len(events)])
        else:
            response = executor._execute(call['name'], call['arguments'], label or 'unused_rejected_specificity_scope', context['view'])
        observation = {'operation': call['name'], 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        require(not any(r['record_id'] == record['record_id'] for r in records), 'duplicate acquired observation')
        records.append(record)
        # S1 lookup tools return their original flat envelope. The evidence
        # collector receives the explicit normalized observation interface;
        # retain the raw tool response separately without changing the row.
        raw_response = ({'status': response['status'], 'provenance': deepcopy(response['provenance']),
                         **deepcopy(response['result'])}
                        if call['name'].startswith('lookup_human_') and response['status'] != 'error' else deepcopy(response))
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': raw_response, 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'source policy did not consume all acquisition labels')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
            'execution_source': deepcopy(executor.receipt), 'records': records, 'tool_events': events, 'turns': turns,
            'terminal': terminal, 'acquisition_labels': deepcopy(labels), 'faults': faults,
            'native_scope_resolver_required': resolver_required}
    plan['plan_id'] = fingerprint(plan)
    return plan


def adapt_row(row, context, bundle, *, plan=None):
    from .s2_12_trace_validation_v2 import validate_rollout_plan
    from .s2_12_trace_render_v2 import render_plan, validate_render_plan, SLOTS
    task, observations, resolver_required = literal_task(row)
    spec = get_case_spec(bundle, task.case_id)
    require(spec['disposition'] == 'editable', 'protected type cannot be authored')
    _validate_source_row(row, context)
    labels = _acquisition_labels(row)
    key = fingerprint({'task': asdict(task), 'observations': observations, 'labels': labels,
                       'native_scope_resolver_required': resolver_required})
    cache, stats = context['_rollout_plan_cache'], context['rollout_stats']
    if key not in cache:
        if plan is None:
            plan = compile_plan(task, observations, labels, resolver_required, context, bundle)
            stats['producer_compilations'] += 1
        expected_task = {**asdict(task), 'family': FAMILY, 'answer_fields': spec['result']['root_fields']}
        require(encoded(plan['task']) == encoded(expected_task) and plan['acquisition_labels'] == labels
                and plan['native_scope_resolver_required'] == resolver_required
                and encoded([r['observation'] for r in plan['records'] if r['origin'] == 'supplied']) == encoded(observations),
                'caller plan differs from the literal request or supplied observations')
        validation = validate_rollout_plan(plan, context, bundle)
        slots = render_plan(plan)
        validate_render_plan(plan, slots)
        stats['independent_validations'] += 1
        cache[key] = deepcopy({'plan': plan, 'slots': slots, 'validation': validation})
    else:
        stats['cache_hits'] += 1
        if plan is not None:
            require(encoded(plan) == encoded(cache[key]['plan']), 'caller plan differs from checked cache')
    result = deepcopy(cache[key])
    plan, slots = result['plan'], result['slots']
    actual_calls = [{'name': m['tool_call']['name'], 'arguments': m['tool_call']['arguments']}
                    for m in row['messages'] if m['role'] == 'assistant' and 'tool_call' in m]
    actual_responses = [m['content'] for m in row['messages'] if m['role'] == 'tool']
    require(encoded(actual_calls) == encoded([e['call'] for e in plan['tool_events']])
            and encoded(actual_responses) == encoded([e['response'] for e in plan['tool_events']]),
            'source-executed trajectory differs from the original calls or responses: ' + row['row_id'] + ' ' + task.case_id)
    final = row['messages'][-1]['content']
    expected = plan['terminal']
    require(all(encoded(final[k]) == encoded(expected[k]) for k in ('status', 'result', 'provenance', 'continuation_decision'))
            and bool(final['blocked_reason']) == expected['blocked_reason_required'], 'source-executed terminal differs')
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'] if m['role'] == 'assistant']
    require(len(assistants) == len(slots), 'assistant prefix coverage differs')
    for message, rendered in zip(assistants, slots):
        message['thinking'] = '\n'.join(rendered[name] for name in SLOTS)
    _validate_source_row(revised, context)
    stats['rows_adapted'] += 1
    result['row'] = revised
    return result
