"""Source-executed S2.2 family candidates; only assistant reasoning changes."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path

from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_trace_plan_v2 import TraceTask, _identity_summary, _interpretation, _inventory, _outcome
from .s2_trace_policy_v2 import decide
from .s2_trace_derivations_v2 import pointer
from .s2_trace_tools_v2 import FixtureExecutor


ROOT = Path(__file__).resolve().parents[2]
VERSION = 'mentor-rl-s2-2-trace-rollout-plan-v2'
FAMILY = 'S2.2'
CASE_IDS = tuple(f'S2.2.{n}' for n in (3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 19, 20, 22))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'
LITERAL_FIELDS = {'gene_ids', 'multiplex_id', 'layer_scope', 'edge_query', 'mode', 'top_k'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    require(set(row) == {'row_id', 'messages', 'tools', 'metadata'}, 'ordinary four-field training row required')
    meta, messages = row['metadata'], row['messages']
    require(meta.get('question_family') == FAMILY and meta.get('catalog_case_id') in CASE_IDS
            and meta.get('split') == 'train', 'only editable S2.2 training types may be revised')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user']
            and messages[-1]['role'] == 'assistant', 'unexpected training trajectory')
    framing = meta['framing']
    require(framing in ('direct', 'step'), 'unknown request framing')
    harness = json.loads(messages[1]['content'])
    require(set(harness) == {'active_graph', 'observations'} and isinstance(harness['observations'], list),
            'explicit source harness required')
    request = {'multiplex_id': harness['active_graph']['multiplex_id'],
               'gene_ids': deepcopy(meta.get('input_genes', meta['gene_ids'])),
               **{key: deepcopy(meta[key]) for key in ('layer_scope', 'edge_query', 'mode', 'top_k')}}
    require(set(request) == LITERAL_FIELDS, 'literal multiplex request fields differ')
    task = TraceTask(meta['catalog_case_id'], request, framing=framing,
                     workflow_target=CONTINUATION_TARGET if framing == 'step' else None, split='train')
    return task, deepcopy(harness['observations']), 'layers' in harness['active_graph']


def prepare_context(baseline, bundle):
    from scripts.freeze_world_model_s2_baseline import Inputs
    from .s2_2_production import load_build_contract
    from .s2_sources import load_source_view
    from .s2_2_identity import load_registry_context
    from .s1_prompt_banks import load_s2_prompt_banks
    inputs = Inputs(ROOT)
    require({c['case_id'] for c in bundle['cases'] if c['family'] == FAMILY and c['disposition'] == 'editable'}
            == set(CASE_IDS), 'S2.2 editability differs from pinned policy')
    pins = {pin['path']: pin for pin in bundle['metadata_input_pins']}
    contract_path = 'runtime/world_model/s2_2_production_v1.json'
    inputs.verify(pins[contract_path])
    extension, _ = inputs.json(pins[contract_path])
    inputs.verify(extension['base_contract'])
    contract = load_build_contract(ROOT / contract_path)
    views = []
    for field, loader in (('source_manifest', load_source_view),):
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
    context = {'view': views[0],
               'contract': contract, 'bank': load_s2_prompt_banks(contract['prompt_bank']),
               'registry': load_registry_context(contract['registry_index']), 'seed': recipe['seed']}
    context['_rollout_executor'] = FixtureExecutor(views[0], registry=context['registry'])
    context['_rollout_inputs'] = inputs
    context['_rollout_plan_cache'] = {}
    context['rollout_stats'] = {'rows_adapted': 0, 'producer_compilations': 0, 'independent_validations': 0,
                                'cache_hits': 0, 'row_validations': 0}
    inputs.assert_unchanged()
    return context


def _validate_source_row(row, context):
    from .s2_2_production import validate_case_row
    validate_case_row(row, context['view'], bank=context['bank'], contract=context['contract'], registry=context['registry'])
    if row['metadata']['catalog_case_id'] in ('S2.2.6', 'S2.2.16'):
        from .s2_conventions_v2 import validate_row_conventions
        validate_row_conventions(row, context['view'])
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
        literal = {'genes': deepcopy(task['request']['gene_ids']),
                   **{key: deepcopy(value) for key, value in task['request'].items() if key != 'gene_ids'}}
        result = {'issue_code': proof.issue_code, 'request': literal,
                  'partial_results': list(deepcopy(proof.used))}
    else:
        result = deepcopy(proof.result)
    return {'status': decision['status'], 'provenance': deepcopy(proof.provenance), 'result': result,
            'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}


def _layer_derivations(task, public, records, proof):
    """Prove layer selection and counts, including collection-null exists mode.

    The frozen general producer assumes every complete supporting-layer count
    has a collection object. Original exists answers intentionally use null.
    These family-local nodes retain that approved answer and use the unchanged
    strict independent value checker for every operand and count.
    """
    if proof.result is None:
        return []
    result = proof.result
    values = {'task': task, 'public_graph': public.to_dict(),
              **{record['record_id']: record['observation'] for record in records}}
    nodes = []
    def ref(source, path=''):
        return {'source': source, 'pointer': path, 'value': deepcopy(pointer(values[source], path))}
    def add(operation, inputs, output, path=None, parameters=None):
        if path is not None:
            require(encoded(pointer(result, path)) == encoded(output), 'layer derivation differs from its supported result')
        node = {'operation': operation, 'inputs': inputs, 'parameters': parameters or {},
                'output': deepcopy(output), 'output_path': path}
        node['derivation_id'] = fingerprint(node)
        nodes.append(node)
        values[node['derivation_id']] = deepcopy(output)
        return node['derivation_id']
    successful = [r for r in records if r['observation']['status'] != 'error']
    root = add('reference_policy_execution', [ref('task'), ref('public_graph'),
               *[ref(r['record_id']) for r in successful]], result, '')
    if not isinstance(result.get('supporting_layer_ids'), list):
        return nodes
    positives = [row['layer_id'] for row in result['layer_results'] if row['edge_exists'] is True]
    displayed = positives[:task['request']['top_k']] if task['request']['mode'] == 'top_k' else positives
    inputs = [ref(root, '/layer_results'), ref('task', '/request')]
    add('supporting_layer_ids', inputs, displayed, '/supporting_layer_ids')
    if type(result['supporting_layer_count']) is int:
        require(not result['coverage']['unchecked_layer_ids'], 'an exhaustive layer count requires checked predicates for every selected layer')
        full = add('supporting_layer_ids', deepcopy(inputs), positives, parameters={'all_checked': True})
        add('list_length', [ref(full)], len(positives), '/supporting_layer_count')
    collection = result.get('collection')
    if isinstance(collection, dict):
        add('list_length', [ref(root, '/supporting_layer_ids')], len(displayed), '/collection/returned_count')
        if collection['complete']:
            add('list_length', [ref(root, '/supporting_layer_ids')], len(displayed), '/collection/total_count')
        elif type(collection.get('total_count')) is int:
            require(type(result['supporting_layer_count']) is int, 'bounded exact total lacks exhaustive layer support')
            add('list_length', [ref(full)], len(positives), '/collection/total_count')
    return nodes


def compile_plan(task, observations, labels, layer_inventory_available, context, bundle):
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': FAMILY, 'answer_fields': spec['result']['root_fields']}
    executor, records = context['_rollout_executor'], []
    for observation in observations:
        if not any(r['observation'] == observation for r in records):
            records.append({'record_id': fingerprint(observation), 'available_at': 0, 'origin': 'supplied',
                            'observation': deepcopy(observation)})
    public = executor.public
    events, turns, failures = [], [], 0
    faults = {'get_edge_layers': [1, False]} if task.case_id == 'S2.2.16' else {}
    while True:
        visible = [r['observation'] for r in records if r['observation']['status'] != 'error']
        proof = decide(FAMILY, public, data['request'], data['options'], visible)
        require(layer_inventory_available, 'editable multiplex cases require their supplied public layer inventory')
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
                'derivations': _layer_derivations(data, public, records, proof), 'decision': decision}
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
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response), 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'source policy did not consume all acquisition labels')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
            'execution_source': deepcopy(executor.receipt), 'records': records, 'tool_events': events, 'turns': turns,
            'terminal': terminal, 'acquisition_labels': deepcopy(labels), 'faults': faults,
            'public_layer_inventory_available': layer_inventory_available}
    plan['plan_id'] = fingerprint(plan)
    return plan


def adapt_row(row, context, bundle, *, plan=None):
    from .s2_2_trace_validation_v2 import validate_rollout_plan
    from .s2_2_trace_render_v2 import render_plan, validate_render_plan, SLOTS
    task, observations, inventory_available = literal_task(row)
    spec = get_case_spec(bundle, task.case_id)
    require(spec['disposition'] == 'editable', 'protected type cannot be authored')
    _validate_source_row(row, context)
    labels = _acquisition_labels(row)
    key = fingerprint({'task': asdict(task), 'observations': observations, 'labels': labels,
                       'public_layer_inventory_available': inventory_available})
    cache, stats = context['_rollout_plan_cache'], context['rollout_stats']
    if key not in cache:
        if plan is None:
            plan = compile_plan(task, observations, labels, inventory_available, context, bundle)
            stats['producer_compilations'] += 1
        expected_task = {**asdict(task), 'family': FAMILY, 'answer_fields': spec['result']['root_fields']}
        require(encoded(plan['task']) == encoded(expected_task) and plan['acquisition_labels'] == labels
                and plan['public_layer_inventory_available'] == inventory_available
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
            'source-executed trajectory differs from the original calls or responses: ' + task.case_id + ' ' + row['row_id'])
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
