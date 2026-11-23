"""S2.1 source-executed edge reasoning with literal reference order preserved."""

from copy import deepcopy
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import re
from string import Formatter

from .s2_1_production import load_build_contract, _proof, _direction_result, _provenance, validate_case_row
from .s2_case_specs_v2 import encoded, fingerprint, get_case_spec
from .s2_corpus import _failure
from .s2_sources import load_source_view
from .s2_subgraphs import SubgraphIndex
from .s2_trace_plan_v2 import TraceTask, _interpretation, _identity_summary, _inventory, _outcome
from .s2_trace_policy_v2 import PublicGraph, PolicyStep, _identities
from .s2_trace_validation_source_v2 import SourceReplay, ValidationSource

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'mentor-rl-s2-1-trace-rollout-plan-v2'
CASE_IDS = tuple(f'S2.1.{n}' for n in (7, 8, 9, 10, 13, 14, 16, 19, 21, 24, 25, 27, 28, 29, 31, 32, 33, 35, 36, 37, 38, 39, 40, 41))
CONTINUATION_TARGET = 'user-requested continuation (later operation unspecified)'


def require(condition, message):
    if not condition:
        raise ValueError(message)


@lru_cache(maxsize=1)
def _patterns():
    contract = json.loads((ROOT / 'runtime/world_model/s2_1_production_v1.json').read_bytes())
    raw = (ROOT / contract['request_bank']['path']).read_bytes()
    import hashlib
    require(hashlib.sha256(raw).hexdigest() == contract['request_bank']['sha256'], 'pinned request bank changed')
    patterns = []
    for kind, templates in json.loads(raw)['train'].items():
        for template in templates:
            chunks = []
            for literal, field, _, _ in Formatter().parse(template):
                chunks.append(re.escape(literal))
                if field:
                    chunks.append('(?P<' + field + '>.+?)')
            patterns.append((kind, re.compile(''.join(chunks))))
    return patterns


def literal_task(row):
    meta, messages = row['metadata'], row['messages']
    require(set(row) == {'row_id', 'messages', 'tools', 'metadata'} and meta['catalog_case_id'] in CASE_IDS
            and meta['question_family'] == 'S2.1' and meta['split'] == 'train', 'only editable frozen S2.1 training rows are accepted')
    require([m['role'] for m in messages[:3]] == ['system', 'harness', 'user'], 'unexpected S2.1 prefix')
    core = messages[2]['content'].split('\n', 1)[1]
    matches = [(kind, match.groupdict()) for kind, pattern in _patterns() if (match := pattern.fullmatch(core))]
    require(len(matches) == 1, 'literal edge request does not match exactly one pinned train template')
    kind, fields = matches[0]
    request = {'multiplex_id': fields['multiplex'], 'layer_id': fields['layer'], 'gene_ids': [fields['first'], fields['second']]}
    kind = 'edge' if kind in ('directed', 'undirected') else kind
    framing = meta['framing']
    harness = json.loads(messages[1]['content'])
    return TraceTask(meta['catalog_case_id'], request, options={'query_kind': kind}, framing=framing,
                     workflow_target=CONTINUATION_TARGET if framing == 'step' else None, split='train'), deepcopy(harness['observations'])


def prepare_context(baseline, bundle):
    from scripts.freeze_world_model_s2_baseline import Inputs
    inputs = Inputs(ROOT)
    require({c['case_id'] for c in bundle['cases'] if c['family'] == 'S2.1' and c['disposition'] == 'editable'} == set(CASE_IDS), 'S2.1 editability differs')
    pins = {p['path']: p for p in bundle['metadata_input_pins']}
    inputs.verify(pins['runtime/world_model/s2_1_production_v1.json'])
    contract = load_build_contract()
    for key in ('source_manifest', 'prompt_bank', 'registry_index', 'request_bank'):
        inputs.verify(contract[key])
    source = next(s for s in baseline['source_views'] if s['manifest']['path'] == contract['source_manifest']['path'])
    require(source['manifest']['sha256'] == contract['source_manifest']['sha256'], 'source binding differs')
    for pin in source['native_source_pins']:
        inputs.verify(pin)
    view = load_source_view(inputs.path(contract['source_manifest']['path']))
    require(view.graph_version == source['graph_version'], 'source graph differs')
    recipe, _ = inputs.json(baseline['recipe'])
    context = {'view': view, 'index': SubgraphIndex(view), 'contract': contract, 'bank': contract['_bank'],
               'registry': contract['_registry'], 'seed': recipe['seed'], '_rollout_inputs': inputs}
    context['_rollout_replay'] = SourceReplay(ValidationSource(view, context['registry']))
    context['_rollout_public'] = PublicGraph.from_view(view)
    context['_rollout_cache'] = {}
    context['rollout_stats'] = dict(rows_adapted=0, producer_compilations=0, independent_validations=0, cache_hits=0, row_validations=0)
    inputs.assert_unchanged()
    return context


def _policy(public, task, observations):
    kind = task['options']['query_kind']
    if kind == 'conflict':
        require(not public.layers[task['request']['layer_id']].directed, 'representation conflict lacks an undirected layer')
        return PolicyStep(None, None, (), {'registry': [], 'graph': []}, 'DIRECTION_UNAVAILABLE', 'invalid_input',
                          entrypoint='runtime.world_model.s2_1_production._run')
    request, pending, identities = _identities(task['request'], observations)
    if pending is not None:
        return pending
    available = [o for o in observations if not o['operation'].startswith('lookup_human_') or o in identities]
    pairs = [request['gene_ids']]
    if kind != 'edge' and public.layers[request['layer_id']].directed:
        pairs.append(request['gene_ids'][::-1])
    results, used = [], []
    for pair in pairs:
        arguments = {**request, 'gene_ids': pair}
        result, support = _proof(public, arguments, available)
        for observation in support:
            if observation not in used:
                used.append(observation)
        if result is None:
            return PolicyStep(None, {'name': 'get_edge', 'arguments': arguments}, tuple(used), _provenance(used),
                              entrypoint='runtime.world_model.s2_1_production._proof')
        results.append(result)
        if result['edge_exists'] is None or kind == 'any_direction' and result['edge_exists'] is True or kind == 'both_directions' and result['edge_exists'] is False:
            break
    result = results[0] if kind == 'edge' else _direction_result(public, request, results, kind)
    return PolicyStep(result, None, tuple(used), _provenance(used), entrypoint='runtime.world_model.s2_1_production._proof')


def _binding(task, public, records, result):
    if result is None:
        return []
    inputs = [{'source': 'task', 'pointer': '', 'value': deepcopy(task)},
              {'source': 'public_graph', 'pointer': '', 'value': public.to_dict()}]
    inputs.extend({'source': r['record_id'], 'pointer': '', 'value': deepcopy(r['observation'])}
                  for r in records if r['observation']['status'] != 'error')
    node = {'operation': 'reference_policy_execution', 'inputs': inputs, 'parameters': {}, 'output': deepcopy(result), 'output_path': ''}
    node['derivation_id'] = fingerprint(node)
    return [node]


def _terminal(task, proof, decision, events, records):
    if decision['status'] == 'error':
        partials = [deepcopy(r['observation']) for r in records if r['observation']['status'] != 'error']
        request, _, _ = _identities(task['request'], partials)
        coverage = None
        if task['options']['query_kind'] != 'edge':
            pairs = [request['gene_ids'], request['gene_ids'][::-1]]
            checked = [o['arguments']['gene_ids'] for o in partials if o['operation'] == 'get_edge'
                       and o['arguments']['layer_id'] == request['layer_id'] and o['result']['edge_exists'] is not None]
            coverage = {'operation': 'edge_checks', 'requested_pairs': pairs, 'checked_pairs': [p for p in pairs if p in checked],
                        'unchecked_pairs': [p for p in pairs if p not in checked]}
        last = events[-1]
        result = {'failed_tool': last['call']['name'], 'error_code': last['response']['error_code'], 'arguments': deepcopy(last['call']['arguments']),
                  'partial_results': partials, 'coverage': coverage}
        provenance = _provenance(partials)
    elif proof.issue_code:
        result = {'issue_code': proof.issue_code, 'request': {'genes': task['request']['gene_ids'],
                  'multiplex_id': task['request']['multiplex_id'], 'layer_id': task['request']['layer_id'], 'direction': 'source_to_target'}, 'partial_results': []}
        provenance = deepcopy(proof.provenance)
    else:
        result, provenance = deepcopy(proof.result), deepcopy(proof.provenance)
    return {'status': decision['status'], 'provenance': provenance, 'result': result,
            'continuation_decision': decision['kind'], 'blocked_reason_required': decision['kind'] == 'defer'}


def _execute(call, label, context):
    if call['name'] == 'get_edge':
        return context['view'].get_edge(**call['arguments'], evidence_id=label)
    require(call['name'] == 'lookup_human_gene_symbol' and set(call['arguments']) == {'gene_symbol'}, 'unsupported edge acquisition')
    raw = call['arguments']['gene_symbol']
    registry = context['registry']
    candidates = registry.gene_ids_by_symbol.get(raw.strip().casefold(), ())
    require(len(candidates) == 1, 'reviewed lookup is not a unique registry symbol')
    gene = candidates[0]
    return {'status': 'resolved', 'result': {'gene_id': gene, 'gene_symbol': registry.symbols_by_id[gene]},
            'provenance': {'registry': [{'registry': 'ensembl', 'release': registry.release, 'evidence_id': label}], 'graph': []}}


def acquisition_labels(row):
    return [None if m['content']['status'] == 'error' else next(r['evidence_id'] for channel in ('registry', 'graph')
            for r in m['content']['provenance'][channel]) for m in row['messages'][3:] if m['role'] == 'tool']


def compile_plan(task, observations, labels, context, bundle):
    spec = get_case_spec(bundle, task.case_id)
    data = {**asdict(task), 'family': 'S2.1', 'answer_fields': spec['result']['root_fields']}
    public = context['_rollout_public']
    records = [{'record_id': fingerprint(o), 'available_at': 0, 'origin': 'supplied', 'observation': deepcopy(o)} for o in observations]
    faults = {'get_edge': [None]} if task.case_id in ('S2.1.19', 'S2.1.36') else {'get_edge': [1, False]} if task.case_id == 'S2.1.41' else {}
    events, turns, failures, attempts = [], [], 0, {}
    while True:
        proof = _policy(public, data, [r['observation'] for r in records if r['observation']['status'] != 'error'])
        used = list(dict.fromkeys(fingerprint(o) for o in proof.used))
        decision = _outcome(data, proof, events[-1] if events else None, failures)
        call = proof.next_call if decision['kind'] in ('call', 'retry') else None
        index = len(turns)
        turns.append({'index': index, 'request_interpretation': _interpretation(data), 'visible_record_ids': [r['record_id'] for r in records],
                      'used_record_ids': used, 'identities': _identity_summary(data, [r['observation'] for r in records if r['observation']['status'] != 'error']),
                      'evidence_inventory': _inventory(records, used, public.graph_version), 'policy_entrypoint': proof.entrypoint,
                      'missing_work': {'next_call': deepcopy(call), 'coverage': deepcopy(proof.coverage),
                                       'issue_code': decision['reason_code'] if decision['status'] == 'error' else proof.issue_code},
                      'result': deepcopy(proof.result), 'provenance': deepcopy(proof.provenance),
                      'derivations': _binding(data, public, records, proof.result), 'decision': decision})
        if call is None:
            terminal = _terminal(data, proof, decision, events, records)
            break
        require(len(events) < len(labels), 'source policy requested an undeclared acquisition')
        name, label = call['name'], labels[len(events)]
        attempt = attempts.get(name, 0)
        attempts[name] = attempt + 1
        allowance = faults[name][attempt] if name in faults and attempt < len(faults[name]) else False
        response = _failure(allowance) if allowance is not False else _execute(call, label, context)
        require((label is None) == (response['status'] == 'error'), 'acquisition label/failure mismatch')
        observation = {'operation': name, 'arguments': deepcopy(call['arguments']), **deepcopy(response)}
        record = {'record_id': fingerprint(observation), 'available_at': index + 1, 'origin': 'tool', 'observation': observation}
        records.append(record)
        events.append({'turn_index': index, 'call': deepcopy(call), 'response': deepcopy(response), 'record_id': record['record_id']})
        failures = failures + 1 if response['status'] == 'error' else 0
    require(len(events) == len(labels), 'execution omitted original acquisitions')
    plan = {'schema_version': VERSION, 'case_id': task.case_id, 'case_spec_bundle_id': bundle['bundle_id'],
            'baseline_case_sha256': fingerprint(spec['baseline']), 'task': data, 'public_graph': public.to_dict(),
            'execution_source': deepcopy(context['_rollout_replay'].receipt), 'records': records, 'turns': turns,
            'tool_events': events, 'terminal': terminal, 'acquisition_labels': deepcopy(labels), 'faults': faults}
    plan['plan_id'] = fingerprint(plan)
    return plan


def adapt_row(row, context, bundle, *, plan=None):
    from .s2_1_trace_validation_v2 import validate_rollout_plan
    from .s2_1_trace_render_v2 import render_plan, validate_render_plan
    task, observations = literal_task(row)
    validate_case_row(row, context['view'], contract=context['contract'], registry=context['registry'], index=context['index'].native_index)
    stats, labels = context['rollout_stats'], acquisition_labels(row)
    stats['row_validations'] += 1
    key = fingerprint({'task': asdict(task), 'observations': observations, 'labels': labels})
    cache = context['_rollout_cache']
    if key not in cache:
        if plan is None:
            plan = compile_plan(task, observations, labels, context, bundle)
            stats['producer_compilations'] += 1
        require(encoded(plan['task']) == encoded({**asdict(task), 'family': 'S2.1', 'answer_fields': get_case_spec(bundle, task.case_id)['result']['root_fields']})
                and plan['acquisition_labels'] == labels, 'plan changes literal inputs or acquisition labels')
        require(encoded([r['observation'] for r in plan['records'] if r['origin'] == 'supplied']) == encoded(observations), 'supplied observations differ')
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
            and terminal['blocked_reason_required'] == bool(target['blocked_reason']), 'source execution changes approved target')
    assistants = [i for i, m in enumerate(row['messages']) if m['role'] == 'assistant']
    require(len(assistants) == len(cached['slots']), 'assistant prefix count differs')
    for event, index in zip(cached['plan']['tool_events'], assistants):
        require(encoded(event['call']) == encoded(row['messages'][index]['tool_call'])
                and encoded(event['response']) == encoded(row['messages'][index + 1]['content']), 'source call or response differs')
    revised = deepcopy(row)
    for index, slots in zip(assistants, cached['slots']):
        revised['messages'][index]['thinking'] = '\n'.join(slots.values())
    validate_case_row(revised, context['view'], contract=context['contract'], registry=context['registry'], index=context['index'].native_index)
    stats['row_validations'] += 1
    stats['rows_adapted'] += 1
    return {'row': revised, **deepcopy(cached)}
