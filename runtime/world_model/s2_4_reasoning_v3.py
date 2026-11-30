"""Short, evidence-dependent S2.4 reasoning over checked native executions.

All 24 retained types use this convention, including the seven protected in
v1 (user authorization, 2026-11-19). Historical renderers/guards stay unchanged.
"""
from copy import deepcopy
from dataclasses import asdict
import json

from . import s2_4_trace_rollout_v2 as execution
from .s2_case_specs_v2 import encoded, fingerprint
from .s2_production_case_4_22 import validate_row
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision

CASE_IDS = tuple(f'S2.4.{n}' for n in range(1, 25))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def literal_task(row):
    meta = row['metadata']
    require(meta['catalog_case_id'] in CASE_IDS and meta['question_family'] == 'S2.4'
            and meta['split'] == 'train', 'v3 S2.4 accepts retained training types only')
    require([m['role'] for m in row['messages'][:3]] == ['system', 'harness', 'user'], 'unexpected prefix')
    harness = json.loads(row['messages'][1]['content'])
    task = TraceTask(meta['catalog_case_id'], {
        'multiplex_id': harness['active_graph']['multiplex_id'], 'gene_id': meta['input_gene'],
        **{k: deepcopy(meta[k]) for k in ('layer_scope', 'direction', 'mode', 'top_k')}, 'cursor': None,
    }, options={'ranking': meta['ranking']}, framing=meta['framing'], split='train',
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    return task, deepcopy(harness['observations'])


def validate_execution(plan, row, context, bundle):
    """Keep native checks; independently check prefixes for newly editable types."""
    validate_row(row, context)
    if plan['case_id'] in execution.CASE_IDS:
        from .s2_4_trace_validation_v2 import validate_rollout_plan
        validate_rollout_plan(plan, context, bundle)
    else:
        # The historical plan checker intentionally rejects protected types.
        # Native row validation above still replays their sources and targets.
        failures = 0
        for index, turn in enumerate(plan['turns']):
            visible = [r for r in plan['records'] if r['available_at'] <= index]
            observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
            proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
            require(encoded(turn['result']) == encoded(proof['result'])
                    and encoded(turn['provenance']) == encoded(proof['provenance'])
                    and turn['missing_work']['coverage'] == proof['coverage']
                    and turn['used_record_ids'] == list(dict.fromkeys(fingerprint(o) for o in proof['used_observations'])),
                    'unsupported prefix result or coverage')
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
    calls = [m['tool_call'] for m in row['messages'] if 'tool_call' in m]
    responses = [m['content'] for m in row['messages'] if m['role'] == 'tool']
    require(calls == [e['call'] for e in plan['tool_events']]
            and responses == [e['response'] for e in plan['tool_events']], 'trajectory changed')


def items(values):
    return '[' + ', '.join(map(str, values)) + ']'


def evidence_ids(observation):
    return [p['evidence_id'] for channel in ('registry', 'graph')
            for p in observation.get('provenance', {}).get(channel, [])]


def scope_text(arguments):
    if 'layer_id' in arguments:
        scope = arguments['layer_id']
    else:
        scope = arguments['layer_scope']
        scope = (items(scope['layer_ids']) if scope['kind'] == 'layers' else
                 'all declared layers' if scope['kind'] == 'all' else str(scope['layer_family']))
    return f"{scope}, direction {arguments['direction']}"


def coverage_text(coverage, kind):
    if kind + '_inputs' in coverage:
        return items(f"{v['layer_id']}/{v['direction']}" for v in coverage[kind + '_inputs'])
    return items(coverage.get(kind + '_layer_ids', []))


def render_turn(plan, index):
    """Only the task and this visible prefix can select text or supply facts."""
    turn, task = plan['turns'][index], plan['task']
    records = [r for r in plan['records'] if r['available_at'] <= index]
    require(turn['visible_record_ids'] == [r['record_id'] for r in records], 'future evidence in prefix')
    eligible = {item['record_id'] for item in turn['evidence_inventory'] if item['used_by_policy']}
    used = [r['observation'] for r in records if r['record_id'] in eligible]
    graph = [o for o in used if not o['operation'].startswith('lookup_human_')]
    decision, request = turn['decision'], task['request']
    call = turn['missing_work']['next_call']
    lines = []
    if index == 0:
        for identity in turn['identities']:
            if identity['state'] == 'resolved':
                lines.append(f"The registry maps {identity['literal']} to {identity['gene_id']} "
                             f"in {items(identity['registry_evidence_ids'])}.")
    gene = turn['identities'][0]['gene_id'] or request['gene_id']
    if decision['kind'] == 'retry':
        last = plan['tool_events'][index - 1]
        lines.append(f"The {last['call']['name']} call failed with {last['response']['error_code']}; "
                     'its response permits one retry. Repeat that call with unchanged arguments.')
        return ' '.join(lines)
    if decision['status'] == 'error':
        last = plan['tool_events'][index - 1]
        coverage = turn['missing_work']['coverage']
        lines.append(f"The {last['call']['name']} call failed with {last['response']['error_code']} "
                     'and has no remaining retry allowance.')
        if graph:
            lines.append(f"Keep {items(e for o in graph for e in evidence_ids(o))} for "
                         f"{coverage_text(coverage, 'checked')}; "
                         f"{coverage_text(coverage, 'unchecked')} remain unresolved.")
        lines.append('Defer because the requested map cannot be completed from this evidence.')
        return ' '.join(lines)
    reason = decision['reason_code']
    if reason == 'DIRECTION_UNAVAILABLE':
        return (f"Direction {request['direction']} is undefined for the requested undirected layers "
                f"{items(request['layer_scope']['layer_ids'])}. Defer for a compatible direction or "
                'layer selection before calling a graph tool.')
    if reason == 'NEIGHBOR_RANKING_AMBIGUOUS':
        return (f"The request asks for the strongest {request['top_k']} neighbors across "
                f"{scope_text(request)}, but supplies no cross-layer ranking rule. "
                'Canonical-ID order would not establish strongest. Defer for the ranking rule.')
    if call is not None:
        for item in turn['evidence_inventory']:
            if item['graph_version_relation'] == 'different':
                lines.append(f"Ignore {items(item['evidence_ids'])}: its graph version differs from the active graph.")
        coverage = turn['missing_work']['coverage'] or {}
        if call['arguments'].get('cursor') is not None:
            last = graph[-1]
            members = [r['gene_id'] for r in last['result']['neighbors']]
            lines.append(f"The page {items(evidence_ids(last))} contains {items(members)} and has a next cursor. "
                         'Follow that cursor because the requested complete map is not finished.')
        else:
            if graph:
                lines.append(f"Reuse {items(e for o in graph for e in evidence_ids(o))} for "
                             f"{coverage_text(coverage, 'checked')}.")
            bounded = [r['observation'] for r in records if r['observation']['operation'] == 'get_neighbor_layers'
                       and r['observation'].get('result') and
                       (r['observation']['result'].get('collection') or {}).get('complete') is False
                       and any(e['record_id'] == r['record_id'] and e['graph_version_relation'] == 'matching'
                               for e in turn['evidence_inventory'])]
            if bounded and request['mode'] == 'complete':
                lines.append(f"The bounded map {items(evidence_ids(bounded[-1]))} does not cover every requested neighbor.")
            need = 'complete map' if call['arguments']['mode'] == 'complete' else f"first {call['arguments']['top_k']} neighbors in canonical-ID order"
            lines.append(f"Retrieve the {need} for {gene} over {scope_text(call['arguments'])} "
                         f"with {call['name']}.")
        if index == 0 and plan['scope_normalization'] is not None:
            layers = plan['scope_normalization']['canonical_scope']['layer_ids']
            lines.append(f"Use the unique requested layers in registered order: {items(layers)}.")
        return ' '.join(lines)
    result = turn['result']
    require(result is not None, 'terminal reasoning needs a supported result')
    ids = items(e for o in used for e in evidence_ids(o))
    if result['missing_gene_ids']:
        return (f"Evidence {ids} marks {items(result['missing_gene_ids'])} outside the multiplex. "
                'Keep the map and totals unavailable; defer because graph membership is missing.')
    members = [r['gene_id'] for r in result['neighbors']]
    require(members == sorted(set(members)), 'neighbor union is not distinct canonical order')
    collection = result['collection']
    require(collection['returned_count'] == len(members), 'returned count disagrees with members')
    combining = len(graph) > 1 or any(o['operation'] == 'get_neighbors' for o in graph)
    if combining:
        for observation in graph:
            entries = observation['result'].get('neighbors')
            if entries is not None:
                names = [entry['gene_id'] for entry in entries]
                lines.append(f"{items(evidence_ids(observation))} lists {items(names)} over "
                             f"{scope_text(observation['arguments'])}.")
        lines.append(f"Merge these lists by gene ID: {items(members)}; the distinct returned count is {len(members)}.")
        for neighbor in result['neighbors']:
            layers = [s['layer_id'] for s in neighbor['supporting_layers']]
            require(neighbor['supporting_layer_count'] == len(layers), 'support count disagrees with layers')
            lines.append(f"{neighbor['gene_id']} has supporting layers {items(layers)}, so its supporting-layer count is {len(layers)}.")
    else:
        lines.append(f"The map in {ids} for {gene} over {scope_text(request)} returns "
                     f"{items(members)}, giving returned_count={len(members)}.")
    if collection['complete']:
        require(result['unique_neighbor_count'] == collection['total_count'] == len(members), 'complete total disagrees')
        lines.append(f"Coverage is complete, so the unique-neighbor total is {len(members)}.")
    elif collection['total_count'] is None:
        lines.append('This bounded result does not disclose the full total; keep unique_neighbor_count and total_count null.')
    else:
        total = collection['total_count']
        require(total == result['unique_neighbor_count'], 'measured total disagrees')
        lines.append(f"The tool reports the full total as {total}; the displayed prefix is not the full neighbor set.")
    if result['layers_without_gene']:
        lines.append(f"The queried gene is absent from {items(result['layers_without_gene'])}; retain those checked absences.")
    for neighbor in result['neighbors']:
        for support in neighbor['supporting_layers']:
            if support['directed'] and len(support['edges']) > 1:
                edges = items(' -> '.join(e['gene_ids']) for e in support['edges'])
                lines.append(f"Keep native edges {edges} in {support['layer_id']} under the same neighbor {neighbor['gene_id']}.")
    if decision['kind'] == 'continue':
        lines.append('The requested map step is complete; continue with the later work requested by the user.')
    else:
        require(decision['kind'] == 'stop', 'unsupported terminal decision')
        lines.append('The map satisfies this standalone request; stop without another call.')
    return ' '.join(lines)


def adapt_row(row, context, bundle, cache):
    task, observations = literal_task(row)
    labels = execution.acquisition_labels(row)
    key = fingerprint([asdict(task), observations, labels])
    validate_row(row, context)
    if key not in cache:
        plan = execution.compile_plan(task, observations, labels, context, bundle)
        validate_execution(plan, row, context, bundle)
        cache[key] = (plan, [render_turn(plan, i) for i in range(len(plan['turns']))])
    plan, texts = cache[key]
    revised = deepcopy(row)
    assistants = [m for m in revised['messages'][3:] if m['role'] == 'assistant']
    require(len(assistants) == len(texts), 'assistant turn count changed')
    for message, text in zip(assistants, texts):
        message['thinking'] = text
    validate_row(revised, context)
    return revised, plan
