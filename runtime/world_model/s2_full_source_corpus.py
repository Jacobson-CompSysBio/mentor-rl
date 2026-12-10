"""Author S2.4 from declared full-source frames, with independent source replay.

The existing family CLI dispatches here for source-foundation configs. Frozen
constructors, policies, numbered-case predicates and legacy evaluation rows are
reused. Catalog compression is reversible and validated against expanded truth.
"""
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import combinations
import json
import multiprocessing
from pathlib import Path
import tempfile
from types import FunctionType, SimpleNamespace

import numpy as np

from .contract import load_contract
from . import s2_4_corpus as corpus, s2_4_case_repairs as repairs
from . import s2_4_reasoning_v3 as reasoning, s2_4_trace_rollout_v2 as execution
from . import s2_neighbor_map_reasoning as request_reasoning
from .s1_prompt_banks import load_s2_prompt_banks
from .s2_2_identity import get_symbols
from .s2_3_tokens import load_tokenizer
from .s2_audit_cases_3_6 import CASE_BINDINGS, _RULES
from .s2_case_specs_v2 import encoded, fingerprint as trace_fingerprint, load_case_specs
from .s2_context_sampling import SCOPE_RULE as LATTICE_SCOPE_RULE
from .s2_full_source import CatalogWire, load_sources
from .s2_neighbor_layers import NeighborLayersRuntime
from .s2_production_cases_4_6 import _reword
from .s2_production_case_4_22 import validate_row as validate_native_row, EXTENSION
from .s2_production_adapter import flatten_row, tools_sha256
from .s2_reasoning_checks_v4 import unseen_values
from .s2_trace_plan_v2 import TraceTask
from .s2_trace_policy_v2 import PublicGraph
from .s2_trace_validation_semantics_v2 import inspect_prefix
from .s2_trace_validation_values_v2 import validate_values
from .s2_trace_validation_v2 import _decision
from .source_foundation import artifact, canonical, fingerprint, gene_split, pinned, require, write_json
from .source_task_reasoning import render_react_turn


CASES = tuple(f'S2.4.{n}' for n in range(1, 25))
NATIVE_CASES = {9, 10, 11, 19, 20}
_ROW_CONTRACT = load_contract()


def prepare(config, root, *, lattice=None):
    if lattice is None:
        foundation, registry, contexts = load_sources(config, root)
        bundle = load_case_specs(pinned(config['case_specs'], root))
    else:
        context, registry, bundle, _, _ = lattice
        foundation, contexts = None, {'lattice': context}
    contract = repairs.load_build_contract()
    if lattice is not None:
        contract['system_prompt'] += LATTICE_SCOPE_RULE
    bank = load_s2_prompt_banks(contract['prompt_bank'])
    for domain, context in contexts.items():
        context.update(contract=contract, bank=bank, registry=registry, seed=config['split_policy']['seed'],
            index=SimpleNamespace(native_index=context['native_index']),
            _rollout_replay=SimpleNamespace(receipt=context['receipt']), _rollout_runtimes={})
        context['_rollout_public'] = PublicGraph.from_view(context['view'])
        context['wire'] = CatalogWire(context['view'], context['representation'])
    if foundation is not None:
        require(config['split_policy'] == foundation.manifest['config']['split_policy'], 'split policy differs from foundation')
    return foundation, contexts, bundle


def choose(values, coordinate, config):
    if not len(values):
        return None
    return values[int(fingerprint([config['sampling']['seed'], 'scope', coordinate])[:16], 16) % len(values)]


def _stored_frame(case, split, foundation, context, proposals, config):
    """Case eligibility and a deterministic companion are fixed before row draws."""
    number = int(case.split('.')[-1])
    cap = config['sampling']['maximum_complete_native_entries']
    view = context['view']
    names = view.layer_order
    genes = foundation.genes if foundation is not None else None
    if foundation is None and number != 23:
        names = tuple(layer for layer in names if not view.layers[layer].directed)
    layer_indices = {name: i for i, name in enumerate(names)}
    rng_key = config['sampling']['seed'], case, split
    index = context['native_index']
    rejected = Counter()
    if number in (6, 23):
        if foundation is None:
            pool = context['registry'].symbols_by_id if number == 6 else view.multiplex_nodes
            ids = (gene for gene in sorted(pool) if gene_split(gene, config['split_policy'])[1] == split)
            # Complete incident retrieval counts each native direction in its own layer.
            if number == 23:
                native_degrees = [index.degrees(layer, side) for layer in names for side in index.directions(layer)]
        else:
            ids = foundation.subject_pool(split, population='registry' if number == 6 else 'graph')
        for gene in ids:
            in_graph = genes[gene]['in_graph'] if genes is not None else gene in view.multiplex_nodes
            if number == 6 and in_graph:
                continue
            if number == 23:
                entries = (int(foundation.degrees[:, genes[gene]['graph_column']].sum()) if genes is not None else
                           sum(degrees.get(gene, 0) for degrees in native_degrees))
                if entries > cap:
                    rejected['complete native-entry size restriction'] += 1
                    continue
                scope = {'kind': 'all', 'layer_ids': [], 'layer_family': None}
            else:
                first = choose(list(range(len(names))), [rng_key, gene, 0], config)
                second = choose([i for i in range(len(names)) if i != first], [rng_key, gene, 1], config)
                scope = {'kind': 'layers', 'layer_ids': [names[i] for i in sorted((first, second))], 'layer_family': None}
            yield {'gene_id': gene, 'scope': scope, 'direction': 'incident', 'mode': 'complete', 'bound': None,
                   'sampling': {'frame': 'full_registry_outside_graph' if number == 6 else 'full_stored_graph',
                                'first_stage_inclusion_probability': 1.0}}, rejected
        return
    require(number not in NATIVE_CASES, 'directed case sent to stored frame')
    for proposal in proposals:
        gene, anchor = proposal['gene_id'], proposal['layer_id']
        if foundation is None:
            in_graph = gene in view.multiplex_nodes
            degrees = np.array([index.degrees(layer, 'undirected').get(gene, 0) for layer in names])
        else:
            row = genes[gene]
            in_graph, column = row['in_graph'], row['graph_column']
            degrees = foundation.degrees[:, column] if column is not None else np.zeros(len(names), dtype=np.uint32)
        first = layer_indices[anchor]
        coordinate = rng_key, gene, anchor
        if number in (21, 22):
            allowed = [i for i in range(len(names)) if i != first]
        elif not in_graph:
            rejected['global absence reserved for case 6'] += 1
            continue
        elif number == 5:
            if degrees[first]:
                rejected['anchor must be absent'] += 1
                continue
            allowed = np.flatnonzero(degrees == 0).tolist()
        elif number in (13, 17):
            if degrees[first] <= 1:
                rejected['bounded anchor must have at least two neighbors'] += 1
                continue
            allowed = (np.flatnonzero(degrees == 0).tolist() if number == 13
                       and config['sampling'].get('bounded_saved_scope') == 'absent_companion'
                       else list(range(len(names))))
        else:
            if not degrees[first] or int(degrees[first]) > cap:
                rejected['positive compact anchor required'] += 1
                continue
            if number == 3:
                allowed = np.flatnonzero(degrees == 0).tolist()
            else:
                allowed = np.flatnonzero((degrees > 0) & (degrees.astype(np.int64) + int(degrees[first]) <= cap)).tolist()
            if number == 4:
                try:
                    symbol = get_symbols([gene], context['registry'])[0]
                except ValueError:
                    rejected['unique assigned registry symbol required'] += 1
                    continue
                identity = foundation.resolve(symbol) if foundation is not None else None
                if foundation is not None and (identity is None or not identity['subject_sampling_eligible']):
                    rejected['registry symbol has ineligible enrichment candidates'] += 1
                    continue
        allowed = [i for i in allowed if i != first]
        second = choose(allowed, coordinate, config)
        if second is None:
            rejected['no eligible companion layer'] += 1
            continue
        selected = sorted((first, second))
        layers = [names[i] for i in selected]
        if number in (12, 18):
            union = {g for layer in layers for g, _ in index.neighbors(layer, gene, 'undirected')}
            if len(union) < 2:
                rejected['two distinct neighbors required'] += 1
                continue
        mode = 'top_k' if number in (13, 17) else 'complete'
        bounds = [k for k in config['sampling']['bounded_top_k'] if k < int(degrees[first])]
        bound = int(choose(bounds, coordinate, config)) if mode == 'top_k' else None
        yield {'gene_id': gene, 'scope': {'kind': 'layers', 'layer_ids': layers, 'layer_family': None},
               'direction': 'incident', 'mode': mode, 'bound': bound,
               'sampling': {'frame': 'foundation_gene_layer_sample', 'anchor_layer': anchor,
                            'first_stage_inclusion_probability': proposal['inclusion_probability'],
                            'first_stage_population': proposal['stratum_population'],
                            'first_stage_sample_size': proposal['stratum_sample_size']}}, rejected


def _native_frame(case, split, context, config):
    """Census case-eligible source units throughout the complete native view."""
    number = int(case.split('.')[-1])
    view, index = context['view'], context['native_index']
    directed = [n for n in view.layer_order if view.layers[n].directed]
    undirected = [n for n in view.layer_order if not view.layers[n].directed]
    if number == 10 and len(directed) < 2:
        return
    scopes = ([tuple(directed)] if number == 10 else [(d,) for d in directed] if number == 19 else
              [(u, d) for u in undirected for d in directed] if number in (9, 20) else
              [group for size in (1, 2) for group in combinations(view.layer_order, size)
               if any(view.layers[n].directed for n in group)])
    groups = {g: gene_split(g, config['split_policy']) for g in view.multiplex_nodes}
    rejected = Counter()
    for gene in sorted(view.multiplex_nodes):
        if groups[gene][1] != split:
            continue
        for scope in scopes:
            selected = [n for n in view.layer_order if n in scope]
            if any(gene not in view.layers[n].nodes for n in selected):
                continue
            entries = {n: {side: index.neighbors(n, gene, side) for side in index.directions(n)} for n in selected}
            if number == 10:
                if len(selected) < 2 or any(entries[n]['out'] for n in selected):
                    continue
                bound = None
            else:
                if number in (9, 20) and any(not any(entries[n].values()) for n in selected):
                    continue
                if number in (19, 20) and any(not entries[n]['in'] for n in selected if view.layers[n].directed):
                    continue
                if number != 11:
                    if sum(len(items) for sides in entries.values() for items in sides.values()) > config['sampling']['maximum_complete_native_entries']:
                        rejected['complete native-entry size restriction'] += 1
                        continue
                    bound = None
                else:
                    reciprocal = set()
                    for n in selected:
                        if view.layers[n].directed:
                            reciprocal |= ({g for g, _ in entries[n]['in']} & {g for g, _ in entries[n]['out']}) - {gene}
                    if not reciprocal:
                        continue
                    union = sorted({g for sides in entries.values() for items in sides.values() for g, _ in items})
                    bound = min(union.index(g) + 1 for g in reciprocal)
                    if bound >= len(union) or bound > config['sampling']['maximum_reciprocal_prefix']:
                        rejected['reciprocal prefix does not fit declared bound'] += 1
                        continue
            yield {'gene_id': gene, 'scope': {'kind': 'layers', 'layer_ids': selected, 'layer_family': None},
                   'direction': 'out' if number == 10 else 'incident',
                   'mode': 'top_k' if number == 11 else 'complete', 'bound': bound,
                   'sampling': {'frame': 'complete_native_source_census', 'first_stage_inclusion_probability': 1.0}}, rejected


def draw_frame(by_unit, amount, case, split, config):
    """Draw across anchor layers with exact conditional frame probabilities.

    With enough draws, take one SRS unit in each layer and a separate SRS bonus
    from the remainder. With fewer draws than layers, sample layers then one
    unit per selected layer. Native/full-gene frames use ordinary SRS.
    """
    seed = config['sampling']['seed']
    groups = defaultdict(list)
    for key, row in by_unit.items():
        groups[row['sampling'].get('anchor_layer')].append(key)
    stratified = config['sampling'].get('frame_allocation') == 'anchor_layer_stratified' and None not in groups
    population = len(by_unit)
    if not stratified:
        ordered = sorted(by_unit, key=lambda key: fingerprint([seed, 'row_draw', case, split, key]))
        return ordered[:amount], {key: amount / population for key in ordered[:amount]}, {}
    cells = sorted(groups, key=lambda layer: fingerprint([seed, 'layer_draw', case, split, layer]))
    first = {layer: min(keys, key=lambda key: fingerprint([seed, 'within_layer', case, split, key]))
             for layer, keys in groups.items()}
    chosen = [first[layer] for layer in cells[:amount]]
    layer_count = len(cells)
    if amount > layer_count:
        excluded = set(chosen)
        bonus = sorted((key for key in by_unit if key not in excluded),
                       key=lambda key: fingerprint([seed, 'bonus_draw', case, split, key]))
        chosen += bonus[:amount - layer_count]
    probabilities = {}
    for key in chosen:
        size = len(groups[by_unit[key]['sampling']['anchor_layer']])
        if amount < layer_count:
            probability = amount / layer_count / size
        elif population == layer_count:
            probability = 1.0
        else:
            probability = 1 / size + (1 - 1 / size) * (amount - layer_count) / (population - layer_count)
        probabilities[key] = probability
    return chosen, probabilities, {layer: len(keys) for layer, keys in sorted(groups.items())}


def select_frame(case, split, foundation, contexts, proposals, config):
    directed = int(case.split('.')[-1]) in NATIVE_CASES
    domain = 'lattice' if 'lattice' in contexts else 'native' if directed else 'stored'
    stream = (_native_frame(case, split, contexts[domain], config) if directed else
              _stored_frame(case, split, foundation, contexts[domain], proposals, config))
    by_unit, rejected = {}, Counter()
    for coordinate, rejected in stream:
        key = fingerprint([domain, coordinate['gene_id'], coordinate['scope'], coordinate['direction'], coordinate['mode'], coordinate['bound']])
        # A deterministic anchor represents a duplicated semantic coordinate;
        # first-stage anchor probability is not claimed as semantic inclusion.
        by_unit.setdefault(key, coordinate)
    population = len(by_unit)
    amount = min(config['sampling']['rows_per_case'][split], population)
    ordered, probabilities, strata = draw_frame(by_unit, amount, case, split, config)
    selected = []
    for key in ordered:
        row = by_unit[key]
        row.update(case=case, split=split, domain=domain, unit=key)
        row['sampling'].update(eligible_realized_frame_size=population, selected_before_token_checks=amount,
            conditional_frame_inclusion_probability=probabilities[key],
            unconditional_semantic_inclusion_probability=None)
        selected.append(row)
    return selected, {'domain': domain, 'eligible_semantic_frame': population, 'selected': amount,
        'frame_restriction_counts': dict(rejected), 'population_unit': '(gene, deterministic scope, direction, selection)',
        'sampling': 'Anchor-layer stratified draw where declared; otherwise SRS. No token-rejection refill or wording inflation.',
        'anchor_layer_frame_sizes': strata,
        'probability_scope': 'conditional on the realized foundation proposal frame; first-stage anchor probabilities do not equal semantic-unit inclusion probabilities'}


def validate_plan(plan, row, context):
    """Check native truth separately from the visible-prefix decision constructor."""
    validate_native_row(row, context)
    require(plan['public_graph'] == context['_rollout_public'].to_dict() and
            plan['execution_source'] == context['receipt'], 'plan source binding changed')
    require(plan['transport'] == row['metadata']['transport'], 'plan transport differs from validated source row')
    failures = 0
    for i, turn in enumerate(plan['turns']):
        visible = [r for r in plan['records'] if r['available_at'] <= i]
        observations = [r['observation'] for r in visible if r['observation']['status'] != 'error']
        proof = inspect_prefix(plan['task'], plan['public_graph'], observations)
        require(turn['result'] == proof['result'] and turn['provenance'] == proof['provenance']
            and turn['missing_work']['coverage'] == proof['coverage'], 'prefix result or coverage exceeds visible evidence')
        require(turn['visible_record_ids'] == [r['record_id'] for r in visible] and
            turn['used_record_ids'] == list(dict.fromkeys(trace_fingerprint(o) for o in proof['used_observations'])), 'prefix inventory differs')
        previous = plan['tool_events'][i - 1] if i else None
        require(turn['decision'] == _decision(plan['task'], proof, previous, failures), 'prefix decision differs')
        call = deepcopy(proof['next_call']) if turn['decision']['kind'] in ('call', 'retry') else None
        normalization = plan['scope_normalization']
        if call and normalization and call['name'] == 'get_neighbor_layers' and call['arguments']['layer_scope'] == normalization['raw_scope']:
            call['arguments']['layer_scope'] = normalization['canonical_scope']
        require(call == turn['missing_work']['next_call'], 'prefix acquisition differs')
        validate_values(plan['task'], plan['public_graph'], visible, turn)
        if call:
            require(call == plan['tool_events'][i]['call'], 'source acquisition differs')
            failures = failures + 1 if plan['tool_events'][i]['response']['status'] == 'error' else 0
    answer = row['messages'][-1]['content']
    require(all(answer[k] == plan['terminal'][k] for k in ('status', 'provenance', 'result', 'continuation_decision')),
            'plan terminal differs from source-validated row')
    require([m['tool_call'] for m in row['messages'] if 'tool_call' in m] == [e['call'] for e in plan['tool_events']]
            and [m['content'] for m in row['messages'] if m['role'] == 'tool'] == [e['response'] for e in plan['tool_events']],
            'source trajectory differs')


def compile_source_plan(task, observations, labels, context, bundle, transport):
    """Bind the frozen compiler to the row's independently validated transport.

    Its historical transport function assumed the original tiny examples.
    Copying the function's globals supplies this dependency without mutating
    pinned code or shared module state. Every event is still replayed and every
    visible prefix is checked by the separate validator.
    """
    environment = {**execution.compile_plan.__globals__, '_transport': lambda case: deepcopy(transport)}
    compiler = FunctionType(execution.compile_plan.__code__, environment)
    return compiler(task, observations, labels, context, bundle)


def author(coordinate, context, bundle, config):
    case = coordinate['case']; number = int(case.split('.')[-1])
    view, index = context['view'], context['native_index']
    runtime = NeighborLayersRuntime(view, index=index)
    gene, scope = coordinate['gene_id'], coordinate['scope']
    unit, split = gene_split(gene, config['split_policy'])
    require(split == coordinate['split'], 'query gene crossed source split')
    fact = (corpus.MapFact(split, gene, scope, 'incident', 'diagnostic', None, (), unit) if number in (21, 22)
            else corpus._fact(runtime, gene, scope, coordinate['direction'], context['seed']))
    # Cosmetic choices are fixed by the source coordinate, before random row selection.
    wording = int(fingerprint(['wording', coordinate['unit'], config['sampling']['seed']])[:16], 16)
    request, wrapper = wording % 4, (wording // 4) % len(context['bank'][split][_RULES[case][2]])
    if number == 22:
        bank = context['bank']
        narrow = {**bank, split: {**bank[split], 'direct': [bank[split]['direct'][wrapper]]}}
        row = repairs.build_row(view, fact, case, narrow, context['contract'], context['registry'],
            index=index, seed=context['seed'], variant_index=request)
        row['metadata'].update(wrapper_index=wrapper, production_extension=EXTENSION)
    elif case in repairs.CASE_IDS:
        row = repairs.build_row(view, fact, case, context['bank'], context['contract'], context['registry'],
            index=index, seed=context['seed'], variant_index=request)
    elif number == 21:
        row = corpus.build_diagnostic(view, fact, 'direct', request, context['bank'], context['contract'], seed=context['seed'])
    else:
        row = corpus.build_row(view, fact, coordinate['mode'], coordinate['bound'], _RULES[case][2],
            CASE_BINDINGS[case]['variants'][0], request, context['bank'], context['contract'],
            index=index, registry=context['registry'], seed=context['seed'])
    row['metadata']['catalog_case_id'] = case
    if number != 22:
        row = _reword(row, context, wrapper, request)
    validate_native_row(row, context)
    meta = row['metadata']
    task = TraceTask(case, {'multiplex_id': view.multiplex_id, 'gene_id': meta['input_gene'],
        **{k: deepcopy(meta[k]) for k in ('layer_scope', 'direction', 'mode', 'top_k')}, 'cursor': None},
        options={'ranking': meta['ranking']}, framing=meta['framing'], split=split,
        workflow_target=execution.CONTINUATION_TARGET if meta['framing'] == 'step' else None)
    observations = json.loads(row['messages'][1]['content'])['observations']
    plan = compile_source_plan(task, observations, execution.acquisition_labels(row), context, bundle, meta['transport'])
    validate_plan(plan, row, context)
    for i, message in enumerate(m for m in row['messages'][3:] if m['role'] == 'assistant'):
        if meta['layer_scope']['kind'] == 'all':
            text = reasoning.render_turn(plan, i)
            if i == 0:
                text = f"The incident request covers all {len(view.layer_order)} registered layers in the active graph. " + text
            result = plan['turns'][i]['result'] or {}
            if result.get('layers_without_gene'):
                text = text.replace(reasoning.items(result['layers_without_gene']), 'the layers marked absent by the catalog result')
        else:
            text = request_reasoning.render_turn(plan, i)
        message['thinking'] = (render_react_turn(plan, i, lambda: text) if coordinate['domain']=='lattice' else text)
    row['metadata'].update(source_domain=coordinate['domain'], source_representation=context['representation'],
        source_sampling=coordinate['sampling'], source_unit=coordinate['unit'])
    if coordinate['domain']=='lattice':
        return row, plan
    compact = context['wire'].compact_row(row, config['wire_contract_version'])
    require(context['wire'].expand_row(compact, context['contract']) == row, 'catalog codec changed source truth')
    # Expansion is also checked through the unchanged native row validator.
    validate_native_row(context['wire'].expand_row(compact, context['contract']), context)
    return compact, plan['plan_id']


def validate_candidate_row(row, contexts, config):
    """Validator entrypoint for compact rows in this config's source domains."""
    meta = row['metadata']
    if meta['source_domain']=='lattice':
        validate_native_row(row, contexts['lattice'])
        return row
    require(meta['wire_format'] == 'layer_catalog' and meta['tool_contract_version'] == config['wire_contract_version'],
            'unsupported catalog wire contract')
    require(meta['source_domain'] in contexts, 'unknown source domain')
    context = contexts[meta['source_domain']]
    require(meta['source_representation'] == context['representation'], 'source representation changed')
    expanded = context['wire'].expand_row(row, context['contract'])
    validate_native_row(expanded, context)
    return expanded


def row_bytes(row):
    """Preserve native row and message field order in the published training wire."""
    return (json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n').encode()


def restore_row_order(row):
    """Restore contract order in a training copy without changing source values."""
    contract = _ROW_CONTRACT
    require(set(row) == set(contract['rows']['row_keys']), 'unexpected source row fields')
    ordered = {key: deepcopy(row[key]) for key in contract['rows']['row_keys']}
    for message in ordered['messages']:
        if message['role'] == 'assistant' and 'content' in message:
            answer = message['content']
            require(set(answer) == set(contract['answer']['keys']), 'unexpected source answer fields')
            message['content'] = {key: answer[key] for key in contract['answer']['keys']}
    require(ordered == row, 'field ordering changed source values')
    return ordered


def _legacy_work(job):
    from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
    raw, split = job
    original = json.loads(raw)
    row = json.loads(row_bytes(restore_row_order(original)))
    meta = row['metadata']
    routes = {meta['question_family']: {
        'contract_version': meta['tool_contract_version'],
        'system_prompt_sha256': meta['system_prompt_sha256'],
        'tools_sha256': tools_sha256(row['tools']),
    }}
    flatten_row(row, expected_split=split, contract_routes=routes)
    require(row == original, 'ordered legacy copy changed source values')
    measurement = deepcopy(row); measurement['metadata']['split'] = 'train'
    budget = measure_row(measurement, _tokenizer)
    require(not budget['violations'], 'ordered legacy token budget: ' + str(budget['violations']))
    return row, budget


def write_ordered_legacy(staging, workers):
    """Keep immutable legacy bytes and publish separately checked trainer copies."""
    summaries = {}
    with (staging / 'ordered_legacy_checks.jsonl').open('wb') as checks:
        for name, split in [('replay_train.jsonl', 'train'), ('legacy_validation.jsonl', 'validation')]:
            output_name = 'ordered_' + name
            count, maximum = 0, 0
            with (staging / name).open('rb') as source, (staging / output_name).open('wb') as target:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
                    for row, budget in pool.map(_legacy_work, ((raw, split) for raw in source), chunksize=4):
                        target.write(row_bytes(row))
                        checks.write(encoded({'source_file': name, 'row_id': row['row_id'], 'budget': budget}))
                        count += 1; maximum = max(maximum, budget['training_tokens'])
            summaries[output_name] = {'source_file': name, 'rows': count,
                'maximum_serialized_tokens': maximum, 'source_values_unchanged': True,
                'serialized_production_adapter_roundtrips_pass': True}
    return summaries


def _work(coordinate):
    from scripts.audit_world_model_s2_gold_budgets_v3 import measure_row
    try:
        row, plan_id = author(coordinate, _contexts[coordinate['domain']], _bundle, _config)
        row = json.loads(row_bytes(row))
        validate_candidate_row(row, _contexts, _config)
        meta = row['metadata']
        route = {meta['question_family']: {
            'contract_version': meta['tool_contract_version'],
            'system_prompt_sha256': meta['system_prompt_sha256'],
            'tools_sha256': tools_sha256(row['tools']),
        }}
        flat = flatten_row(row, expected_split=coordinate['split'], contract_routes=route)
        require(json.loads(flat['trace_json']) == row, 'production adapter changed the saved row')
        require(not unseen_values(row), f'unseen reasoning values: {unseen_values(row)[:3]}')
        measurement = deepcopy(row); measurement['metadata']['split'] = 'train'
        budget = measure_row(measurement, _tokenizer)
        require(not budget['violations'], 'token budget: ' + ', '.join(budget['violations']))
        return row, {'source_unit': coordinate['unit'], 'plan_id': plan_id, 'budget': budget,
                     'serialized_production_adapter_roundtrip_pass': True}, None
    except (ValueError, KeyError, TypeError, AssertionError) as error:
        return None, coordinate, f'{type(error).__name__}: {str(error)[:300]}'


def build_candidate(config_path, workers, root):
    global _contexts, _bundle, _tokenizer, _config
    _config = config = json.loads(config_path.read_text())
    require(config['family'] == 'S2.4' and workers > 0, 'full-source authoring currently supports S2.4')
    foundation, _contexts, _bundle = prepare(config, root)
    baseline = json.loads(pinned(_bundle['baseline'], root).read_text())
    _tokenizer = load_tokenizer(baseline['tokenizer'])
    output = (root / config['output']).resolve()
    require(output.is_relative_to(root), 'candidate output escapes repository')
    output.parent.mkdir(parents=True, exist_ok=True)
    implementation = {str(p.relative_to(root)): artifact(p) for p in [Path(__file__),
        root / 'runtime/world_model/s2_full_source.py', root / 'runtime/world_model/s2_neighbor_map_reasoning.py',
        root / 'scripts/build_world_model_s2_family_candidate.py']}
    report, summaries, split_subjects = {}, {}, {}
    with tempfile.TemporaryDirectory(prefix='.' + output.name + '-', dir=output.parent) as temporary:
        staging = Path(temporary)
        for split in ('train', 'validation'):
            proposals = [r for r in foundation.records(f'sampling_preview.{split}.jsonl') if r['population'] == 'gene_layer']
            jobs = []
            for case in CASES:
                selected, frame_report = select_frame(case, split, foundation, _contexts, proposals, config)
                require(selected, f'no eligible full-source frame for {split}/{case}')
                jobs.extend(selected); report[f'{split}/{case}'] = frame_report
                print(f'{split}/{case}: frame={frame_report["eligible_semantic_frame"]}, selected={len(selected)}', flush=True)
            counts, rejected = Counter(), defaultdict(Counter)
            semantic, subjects, layers, directions = defaultdict(set), defaultdict(set), defaultdict(set), defaultdict(set)
            maximum_tokens = 0
            with (staging / f'{split}.jsonl').open('wb') as handle, (staging / f'{split}_checks.jsonl').open('wb') as checks:
                with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
                    for coordinate, (row, check, failure) in zip(jobs, pool.map(_work, jobs, chunksize=4)):
                        case = coordinate['case']
                        if failure:
                            rejected[case][failure] += 1
                            continue
                        handle.write(row_bytes(row)); checks.write(encoded({'row_id': row['row_id'], **check}))
                        meta = row['metadata']; counts[case] += 1
                        subjects[case].add(meta['gene_id']); semantic[case].add(meta['source_unit'])
                        selected_scope = _contexts[meta['source_domain']]['view'].layer_order if meta['layer_scope']['kind'] == 'all' else meta['layer_scope']['layer_ids']
                        layers[case].update(selected_scope); directions[case].add(meta['direction'])
                        maximum_tokens = max(maximum_tokens, check['budget']['training_tokens'])
            for case in CASES:
                report[f'{split}/{case}'].update(retained=counts[case], rejections=dict(rejected[case]))
            require(all(counts[c] > 0 for c in CASES), f'{split} has empty cases: ' + str(dict(rejected)))
            summaries[split] = {'rows': sum(counts.values()), 'replacements': sum(counts.values()),
                'maximum_serialized_tokens': maximum_tokens,
                'cases': {case: {'rows': counts[case], 'distinct_subjects': len(subjects[case]),
                    'semantic_units': len(semantic[case]), 'distinct_layers': len(layers[case]),
                    'directions': sorted(directions[case])} for case in CASES}}
            split_subjects[split] = set().union(*subjects.values())
            print(f'{split}: retained {sum(counts.values())}/{len(jobs)} source rows', flush=True)
        require(not split_subjects['train'] & split_subjects['validation'], 'new query subjects cross splits')
        legacy = pinned(config['legacy_validation'], root)
        legacy_subjects = {json.loads(line)['metadata']['gene_id'] for line in legacy.open()}
        require(not split_subjects['train'] & legacy_subjects, 'new training subjects overlap legacy validation')
        (staging / 'legacy_validation.jsonl').write_bytes(legacy.read_bytes())
        protected = {json.loads(line)['new_row_id'] for line in pinned(config['protected_source_changes'], root).open()}
        replay = [line for line in pinned(config['replay_train'], root).open('rb') if json.loads(line)['row_id'] in protected]
        require(len(replay) == len(protected), 'protected replay rows missing')
        require(all(gene_split(json.loads(line)['metadata']['gene_id'], config['split_policy'])[1] == 'train'
                    and json.loads(line)['metadata']['gene_id'] not in split_subjects['validation'] for line in replay),
                'protected replay subjects cross held-out pools')
        (staging / 'replay_train.jsonl').write_bytes(b''.join(replay))
        write_json(staging / 'sampling_report.json', report)
        return publish_candidate(staging, config_path, _contexts, summaries, len(replay), implementation, workers, root)


def publish_candidate(staging, config_path, contexts, summaries, replay_count, implementation, workers, root):
    """Finalize checked fresh files and immutable legacy inputs into one ingredient."""
    from scripts.freeze_world_model_s2_baseline import publish
    config = json.loads(config_path.read_text())
    ordered_legacy = write_ordered_legacy(staging, workers)
    require(all(artifact(root / name) == pin for name, pin in implementation.items()), 'implementation changed during build')
    manifest = {'schema_version': 'mentor-rl-s2-full-source-candidate-v1', 'candidate_id': config['candidate_id'],
            'config': {'path': str(config_path.relative_to(root)), **artifact(config_path)},
            'foundation_build_id': config['foundation_build_id'], 'source_domains': {
                domain: {'multiplex_id': c['view'].multiplex_id, 'graph_version': c['view'].graph_version,
                         'representation': c['representation'], 'genes': len(c['view'].multiplex_nodes),
                         'layers': len(c['view'].layers), 'receipt': c['receipt']} for domain, c in contexts.items()},
            'splits': summaries, 'protected_replay_rows': replay_count, 'legacy_validation_unchanged': True,
            'validator': 'runtime.world_model.s2_full_source_corpus.validate_candidate_row',
            'validation_cohort': 'new held-out full-source subjects, additional to unchanged legacy validation',
            'source_and_visible_prefix_checks_pass': True, 'lossless_catalog_roundtrip_pass': True,
            'fresh_serialized_production_adapter_roundtrips_pass': True,
            'ordered_legacy_files': ordered_legacy,
            'all_published_gold_budgets_pass': True, 'train_validation_subject_overlap': 0,
            'sampling_probability_note': 'Conditional frame selection and first-stage anchor probabilities are recorded separately. No unconditional semantic inclusion probability is claimed.',
            'production_ready': False, 'remaining': ['Full S2 v5 assembly, corpus-wide replay/mixture checks and evaluator integration',
                'Training and generation evaluation; no accuracy improvement has been measured'],
            'code': implementation, 'files': {p.name: artifact(p) for p in sorted(staging.iterdir())}}
    manifest['build_id'] = fingerprint(manifest)
    write_json(staging / 'manifest.json', manifest)
    publish(staging, (root / config['output']).resolve())
    return manifest
